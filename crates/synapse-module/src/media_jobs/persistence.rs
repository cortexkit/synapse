use super::*;
use crate::sqlite_integer::{row_optional_u64, row_u64, sql_i64};
use std::ffi::{OsStr, OsString};

pub(super) fn db<T>(
    state: &ModuleState,
    f: impl FnOnce(&rusqlite::Connection) -> rusqlite::Result<T>,
) -> Answer<T> {
    state.store.sqlite().with_conn(f).map_err(internal)
}
pub(super) fn mutate<T>(
    state: &ModuleState,
    f: impl FnOnce(&rusqlite::Transaction<'_>) -> rusqlite::Result<T>,
) -> Answer<T> {
    state.store.sqlite().with_conn_fenced(f).map_err(internal)
}
pub(super) fn directory(state: &ModuleState) -> Answer<PathBuf> {
    let path: String = db(state, |c| {
        c.query_row("PRAGMA database_list", [], |r| r.get(2))
    })?;
    let root = PathBuf::from(path)
        .parent()
        .ok_or_else(|| internal("store has no data directory"))?
        .join("media-audio");
    fs::create_dir_all(&root).map_err(internal)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).map_err(internal)?;
    }
    Ok(root)
}
pub(super) fn new_id(state: &ModuleState) -> Answer<String> {
    db(state, |c| {
        c.query_row("SELECT lower(hex(randomblob(16)))", [], |r| r.get(0))
    })
}
/// Ids become file names, so nothing else may reach a path.
pub(super) fn is_object_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
}
/// The file of a recording.
fn path(state: &ModuleState, id: &str) -> Answer<PathBuf> {
    if !is_object_id(id) {
        return Err(fault("unknown_object", None));
    }
    Ok(directory(state)?.join(id))
}
fn create(state: &ModuleState, id: &str, bytes: &[u8]) -> Answer<()> {
    results::create_file(&path(state, id)?, bytes).map_err(|error| {
        // A full disk can cut the file off. No row names it, so nobody else
        // would delete it before the next start.
        remove_file(state, id);
        internal(error)
    })
}
/// The name of an object's file in the media-audio folder.
fn file_name(kind: &str, id: &str) -> String {
    if kind == "result" {
        results::file_name(id)
    } else {
        id.to_owned()
    }
}
/// Files no row refers to that could not be deleted yet. They count against the
/// storage limit until they are gone.
pub(super) type Leftovers = Mutex<BTreeSet<OsString>>;

fn try_remove(state: &ModuleState, name: &OsStr) -> std::io::Result<()> {
    let folder = directory(state).map_err(|e| std::io::Error::other(e.0.to_string()))?;
    match fs::remove_file(folder.join(name)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        removed => removed,
    }
}
/// Removes a file no row refers to. A file that can't be deleted now, for
/// example because another program holds it open on Windows, is remembered and
/// tried again once a minute.
pub(super) fn remove_file(state: &ModuleState, name: impl AsRef<OsStr>) {
    let name = name.as_ref();
    if let Err(error) = try_remove(state, name) {
        tracing::warn!(file = %name.display(), %error,
            "a leftover speech file could not be deleted; maintenance tries again");
        let mut leftovers = state.runtime.media.leftovers.lock().unwrap();
        leftovers.insert(name.to_owned());
    }
}
pub(super) fn retry_leftovers(state: &ModuleState) {
    let mut leftovers = state.runtime.media.leftovers.lock().unwrap();
    leftovers.retain(|name| try_remove(state, name).is_err());
}

/// Whether a queued or running job still needs object `o`.
const IN_USE: &str =
    "EXISTS(SELECT 1 FROM media_jobs j WHERE j.object_id=o.id AND j.state IN ('queued','running'))";
/// Whether a job has not ended, or is still kept at the time that the statement
/// gets as its third parameter. The column `expired` alone can't tell, because
/// only the sweep sets it.
const JOB_CURRENT: &str = "(state IN ('queued','running') OR retained_ms>?3)";

/// By how much `bytes` more exceed the storage limit.
fn missing_room(state: &ModuleState, bytes: u64) -> Answer<u64> {
    let reserved: u64 = db(state, |c| {
        c.query_row(
            "SELECT coalesce(sum(bytes),0) FROM media_objects WHERE state != 'gone'",
            [],
            |r| row_u64(r, 0),
        )
    })?;
    let folder = directory(state)?;
    let undeleted: u64 = {
        let leftovers = state.runtime.media.leftovers.lock().unwrap();
        let size = |name: &OsString| fs::metadata(folder.join(name)).map_or(0, |file| file.len());
        leftovers.iter().map(size).sum()
    };
    Ok(reserved
        .saturating_add(undeleted)
        .saturating_add(bytes)
        .saturating_sub(STORAGE_MAX))
}
/// The recordings that a new object takes the place of. Their rows end in the
/// transaction that records the new object, and only after it their files are
/// deleted. So a request that is refused or can't be recorded costs nobody a
/// recording, and a crash in between leaves only files that the next start
/// deletes.
#[derive(Debug, Default)]
pub(super) struct Room(Vec<String>);
impl Room {
    pub(super) fn take(&self, t: &rusqlite::Transaction<'_>) -> rusqlite::Result<()> {
        for id in &self.0 {
            t.execute("UPDATE media_objects SET state='gone' WHERE id=?1", [id])?;
        }
        Ok(())
    }
    pub(super) fn delete_files(self, state: &ModuleState) {
        for id in self.0 {
            remove_file(state, file_name("audio", &id));
        }
    }
}
/// Finds room for `bytes` more within the storage limit. Returns the recordings
/// to give up for that, no more than needed. Those of finished jobs come first,
/// the longest unused first: their result is stored, and a repeated submit
/// compares hashes, so nothing needs the audio any more. After those come uploads
/// that have been silent for `UPLOAD_IDLE_MS`, the longest silent first. Refuses
/// if all of them together wouldn't make enough room. This deletes only what has
/// expired. Call under the media gate, and hold it until the room is used.
pub(super) fn find_room(state: &ModuleState, bytes: u64) -> Answer<Room> {
    if missing_room(state, bytes)? == 0 {
        return Ok(Room::default());
    }
    let now = clock_ms(state);
    sweep(state, now)?;
    let mut missing = missing_room(state, bytes)?;
    if missing == 0 {
        return Ok(Room::default());
    }
    let expendable: Vec<(String, u64)> = db(state, |c| {
        let mut q = c.prepare(&format!(
            "SELECT id,bytes FROM media_objects o WHERE kind='audio' AND (
                 (state='committed' AND NOT {IN_USE}
                  AND EXISTS(SELECT 1 FROM media_jobs j WHERE j.object_id=o.id))
                 OR (state='open' AND retained_ms<=?1))
             ORDER BY state='open',retained_ms,rowid"
        ))?;
        let rows = q
            .query_map([sql_i64(silent_until(now))?], |r| {
                Ok((r.get(0)?, row_u64(r, 1)?))
            })?
            .collect();
        rows
    })?;
    let mut room = Room::default();
    for (id, size) in expendable {
        room.0.push(id);
        missing = missing.saturating_sub(size);
        if missing == 0 {
            return Ok(room);
        }
    }
    Err(no_room(state, now)?)
}
/// An open upload's row holds the end of its hour, counted from its last data.
/// Uploads that end by this time have been silent for `UPLOAD_IDLE_MS`.
fn silent_until(now: u64) -> u64 {
    now.saturating_add(RETENTION_MS - UPLOAD_IDLE_MS)
}
/// The refusal of a new recording for lack of room, with the wait until the next
/// moment at which more can be had: an object expires, or an upload has been
/// silent long enough to be given up.
fn no_room(state: &ModuleState, now: u64) -> Answer<Fault> {
    let next: Option<u64> = db(state, |c| {
        c.query_row(
            &format!(
                "SELECT min(CASE WHEN state='open' AND retained_ms>?2
                            THEN retained_ms-(?2-?1) ELSE retained_ms END)
                 FROM media_objects o
                 WHERE state IN ('open','committed') AND retained_ms>?1 AND NOT {IN_USE}"
            ),
            [sql_i64(now)?, sql_i64(silent_until(now))?],
            |r| row_optional_u64(r, 0),
        )
    })?;
    let mut full = fault("queue_full", None);
    full.0["message"] = json!(
        "There is no room for another recording right now. Try again after the given wait, when an older one can make room."
    );
    // Without such a moment in sight, all space belongs to jobs that are still
    // waiting or running; one of them may be done in a minute.
    full.0["detail"]["retry_after_ms"] = json!(next.map_or(60_000, |at| at - now));
    Ok(full)
}
#[derive(Debug)]
struct Object {
    id: String,
    mime: String,
    bytes: u64,
    sha256: String,
    state: String,
    received: u64,
    kind: String,
}
/// The object as callers may see it. One whose time is over counts as gone, even
/// if the sweep hasn't deleted its file yet, and so does an upload that a
/// certification rerun has claimed.
fn object(state: &ModuleState, owner: &str, id: &str, code: &str) -> Answer<Object> {
    db(state, |c| c.query_row(&format!("SELECT id,mime,bytes,sha256,CASE WHEN state='rerun' OR (state IN ('open','committed') AND retained_ms<=?3 AND NOT {IN_USE}) THEN 'gone' ELSE state END,received,kind FROM media_objects o WHERE owner=?1 AND id=?2"), params![owner,id,sql_i64(clock_ms(state))?], |r| Ok(Object {id:r.get(0)?,mime:r.get(1)?,bytes:row_u64(r, 2)?,sha256:r.get(3)?,state:r.get(4)?,received:row_u64(r, 5)?,kind:r.get(6)?})).optional())?.ok_or_else(|| fault(code,None))
}
/// The recording was deleted: its time was over, or another one needed the
/// space. `code` is `upload_gone` for the upload itself and `unknown_object` for
/// a request that names it as an object, as the media contract has it.
fn gone(code: &str) -> Fault {
    let mut error = fault(code, None);
    error.0["message"] = json!("This recording is no longer stored. Upload it again.");
    error
}
fn usable(o: &Object) -> Answer<()> {
    match o.state.as_str() {
        "committed" => Ok(()),
        "open" => Err(fault("upload_not_committed", None)),
        "gone" if o.kind == "audio" => Err(gone("unknown_object")),
        _ => Err(fault("unknown_object", None)),
    }
}
/// Starts the retention hour again for the job or object `id`, and for
/// everything that belongs to the same job: the job, its recording and its
/// result expire together. A job whose time is over already stays expired.
fn extend(state: &ModuleState, id: &str, now: u64) -> Answer<()> {
    let jobs =
        format!("expired=0 AND {JOB_CURRENT} AND (id=?1 OR object_id=?1 OR result_object=?1)");
    mutate(state, |t| {
        let retained = sql_i64(now.saturating_add(RETENTION_MS))?;
        let now = sql_i64(now)?;
        t.execute(
            &format!(
                "UPDATE media_objects SET retained_ms=max(retained_ms,?2) WHERE id=?1
                 OR id IN (SELECT object_id FROM media_jobs WHERE {jobs})
                 OR id IN (SELECT result_object FROM media_jobs WHERE {jobs})"
            ),
            params![id, retained, now],
        )?;
        t.execute(
            &format!("UPDATE media_jobs SET retained_ms=max(retained_ms,?2) WHERE {jobs}"),
            params![id, retained, now],
        )?;
        Ok(())
    })
}

pub(super) fn upload_begin(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    let p: objects::UploadBeginRequest = parse(p, "params")?;
    if p.mime.is_empty() || p.mime.chars().count() > 256 {
        return Err(invalid("mime"));
    }
    if !objects::sha256_is_valid(&p.sha256) {
        return Err(invalid("sha256"));
    }
    if p.bytes > UPLOAD_MAX {
        return Err(fault("input_too_large", Some("audio")));
    }
    let room = find_room(state, p.bytes)?;
    let id = new_id(state)?;
    create(state, &id, &[])?;
    let result = mutate(state, |t| {
        room.take(t)?;
        t.execute("INSERT INTO media_objects(id,owner,mime,bytes,sha256,state,retained_ms) VALUES(?1,?2,?3,?4,?5,'open',?6)",params![id,owner,p.mime,sql_i64(p.bytes)?,p.sha256,sql_i64(clock_ms(state).saturating_add(RETENTION_MS))?])?;
        Ok(())
    });
    if result.is_err() {
        remove_file(state, &id);
    }
    result?;
    room.delete_files(state);
    Ok(json!({"upload_id":id}))
}
/// The lock of one upload. Its appends and its commit write and read the file
/// without the media gate, so they take turns with this instead. Take it before
/// the gate, never while holding the gate.
fn upload_turn(runtime: &RuntimeState, id: &str) -> Arc<Mutex<()>> {
    let mut uploads = runtime.media.uploads.lock().expect("upload turns");
    uploads.retain(|_, turn| Arc::strong_count(turn) > 1);
    uploads.entry(id.to_owned()).or_default().clone()
}
/// The upload, unless its recording was deleted. Whoever worked on the file
/// without the gate asks again before changing the row, because the upload can be
/// given up meanwhile.
fn kept_upload(state: &ModuleState, owner: &str, id: &str) -> Answer<Object> {
    let o = object(state, owner, id, "unknown_upload")?;
    if o.state == "gone" {
        return Err(gone("upload_gone"));
    }
    Ok(o)
}
/// Writes `bytes` at `offset` and cuts off what follows. The database is
/// authoritative after an interrupted append, so this overwrites a file tail
/// that it never recorded.
fn write_at(path: &Path, offset: u64, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = fs::OpenOptions::new().write(true).open(path)?;
    f.set_len(offset)?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(bytes)?;
    f.sync_all()
}
/// Size and SHA-256 of a file, without holding the file in memory.
fn hash_file(path: &Path) -> std::io::Result<(u64, String)> {
    let mut hash = Sha256::new();
    let bytes = std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok((bytes, format!("{:x}", hash.finalize())))
}
pub(super) fn upload_append(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    let p: objects::UploadAppendRequest = parse(p, "params")?;
    let turn = upload_turn(&state.runtime, &p.upload_id);
    let _turn = turn.lock().expect("upload turn");
    let o = {
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        kept_upload(state, owner, &p.upload_id)?
    };
    if o.state != "open" {
        return Err(invalid("upload_id"));
    }
    let bytes = objects::check_upload_append(&p, o.received).map_err(|e| {
        let mut error = fault(&e.code, None);
        if e.code == "upload_offset_mismatch" {
            error.0["detail"]["received"] = json!(o.received);
        }
        error
    })?;
    let received = o.received.saturating_add(bytes.len() as u64);
    if received > o.bytes {
        return Err(fault("upload_size_mismatch", None));
    }
    let written =
        path(state, &o.id).and_then(|path| write_at(&path, o.received, &bytes).map_err(internal));
    let _gate = state.runtime.media.gate.lock().expect("media gate");
    kept_upload(state, owner, &p.upload_id)?;
    written?;
    mutate(state, |t| {
        t.execute(
            "UPDATE media_objects SET received=?2,retained_ms=?3 WHERE id=?1",
            params![
                o.id,
                sql_i64(received)?,
                sql_i64(clock_ms(state).saturating_add(RETENTION_MS))?
            ],
        )?;
        Ok(())
    })?;
    Ok(json!({"received":received}))
}
pub(super) fn upload_status(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    let p: objects::UploadStatusRequest = parse(p, "params")?;
    let o = object(state, owner, &p.upload_id, "unknown_upload")?;
    Ok(json!({"state":o.state,"received":o.received}))
}
pub(super) fn upload_commit(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    let p: objects::UploadCommitRequest = parse(p, "params")?;
    let turn = upload_turn(&state.runtime, &p.upload_id);
    let _turn = turn.lock().expect("upload turn");
    let o = {
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        kept_upload(state, owner, &p.upload_id)?
    };
    if o.state == "open" {
        // The file can hold bytes of an append that was refused at the end. Only
        // the recorded count says what the caller was told has arrived.
        if o.received != o.bytes {
            return Err(fault("upload_size_mismatch", None));
        }
        let hashed = path(state, &o.id).and_then(|path| hash_file(&path).map_err(internal));
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        kept_upload(state, owner, &p.upload_id)?;
        let (bytes, sha256) = hashed?;
        if bytes != o.bytes {
            return Err(fault("upload_size_mismatch", None));
        }
        if sha256 != o.sha256 {
            return Err(fault("upload_sha256_mismatch", None));
        }
        mutate(state, |t| {
            t.execute(
                "UPDATE media_objects SET state='committed',retained_ms=?2 WHERE id=?1",
                params![o.id, sql_i64(clock_ms(state).saturating_add(RETENTION_MS))?],
            )?;
            Ok(())
        })?;
    }
    Ok(json!({"state":"committed","sha256":o.sha256,"mime":o.mime,"bytes":o.bytes}))
}
pub(super) fn read(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    let p: objects::ReadRequest = parse(p, "params")?;
    let o = object(state, owner, &p.object_id, "unknown_object")?;
    usable(&o)?;
    objects::check_read(&p, o.bytes).map_err(|e| fault(&e.code, e.field.as_deref()))?;
    let bytes = if o.kind == "result" {
        let output = results::read(state, &o.id)?;
        let end = (p.offset + p.length).min(output.len() as u64) as usize;
        output[p.offset as usize..end].to_vec()
    } else {
        read_recording(state, &o.id, p.offset, p.length.min(o.bytes - p.offset))?
    };
    extend(state, &o.id, clock_ms(state))?;
    Ok(json!({"data":base64_encode(&bytes)}))
}
pub(super) fn audio_bytes(
    state: &ModuleState,
    owner: &str,
    audio: &objects::MediaValue,
) -> Answer<Vec<u8>> {
    match check_audio(state, owner, audio)? {
        Some(bytes) => Ok(bytes),
        None => read_object(state, audio),
    }
}

/// Returns inline audio decoded, or checks an uploaded object against the
/// stated facts and returns `None`; its bytes are read by `read_object`,
/// outside the media gate.
pub(super) fn check_audio(
    state: &ModuleState,
    owner: &str,
    audio: &objects::MediaValue,
) -> Answer<Option<Vec<u8>>> {
    if let Some(data) = &audio.data {
        return STANDARD
            .decode(data)
            .map(Some)
            .map_err(|_| invalid("audio"));
    }
    let o = object(
        state,
        owner,
        audio.object_id.as_deref().unwrap_or(""),
        "unknown_object",
    )?;
    usable(&o)?;
    for (field, equal) in [
        ("mime", audio.mime == o.mime),
        ("bytes", audio.bytes == o.bytes),
        ("sha256", audio.sha256 == o.sha256),
    ] {
        if !equal {
            let _ = field;
            return Err(fault("object_mismatch", Some("input.audio")));
        }
    }
    Ok(None)
}

/// Reads the whole recording of a request that passed `check_audio`.
pub(super) fn read_object(state: &ModuleState, audio: &objects::MediaValue) -> Answer<Vec<u8>> {
    let id = audio.object_id.as_deref().unwrap_or("");
    read_recording(state, id, 0, audio.bytes)
}

/// Reads `length` bytes of a recording that the store has. Only a missing file
/// means that the caller has to upload it again: another program, such as a
/// virus scanner, can hold a file for a moment.
fn read_recording(state: &ModuleState, id: &str, offset: u64, length: u64) -> Answer<Vec<u8>> {
    let path = path(state, id)?;
    let read = fs::File::open(path).and_then(|mut file| {
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::with_capacity(usize::try_from(length).unwrap_or(0));
        file.take(length).read_to_end(&mut bytes)?;
        Ok(bytes)
    });
    match read {
        Ok(bytes) if bytes.len() as u64 == length => Ok(bytes),
        Ok(_) => {
            let mut damaged = fault("store_failure", None);
            damaged.0["message"] = json!("The stored recording is damaged. Upload it again.");
            Err(damaged)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Err(fault("unknown_object", None))
        }
        Err(error) => {
            tracing::warn!(object_id = %id, %error, "speech recording could not be read");
            Err(results::busy(
                "The recording can't be read right now. Try again in a moment.",
            ))
        }
    }
}

/// Writes inline audio to a new object file before the media gate is taken
/// to record the job. `discard` removes it if admission then refuses.
pub(super) fn stage(state: &ModuleState, bytes: &[u8]) -> Answer<String> {
    let id = new_id(state)?;
    create(state, &id, bytes)?;
    Ok(id)
}

pub(super) fn discard(state: &ModuleState, id: &str) {
    remove_file(state, id);
}

/// The deadline while the job is in the given active state, or `None` if it
/// moved on, was cancelled or expired.
pub(super) fn active_deadline(
    state: &ModuleState,
    id: &str,
    status: &str,
) -> Answer<Option<Option<u64>>> {
    let _gate = state.runtime.media.gate.lock().expect("media gate");
    check_deadline(state, id, clock_ms(state))?;
    db(state, |c| {
        c.query_row(
            "SELECT deadline_ms FROM media_jobs WHERE id=?1 AND state=?2",
            params![id, status],
            |r| row_optional_u64(r, 0),
        )
        .optional()
    })
}

/// The members in which a repeated submit must equal the first one.
const BOUND: [&str; 6] = [
    "kind",
    "input",
    "model",
    "decision_id",
    "deadline_ms",
    "agent_id",
];

pub(super) fn binding(p: &Value) -> Value {
    let mut result = json!({});
    // Hash each request member independently so replays can name the first
    // changed field without persisting inline recordings in the backup store.
    for key in BOUND {
        result[key] = json!(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&p[key]).expect("JSON member"))
        ));
    }
    result
}
pub(super) fn replay(
    state: &ModuleState,
    owner: &str,
    client: &str,
    binding: &Value,
) -> Answer<Option<String>> {
    let cutoff = clock_ms(state).saturating_sub(TOMBSTONE_MS);
    let row: Option<(String, String, bool)> = db(state, |c| {
        c.query_row(
            &format!(
                "SELECT id,binding,NOT {JOB_CURRENT} FROM media_jobs WHERE owner=?1 AND client_id=?2"
            ),
            params![owner, client, sql_i64(cutoff)?],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()
    })?;
    let Some((id, old, forgotten)) = row else {
        return Ok(None);
    };
    if forgotten {
        // The next sweep would delete the row, but the client_job_id is free now.
        mutate(state, |t| {
            t.execute("DELETE FROM media_jobs WHERE id=?1", [&id])
        })?;
        return Ok(None);
    }
    let old: Value = serde_json::from_str(&old).map_err(internal)?;
    for key in BOUND {
        // A job from before an update may lack a member that is bound since.
        if old.get(key).is_some_and(|old| *old != binding[key]) {
            return Err(fault("client_job_id_reuse", Some(key)));
        }
    }
    Ok(Some(id))
}
pub(super) fn check_lane_capacity(state: &ModuleState, lane: &str) -> Answer<()> {
    let n: u64 = db(state, |c| {
        c.query_row(
            "SELECT count(*) FROM media_jobs WHERE lane=?1 AND state IN ('queued','running') AND (deadline_ms IS NULL OR deadline_ms>?2)",
            params![lane, sql_i64(clock_ms(state))?],
            |r| row_u64(r, 0),
        )
    })?;
    if n >= LANE_MAX {
        Err(fault("queue_full", None))
    } else {
        Ok(())
    }
}
/// Records the job, and for inline audio the object staged by `stage`. Only a
/// valid recording gets here, so only now older ones make room for it. Call
/// under the media gate.
#[allow(clippy::too_many_arguments)]
pub(super) fn admit(
    state: &ModuleState,
    owner: &str,
    request: &SubmitRequest,
    binding: &Value,
    lane: &str,
    audio: &objects::MediaValue,
    staged: Option<&str>,
) -> Answer<String> {
    let new_object = staged.is_some();
    let room = if new_object {
        find_room(state, audio.bytes)?
    } else {
        Room::default()
    };
    let id = new_id(state)?;
    let object_id = match staged {
        Some(id) => id.to_owned(),
        None => audio.object_id.clone().unwrap_or_default(),
    };
    let now = clock_ms(state);
    mutate(state, |t| {
        if new_object {
            room.take(t)?;
            t.execute("INSERT INTO media_objects(id,owner,mime,bytes,sha256,state,received,retained_ms) VALUES(?1,?2,?3,?4,?5,'committed',?4,?6)",params![object_id,owner,audio.mime,sql_i64(audio.bytes)?,audio.sha256,sql_i64(now.saturating_add(RETENTION_MS))?])?;
        }
        t.execute("INSERT INTO media_jobs(id,owner,client_id,binding,lane,object_id,state,accepted_ms,deadline_ms,retained_ms) VALUES(?1,?2,?3,?4,?5,?6,'queued',?7,?8,?9)",params![id,owner,request.client_job_id,binding.to_string(),lane,object_id,sql_i64(now)?,request.deadline_ms.map(|d|sql_i64(now.saturating_add(d))).transpose()?,sql_i64(now.saturating_add(RETENTION_MS))?])?;
        t.execute(
            "UPDATE media_objects SET retained_ms=max(retained_ms,?2) WHERE id=?1",
            params![object_id, sql_i64(now.saturating_add(RETENTION_MS))?],
        )?;
        Ok(())
    })?;
    room.delete_files(state);
    Ok(id)
}

pub(super) fn failure(e: Fault) -> Value {
    let mut value = json!({"code":e.0["code"],"class":e.0["detail"]["class"],"message":e.0["message"].as_str().unwrap_or("media failure").chars().take(1024).collect::<String>()});
    let mut detail = e.0["detail"].clone();
    if let Some(retry) = detail
        .as_object_mut()
        .and_then(|m| m.remove("retry_after_ms"))
    {
        value["retry_after_ms"] = retry;
    }
    if let Some(map) = detail.as_object_mut() {
        map.remove("class");
    }
    if detail != json!({}) {
        value["detail"] = detail;
    }
    value
}
/// A stored failure as `media.status` answers it, and its causes, which stand
/// beside it. The media contract allows only strings of up to 256 characters
/// in a failure's detail; its reader refuses the whole answer otherwise.
fn split_failure(mut failure: Value) -> (Value, Option<Value>) {
    let Some(detail) = failure.get_mut("detail").and_then(Value::as_object_mut) else {
        return (failure, None);
    };
    let causes = detail.remove("causes");
    detail.retain(|_, value| !value.is_null());
    for value in detail.values_mut() {
        let text = match value.take() {
            Value::String(text) => text,
            other => other.to_string(),
        };
        *value = json!(text.chars().take(256).collect::<String>());
    }
    if detail.is_empty() {
        failure
            .as_object_mut()
            .expect("it has a detail")
            .remove("detail");
    }
    (failure, causes)
}

pub(super) fn start(state: &ModuleState, id: &str) -> Answer<bool> {
    let _gate = state.runtime.media.gate.lock().expect("media gate");
    check_deadline(state, id, clock_ms(state))?;
    mutate(state, |t| {
        Ok(t.execute(
            "UPDATE media_jobs SET state='running' WHERE id=?1 AND state='queued'",
            [id],
        )? == 1)
    })
}
/// Ends job `id` if its deadline has passed. A look at the one row is enough
/// for nearly every call.
pub(super) fn check_deadline(state: &ModuleState, id: &str, now: u64) -> Answer<()> {
    let overdue: bool = db(state, |c| {
        c.query_row(
            "SELECT EXISTS(SELECT 1 FROM media_jobs WHERE id=?1 AND state IN ('queued','running') AND deadline_ms<=?2)",
            params![id, sql_i64(now)?],
            |r| r.get(0),
        )
    })?;
    if overdue {
        expire_deadlines(state, now)?;
    }
    Ok(())
}
fn expire_deadlines(state: &ModuleState, now: u64) -> Answer<()> {
    let error = failure(fault("deadline_exceeded", None)).to_string();
    let expired = mutate(state, |t| {
        t.execute("UPDATE media_objects SET retained_ms=max(retained_ms,?1) WHERE id IN (SELECT object_id FROM media_jobs WHERE state IN ('queued','running') AND deadline_ms <= ?2)",params![sql_i64(now.saturating_add(RETENTION_MS))?,sql_i64(now)?])?;
        t.execute("UPDATE media_jobs SET state='failed',failure=?1,retained_ms=?2 WHERE state IN ('queued','running') AND deadline_ms<=?3",params![error,sql_i64(now.saturating_add(RETENTION_MS))?,sql_i64(now)?])
    })?;
    if expired > 0 {
        // Queued jobs waiting for their lane re-check their state on this signal.
        state.runtime.media.changed.notify_waiters();
    }
    Ok(())
}
pub(super) fn job_answer(
    state: &ModuleState,
    owner: &str,
    method: &str,
    p: Value,
) -> Answer<Value> {
    let id = string(&p, "job_id")?;
    let now = clock_ms(state);
    check_deadline(state, id, now)?;
    let row: Option<(String, Option<String>, Option<String>, String)> = db(state, |c| {
        c.query_row(&format!("SELECT state,result_object,failure,object_id FROM media_jobs WHERE owner=?1 AND id=?2 AND expired=0 AND {JOB_CURRENT}"),params![owner,id,sql_i64(now)?],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?,r.get(3)?))).optional()
    })?;
    let Some((status, result, error, object)) = row else {
        return Err(fault("unknown_job", None));
    };
    if method == "media.cancel" {
        if status == "queued" || status == "running" {
            mutate(state, |t| {
                t.execute("UPDATE media_jobs SET state='cancelled',retained_ms=?2 WHERE id=?1 AND state IN ('queued','running')",params![id,sql_i64(clock_ms(state).saturating_add(RETENTION_MS))?])?;
                Ok(())
            })?;
            // A queued job waiting for its lane stops waiting on this signal.
            state.runtime.media.changed.notify_waiters();
            extend(state, &object, clock_ms(state))?;
            return Ok(json!({"status":"cancelled"}));
        }
        return Ok(json!({"status":status}));
    }
    if method == "media.status" {
        let mut v = json!({"status":status});
        if let Some(error) = error {
            let (failure, causes) = split_failure(serde_json::from_str(&error).map_err(internal)?);
            v["failure"] = failure;
            if let Some(causes) = causes {
                v["causes"] = causes;
            }
        }
        return Ok(v);
    }
    if status != "done" {
        let mut e = fault("job_not_done", None);
        e.0["detail"]["class"] = json!(if matches!(status.as_str(), "queued" | "running") {
            "transient"
        } else {
            "permanent"
        });
        e.0["detail"]["status"] = json!(status);
        return Err(e);
    }
    let answer = results::answer(state, result.as_deref())?;
    extend(state, id, clock_ms(state))?;
    Ok(answer)
}

pub(super) fn observation(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    if !state.runtime.certify_observation {
        return Err(fault("certify_observation_disabled", None));
    }
    let id = string(&p, "job_id")?;
    let part = string(&p, "part")?;
    if !matches!(part, "encoder_output" | "decode_trace") {
        return Err(invalid("part"));
    }
    let page = p["page"].as_u64().ok_or_else(|| invalid("page"))?;
    let known: bool = db(state, |c| {
        c.query_row(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM media_jobs WHERE owner=?1 AND id=?2 AND expired=0 AND {JOB_CURRENT})"
            ),
            params![owner, id, sql_i64(clock_ms(state))?],
            |r| r.get(0),
        )
    })?;
    if !known {
        return Err(fault("unknown_job", None));
    }
    let data: Option<Vec<u8>> = db(state, |c| {
        c.query_row(
            "SELECT data FROM media_observation_pages WHERE job_id=?1 AND part=?2 AND page=?3",
            params![id, part, sql_i64(page)?],
            |r| r.get(0),
        )
        .optional()
    })?;
    let data = data.ok_or_else(|| invalid("page"))?;
    Ok(json!({"data":base64_encode(&data)}))
}

/// Ends overdue jobs and deletes what nobody can use any more. Calls check only
/// the job or object they name, so nothing waits for this: it runs once a
/// minute, and before a new recording is refused for lack of room.
pub(super) fn sweep(state: &ModuleState, now: u64) -> Answer<()> {
    expire_deadlines(state, now)?;
    let tombstone_cutoff = now.saturating_sub(TOMBSTONE_MS);
    let expired: Vec<(String, String)> = mutate(state, |t| {
        let expired = {
            let mut q = t.prepare(&format!(
                "UPDATE media_objects AS o SET state='gone'
                 WHERE state IN ('open','committed') AND retained_ms<=?1 AND NOT {IN_USE}
                 RETURNING kind,id"
            ))?;
            let rows = q.query_map([sql_i64(now)?], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        t.execute("DELETE FROM media_observation_pages WHERE job_id IN (SELECT id FROM media_jobs WHERE expired=0 AND state NOT IN ('queued','running') AND retained_ms<=?1)",[sql_i64(now)?])?;
        // An expired job keeps only its replay binding and id, so a replay
        // inside the tombstone window still returns the original id.
        t.execute("UPDATE media_jobs SET result_object=NULL,failure=NULL,transcribe_measurements=NULL,transcribe_fingerprint=NULL,expired=1 WHERE expired=0 AND state NOT IN ('queued','running') AND retained_ms<=?1",[sql_i64(now)?])?;
        // Metadata is bounded by live work plus one tombstone window: after it
        // the client_job_id is free again and a replay starts new work.
        t.execute(
            "DELETE FROM media_jobs WHERE expired=1 AND retained_ms<=?1",
            [sql_i64(tombstone_cutoff)?],
        )?;
        // Gone objects keep their row for the same window, so a lost upload
        // still answers upload_gone rather than unknown_upload until then.
        t.execute("DELETE FROM media_objects WHERE state='gone' AND retained_ms<=?1 AND NOT EXISTS(SELECT 1 FROM media_jobs WHERE object_id=media_objects.id)",[sql_i64(tombstone_cutoff)?])?;
        Ok(expired)
    })?;
    for (kind, id) in expired {
        remove_file(state, file_name(&kind, &id));
    }
    // What a rerun left behind that couldn't delete its upload or never ran.
    let claimed: Vec<String> = db(state, |c| {
        let mut q = c.prepare("SELECT id FROM media_objects WHERE state='rerun'")?;
        let ids = q.query_map([], |r| r.get(0))?.collect();
        ids
    })?;
    for id in claimed {
        let running = state.runtime.media.reruns.lock().expect("media reruns");
        if !running.contains(&id) {
            drop(running);
            delete_rerun(state, &id)?;
        }
    }
    Ok(())
}
pub(super) fn recover(state: &ModuleState) -> Answer<()> {
    let root = directory(state)?;
    let now = clock_ms(state);
    let error =
        failure(fault("module_restarted", None).because(causes::work_interrupted())).to_string();
    mutate(state, |t| {
        t.execute("UPDATE media_objects SET retained_ms=max(retained_ms,?1) WHERE id IN (SELECT object_id FROM media_jobs WHERE state IN ('queued','running'))",[sql_i64(now.saturating_add(RETENTION_MS))?])?;
        t.execute("UPDATE media_jobs SET state='failed',failure=?1,retained_ms=?2 WHERE state IN ('queued','running')",params![error,sql_i64(now.saturating_add(RETENTION_MS))?])?;
        t.execute(
            "UPDATE media_objects SET state='gone' WHERE state IN ('open','rerun')",
            [],
        )?;
        Ok(())
    })?;
    let keep: BTreeSet<String> = db(state, |c| {
        let mut q = c.prepare("SELECT kind,id FROM media_objects WHERE state='committed'")?;
        let names = q
            .query_map([], |r| {
                Ok(file_name(&r.get::<_, String>(0)?, &r.get::<_, String>(1)?))
            })?
            .collect();
        names
    })?;
    // No file here may stop the start: without this loop the engine runs just as
    // well, and maintenance tries again to delete what stays.
    match fs::read_dir(root) {
        Ok(entries) => {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if !keep.contains(name.to_string_lossy().as_ref()) {
                    remove_file(state, name);
                }
            }
        }
        Err(error) => {
            tracing::warn!(%error, "leftover speech files could not be listed");
        }
    }
    sweep(state, now)
}

pub(super) fn job_audio(state: &ModuleState, id: &str) -> Answer<Vec<u8>> {
    let (object, bytes): (String, u64) = db(state, |c| {
        c.query_row(
            "SELECT o.id,o.bytes FROM media_jobs j JOIN media_objects o ON o.id=j.object_id WHERE j.id=?1",
            [id],
            |r| Ok((r.get(0)?, row_u64(r, 1)?)),
        )
    })?;
    read_recording(state, &object, 0, bytes)
}

struct CompletedCertification {
    lane: String,
    fingerprint: Option<String>,
    measurements: Option<String>,
    object: String,
    sha256: String,
}

fn completed_certification(
    state: &ModuleState,
    owner: &str,
    p: &Value,
) -> Answer<CompletedCertification> {
    let id = string(p, "job_id")?;
    let row = db(state, |c| {
        c.query_row("SELECT j.state,j.lane,j.transcribe_fingerprint,j.transcribe_measurements,j.object_id,o.sha256 FROM media_jobs j JOIN media_objects o ON o.id=j.object_id WHERE j.owner=?1 AND j.id=?2 AND j.expired=0 AND j.retained_ms>?3", params![owner,id,sql_i64(clock_ms(state))?], |r| {
            Ok((r.get::<_,String>(0)?, CompletedCertification {lane:r.get(1)?,fingerprint:r.get(2)?,measurements:r.get(3)?,object:r.get(4)?,sha256:r.get(5)?}))
        }).optional()
    })?;
    let (status, job) = row.ok_or_else(|| fault("unknown_job", None))?;
    if status != "done" {
        let mut error = fault("job_not_done", None);
        error.0["detail"]["status"] = json!(status);
        return Err(error);
    }
    Ok(job)
}

pub(super) fn measurements(state: &ModuleState, owner: &str, p: Value) -> Answer<Value> {
    if !state.runtime.certify_observation {
        return Err(fault("certify_observation_disabled", None));
    }
    let job = completed_certification(state, owner, &p)?;
    let missing = |field: &str| {
        fault(
            "measurement_unavailable",
            Some(&format!("certify.transcribe_measurements.{field}")),
        )
    };
    let value: Value = serde_json::from_str(
        job.measurements
            .as_deref()
            .ok_or_else(|| missing("self_check_wall_ms"))?,
    )
    .map_err(internal)?;
    for field in ["self_check_wall_ms", "longest_progress_interval_ms"] {
        if !value[field].is_u64() {
            return Err(missing(field));
        }
    }
    for (field, required) in [
        (
            "peak_device_memory_bytes",
            job.lane.ends_with("-cuda") || job.lane.ends_with("-vulkan"),
        ),
        ("peak_storage_buffer_bytes", job.lane.ends_with("-vulkan")),
    ] {
        if required && !value[field].as_u64().is_some_and(|n| n > 0) {
            return Err(missing(field));
        }
    }
    Ok(value)
}

pub(super) struct RerunInput {
    pub lane: String,
    pub fingerprint: String,
    pub bytes: Vec<u8>,
    pub object: String,
}

pub(super) fn rerun_input(state: &ModuleState, owner: &str, p: &Value) -> Answer<RerunInput> {
    let job = completed_certification(state, owner, p)?;
    let audio: objects::MediaValue = parse(p["audio"].clone(), "audio")?;
    objects::check_media(&audio).map_err(|_| invalid("audio"))?;
    let object = audio
        .object_id
        .as_ref()
        .filter(|_| audio.data.is_none())
        .ok_or_else(|| invalid("audio.object_id"))?;
    if audio.mime != "audio/wav" {
        return Err(unsupported("audio.mime"));
    }
    if audio.sha256 != job.sha256 {
        return Err(fault("object_mismatch", Some("audio.sha256")));
    }
    let used: bool = db(state, |c| {
        c.query_row(
            "SELECT EXISTS(SELECT 1 FROM media_jobs WHERE object_id=?1)",
            [object],
            |r| r.get(0),
        )
    })?;
    if *object == job.object || used {
        return Err(invalid("audio.object_id"));
    }
    let bytes = audio_bytes(state, owner, &audio)?;
    if bytes.len() as u64 != audio.bytes || format!("{:x}", Sha256::digest(&bytes)) != job.sha256 {
        return Err(fault("object_mismatch", Some("audio.sha256")));
    }
    Ok(RerunInput {
        lane: job.lane,
        fingerprint: job
            .fingerprint
            .ok_or_else(|| fault("measurement_unavailable", Some("job_id")))?,
        bytes,
        object: object.clone(),
    })
}

/// A certification rerun's hold on its upload. Once it is dropped, the sweep
/// deletes the upload if the rerun hasn't.
pub(super) struct RerunClaim {
    runtime: Arc<RuntimeState>,
    pub object: String,
}

impl Drop for RerunClaim {
    fn drop(&mut self) {
        let mut reruns = self.runtime.media.reruns.lock().expect("media reruns");
        reruns.remove(&self.object);
    }
}

/// Call under the media gate, so that no sweep comes between the changed row and
/// the claim.
pub(super) fn claim_rerun(state: &ModuleState, object: &str) -> Answer<RerunClaim> {
    let changed = mutate(state, |t| {
        t.execute(
            "UPDATE media_objects SET state='rerun' WHERE id=?1 AND state='committed'",
            [object],
        )
    })?;
    if changed != 1 {
        return Err(fault("unknown_object", None));
    }
    let mut reruns = state.runtime.media.reruns.lock().expect("media reruns");
    reruns.insert(object.to_owned());
    Ok(RerunClaim {
        runtime: state.runtime.clone(),
        object: object.to_owned(),
    })
}

pub(super) fn delete_rerun(state: &ModuleState, object: &str) -> Answer<()> {
    mutate(state, |t| {
        t.execute(
            "UPDATE media_objects SET state='gone' WHERE id=?1",
            [object],
        )?;
        Ok(())
    })?;
    remove_file(state, object);
    Ok(())
}
