//! What a finished speech job leaves behind. A transcript is private, so it goes
//! to a file in the media-audio folder, beside its recording, and not into the
//! store. The store keeps the file's size, hash and lifetime as an object row,
//! so quota, expiry and cleanup treat it like a recording.
use super::persistence::{
    check_deadline, db, directory, failure, is_object_id, mutate, new_id, Room,
};
use super::*;
use crate::sqlite_integer::sql_i64;

/// A result file that has been written, but may not be recorded yet.
pub(super) struct ResultFile {
    id: String,
    bytes: u64,
    sha256: String,
}

/// Recordings are named by their bare id, so the prefix keeps the two apart.
pub(super) fn file_name(id: &str) -> String {
    format!("result-{id}.json")
}

fn owner_only() -> fs::OpenOptions {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

/// Writes and syncs a new file that only its owner can read.
pub(super) fn create_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = owner_only().open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

impl ResultFile {
    fn write(state: &ModuleState, bytes: &[u8]) -> Answer<Self> {
        let id = new_id(state)?;
        let folder = directory(state)?;
        let name = file_name(&id);
        let temporary = format!("{name}.tmp");
        let written = create_file(&folder.join(&temporary), bytes)
            .and_then(|()| fs::rename(folder.join(&temporary), folder.join(&name)));
        if let Err(error) = written {
            persistence::remove_file(state, &temporary);
            return Err(internal(error));
        }
        // The rename itself must survive a power cut before the job is recorded
        // as done. Windows can't sync a folder, and its rename is journaled.
        #[cfg(unix)]
        if let Err(error) = fs::File::open(&folder).and_then(|folder| folder.sync_all()) {
            persistence::remove_file(state, &name);
            return Err(internal(error));
        }
        Ok(Self {
            id,
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        })
    }

    fn remove(&self, state: &ModuleState) {
        persistence::remove_file(state, file_name(&self.id));
    }
}

/// The saved result can't be given out any more. The job is over and its
/// recording may be gone, so only a new job helps.
fn damaged() -> Fault {
    let mut error = fault("store_failure", None);
    error.0["message"] = json!(
        "The saved result of this transcription is missing or damaged. Submit the recording again as a new job."
    );
    error
}

/// A stored file can't be read now, but it is still there.
pub(super) fn busy(message: &str) -> Fault {
    let mut error = fault("store_failure", None);
    error.0["message"] = json!(message);
    error.0["detail"]["class"] = json!("transient");
    error.0["detail"]["retry_after_ms"] = json!(1000);
    error
}

/// Reads a whole result and checks it against the hash in the store, so a
/// damaged file never passes as a transcript.
pub(super) fn read(state: &ModuleState, id: &str) -> Answer<Vec<u8>> {
    let sha256: Option<String> = db(state, |c| {
        c.query_row(
            "SELECT sha256 FROM media_objects WHERE id=?1 AND kind='result' AND state='committed'",
            [id],
            |r| r.get(0),
        )
        .optional()
    })?;
    let sha256 = sha256.filter(|_| is_object_id(id)).ok_or_else(damaged)?;
    match fs::read(directory(state)?.join(file_name(id))) {
        Ok(bytes) if format!("{:x}", Sha256::digest(&bytes)) == sha256 => Ok(bytes),
        Ok(_) => Err(damaged()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(damaged()),
        // Another program can hold the file for a moment; the result is still there.
        Err(error) => {
            tracing::warn!(object_id = %id, %error, "speech result could not be read");
            Err(busy("The saved result of this transcription can't be read right now. Try again in a moment."))
        }
    }
}

/// The `media.result` answer for a stored result. One above the message limit
/// is offered as an object to read page by page.
pub(super) fn answer(state: &ModuleState, id: Option<&str>) -> Answer<Value> {
    let id = id.ok_or_else(damaged)?;
    let bytes = read(state, id)?;
    if bytes.len() > cortexkit_role_media::MESSAGE_MAX {
        return Ok(json!({"output_object":{
            "mime":"application/json","bytes":bytes.len(),
            "sha256":format!("{:x}", Sha256::digest(&bytes)),"object_id":id,
        }}));
    }
    serde_json::from_slice(&bytes).map_err(|_| damaged())
}

/// The job's outcome couldn't be written. The engine's work is lost, so the job
/// ends as failed instead of staying queued or running.
pub(super) fn not_saved() -> Fault {
    let mut error = fault("store_failure", None);
    error.0["message"] = json!(
        "The transcription could not be saved, most likely because the disk is full. Free some space and submit the recording again as a new job."
    );
    error.0["detail"]["class"] = json!("transient");
    error.0["detail"]["retry_after_ms"] = json!(60_000);
    error
}

/// Outcomes the store refused, by job id, until a later try writes them.
pub(super) type Unwritten = Mutex<BTreeMap<String, Outcome>>;

/// How a job ended, ready to be recorded. Its transcript is already on disk.
pub(super) struct Outcome {
    failure: Option<Value>,
    file: Option<ResultFile>,
    measurements: Option<Value>,
    fingerprint: Option<String>,
    observation: Vec<(&'static str, Vec<u8>)>,
}

impl Outcome {
    fn failed(error: Fault) -> Self {
        Self {
            failure: Some(failure(error)),
            file: None,
            measurements: None,
            fingerprint: None,
            observation: Vec::new(),
        }
    }

    fn new(state: &ModuleState, result: Answer<Value>) -> Self {
        result
            .and_then(|output| Self::done(state, output))
            .unwrap_or_else(Self::failed)
    }

    fn done(state: &ModuleState, mut output: Value) -> Answer<Self> {
        let mut take = |key: &str| output.as_object_mut().and_then(|map| map.remove(key));
        let measurements = take("_measurements");
        let fingerprint = take("_fingerprint").and_then(|v| v.as_str().map(str::to_owned));
        let mut observation = Vec::new();
        if let Some(mut metadata) = take("_observation") {
            for part in ["encoder_output", "decode_trace"] {
                let bytes = STANDARD
                    .decode(metadata[part].as_str().unwrap_or(""))
                    .map_err(internal)?;
                metadata[part] = json!({"bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes)),"pages":bytes.len().div_ceil(PAGE)});
                observation.push((part, bytes));
            }
            attach_certify_observation(&mut output, Some(metadata));
        }
        let bytes = serde_json::to_vec(&output).expect("JSON output");
        let file = ResultFile::write(state, &bytes).map_err(|error| {
            tracing::error!(error = %error.0, "speech result could not be written");
            not_saved()
        })?;
        Ok(Self {
            failure: None,
            file: Some(file),
            measurements,
            fingerprint,
            observation,
        })
    }

    fn discard(&self, state: &ModuleState) {
        if let Some(file) = &self.file {
            file.remove(state);
        }
    }

    /// Stores the outcome in one transaction. Returns `false`, changing
    /// nothing, when the job had already ended or no longer exists.
    fn commit(&self, state: &ModuleState, id: &str, room: &Room) -> Answer<bool> {
        let now = clock_ms(state);
        let retained = now.saturating_add(RETENTION_MS);
        mutate(state, |t| {
            let owner: Option<String> = t
                .query_row(
                    "SELECT owner FROM media_jobs WHERE id=?1 AND state IN ('queued','running')",
                    [id],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(owner) = owner else {
                return Ok(false);
            };
            for (part, bytes) in &self.observation {
                for (page, data) in bytes.chunks(PAGE).enumerate() {
                    t.execute("INSERT INTO media_observation_pages(job_id,part,page,data) VALUES(?1,?2,?3,?4)",params![id,part,sql_i64(page)?,data])?;
                }
            }
            if let Some(file) = &self.file {
                room.take(t)?;
                t.execute("INSERT INTO media_objects(id,owner,mime,bytes,sha256,state,received,retained_ms,kind) VALUES(?1,?2,'application/json',?3,?4,'committed',?3,?5,'result')",params![file.id,owner,sql_i64(file.bytes)?,file.sha256,sql_i64(retained)?])?;
            }
            t.execute(
                "UPDATE media_jobs SET state=?2,result_object=?3,failure=?4,retained_ms=?5,transcribe_measurements=?6,transcribe_fingerprint=?7 WHERE id=?1",
                params![
                    id,
                    if self.failure.is_some() { "failed" } else { "done" },
                    self.file.as_ref().map(|file| &file.id),
                    self.failure.as_ref().map(Value::to_string),
                    sql_i64(retained)?,
                    self.measurements.as_ref().map(Value::to_string),
                    self.fingerprint,
                ],
            )?;
            t.execute("UPDATE media_objects SET retained_ms=max(retained_ms,?2) WHERE id=(SELECT object_id FROM media_jobs WHERE id=?1)",params![id,sql_i64(retained)?])?;
            Ok(true)
        })
    }
}

/// Records how a job ended. Call it without the media gate: the result file is
/// written and synced before the gate is taken for the short transaction.
pub(super) fn finish(state: &ModuleState, id: &str, result: Answer<Value>) {
    let pending: Answer<bool> = db(state, |c| {
        c.query_row(
            "SELECT EXISTS(SELECT 1 FROM media_jobs WHERE id=?1 AND state IN ('queued','running'))",
            [id],
            |r| r.get(0),
        )
    });
    // Nothing to write for a cancelled job. If the store can't tell, go on: the
    // transaction that records the outcome checks again.
    if !matches!(pending, Ok(false)) {
        record(state, id, Outcome::new(state, result));
    }
}

/// Tries again to record outcomes the store refused earlier, for example while
/// the disk was full. Without this their jobs would show as queued or running
/// until a restart, hold a place in the lane and block removal of the model.
pub(super) fn retry_unwritten(state: &ModuleState) {
    let unwritten = std::mem::take(&mut *state.runtime.media.unwritten.lock().unwrap());
    for (id, outcome) in unwritten {
        record(state, &id, outcome);
    }
}

fn record(state: &ModuleState, id: &str, mut outcome: Outcome) {
    let _gate = state.runtime.media.gate.lock().expect("media gate");
    match try_record(state, id, &mut outcome) {
        Ok(true) => {}
        Ok(false) => outcome.discard(state),
        Err(error) => {
            tracing::error!(job_id = %id, error = %error.0,
                "media job outcome could not be stored; the next maintenance pass tries again");
            let mut unwritten = state.runtime.media.unwritten.lock().unwrap();
            unwritten.insert(id.to_owned(), outcome);
        }
    }
}

fn try_record(state: &ModuleState, id: &str, outcome: &mut Outcome) -> Answer<bool> {
    check_deadline(state, id, clock_ms(state))?;
    // A short transcript is worth more than an exact quota: only a result too
    // large for one message can be refused for lack of space.
    let bytes = outcome.file.as_ref().map_or(0, |file| file.bytes);
    let mut room = Room::default();
    if bytes > cortexkit_role_media::MESSAGE_MAX as u64 {
        match persistence::find_room(state, bytes) {
            Err(full) if full.0["code"] == "queue_full" => {
                outcome.discard(state);
                *outcome = Outcome::failed(full);
            }
            found => room = found?,
        }
    }
    let recorded = outcome.commit(state, id, &room)?;
    if recorded {
        room.delete_files(state);
    }
    Ok(recorded)
}
