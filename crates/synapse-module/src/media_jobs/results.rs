//! What a finished speech job leaves behind. A transcript is private and the
//! store is part of every backup, so the transcript goes to a file in the
//! media-audio folder, which backups leave out. The store keeps the file's
//! size, hash and lifetime as an object row, so quota, expiry and cleanup treat
//! it like a recording.
use super::persistence::{db, directory, expire_deadlines, failure, is_object_id, mutate, new_id};
use super::*;
use crate::sqlite_integer::{row_u64, sql_i64};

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
            let _ = fs::remove_file(folder.join(&temporary));
            return Err(internal(error));
        }
        // The rename itself must survive a power cut before the job is recorded
        // as done. Windows can't sync a folder, and its rename is journaled.
        #[cfg(unix)]
        if let Err(error) = fs::File::open(&folder).and_then(|folder| folder.sync_all()) {
            let _ = fs::remove_file(folder.join(&name));
            return Err(internal(error));
        }
        Ok(Self {
            id,
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        })
    }

    fn remove(&self, state: &ModuleState) {
        persistence::remove_file(state, &file_name(&self.id));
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
    let sha256 = sha256
        .filter(|_| is_object_id(id))
        .ok_or_else(damaged)?;
    match fs::read(directory(state)?.join(file_name(id))) {
        Ok(bytes) if format!("{:x}", Sha256::digest(&bytes)) == sha256 => Ok(bytes),
        Ok(_) => Err(damaged()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(damaged()),
        // Another program can hold the file for a moment; the result is still there.
        Err(error) => {
            tracing::warn!(object_id = %id, %error, "speech result could not be read");
            let mut busy = fault("store_failure", None);
            busy.0["message"] = json!(
                "The saved result of this transcription can't be read right now. Try again in a moment."
            );
            busy.0["detail"]["class"] = json!("transient");
            busy.0["detail"]["retry_after_ms"] = json!(1000);
            Err(busy)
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

/// How a job ended, ready to be recorded. Its transcript is already on disk.
struct Outcome {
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
        let file = ResultFile::write(state, &bytes)?;
        Ok(Self {
            failure: None,
            file: Some(file),
            measurements,
            fingerprint,
            observation,
        })
    }

    /// Stores the outcome in one transaction. Returns `false`, changing
    /// nothing, when the job had already ended or no longer exists.
    fn commit(&self, state: &ModuleState, id: &str) -> Answer<bool> {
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
pub(super) fn finish(state: &ModuleState, id: &str, result: Answer<Value>) -> Answer<()> {
    let pending: bool = db(state, |c| {
        c.query_row(
            "SELECT EXISTS(SELECT 1 FROM media_jobs WHERE id=?1 AND state IN ('queued','running'))",
            [id],
            |r| r.get(0),
        )
    })?;
    if !pending {
        return Ok(());
    }
    let outcome = Outcome::new(state, result);
    record(state, id, outcome)
}

fn record(state: &ModuleState, id: &str, outcome: Outcome) -> Answer<()> {
    let _gate = state.runtime.media.gate.lock().expect("media gate");
    expire_deadlines(state, clock_ms(state))?;
    let outcome = match &outcome.file {
        // A short transcript is worth more than an exact quota: only a result
        // too large for one message can be refused for lack of space.
        Some(file) if file.bytes > cortexkit_role_media::MESSAGE_MAX as u64 => {
            match persistence::capacity(state, file.bytes) {
                Ok(()) => outcome,
                Err(error) => {
                    file.remove(state);
                    Outcome::failed(error)
                }
            }
        }
        _ => outcome,
    };
    let recorded = outcome.commit(state, id);
    if !matches!(recorded, Ok(true)) {
        if let Some(file) = &outcome.file {
            file.remove(state);
        }
    }
    recorded.map(drop)
}
