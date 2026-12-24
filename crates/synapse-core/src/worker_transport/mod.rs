use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub mod windows_client;

#[cfg(unix)]
pub use unix::{
    accept_worker_handshake, accept_worker_handshake_with_engine,
    accept_worker_handshake_with_engine_and_protocol_version, accept_worker_handshake_with_hello,
    bind_listener, handshake_on_stream, handshake_on_stream_with_engine,
    handshake_on_stream_with_engine_and_protocol_version, handshake_on_stream_with_hello,
    prepare_listener, read_json, read_raw, write_json, write_raw, TransportError,
    WorkerTransportStream,
};
#[cfg(windows)]
pub use windows::{
    accept_worker_handshake, accept_worker_handshake_with_engine,
    accept_worker_handshake_with_engine_and_protocol_version, accept_worker_handshake_with_hello,
    bind_listener, handshake_on_stream, handshake_on_stream_with_engine,
    handshake_on_stream_with_engine_and_protocol_version, handshake_on_stream_with_hello,
    prepare_listener, read_json, read_raw, write_json, write_raw, TransportError,
    WorkerTransportStream,
};

/// Short stable digest of `worker_id` for IPC endpoint names (SUN_LEN-safe on Unix).
pub fn worker_endpoint_digest(worker_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(worker_id.as_bytes());
    hex::encode(&hasher.finalize()[..8])
}

/// Default directory for worker sockets.
///
/// Linux shares the temp folder between all users of a computer, so anyone there
/// can create a folder with the name below first, and this user's workers could
/// never start. `XDG_RUNTIME_DIR` is private to the user, but only exists in a
/// login session.
pub fn default_worker_runtime_dir() -> PathBuf {
    #[cfg(target_os = "linux")]
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR").and_then(|dir| own_runtime_dir(&dir)) {
        return dir;
    }
    #[cfg(unix)]
    let name = format!("synapse-workers-{}", rustix::process::geteuid().as_raw());
    #[cfg(not(unix))]
    let name = "synapse-workers";
    std::env::temp_dir().join(name)
}

/// The socket directory inside the session's runtime folder, unless that folder
/// isn't this user's own or its path is too long for a socket.
#[cfg(target_os = "linux")]
fn own_runtime_dir(session: &std::ffi::OsStr) -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    let session = Path::new(session);
    let folder = std::fs::metadata(session).ok()?;
    let dir = session.join("synapse-workers");
    (session.is_absolute()
        && folder.is_dir()
        && folder.uid() == rustix::process::geteuid().as_raw()
        && unix::check_socket_path_len(&worker_socket_path(&dir, "")).is_ok())
    .then_some(dir)
}

/// Module-owned Unix socket path: `<runtime_dir>/wk-<digest>.sock`.
pub fn worker_socket_path(runtime_dir: &Path, worker_id: &str) -> PathBuf {
    let digest = worker_endpoint_digest(worker_id);
    runtime_dir.join(format!("wk-{digest}.sock"))
}

/// A new Windows named pipe for one start of this worker:
/// `\\.\pipe\synapse-<digest>-<random>`.
///
/// Pipe names count for the whole computer, not for one user account. The random
/// part keeps two people who run the same model from claiming the same name; the
/// worker learns the full name from its command line.
pub fn worker_pipe_name(worker_id: &str) -> String {
    // The standard library seeds `RandomState` from the operating system, so an
    // empty hash is a random number without another dependency.
    let random = RandomState::new().build_hasher().finish();
    format!(
        r"\\.\pipe\synapse-{}-{random:016x}",
        worker_endpoint_digest(worker_id)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_is_stable_and_short() {
        let a = worker_endpoint_digest("synapse-llama-test");
        let b = worker_endpoint_digest("synapse-llama-test");
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
    }

    #[test]
    fn socket_path_uses_digest_not_raw_id() {
        let path = worker_socket_path(
            Path::new("/tmp/syn"),
            "very-long-worker-id-that-would-overflow-sun-len",
        );
        let name = path.file_name().unwrap().to_string_lossy();
        assert!(name.starts_with("wk-"));
        assert!(name.ends_with(".sock"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sockets_go_to_the_users_own_session_folder_if_they_fit_there() {
        let root = std::env::temp_dir().join(format!("syn-run-{}", std::process::id()));
        let session = root.join("session");
        std::fs::create_dir_all(&session).unwrap();
        assert_eq!(
            own_runtime_dir(session.as_os_str()),
            Some(session.join("synapse-workers"))
        );
        // Socket names have a fixed length, so every worker's path fits.
        let long = root.join("d".repeat(100 - root.as_os_str().len()));
        std::fs::create_dir_all(&long).unwrap();
        assert_eq!(own_runtime_dir(long.as_os_str()), None);
        assert_eq!(own_runtime_dir(root.join("missing").as_os_str()), None);
        assert_eq!(own_runtime_dir("".as_ref()), None);
        if !rustix::process::geteuid().is_root() {
            assert_eq!(own_runtime_dir("/usr".as_ref()), None);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_start_gets_its_own_pipe_name() {
        let name = worker_pipe_name("worker-a");
        assert!(name.starts_with(r"\\.\pipe\synapse-"));
        assert_ne!(name, worker_pipe_name("worker-a"));
    }
}
