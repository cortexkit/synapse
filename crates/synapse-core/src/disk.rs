//! Free disk space, and recognising that a write failed because the disk is full.

use std::{io, path::Path};

/// Whether a write failed because the drive is full or the user's quota on it
/// is used up. The raw codes are listed next to the error kinds because an
/// error that crossed another library can carry one without the other.
#[must_use]
pub fn is_storage_full(error: &io::Error) -> bool {
    if matches!(
        error.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    ) {
        return true;
    }
    // ERROR_HANDLE_DISK_FULL and ERROR_DISK_FULL.
    #[cfg(windows)]
    const FULL: &[i32] = &[39, 112];
    // ENOSPC, no space left, and EDQUOT, over the disk quota, which is 122 on
    // Linux and 69 on macOS.
    #[cfg(target_os = "macos")]
    const FULL: &[i32] = &[28, 69];
    #[cfg(not(any(windows, target_os = "macos")))]
    const FULL: &[i32] = &[28, 122];
    error
        .raw_os_error()
        .is_some_and(|code| FULL.contains(&code))
}

/// Bytes this user can still write on the drive holding `path`, which must exist.
pub fn available_space(path: &Path) -> io::Result<u64> {
    #[cfg(unix)]
    {
        let stat = rustix::fs::statvfs(path)?;
        Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
    }
    #[cfg(windows)]
    {
        synapse_native_probe::windows::available_space(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_disk_is_recognised_by_code_and_by_kind() {
        #[cfg(windows)]
        let codes = [39, 112];
        #[cfg(target_os = "macos")]
        let codes = [28, 69];
        #[cfg(not(any(windows, target_os = "macos")))]
        let codes = [28, 122];
        for code in codes {
            assert!(
                is_storage_full(&io::Error::from_raw_os_error(code)),
                "{code}"
            );
        }
        assert!(is_storage_full(&io::Error::from(
            io::ErrorKind::StorageFull
        )));
        assert!(!is_storage_full(&io::Error::from(
            io::ErrorKind::PermissionDenied
        )));
        // "Too many open files" on Unix, "write protected" is 19 on Windows.
        assert!(!is_storage_full(&io::Error::from_raw_os_error(24)));
    }

    #[test]
    fn available_space_answers_for_an_existing_folder() {
        assert!(available_space(&std::env::temp_dir()).unwrap() > 0);
        assert!(available_space(&std::env::temp_dir().join("synapse-no-such-folder")).is_err());
    }
}
