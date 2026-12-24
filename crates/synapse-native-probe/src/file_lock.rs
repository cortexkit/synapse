//! Asks whether another process has a lock file locked, without locking it.
//!
//! A program that takes such a lock for a moment to see whether it is free can
//! make the real owner's single attempt fail. These queries never hold the lock.

use std::{fs::File, io, path::Path};

/// Whether an exclusive lock on the whole file is held through another handle:
/// `flock` on Unix, `LockFileEx` on Windows.
///
/// `true` also covers a file whose state is ambiguous, so that callers treat an
/// unclear answer like a running owner.
pub fn is_locked_exclusively(path: &Path) -> io::Result<bool> {
    let file = File::open(path)?;
    Ok(is_on_network(path)? || platform::is_locked_exclusively(&file)?)
}

/// Whether an existing file is on a network file system. This computer doesn't
/// see the locks that programs on other computers hold there.
pub fn is_on_network(path: &Path) -> io::Result<bool> {
    platform::is_on_network(path)
}

#[cfg(target_os = "linux")]
mod platform {
    use std::{
        fs,
        mem::MaybeUninit,
        os::{fd::AsRawFd, unix::fs::MetadataExt},
    };

    use super::{io, File, Path};

    pub(super) fn is_on_network(path: &Path) -> io::Result<bool> {
        let file = File::open(path)?;
        let mut info = MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: the descriptor is open for the whole call, which writes one
        // `statfs` structure and doesn't keep the pointer.
        if unsafe { libc::fstatfs(file.as_raw_fd(), info.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the call succeeded and filled the structure.
        let info = unsafe { info.assume_init() };
        Ok(is_network_type(info.f_type as u32))
    }

    /// File system numbers from the kernel's `magic.h`. FUSE and 9p can serve
    /// local files too, but nothing tells which.
    pub(super) fn is_network_type(number: u32) -> bool {
        matches!(
            number,
            0x6969 // NFS
                | 0x517B | 0xFF53_4D42 | 0xFE53_4D42 // SMB, CIFS, SMB2
                | 0x0102_1997 // 9p
                | 0x6573_5546 // FUSE
                | 0x00C3_6400 // Ceph
                | 0x5346_414F // AFS
                | 0x7375_7245 // Coda
        )
    }

    // Linux keeps `flock` locks apart from `fcntl` locks, so `F_GETLK` can't see
    // them. The kernel lists both in /proc/locks.
    pub(super) fn is_locked_exclusively(file: &File) -> io::Result<bool> {
        let inode = file.metadata()?.ino();
        Ok(lists_exclusive_flock(
            &fs::read_to_string("/proc/locks")?,
            inode,
        ))
    }

    /// Looks for `1: FLOCK ADVISORY WRITE 4711 08:01:131 0 EOF`, where the last
    /// part of `08:01:131` is the inode. The device isn't compared: on btrfs and
    /// overlay file systems the kernel prints another one here than `stat` does.
    /// Two files on different disks can share an inode number, and then the
    /// answer is "locked", the cautious one.
    pub(super) fn lists_exclusive_flock(locks: &str, inode: u64) -> bool {
        locks.lines().any(|line| {
            let mut fields = line.split_whitespace().skip(1);
            fields.next() == Some("FLOCK")
                && fields.nth(1) == Some("WRITE")
                && fields
                    .nth(1)
                    .and_then(|place| place.rsplit(':').next())
                    .and_then(|number| number.parse().ok())
                    == Some(inode)
        })
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::{mem::MaybeUninit, os::fd::AsRawFd};

    use super::{io, File, Path};

    pub(super) fn is_on_network(path: &Path) -> io::Result<bool> {
        let file = File::open(path)?;
        let mut info = MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: the descriptor is open for the whole call, which writes one
        // `statfs` structure and doesn't keep the pointer.
        if unsafe { libc::fstatfs(file.as_raw_fd(), info.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the call succeeded and filled the structure.
        let info = unsafe { info.assume_init() };
        Ok(info.f_flags & libc::MNT_LOCAL as u32 == 0)
    }

    // macOS keeps `flock` and `fcntl` locks in one list, so `F_GETLK` reports
    // both kinds.
    pub(super) fn is_locked_exclusively(file: &File) -> io::Result<bool> {
        let mut lock = libc::flock {
            l_start: 0,
            l_len: 0,
            l_pid: 0,
            // Only an exclusive lock is in the way of a read lock.
            l_type: libc::F_RDLCK,
            l_whence: libc::SEEK_SET as libc::c_short,
        };
        // SAFETY: the descriptor is open for the whole call, and F_GETLK reads
        // and writes one initialized `flock` structure without keeping it.
        let status = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETLK, &mut lock) };
        if status == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(lock.l_type != libc::F_UNLCK)
    }
}

#[cfg(windows)]
mod platform {
    use std::{
        io::Read,
        path::{Component, Prefix},
    };

    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;

    use super::{io, File, Path};

    pub(super) fn is_on_network(path: &Path) -> io::Result<bool> {
        // The system resolves a drive letter of a network share to its UNC path.
        Ok(is_unc(&path.canonicalize()?))
    }

    pub(super) fn is_unc(path: &Path) -> bool {
        matches!(
            path.components().next(),
            Some(Component::Prefix(prefix))
                if matches!(prefix.kind(), Prefix::VerbatimUNC(..) | Prefix::UNC(..))
        )
    }

    // A Windows lock also refuses reads through other handles, so reading one
    // byte answers the question.
    pub(super) fn is_locked_exclusively(mut file: &File) -> io::Result<bool> {
        match file.read(&mut [0_u8; 1]) {
            // An empty file has no byte that a lock could refuse. Owners write
            // to it right after locking it, so one may be starting now.
            Ok(length) => Ok(length == 0),
            Err(error) if error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) => Ok(true),
            Err(error) => Err(error),
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod platform {
    use super::{io, File, Path};

    pub(super) fn is_locked_exclusively(_file: &File) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub(super) fn is_on_network(_path: &Path) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos", windows)))]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn sees_an_exclusive_lock_and_its_release_without_taking_it() {
        let path =
            std::env::temp_dir().join(format!("synapse-file-lock-{}.lease", std::process::id()));
        fs::write(&path, b"7").unwrap();
        let open = || File::options().read(true).write(true).open(&path).unwrap();
        assert!(!is_locked_exclusively(&path).unwrap());

        // A query that left any lock behind would refuse this owner.
        let owner = open();
        owner.try_lock().unwrap();
        assert!(is_locked_exclusively(&path).unwrap());

        owner.unlock().unwrap();
        assert!(!is_locked_exclusively(&path).unwrap());
        fs::remove_file(path).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn network_file_systems_are_told_from_local_ones() {
        assert!(platform::is_network_type(libc::NFS_SUPER_MAGIC as u32));
        assert!(platform::is_network_type(libc::SMB_SUPER_MAGIC as u32));
        assert!(platform::is_network_type(libc::FUSE_SUPER_MAGIC as u32));
        assert!(!platform::is_network_type(libc::EXT4_SUPER_MAGIC as u32));
        assert!(!platform::is_network_type(libc::BTRFS_SUPER_MAGIC as u32));
    }

    #[cfg(windows)]
    #[test]
    fn network_shares_are_told_from_local_drives() {
        assert!(platform::is_unc(Path::new(
            r"\\?\UNC\server\share\store.db"
        )));
        assert!(platform::is_unc(Path::new(r"\\server\share\store.db")));
        assert!(!platform::is_unc(Path::new(r"\\?\C:\data\store.db")));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reads_only_exclusive_flock_entries_of_the_inode() {
        let locks = "1: POSIX  ADVISORY  WRITE 10 08:01:131 0 EOF\n\
                     2: FLOCK  ADVISORY  READ 11 08:01:132 0 EOF\n\
                     3: FLOCK  ADVISORY  WRITE 12 00:2f:133 0 EOF\n\
                     3: -> FLOCK  ADVISORY  WRITE 13 00:2f:133 0 EOF\n";
        let locked = |inode| platform::lists_exclusive_flock(locks, inode);
        assert!(!locked(131));
        assert!(!locked(132));
        assert!(locked(133));
        assert!(!locked(33));
    }
}
