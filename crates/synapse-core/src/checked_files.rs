//! What the module already knows about a model's files. Hashing gigabytes takes an
//! older processor half a minute, and a worker loads its model again after every
//! quiet time, so it takes the module's word for a file that hasn't changed.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek},
};

use sha2::{Digest, Sha256};

/// The load setting with the files that the module has hashed.
pub const LOAD_CHECKED_FILES: &str = "checked_files";

/// Device, inode, size, and the times of the last write and the last change.
pub type FileStamp = [String; 5];

/// Changes with every write to a file, also one that sets the write time back.
/// `None` where the file system can't tell; such a file is hashed each time.
pub fn file_stamp(file: &File) -> Option<FileStamp> {
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let nanoseconds = |seconds: i64, rest: i64| {
            (i128::from(seconds) * 1_000_000_000 + i128::from(rest)).to_string()
        };
        Some([
            metadata.dev().to_string(),
            metadata.ino().to_string(),
            metadata.size().to_string(),
            nanoseconds(metadata.mtime(), metadata.mtime_nsec()),
            nanoseconds(metadata.ctime(), metadata.ctime_nsec()),
        ])
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // The Windows counterparts of device, inode and change time. FAT has
        // neither a file id nor a change time.
        let identity = synapse_native_probe::windows::file_identity(file).ok()?;
        if identity.file_id == [0; 16] || identity.change_time == 0 {
            return None;
        }
        Some([
            identity.volume_serial.to_string(),
            hex::encode(identity.file_id),
            metadata.file_size().to_string(),
            metadata.last_write_time().to_string(),
            identity.change_time.to_string(),
        ])
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// Files whose SHA-256 is known, by hash and stamp and without their names: the
/// same file can be linked into several folders.
#[derive(Debug, Default)]
pub struct CheckedFiles(RefCell<Vec<(String, FileStamp)>>);

impl CheckedFiles {
    pub fn new(files: impl IntoIterator<Item = (String, FileStamp)>) -> Self {
        let bare = |(digest, stamp): (String, FileStamp)| (hash_of(&digest).to_owned(), stamp);
        Self(RefCell::new(files.into_iter().map(bare).collect()))
    }

    /// Reads the setting of a load. Without it, or if it can't be read, nothing is
    /// known and every file is hashed.
    pub fn from_load(settings: &BTreeMap<String, String>) -> Self {
        let files = settings
            .get(LOAD_CHECKED_FILES)
            .and_then(|files| serde_json::from_str::<Vec<_>>(files).ok());
        Self::new(files.unwrap_or_default())
    }

    /// The value of [`LOAD_CHECKED_FILES`], or `None` when nothing is known.
    pub fn to_load(&self) -> Option<String> {
        let files = self.0.borrow();
        (!files.is_empty()).then(|| serde_json::json!(*files).to_string())
    }

    /// Whether this open file is known to have the SHA-256 `expected`.
    pub fn knows(&self, file: &File, expected: &str) -> bool {
        file_stamp(file).is_some_and(|stamp| {
            self.0
                .borrow()
                .iter()
                .any(|(digest, known)| digest == hash_of(expected) && *known == stamp)
        })
    }

    /// Whether the file has the SHA-256 `expected`. Hashes it only if that isn't
    /// known, and remembers the answer. The file is at its beginning afterwards.
    pub fn verify(&self, file: &mut File, expected: &str) -> io::Result<bool> {
        if self.knows(file, expected) {
            return Ok(true);
        }
        // Taken before the hash, so that a write in between leaves an old stamp.
        let stamp = file_stamp(file);
        file.rewind()?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        loop {
            match file.read(&mut buffer)? {
                0 => break,
                read => hash.update(&buffer[..read]),
            }
        }
        file.rewind()?;
        let same = hex::encode(hash.finalize()) == hash_of(expected);
        if let Some(stamp) = stamp.filter(|_| same) {
            self.0
                .borrow_mut()
                .push((hash_of(expected).to_owned(), stamp));
        }
        Ok(same)
    }
}

fn hash_of(digest: &str) -> &str {
    digest.strip_prefix("sha256:").unwrap_or(digest)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn a_known_file_is_not_hashed_until_it_changes() {
        let path =
            std::env::temp_dir().join(format!("synapse-checked-files-{}", std::process::id()));
        std::fs::write(&path, b"weights").unwrap();
        let right = format!("sha256:{:x}", Sha256::digest(b"weights"));
        let mut file = File::open(&path).unwrap();
        let checked = CheckedFiles::default();
        assert_eq!(checked.to_load(), None);
        assert!(!checked.knows(&file, &right));
        assert!(!checked.verify(&mut file, &"0".repeat(64)).unwrap());
        assert!(checked.verify(&mut file, &right).unwrap());

        // What one program found out, another one takes over from the load setting.
        let settings =
            BTreeMap::from([(LOAD_CHECKED_FILES.to_owned(), checked.to_load().unwrap())]);
        let told = CheckedFiles::from_load(&settings);
        assert!(told.knows(&file, &right));
        assert!(!told.knows(&file, &"0".repeat(64)));

        // A wrong word shows that a known file isn't read.
        let wrong = "1".repeat(64);
        let believed = CheckedFiles::new([(wrong.clone(), file_stamp(&file).unwrap())]);
        assert!(believed.verify(&mut file, &wrong).unwrap());

        // The same length, and the write time set back.
        let written = file.metadata().unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let mut writer = File::options().write(true).open(&path).unwrap();
        writer.write_all(b"WEIGHTS").unwrap();
        writer.set_modified(written).unwrap();
        drop(writer);
        assert!(!told.knows(&file, &right));
        assert!(!told.verify(&mut file, &right).unwrap());
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_setting_that_cannot_be_read_means_that_nothing_is_known() {
        let settings = BTreeMap::from([(LOAD_CHECKED_FILES.to_owned(), "{".to_owned())]);
        assert_eq!(CheckedFiles::from_load(&settings).to_load(), None);
    }
}
