use super::*;
use crate::store::*;
use cortexkit_store_types::{Isolation, StorageBackend, StorageDescriptor};
use rusqlite::params;
#[cfg(unix)]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(unix)]
use synapse_core::checked_files::{CheckedFiles, LOAD_CHECKED_FILES};

static JOB_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn verification_fixture() -> (
    std::path::PathBuf,
    SynapseStore,
    CatalogInstallRecord,
    std::path::PathBuf,
    String,
) {
    let (root, descriptor) = temp_descriptor("catalog-verification");
    let store = SynapseStore::open(&descriptor).unwrap();
    let path = root.join("weights");
    std::fs::write(&path, b"original").unwrap();
    let digest = crate::sha256_file(&path).unwrap();
    let install = CatalogInstallRecord {
        catalog_id: "model".into(),
        manifest_digest: "manifest".into(),
        backend: "metal".into(),
        members: vec![CatalogInstallMember {
            path: "weights".into(),
            digest: digest.clone(),
        }],
    };
    store.sqlite().with_conn_fenced(|tx| {
            tx.execute("INSERT INTO catalog_installs VALUES ('model','manifest','metal')", [])?;
            tx.execute("INSERT INTO catalog_install_members VALUES ('model','manifest','metal','weights',?1)", params![digest])?;
            Ok(())
        }).unwrap();
    (root, store, install, path, digest)
}

#[cfg(unix)]
#[test]
fn catalog_verification_unchanged_cold_load_skips_hash_and_removal_clears_row() {
    let (root, store, install, path, digest) = verification_fixture();
    let calls = std::cell::Cell::new(0);
    for _ in 0..2 {
        let result =
            crate::verified_catalog_file_digest(&store, &install, "weights", &digest, &path, |p| {
                calls.set(calls.get() + 1);
                crate::sha256_file(p)
            })
            .unwrap();
        assert_eq!(result.as_deref(), Some(digest.as_str()));
    }
    assert_eq!(calls.get(), 1);
    assert_eq!(table_count(&store, "catalog_file_verifications"), 1);
    // What the module tells a worker about the file spares the worker the hash.
    let known = CheckedFiles::new(store.catalog_checked_files(&install).unwrap());
    let settings = BTreeMap::from([(LOAD_CHECKED_FILES.into(), known.to_load().unwrap())]);
    let file = std::fs::File::open(&path).unwrap();
    assert!(CheckedFiles::from_load(&settings).knows(&file, &digest));
    store
        .forget_catalog_file_verifications("model", "manifest", "metal")
        .unwrap();
    assert_eq!(store.catalog_checked_files(&install).unwrap(), []);
    store
        .record_catalog_file_verification(
            &install,
            "weights",
            &digest,
            &crate::catalog_file_stamp(&path).unwrap(),
        )
        .unwrap();
    store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute("DELETE FROM catalog_install_members", [])?;
            Ok(())
        })
        .unwrap();
    assert_eq!(table_count(&store, "catalog_file_verifications"), 0);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn catalog_verification_touch_forces_rehash() {
    let (root, store, install, path, digest) = verification_fixture();
    crate::verified_catalog_file_digest(
        &store,
        &install,
        "weights",
        &digest,
        &path,
        crate::sha256_file,
    )
    .unwrap();
    let old = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(old + std::time::Duration::from_secs(1))
        .unwrap();
    let calls = std::cell::Cell::new(0);
    let result =
        crate::verified_catalog_file_digest(&store, &install, "weights", &digest, &path, |p| {
            calls.set(calls.get() + 1);
            crate::sha256_file(p)
        })
        .unwrap();
    assert_eq!(
        calls.get(),
        1,
        "a changed file identity reused verification"
    );
    assert_eq!(result.as_deref(), Some(digest.as_str()));
    std::fs::remove_dir_all(root).unwrap();
}

/// A file that changes while it is being hashed can't vouch for the bytes
/// that are loaded afterwards. The hash closure here returns the expected
/// digest (as it would if it read the file before the write) but bumps the
/// file's mtime mid-hash. The result must not count as verified, and no
/// verification row may be recorded, so the next load hashes in full.
#[cfg(unix)]
#[test]
fn catalog_verification_file_changed_during_hash_is_not_recorded() {
    let (root, store, install, path, digest) = verification_fixture();
    let result =
        crate::verified_catalog_file_digest(&store, &install, "weights", &digest, &path, |p| {
            let old = std::fs::metadata(p).unwrap().modified().unwrap();
            std::fs::File::options()
                .write(true)
                .open(p)
                .unwrap()
                .set_modified(old + std::time::Duration::from_secs(1))
                .unwrap();
            Ok::<_, std::io::Error>(digest.clone())
        });
    // Neither verified nor condemned: the file may be fine by now.
    let error = result.expect_err("a file changed mid-hash must not verify");
    assert_eq!(error.class, crate::ErrorClass::Transient);
    let calls = std::cell::Cell::new(0);
    crate::verified_catalog_file_digest(&store, &install, "weights", &digest, &path, |p| {
        calls.set(calls.get() + 1);
        crate::sha256_file(p)
    })
    .unwrap();
    assert_eq!(calls.get(), 1, "no verification row may have been recorded");
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn catalog_verification_content_change_with_restored_mtime_is_refused() {
    let (root, store, install, path, digest) = verification_fixture();
    crate::verified_catalog_file_digest(
        &store,
        &install,
        "weights",
        &digest,
        &path,
        crate::sha256_file,
    )
    .unwrap();
    let old = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::fs::write(&path, b"tampered").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(old)
        .unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), old);
    let calls = std::cell::Cell::new(0);
    let result =
        crate::verified_catalog_file_digest(&store, &install, "weights", &digest, &path, |p| {
            calls.set(calls.get() + 1);
            crate::sha256_file(p)
        })
        .unwrap();
    assert_ne!(
        result.as_deref(),
        Some(digest.as_str()),
        "corrupted artifact must be refused"
    );
    assert_eq!(calls.get(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn catalog_verification_startup_discards_orphaned_rows() {
    let (root, store, install, path, digest) = verification_fixture();
    crate::verified_catalog_file_digest(
        &store,
        &install,
        "weights",
        &digest,
        &path,
        crate::sha256_file,
    )
    .unwrap();
    store.sqlite().with_conn_fenced(|tx| {
            tx.execute("INSERT INTO catalog_file_verifications VALUES ('orphan','manifest','metal','weights',?1,'1','2','3','4','5')", params![digest])?;
            Ok(())
        }).unwrap();
    assert_eq!(table_count(&store, "catalog_file_verifications"), 2);
    store
        .reconcile_persisted_registrations(&|_| false, &|_| true, &FakeBlobCache::default())
        .unwrap();
    assert_eq!(table_count(&store, "catalog_file_verifications"), 1);
    assert!(store
        .catalog_file_verified(
            &install,
            "weights",
            &digest,
            &crate::catalog_file_stamp(&path).unwrap()
        )
        .unwrap());
    std::fs::remove_dir_all(root).unwrap();
}

fn temp_descriptor(label: &str) -> (std::path::PathBuf, StorageDescriptor) {
    let root = std::env::temp_dir().join(format!(
        "synapse-store-{label}-{}-{}",
        std::process::id(),
        JOB_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let descriptor = StorageDescriptor {
        module_id: crate::DEFAULT_MODULE_ID.to_string(),
        storage_namespace: "default".to_string(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: root.join("store.db").to_string_lossy().to_string(),
        },
    };
    (root, descriptor)
}

#[cfg(unix)]
fn table_count(store: &SynapseStore, table: &str) -> i64 {
    store
        .sqlite()
        .with_conn(|connection| {
            connection.query_row(&format!("SELECT COUNT(*) FROM \"{table}\""), [], |row| {
                row.get(0)
            })
        })
        .unwrap()
}

/// In-memory stand-in for the model cache: blob sizes by digest and pinned
/// digests.
#[derive(Default)]
#[cfg(unix)]
struct FakeBlobCache {
    blobs: std::cell::RefCell<BTreeMap<String, u64>>,
    pins: std::cell::RefCell<BTreeSet<String>>,
}

#[cfg(unix)]
impl CatalogBlobCache for FakeBlobCache {
    fn blob_size(&self, digest: &str) -> std::io::Result<Option<u64>> {
        Ok(self.blobs.borrow().get(digest).copied())
    }

    fn is_pinned(&self, digest: &str) -> std::io::Result<bool> {
        Ok(self.pins.borrow().contains(digest))
    }

    fn remove_pins(&self, digest: &str) -> std::io::Result<()> {
        self.pins.borrow_mut().remove(digest);
        Ok(())
    }

    fn delete_blob(&self, digest: &str) -> std::io::Result<u64> {
        Ok(self.blobs.borrow_mut().remove(digest).unwrap_or(0))
    }
}
