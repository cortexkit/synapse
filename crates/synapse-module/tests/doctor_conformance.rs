use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

use cortexkit_doctor::{CheckOutput, FixClass, Severity};
use cortexkit_doctor_conformance::{Adapter, Outcome};
use cortexkit_store_types::{Isolation, StorageBackend, StorageDescriptor};
use rusqlite::{params, Connection};
use synapse_store::SynapseStore;

const MODEL: &str = "gte-modernbert-base";
const MANIFEST: &str = "fcfcb22cb62a099048c6c99daac7bd745c56f8ece1260043df854f161d6a967f";
const MODEL_DIGEST: &str = "3e85899d5728cb7de79781c0c3acfb91ccef9f875f1f7e0b3c9f3dd4b6a724ba";
const TOKENIZER_DIGEST: &str = "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30";

struct Synapse(PathBuf);

impl Adapter for Synapse {
    fn program(&self) -> &Path {
        &self.0
    }

    fn seed(&mut self, data: &Path, _config: &Path) -> io::Result<()> {
        let db = data.join("cortexkit/synapse/store.db");
        fs::create_dir_all(db.parent().unwrap())?;
        let blobs = data.join("cortexkit/models/blobs");
        fs::create_dir_all(&blobs)?;
        // Keep the tokenizer at the pinned size and omit the weights so the
        // actual CLI sees an incomplete install, independent of GPU support.
        fs::File::create(blobs.join(TOKENIZER_DIGEST))?.set_len(3_583_228)?;
        let conn = Connection::open(db).map_err(io::Error::other)?;
        conn.execute_batch("CREATE TABLE catalog_installs(catalog_id TEXT, manifest_digest TEXT, backend TEXT);
            CREATE TABLE catalog_install_members(catalog_id TEXT, manifest_digest TEXT, backend TEXT, path TEXT, digest TEXT);")
            .map_err(io::Error::other)?;
        conn.execute(
            "INSERT INTO catalog_installs VALUES (?1, ?2, 'cuda')",
            params![MODEL, MANIFEST],
        )
        .map_err(io::Error::other)?;
        for (path, digest) in [
            ("model.safetensors", MODEL_DIGEST),
            ("tokenizer.json", TOKENIZER_DIGEST),
        ] {
            conn.execute(
                "INSERT INTO catalog_install_members VALUES (?1, ?2, 'cuda', ?3, ?4)",
                params![MODEL, MANIFEST, path, digest],
            )
            .map_err(io::Error::other)?;
        }
        Ok(())
    }
}

fn check(
    program: &Path,
    data: &Path,
    config: &Path,
    person: &Path,
    local_app_data: &Path,
) -> CheckOutput {
    let output = Command::new(program)
        .env_clear()
        .env("XDG_DATA_HOME", data)
        .env("XDG_CONFIG_HOME", config)
        // Keep the real user's data and model paths out of the check.
        .env("HOME", person)
        .env("LOCALAPPDATA", local_app_data)
        .args(["doctor", "check", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    print!("{}", std::str::from_utf8(&output.stdout).unwrap());
    CheckOutput::decode(&output.stdout).unwrap()
}

#[test]
fn production_doctor_passes_read_only_conformance() {
    let temp = tempfile::tempdir().unwrap();
    let program =
        synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), temp.path())
            .unwrap();
    let mut adapter = Synapse(program);
    let rules = cortexkit_doctor_conformance::run(&mut adapter);
    let mut passed = Vec::new();
    let mut skipped = Vec::new();
    for rule in rules {
        match rule.outcome {
            Outcome::Passed => passed.push(rule.name),
            Outcome::Skipped { .. } => skipped.push(rule.name),
            outcome => panic!("{}: {outcome:?}", rule.name),
        }
    }
    passed.sort_unstable();
    skipped.sort_unstable();
    assert_eq!(
        passed,
        [
            "check.full",
            "check.read_only",
            "check.unasked_members",
            "cli.help",
            "manifest.digest",
            "manifest.valid",
            "output.valid"
        ]
    );
    assert_eq!(
        skipped,
        [
            "fix.full_recheck",
            "fix.module_running",
            "fix.no_change_on_refusal",
            "fix.no_presence_prompt",
            "fix.stale_digest"
        ]
    );

    let data = temp.path().join("data");
    let config = temp.path().join("config");
    adapter.seed(&data, &config).unwrap();
    let document = check(
        adapter.program(),
        &data,
        &config,
        &temp.path().join("person"),
        &data,
    );
    let finding = document
        .findings()
        .iter()
        .find(|finding| finding.id().as_str() == "models.files_missing.gte-modernbert-base")
        .unwrap();
    assert_eq!(finding.severity(), Severity::Error);
    assert_eq!(finding.fix().class(), FixClass::None);
    assert_eq!(finding.summary(), "The model gte-modernbert-base has missing or damaged files. Run `ck synapse models download gte-modernbert-base` to download them again.");
}

#[test]
fn doctor_recognizes_a_running_engine_by_its_open_store() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let program =
        synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), root).unwrap();
    let data = root.join("data");
    let descriptor = StorageDescriptor {
        module_id: "synapse".into(),
        storage_namespace: "default".into(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: data
                .join("cortexkit/synapse/store.db")
                .to_str()
                .unwrap()
                .into(),
        },
    };
    // The engine keeps this store open in its own process. Doctor must ask
    // from another process so it never interferes with the store's locks.
    let running = SynapseStore::open(&descriptor).unwrap();
    // Even on Windows, doctor checks the runner's data home, not LOCALAPPDATA.
    let person = root.join("person");
    let document = check(&program, &data, &root.join("config"), &person, &person);
    let finding = document
        .findings()
        .iter()
        .find(|finding| finding.id().as_str() == "store.in_use")
        .unwrap();
    assert_eq!(finding.severity(), Severity::Info);
    assert_eq!(finding.fix().class(), FixClass::None);
    assert!(!finding.fix().needs_stop());
    drop(running);
}
