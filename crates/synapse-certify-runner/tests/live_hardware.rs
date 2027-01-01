//! Opt-in certification of an extracted release candidate on the M5.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires candidate ck-synapse, M5 and pinned HF-layout mirror"]
fn metal_m5_live_candidate_writes_passed_without_floor_probe() {
    use std::path::PathBuf;
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model =
        std::env::var("SYNAPSE_CERTIFY_MODEL").unwrap_or_else(|_| "gte-modernbert-base".into());
    let root = crate_root.join(format!(".live/hardware-checkout-{}", std::process::id()));
    std::fs::create_dir_all(root.join("bench")).unwrap();
    let parity = root.join("bench/parity");
    if !parity.exists() {
        std::os::unix::fs::symlink(
            crate_root
                .join("../../bench/parity")
                .canonicalize()
                .unwrap(),
            &parity,
        )
        .unwrap();
    }
    let candidate = PathBuf::from(
        std::env::var_os("SYNAPSE_CERTIFY_CANDIDATE")
            .expect("set SYNAPSE_CERTIFY_CANDIDATE to release ck-synapse"),
    );
    let assets = root.join("assets");
    std::fs::create_dir_all(assets.join("darwin-arm64")).unwrap();
    std::fs::hard_link(candidate, assets.join("darwin-arm64/ck-synapse")).unwrap();
    // The assets directory has no worker binary: any hardware-floor subprocess
    // mistakenly invoked for in-process Metal must fail instead of going unnoticed.
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_ckdev-synapse-certify"))
        .args(["run", "--row", "metal-m5", "--model"])
        .arg(&model)
        .arg("--assets")
        .arg(assets.canonicalize().unwrap())
        .arg("--checkout")
        .arg(root.canonicalize().unwrap())
        .arg("--mirror")
        .arg(
            std::env::var_os("SYNAPSE_CERTIFY_MIRROR")
                .expect("set SYNAPSE_CERTIFY_MIRROR to the HF-layout mirror"),
        )
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let record: synapse_certify::Record = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(record.status, "passed");
    assert_eq!(record.row_id, "metal-m5");
    assert_eq!(record.executed_artifacts.len(), 1);
    assert_eq!(record.schema, 3);
    assert_eq!(record.executed_artifacts[0].file, "darwin-arm64/ck-synapse");
    let bytes = std::fs::read(record.path(&root)).unwrap();
    println!("{}", String::from_utf8(bytes.clone()).unwrap());
    let stored: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(stored, serde_json::to_value(&record).unwrap());
    let catalog = catalog();
    synapse_certify::validate_record(&record, &root, &assets, &catalog).unwrap();
}

#[cfg(target_os = "macos")]
fn catalog() -> synapse_certify::Catalog {
    let raw: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../synapse-module/src/catalog/models.json"
    ))
    .unwrap();
    let mut catalog = synapse_certify::Catalog::default();
    // The page reader uses llama.cpp, so we measured its accuracy once on real
    // pages and each computer checks it with a test picture before first use.
    for model in raw["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|model| model["task"] != "read_page")
    {
        let id = model["id"].as_str().unwrap();
        catalog
            .tasks
            .insert(id.into(), model["task"].as_str().unwrap().into());
        for backend in model["backends"].as_array().unwrap() {
            let mut lane = synapse_certify::CatalogLane::from((
                id.into(),
                backend["backend"].as_str().unwrap().into(),
                backend["engine"].as_str().unwrap().into(),
                backend["fingerprint"].as_str().unwrap().into(),
            ));
            if let Some(variant) = backend["variant"].as_str() {
                lane.variant_lane_id = Some(format!("{id}-{}-{variant}", lane.backend));
                lane.profile_id = backend["profile"].as_str().unwrap().into();
            }
            catalog.lanes.push(lane);
        }
    }
    catalog
}
