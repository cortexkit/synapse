use super::CertifiedLanes;
use crate::{catalog_lane_tests::install_record, catalog_runtime_tests::isolated_catalog_state, *};

const MODEL: &str = "gte-modernbert-base";
const LANE: &str = "gte-modernbert-base-vulkan";
/// Names a folder that gets the new samples, because the build server keeps the
/// sources read-only.
const REGENERATE: &str = "SYNAPSE_REGENERATE_EXPERIMENTAL_LANE_SAMPLES";

async fn responses(os_arch: &str) -> [(Value, Value); 2] {
    let (root, mut state) = isolated_catalog_state(os_arch, false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.certified_lanes = CertifiedLanes::for_os_arch(os_arch);
    runtime.backends.set_runnable(["vulkan"]);
    // Whatever the computer that runs this has.
    runtime
        .backends
        .set_refusals(BTreeMap::from([("cuda".into(), "driver_missing".into())]));
    install_record(
        &state,
        state.runtime.release_catalog.entry(MODEL).unwrap(),
        "vulkan",
    );

    let mut replies = Vec::new();
    for (method, params) in [
        ("models.list", json!({})),
        ("models.catalog", json!({"query": MODEL, "task": "embed"})),
    ] {
        let HandlerOutcome::Response(bytes) = dispatch_request(
            state.clone(),
            MethodEnvelope {
                method: method.into(),
                params: params.clone(),
            },
        )
        .await
        else {
            panic!("{method} must return a response");
        };
        let mut reply: Value = serde_json::from_slice(&bytes).unwrap();
        if let Some(free) = reply["result"].get_mut("free_bytes") {
            *free = json!(250_000_000_000_u64);
        }
        replies.push((json!({"method": method, "params": params}), reply));
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
    replies.try_into().unwrap()
}

fn check_sample(name: &str, request: &Value, response: &Value) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples/experimental-lane-v1");
    let path = dir.join(format!("{name}.json"));
    let text = format!(
        "{{\n  \"name\": \"{name}\",\n  \"request\": {request},\n  \"response\": {response}\n}}\n"
    );
    if let Some(folder) = env::var_os(REGENERATE) {
        fs::create_dir_all(&folder).unwrap();
        fs::write(Path::new(&folder).join(format!("{name}.json")), text).unwrap();
    } else {
        assert!(
            fs::read(&path).ok().as_deref() == Some(text.as_bytes()),
            "{} is missing or stale; rerun with {REGENERATE}=<folder>",
            path.display()
        );
    }
}

fn vulkan_row<'a>(rows: &'a [Value], id_key: &str) -> &'a Value {
    rows.iter().find(|row| row[id_key] == LANE).unwrap()
}

#[tokio::test]
async fn experimental_lane_wire_samples_keep_the_certified_lanes_fingerprint() {
    let arm = responses("windows-arm64").await;
    let x64 = responses("windows-x64").await;
    for (i, (name, container, id_key, fingerprint_key)) in [
        ("models-list", "/result/models", "model_id", "fingerprints"),
        (
            "models-catalog",
            "/result/models/0/backends",
            "lane_id",
            "fingerprint",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (request, response) = &arm[i];
        let arm_rows = response.pointer(container).unwrap().as_array().unwrap();
        let x64_rows = x64[i].1.pointer(container).unwrap().as_array().unwrap();
        for row in x64_rows {
            assert!(row.get("experimental").is_none(), "x64: {row}");
        }
        if name == "models-catalog" {
            for row in arm_rows.iter().filter(|row| row["runnable"] == false) {
                assert!(row.get("experimental").is_none(), "Arm64: {row}");
            }
        }
        let mut experimental = vulkan_row(arm_rows, id_key).clone();
        let certified = vulkan_row(x64_rows, id_key);
        assert_eq!(
            experimental.as_object_mut().unwrap().remove("experimental"),
            Some(Value::Bool(true))
        );
        assert_eq!(experimental[fingerprint_key], certified[fingerprint_key]);
        assert_eq!(&experimental, certified);
        check_sample(name, request, response);
    }
}
