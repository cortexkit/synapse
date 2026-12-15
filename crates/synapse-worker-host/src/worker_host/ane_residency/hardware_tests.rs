#![cfg(test)]

use super::*;
use crate::worker_host::{WorkerConnection, WorkerHost, WorkerHostConfig};
use serde_json::{json, Value};
use std::time::Duration;
use synapse_core::{
    decode_f32_frame, encode_i32_frame, WorkerPooling, WorkerSequence, WorkerTokenItem,
    DEFAULT_MAX_FRAME_BYTES,
};
use tokio::process::Child;
type RealChannel = Arc<AneWorkerChannel<tokio::net::UnixStream>>;
const SLUGS: [&str; 4] = [
    "gte-modernbert-base",
    "gte-reranker-modernbert-base",
    "qwen3-embedding-0.6b",
    "qwen3-reranker-0.6b",
];

struct Factory {
    root: PathBuf,
    children: Arc<Mutex<Vec<Child>>>,
    lock: Arc<std::fs::File>,
}
impl Factory {
    fn new(root: PathBuf, lock: &AneDirectLaneLock) -> Self {
        std::fs::create_dir_all(&root).unwrap();
        Self {
            root,
            children: Arc::new(Mutex::new(Vec::new())),
            lock: lock.file.clone(),
        }
    }
    async fn connect(&self, id: &str) -> RealChannel {
        let children = self.children.clone();
        let lock = self.lock.clone();
        let root = self.root.clone();
        let worker_id = id.to_owned();
        let connector: AneWorkerConnector<tokio::net::UnixStream> = Box::new(move || {
            let children = children.clone();
            let lock = lock.clone();
            let root = root.clone();
            let id = worker_id.clone();
            Box::pin(async move {
                let binary = std::env::var_os("ANE_TEST_WORKER").expect("ANE_TEST_WORKER");
                let binary =
                    synapse_core::dev_binary::ckdev_binary(PathBuf::from(binary), &root).unwrap();
                let mut config = WorkerHostConfig::new(binary, root);
                config.worker_id = id;
                config.inherited_lane_lock = Some(lock);
                let mut host = WorkerHost::new(config);
                host.ping()
                    .await
                    .map_err(|error| AneResidencyError::Channel(format!("{error:?}")))?;
                let WorkerConnection { stream, child, .. } = host.connection.take().unwrap();
                let pid = child.id().expect("new child pid");
                children.lock().unwrap().push(child);
                Ok(AneWorkerSession {
                    pid: None,
                    packed: None,
                    stream,
                    max_frame: None,
                    confirm_exit: Box::pin(async move {
                        let mut child = {
                            let mut children = children.lock().unwrap();
                            let index = children
                                .iter()
                                .position(|child| child.id() == Some(pid))
                                .ok_or_else(|| {
                                AneResidencyError::Channel("old worker child handle missing".into())
                            })?;
                            children.remove(index)
                        };
                        match tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
                            .await
                        {
                            Ok(status) => {
                                status.map_err(|error| {
                                    AneResidencyError::Channel(format!("worker exit wait: {error}"))
                                })?;
                            }
                            Err(_) => {
                                child.start_kill().map_err(|error| {
                                    AneResidencyError::Channel(format!(
                                        "worker termination: {error}"
                                    ))
                                })?;
                                child.wait().await.map_err(|error| {
                                    AneResidencyError::Channel(format!(
                                        "worker exit confirmation: {error}"
                                    ))
                                })?;
                            }
                        }
                        Ok(())
                    }),
                })
            })
        });
        let channel = AneWorkerChannel::connect(id, DEFAULT_MAX_FRAME_BYTES, connector)
            .await
            .unwrap();
        // Real workers compile for real: use the pinned cost seeds, as
        // production does, so the compile queue orders and predicts.
        *channel.test_compile_seed.lock().unwrap() = None;
        Arc::new(channel)
    }
    fn pids(&self) -> Vec<u32> {
        self.children
            .lock()
            .unwrap()
            .iter()
            .filter_map(Child::id)
            .collect()
    }
    async fn stop(&self) {
        let children = std::mem::take(&mut *self.children.lock().unwrap());
        for mut child in children {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}
fn manifest() -> Value {
    serde_json::from_slice(include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/parity/models.json"
    )))
    .unwrap()
}
fn fixture(slug: &str) -> Value {
    serde_json::from_slice(
        &std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../bench/parity/fixtures/{slug}/{slug}.ref-v1.transformers-5.16.1.seed-0.json"
        )))
        .unwrap(),
    )
    .unwrap()
}
fn fixture_ids(slug: &str, id: &str) -> Vec<i32> {
    let value = fixture(slug);
    serde_json::from_value(
        value["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap()["input_ids"]
            .clone(),
    )
    .unwrap()
}
async fn load(channel: &RealChannel, slug: &str) -> String {
    let manifest = manifest();
    let profile = format!("{slug}.ane-direct-worker");
    let digest = manifest["profiles"][&profile]["converted_package_digest"]
        .as_str()
        .unwrap();
    let root = PathBuf::from(std::env::var_os("ANE_TEST_PACKAGES").expect("ANE_TEST_PACKAGES"));
    let operation = if slug.contains("reranker") {
        "rerank"
    } else {
        "embed"
    };
    let request = WorkerRequest::Load {
        req_id: channel.next_req_id("load"),
        artifact_path: root
            .join(format!("{slug}.safetensors"))
            .to_string_lossy()
            .into_owned(),
        artifact_digest: digest.to_owned(),
        format: "safetensors-package".into(),
        runtime_config: [
            ("profile".into(), profile),
            ("operation".into(), operation.into()),
        ]
        .into_iter()
        .collect(),
    };
    match channel.exchange(&request, None).await.unwrap().0 {
        WorkerResponse::Loaded { model_ref, .. } => model_ref,
        other => panic!("real LOAD failed: {other:?}"),
    }
}
fn signal(pid: u32, number: i32) {
    assert!(
        synapse_core::without_launch_nonce(std::process::Command::new("/bin/kill"))
            .args([format!("-{number}"), pid.to_string()])
            .status()
            .unwrap()
            .success()
    );
}
#[derive(Default)]
struct Ledger {
    compile_samples: BTreeMap<String, Vec<Value>>,
    admitted: usize,
    evicted: usize,
    leased_evicts: usize,
    shape_not_admitted: usize,
    no_ane_resources: usize,
}
struct Observed {
    channel: RealChannel,
    supervisor: std::sync::Weak<Inner>,
    ledger: Arc<Mutex<Ledger>>,
    slug: String,
    model_ref: String,
}
impl AneShapeWorker for Observed {
    fn stream_idle(&self) -> bool {
        self.channel.stream_idle()
    }
    fn worker_id(&self) -> &str {
        self.channel.worker_id()
    }
    fn generation(&self) -> u64 {
        self.channel.generation()
    }
    fn admit_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        self.admit_shape_at_generation(self.generation(), model_ref, shape)
    }
    fn admit_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        Box::pin(async move {
            let elapsed = Arc::new(Mutex::new(None));
            let result = COMPILE_RPC_MS
                .scope(
                    elapsed.clone(),
                    self.channel
                        .admit_shape_at_generation(generation, model_ref, shape),
                )
                .await;
            // No compilation RPC is written until the worker socket mutex
            // is acquired; a refusal before that point has zero dispatched time.
            let milliseconds = elapsed.lock().unwrap().unwrap_or(0.0);
            self.ledger
                .lock()
                .unwrap()
                .compile_samples
                .entry(self.slug.clone())
                .or_default()
                .push(json!({"shape":shape,"elapsed_ms":milliseconds,"admitted":result.is_ok()}));
            match &result {
                Ok(inventory) => {
                    let model = &manifest()["models"][&self.slug];
                    let layers = model["architecture"]["params"]["num_hidden_layers"]
                        .as_u64()
                        .unwrap() as usize;
                    let mut covered: Vec<u32> = inventory
                        .executables
                        .iter()
                        .flat_map(|entry| entry.layers.iter().copied())
                        .collect();
                    covered.sort();
                    if covered != (0..layers as u32).collect::<Vec<_>>()
                        || inventory.cpu_stages.iter().any(|stage| {
                            ![
                                "token_embedding",
                                "mask_position",
                                "rotation_in",
                                "rotation_out",
                                "final_norm",
                                "pooling",
                                "gte_classifier_head",
                                "qwen_yes_no_readout",
                            ]
                            .contains(&stage.as_str())
                        })
                    {
                        return Err(AneResidencyError::Channel(
                            "invalid ADMITTED placement inventory".into(),
                        ));
                    }
                    self.ledger.lock().unwrap().admitted += 1;
                }
                Err(error) if error.code() == Some(ERR_ANE_RESOURCES_EXHAUSTED) => {
                    self.ledger.lock().unwrap().no_ane_resources += 1
                }
                _ => (),
            }
            result
        })
    }
    fn evict_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        self.evict_shape_at_generation(self.generation(), model_ref, shape)
    }
    fn evict_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move {
            if self
                .supervisor
                .upgrade()
                .unwrap()
                .lock()
                .slots
                .get(&ShapeKey {
                    worker_id: self.worker_id().to_owned(),
                    model_ref: model_ref.into(),
                    shape,
                    program: AneProgram::Single,
                })
                .is_some_and(|slot| slot.leases != 0)
            {
                self.ledger.lock().unwrap().leased_evicts += 1;
            }
            self.channel
                .evict_shape_at_generation(generation, model_ref, shape)
                .await?;
            self.ledger.lock().unwrap().evicted += 1;
            Ok(())
        })
    }
    fn restart<'a>(&'a self) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move { self.channel.restart().await })
    }
}
async fn infer(
    worker: &Observed,
    ids: Vec<i32>,
    rerank: bool,
) -> Result<Vec<f32>, AneResidencyError> {
    let item = WorkerTokenItem {
        id: "candidate".into(),
        n_tokens: ids.len(),
    };
    let request = if rerank {
        WorkerRequest::RerankSequences {
            req_id: worker.channel.next_req_id("score"),
            model_ref: worker.model_ref.clone(),
            sequences: vec![WorkerSequence {
                n_tokens: ids.len(),
            }],
        }
    } else {
        WorkerRequest::EmbedBatch {
            req_id: worker.channel.next_req_id("embed"),
            model_ref: worker.model_ref.clone(),
            items: vec![item],
            pooling: WorkerPooling::Mean,
            normalize: true,
        }
    };
    let (response, raw) = worker
        .channel
        .exchange(&request, Some(&encode_i32_frame(&ids)))
        .await?;
    match response {
        WorkerResponse::Scores { .. } | WorkerResponse::Vectors { .. } => {
            let result = decode_f32_frame(&raw.unwrap())
                .map_err(|e| AneResidencyError::Channel(e.to_string()))?;
            assert!(!result.is_empty() && result.iter().all(|value| value.is_finite()));
            Ok(result)
        }
        WorkerResponse::Err { code, msg, .. } => {
            if code == "shape_not_admitted" {
                worker.ledger.lock().unwrap().shape_not_admitted += 1;
            }
            Err(AneResidencyError::WorkerErr { code, msg })
        }
        other => Err(AneResidencyError::Channel(format!(
            "unexpected inference response: {other:?}"
        ))),
    }
}
fn output(command: &str, args: &[&str]) -> String {
    let result = synapse_core::without_launch_nonce(std::process::Command::new(command))
        .args(args)
        .output()
        .unwrap();
    assert!(result.status.success(), "metadata command {command} failed");
    String::from_utf8(result.stdout).unwrap().trim().to_owned()
}
fn load_averages() -> Vec<f64> {
    output("sysctl", &["-n", "vm.loadavg"])
        .split_whitespace()
        .filter_map(|part| part.parse().ok())
        .collect()
}
// This small validator supports the assertions used by the committed
// development schema; newly added assertions must not pass unchecked.
fn schema_validate(value: &Value, schema: &Value) -> Result<(), String> {
    for key in schema.as_object().ok_or("schema must be an object")?.keys() {
        if ![
            "$schema",
            "title",
            "type",
            "required",
            "additionalProperties",
            "properties",
            "items",
            "const",
            "enum",
            "minimum",
            "minLength",
            "maxLength",
            "minItems",
            "maxItems",
            "uniqueItems",
        ]
        .contains(&key.as_str())
        {
            return Err(format!("unsupported schema assertion {key}"));
        }
    }
    if let Some(kind) = schema["type"].as_str() {
        let valid = match kind {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "integer" => value.is_u64() || value.is_i64(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            other => return Err(format!("unsupported schema type {other}")),
        };
        if !valid {
            return Err(format!("expected {kind}"));
        }
    }
    if let Some(expected) = schema.get("const") {
        if value != expected {
            return Err("const mismatch".into());
        }
    }
    if let Some(choices) = schema["enum"].as_array() {
        if !choices.contains(value) {
            return Err("enum mismatch".into());
        }
    }
    if let Some(minimum) = schema["minimum"].as_f64() {
        if value.as_f64().unwrap() < minimum {
            return Err("below minimum".into());
        }
    }
    if let Some(text) = value.as_str() {
        for (key, less) in [("minLength", true), ("maxLength", false)] {
            if let Some(limit) = schema[key].as_u64() {
                let n = text.chars().count() as u64;
                if (less && n < limit) || (!less && n > limit) {
                    return Err(format!("{key} violated"));
                }
            }
        }
    }
    if let Some(map) = value.as_object() {
        if let Some(required) = schema["required"].as_array() {
            for key in required {
                if !map.contains_key(key.as_str().unwrap()) {
                    return Err(format!("missing {key}"));
                }
            }
        }
        for (key, child) in map {
            if let Some(child_schema) = schema["properties"].get(key) {
                schema_validate(child, child_schema).map_err(|error| format!("{key}: {error}"))?;
            } else if schema["additionalProperties"] == false {
                return Err(format!("unexpected {key}"));
            } else if schema["additionalProperties"].is_object() {
                schema_validate(child, &schema["additionalProperties"])?;
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(n) = schema["minItems"].as_u64() {
            if items.len() < n as usize {
                return Err("too few items".into());
            }
        }
        if let Some(n) = schema["maxItems"].as_u64() {
            if items.len() > n as usize {
                return Err("too many items".into());
            }
        }
        if schema["uniqueItems"] == true
            && items
                .iter()
                .enumerate()
                .any(|(i, item)| items[..i].contains(item))
        {
            return Err("duplicate items".into());
        }
        if let Some(item_schema) = schema.get("items") {
            for item in items {
                schema_validate(item, item_schema)?;
            }
        }
    }
    Ok(())
}
fn stress_schema() -> Value {
    serde_json::from_slice(include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../synapse-worker-ane-direct/tests/fixtures/ane-direct-stress.schema.json"
    )))
    .unwrap()
}
#[test]
fn stress_schema_rejects_missing_counts_wrong_types_and_invalid_shapes() {
    let mut valid = json!({"schema":2,"case":"residency_safety","wall_time_ms":1,"admission_wait_bound_ms":2100000,"admission_timeline":[],"kind":"development","harness_profile":"debug","source_commit":"1".repeat(40),"machine":{"model_identifier":"test"},"os":{"version":"test","build":"test"},"load_1_5_15_start":[0,0,0],"load_1_5_15_end":[0,0,0],"request_count":37,"completed_count":37,"request_errors":[],"sample_count":1,"samples":[{"m":[128]}],"max_resident_per_model":1,"max_resident_total":1,"admitted_count":1,"evicted_count":0,"shape_not_admitted_count":0,"leased_evict_count":0,"no_ane_resources":{"count":0},"ane_lane_busy":{"status":"tested"},"metal_ranking_check":{"status":"skipped","reason":"test"},"reranker_pool_check":{"finite":"passed","byte_identical_repeats":"passed"}});
    let schema = stress_schema();
    assert!(
        schema_validate(&valid, &schema).is_ok(),
        "version 2 reports may omit the older optional timing summaries"
    );
    valid["admission_timeline"] = json!([{"event":"queue_entry","at_ms":0,"request_id":"r","model":"m","shape":128,"ticket":0}]);
    valid["compile_duration_ms_by_model"] = json!({"gte-modernbert-base":{"count":1,"min":10,"median":10,"max":10,"samples":[{"shape":128,"elapsed_ms":10,"admitted":true}]}});
    valid["request_wait_times"]=json!((0..37).map(|index|json!({"model":"gte-modernbert-base","request_id":format!("request-{index}"),"admission_wait_ms":12,"waits":[{"shape":128,"elapsed_ms":12,"admitted":true}]})).collect::<Vec<_>>());
    assert!(schema_validate(&valid, &schema).is_ok());
    let mut missing = valid.clone();
    missing.as_object_mut().unwrap().remove("sample_count");
    assert!(schema_validate(&missing, &schema).is_err());
    for (field, bad) in [
        ("load_1_5_15_start", json!(["wrong", 0, 0])),
        ("load_1_5_15_end", json!([0, 0])),
        ("samples", json!([{"m":[17]}])),
        ("samples", json!([{"m":[128,128]}])),
        ("completed_count", json!("37")),
        ("schema", json!(1)),
        ("case", json!("unknown")),
        ("wall_time_ms", json!(-1)),
        ("admission_wait_bound_ms", json!(600000)),
        ("admission_timeline", json!([{"event":"rpc_start"}])),
        (
            "admission_timeline",
            json!([{"event":"payload","at_ms":0,"request_id":"r","model":"m","shape":128}]),
        ),
        (
            "admission_timeline",
            json!([{"event":"queue_entry","at_ms":-1,"request_id":"r","model":"m","shape":128}]),
        ),
        (
            "admission_timeline",
            json!([{"event":"queue_entry","at_ms":0,"request_id":"r","model":"m","shape":17}]),
        ),
        (
            "admission_timeline",
            json!([{"event":"queue_entry","at_ms":0,"request_id":"r","model":"m","shape":128,"ticket":-1}]),
        ),
        (
            "admission_timeline",
            json!([{"event":"queue_entry","at_ms":0,"request_id":"r","model":"m","shape":128,"payload":"forbidden"}]),
        ),
        ("sample_count", json!(-1)),
        ("source_commit", json!("short")),
        ("request_wait_times", json!([])),
        (
            "compile_duration_ms_by_model",
            json!({"m":{"count":1,"min":-1,"median":0,"max":0,"samples":[]}}),
        ),
        (
            "compile_duration_ms_by_model",
            json!({"m":{"count":1,"min":1,"median":1,"max":1,"samples":[{"shape":128,"elapsed_ms":1,"admitted":"true"}]}}),
        ),
    ] {
        let mut malformed = valid.clone();
        malformed[field] = bad;
        assert!(
            schema_validate(&malformed, &schema).is_err(),
            "{field} must be rejected"
        );
    }
    let mut extra = valid;
    extra["unknown"] = json!(true);
    assert!(schema_validate(&extra, &schema).is_err());
}
type RequestWaits = Arc<Mutex<BTreeMap<(String, String), AdmissionWaits>>>;

fn spawn_stress_request(
    tasks: &mut tokio::task::JoinSet<Result<(), AneResidencyError>>,
    waits: &RequestWaits,
    timeline: &Arc<admission_trace::Timeline>,
    model: String,
    request_id: String,
    request: impl std::future::Future<Output = Result<(), AneResidencyError>> + Send + 'static,
) {
    let samples = AdmissionWaits::default();
    let context = admission_trace::Context::new(timeline.clone(), format!("{model}/{request_id}"));
    waits
        .lock()
        .unwrap()
        .insert((model, request_id), samples.clone());
    tasks.spawn(admission_trace::scope(
        Some(context),
        ADMISSION_WAITS.scope(samples, request),
    ));
}

fn compile_duration_summary(samples: &BTreeMap<String, Vec<Value>>) -> Value {
    let mut summary = serde_json::Map::new();
    for (model, records) in samples {
        let mut elapsed = records
            .iter()
            .map(|record| record["elapsed_ms"].as_f64().unwrap())
            .collect::<Vec<_>>();
        elapsed.sort_by(f64::total_cmp);
        let count = elapsed.len();
        if count > 0 {
            summary.insert(model.clone(),json!({"count":count,"min":elapsed[0],"median":(elapsed[(count-1)/2]+elapsed[count/2])/2.0,"max":elapsed[count-1],"samples":records}));
        }
    }
    Value::Object(summary)
}

fn request_wait_summary(waits: &RequestWaits) -> Vec<Value> {
    waits.lock().unwrap().iter().map(|((model,request_id),samples)|{
                let samples=samples.lock().unwrap();
                json!({"model":model,"request_id":request_id,"admission_wait_ms":samples.iter().map(|sample|sample.elapsed_ms).sum::<f64>(),"waits":*samples})
            }).collect()
}

#[test]
fn compile_duration_summary_reports_independent_even_and_odd_medians() {
    let records = |elapsed: &[f64]| {
        elapsed
            .iter()
            .map(|elapsed| json!({"shape":128,"elapsed_ms":elapsed,"admitted":true}))
            .collect::<Vec<_>>()
    };
    let summary = compile_duration_summary(&BTreeMap::from([
        ("gte".into(), records(&[9.0, 1.0, 7.0, 3.0])),
        ("qwen".into(), records(&[8.0, 4.0, 2.0])),
    ]));
    assert_eq!(summary["gte"]["min"], 1.0);
    assert_eq!(summary["gte"]["median"], 5.0);
    assert_eq!(summary["gte"]["max"], 9.0);
    assert_eq!(summary["gte"]["count"], 4);
    assert_eq!(summary["qwen"]["min"], 2.0);
    assert_eq!(summary["qwen"]["median"], 4.0);
    assert_eq!(summary["qwen"]["max"], 8.0);
    assert_eq!(summary["qwen"]["count"], 3);
}

fn write_stress(out: &Path, report: &Value) {
    schema_validate(report, &stress_schema()).unwrap();
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(out, serde_json::to_vec_pretty(report).unwrap()).unwrap();
    println!("ANE_STRESS_OUTPUT={}", out.display());
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "real four-worker stress; load1<16 and load5<20 required"]
async fn real_direct_ane_residency_safety() {
    run_direct_ane_stress("residency_safety").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "cold-throughput characterization; exclusive ANE access required"]
async fn real_direct_ane_cold_throughput() {
    run_direct_ane_stress("cold_throughput").await;
}

/// A real worker whose shape compiles are timed against one epoch, so
/// the compile-scheduling case can show which compiles overlapped.
struct TimedWorker {
    channel: RealChannel,
    slug: String,
    epoch: std::time::Instant,
    compiles: Arc<Mutex<Vec<Value>>>,
}
impl AneShapeWorker for TimedWorker {
    fn stream_idle(&self) -> bool {
        self.channel.stream_idle()
    }
    fn worker_id(&self) -> &str {
        self.channel.worker_id()
    }
    fn generation(&self) -> u64 {
        self.channel.generation()
    }
    fn admit_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        self.admit_shape_at_generation(self.generation(), model_ref, shape)
    }
    fn admit_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        Box::pin(async move {
            let start = self.epoch.elapsed().as_secs_f64();
            let result = self
                .channel
                .admit_shape_at_generation(generation, model_ref, shape)
                .await;
            let end = self.epoch.elapsed().as_secs_f64();
            self.compiles.lock().unwrap().push(json!({
                "slug": self.slug,
                "shape": shape,
                "start_s": start,
                "end_s": end,
                "admitted": result.is_ok(),
                "code": result.as_ref().err().and_then(AneResidencyError::code),
            }));
            result
        })
    }
    fn evict_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        self.channel.evict_shape(model_ref, shape)
    }
    fn evict_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        self.channel
            .evict_shape_at_generation(generation, model_ref, shape)
    }
    fn restart<'a>(&'a self) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move { self.channel.restart().await })
    }
}

/// One request of a compile-scheduling arm: model slug, shape, when to
/// ask (seconds after the arm's epoch) and an optional deadline in
/// seconds after asking.
type ScheduledRequest = (&'static str, usize, f64, Option<f64>);

/// Runs one arm on fresh workers and a fresh supervisor (production
/// limits and 600 s bound), so every shape compiles cold, as after a
/// restart. `sequential` asks each request only after the previous one
/// was answered (standalone timings); otherwise requests are asked at
/// their own times. Returns every answer and every compile, timed.
async fn compile_scheduling_arm(
    lock: &AneDirectLaneLock,
    root: &Path,
    name: &str,
    sequential: bool,
    requests: &[ScheduledRequest],
) -> Value {
    let factory = Factory::new(root.join(name), lock);
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits::default());
    let compiles = Arc::new(Mutex::new(Vec::new()));
    let mut slugs: Vec<&str> = requests.iter().map(|request| request.0).collect();
    slugs.sort();
    slugs.dedup();
    let mut loaded = Vec::new();
    for slug in &slugs {
        let channel = factory.connect(&format!("{name}-{slug}")).await;
        let model_ref = load(&channel, slug).await;
        loaded.push((*slug, channel, model_ref));
    }
    let epoch = std::time::Instant::now();
    let workers: BTreeMap<&str, (Arc<dyn AneShapeWorker>, String)> = loaded
        .into_iter()
        .map(|(slug, channel, model_ref)| {
            let worker: Arc<dyn AneShapeWorker> = Arc::new(TimedWorker {
                channel,
                slug: slug.into(),
                epoch,
                compiles: compiles.clone(),
            });
            (slug, (worker, model_ref))
        })
        .collect();
    let ask = |request: ScheduledRequest| {
        let (slug, shape, at, deadline) = request;
        let (worker, model_ref) = workers[slug].clone();
        let supervisor = supervisor.clone();
        async move {
            if !sequential {
                tokio::time::sleep_until(
                    tokio::time::Instant::from_std(epoch) + Duration::from_secs_f64(at),
                )
                .await;
            }
            let asked = epoch.elapsed().as_secs_f64();
            let request_deadline = deadline
                .map(|seconds| tokio::time::Instant::now() + Duration::from_secs_f64(seconds));
            let result = supervisor
                .lease_until(&worker, &model_ref, shape, request_deadline)
                .await;
            let answered = epoch.elapsed().as_secs_f64();
            let (code, retry_after_ms) = match &result {
                Ok(_) => (None, None),
                Err(error) => (
                    Some(error.code().unwrap_or("other").to_owned()),
                    error
                        .to_engine_error(synapse_core::EngineErrorStage::Inference)
                        .retry_after_ms,
                ),
            };
            drop(result);
            json!({
                "slug": slug,
                "shape": shape,
                "deadline_s": deadline,
                "asked_s": asked,
                "answered_s": answered,
                "code": code,
                "retry_after_ms": retry_after_ms,
            })
        }
    };
    let mut answers = Vec::new();
    if sequential {
        for request in requests {
            answers.push(ask(*request).await);
        }
    } else {
        let mut tasks = Vec::new();
        for request in requests {
            tasks.push(tokio::spawn(ask(*request)));
        }
        for task in tasks {
            answers.push(task.await.unwrap());
        }
    }
    // A refused request leaves its compile queued for the retry; wait
    // until the queue is empty so that compile is timed too.
    let drained = tokio::time::timeout(Duration::from_secs(900), async {
        loop {
            let idle = {
                let state = supervisor.inner.lock();
                state.entries.is_empty() && !state.compile_running()
            };
            if idle {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .is_ok();
    factory.stop().await;
    let compiles = compiles.lock().unwrap().clone();
    json!({
        "arm": name,
        "sequential": sequential,
        "queue_drained": drained,
        "answers": answers,
        "compiles": compiles,
    })
}

/// Hardware check of the compile queue, started by the operator on a
/// Mac with exclusive Neural Engine access (run_stress.py --case
/// compile-scheduling):
/// standalone compile times, then a small shape asked together with
/// and after a wide one, six shapes asked at once, and a request
/// whose deadline the queue predicts it cannot meet. It writes a JSON
/// report (ANE_STRESS_OUT) and asserts only what must hold on any
/// machine: no two compiles overlap and the Neural Engine never ran
/// out of resources. Latency is judged by the operator's runner, which
/// compares each arm with the standalone times in the same report.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compile-scheduling hardware check; exclusive ANE access required"]
async fn real_direct_ane_compile_scheduling() {
    const GTE: &str = "gte-modernbert-base";
    const QWEN: &str = "qwen3-embedding-0.6b";
    let load_start = load_averages();
    let root = PathBuf::from(format!(
        "../../target/ane-compile-scheduling-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let lock = AneDirectLaneLock::acquire(&root.join("lane.lock")).unwrap();
    let standalone: Vec<ScheduledRequest> = [
        (GTE, 128),
        (GTE, 512),
        (GTE, 2048),
        (QWEN, 128),
        (QWEN, 512),
        (QWEN, 2048),
        (QWEN, 4096),
    ]
    .into_iter()
    .map(|(slug, shape)| (slug, shape, 0.0, None))
    .collect();
    let batch: Vec<ScheduledRequest> = standalone[..6]
        .iter()
        .map(|(slug, shape, _, _)| (*slug, *shape, 0.0, None))
        .collect();
    let arms: [(&str, bool, Vec<ScheduledRequest>); 5] = [
        ("standalone", true, standalone),
        (
            "together",
            false,
            vec![(QWEN, 4096, 0.0, None), (GTE, 128, 0.001, None)],
        ),
        (
            "late",
            false,
            vec![(QWEN, 4096, 0.0, None), (GTE, 128, 10.0, None)],
        ),
        ("batch", false, batch),
        (
            "refusal",
            false,
            vec![(QWEN, 4096, 0.0, None), (GTE, 512, 1.0, Some(30.0))],
        ),
    ];
    let mut results = Vec::new();
    for (name, sequential, requests) in arms {
        println!("COMPILE_SCHEDULING_ARM={name}");
        results.push(compile_scheduling_arm(&lock, &root, name, sequential, &requests).await);
    }
    let report = json!({
        "schema": 1,
        "case": "compile_scheduling",
        "os": {
            "version": output("sw_vers", &["-productVersion"]),
            "build": output("sw_vers", &["-buildVersion"]),
            "model": output("sysctl", &["-n", "hw.model"]),
        },
        "load_start": load_start,
        "load_end": load_averages(),
        "arms": results,
    });
    let out = std::env::var_os("ANE_STRESS_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("compile-scheduling.json"));
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("ANE_STRESS_OUTPUT={}", out.display());
    for arm in report["arms"].as_array().unwrap() {
        let mut spans: Vec<(f64, f64)> = arm["compiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|compile| {
                (
                    compile["start_s"].as_f64().unwrap(),
                    compile["end_s"].as_f64().unwrap(),
                )
            })
            .collect();
        spans.sort_by(|left, right| left.0.total_cmp(&right.0));
        assert!(
            spans.windows(2).all(|pair| pair[1].0 >= pair[0].1),
            "{}: two shape compiles overlapped: {spans:?}",
            arm["arm"]
        );
        let codes: Vec<&Value> = arm["answers"]
            .as_array()
            .unwrap()
            .iter()
            .chain(arm["compiles"].as_array().unwrap())
            .map(|entry| &entry["code"])
            .collect();
        assert!(
            !codes
                .iter()
                .any(|code| code.as_str() == Some(ERR_ANE_RESOURCES_EXHAUSTED)),
            "{}: the Neural Engine ran out of resources",
            arm["arm"]
        );
    }
}

async fn run_direct_ane_stress(case: &str) {
    let timeline = admission_trace::Timeline::new();
    let load_start = load_averages();
    assert_eq!(load_start.len(), 3);
    assert!(
        load_start[0] < 16.0 && load_start[1] < 20.0,
        "stress deferred: load={load_start:?}"
    );
    let root = PathBuf::from(format!("../../target/ane-stress-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let lock = AneDirectLaneLock::acquire(&root.join("lane.lock")).unwrap();
    let factory = Factory::new(root.clone(), &lock);
    let mut supervisor =
        AneResidencySupervisor::with_lane_lock(AneResidencyLimits::default(), lock);
    // QE's five measured RPCs took 492.198 s and ended at 528.815 s;
    // GE then needed 118.356 s, reaching 647.171 s before ten unmeasured
    // keys. Allow 3 * (528.815 + 118.356) = 1941.513 s, rounded up to
    // 2100 s for safety coverage, not a throughput promise. Both cases
    // use this test-only backstop; production remains 600 s.
    Arc::get_mut(&mut supervisor.inner).unwrap().wait_timeout = Duration::from_secs(2100);
    // Serialize shape compiles only in this test to isolate concurrency effects from residency limits.
    if std::env::var_os("ANE_STRESS_SERIALIZE_ADMISSION").is_some() {
        Arc::get_mut(&mut supervisor.inner).unwrap().admission_gate =
            Some(Arc::new(tokio::sync::Mutex::new(())));
    }
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let mut workers = Vec::new();
    for (index, slug) in SLUGS.iter().enumerate() {
        let channel = factory.connect(&format!("w{index}")).await;
        let model_ref = load(&channel, slug).await;
        workers.push(Arc::new(Observed {
            channel,
            supervisor: Arc::downgrade(&supervisor.inner),
            ledger: ledger.clone(),
            slug: (*slug).into(),
            model_ref,
        }));
    }
    let barrier = Arc::new(tokio::sync::Barrier::new(38));
    let mut tasks = tokio::task::JoinSet::new();
    let request_waits = RequestWaits::default();
    for worker in &workers {
        for shape in [128, 256, 512, 1024, 2048, 4096, 8192] {
            let worker = worker.clone();
            let supervisor = supervisor.clone();
            let barrier = barrier.clone();
            spawn_stress_request(
                &mut tasks,
                &request_waits,
                &timeline,
                worker.slug.clone(),
                format!("admit-{shape}"),
                async move {
                    barrier.wait().await;
                    let channel: Arc<dyn AneShapeWorker> = worker.clone();
                    let lease = supervisor.lease(&channel, &worker.model_ref, shape).await?;
                    assert!(!lease.inventory().unwrap().executables.is_empty());
                    drop(lease);
                    Ok::<_, AneResidencyError>(())
                },
            );
        }
    }
    for index in 0..8 {
        let worker = workers[0].clone();
        let supervisor = supervisor.clone();
        let barrier = barrier.clone();
        spawn_stress_request(
            &mut tasks,
            &request_waits,
            &timeline,
            worker.slug.clone(),
            format!("embed-{index}"),
            async move {
                barrier.wait().await;
                let ids = [
                    fixture_ids(SLUGS[0], "boundary-128"),
                    fixture_ids(SLUGS[0], "boundary-129"),
                ];
                let channel: Arc<dyn AneShapeWorker> = worker.clone();
                supervisor
                    .run_by_rung(&channel, &worker.model_ref, &[128, 129], |_, indices| {
                        let worker = worker.clone();
                        let input = ids[indices[0]].clone();
                        async move { infer(&worker, input, false).await.map(|_| vec![()]) }
                    })
                    .await
                    .map(|_| ())
            },
        );
    }
    let pool_results: Arc<Mutex<Vec<(usize, f32)>>> = Arc::new(Mutex::new(Vec::new()));
    let pool_result_task = pool_results.clone();
    let worker = workers[1].clone();
    let supervisor_pool = supervisor.clone();
    let barrier_pool = barrier.clone();
    spawn_stress_request(
        &mut tasks,
        &request_waits,
        &timeline,
        worker.slug.clone(),
        "reranker-pool".into(),
        async move {
            barrier_pool.wait().await;
            let mut long = fixture_ids(SLUGS[1], "long-8192");
            let eos = *long.last().unwrap();
            long.truncate(1535);
            long.push(eos);
            let ids = [
                fixture_ids(SLUGS[1], "short-0"),
                fixture_ids(SLUGS[1], "boundary-511"),
                long,
            ];
            let channel: Arc<dyn AneShapeWorker> = worker.clone();
            supervisor_pool
                .run_by_rung(
                    &channel,
                    &worker.model_ref,
                    &[ids[0].len(), ids[1].len(), ids[2].len()],
                    |shape, indices| {
                        let worker = worker.clone();
                        let input = ids[indices[0]].clone();
                        let pool_results = pool_result_task.clone();
                        async move {
                            let first = infer(&worker, input.clone(), true).await?;
                            let second = infer(&worker, input, true).await?;
                            assert_eq!(
                                first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                second.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            assert_eq!(first.len(), 1);
                            pool_results.lock().unwrap().push((shape, first[0]));
                            Ok::<_, AneResidencyError>(vec![()])
                        }
                    },
                )
                .await
                .map(|_| ())
        },
    );
    assert_eq!(tasks.len(), 37);
    barrier.wait().await;
    let mut completed = 0;
    let mut errors = Vec::new();
    while let Some(result) = tasks.join_next().await {
        match result {
            Ok(Ok(())) => completed += 1,
            other => errors.push(format!("{other:?}")),
        }
    }
    let stats = supervisor.stats();
    let samples = supervisor.inner.lock().recorded_samples.clone();
    let mut pool_results = pool_results.lock().unwrap().clone();
    pool_results.sort_by_key(|entry| entry.0);
    let pool_passed =
        pool_results.iter().map(|entry| entry.0).collect::<Vec<_>>() == [128, 512, 2048];
    let clean = {
        let ledger = ledger.lock().unwrap();

        let report = json!({"schema":2, "case":case, "wall_time_ms":timeline.elapsed_ms(), "admission_wait_bound_ms":2100000, "admission_timeline":timeline.snapshot(), "kind":"development", "harness_profile":if cfg!(debug_assertions) {"debug"} else {"release"}, "source_commit":output("git", &["rev-parse", "HEAD"]), "machine":{"model_identifier":output("sysctl", &["-n", "hw.model"])}, "os":{"version":output("sw_vers", &["-productVersion"]), "build":output("sw_vers", &["-buildVersion"])}, "load_1_5_15_start":load_start, "load_1_5_15_end":load_averages(), "request_count":37, "completed_count":completed, "request_errors":errors, "sample_count":samples.len(), "samples":samples, "max_resident_per_model":stats.max_resident_per_model, "max_resident_total":stats.max_resident_total, "admitted_count":ledger.admitted, "evicted_count":ledger.evicted, "compile_duration_ms_by_model":compile_duration_summary(&ledger.compile_samples),"request_wait_times":request_wait_summary(&request_waits), "shape_not_admitted_count":ledger.shape_not_admitted, "leased_evict_count":ledger.leased_evicts, "no_ane_resources":{"count":ledger.no_ane_resources}, "ane_lane_busy":{"status":"covered_by_killed_holder_test"}, "metal_ranking_check":{"status":"skipped", "reason":"Metal rerank package/lane unavailable in isolated worktree; missing2048-rung parity fixture is a parity-crate follow-up"}, "reranker_pool_check":{"finite":if pool_passed {"passed"} else {"failed"}, "byte_identical_repeats":if pool_passed {"passed"} else {"failed"}, "scores_by_rung":pool_results.iter().map(|(shape, score)|json!({"shape":shape, "score":score})).collect::<Vec<_>>()}});
        let out = std::env::var_os("ANE_STRESS_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("ane-direct-stress-{}.json", std::process::id()))
            });
        write_stress(&out, &report);
        pool_passed
            && completed == 37
            && errors.is_empty()
            && stats.samples as usize == ledger.admitted + ledger.evicted
            && ledger.leased_evicts == 0
            && ledger.shape_not_admitted == 0
            && ledger.no_ane_resources == 0
            && stats.max_resident_per_model <= 4
            && stats.max_resident_total <= 8
            && samples.iter().all(|sample| {
                sample
                    .iter()
                    .map(|(model, shapes)| {
                        let worker = workers
                            .iter()
                            .find(|worker| worker.model_ref == *model)
                            .unwrap();
                        shapes.len() * worker.executable_count(model).unwrap()
                    })
                    .sum::<usize>()
                    <= ANE_RESIDENT_EXECUTABLES_TOTAL
            })
    };
    drop(workers);
    drop(supervisor);
    factory.stop().await;
    std::fs::remove_dir_all(root).unwrap();
    if case == "residency_safety" {
        assert!(clean, "stress failed; see ANE_STRESS_OUTPUT above");
    }
}
struct StoppedWorker(Option<u32>);
impl Drop for StoppedWorker {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = synapse_core::without_launch_nonce(std::process::Command::new("/bin/kill"))
                .args(["-9".to_owned(), pid.to_string()])
                .status();
        }
    }
}
#[tokio::test]
#[ignore = "subprocess entry for the real killed-holder test"]
async fn real_lane_holder_process() {
    let root = PathBuf::from(std::env::var_os("ANE_HOLDER_ROOT").expect("ANE_HOLDER_ROOT"));
    let lock = AneDirectLaneLock::acquire(&root.join("lane.lock")).unwrap();
    let factory = Factory::new(root.clone(), &lock);
    let supervisor = AneResidencySupervisor::with_lane_lock(AneResidencyLimits::default(), lock);
    let channel = factory.connect("holder").await;
    let model_ref = load(&channel, SLUGS[0]).await;
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let _lease = supervisor.lease(&worker, &model_ref, 128).await.unwrap();
    let ids = fixture_ids(SLUGS[0], "boundary-128");
    let items: Vec<_> = (0..256)
        .map(|index| WorkerTokenItem {
            id: index.to_string(),
            n_tokens: ids.len(),
        })
        .collect();
    let raw = encode_i32_frame(&ids.repeat(256));
    let request = WorkerRequest::EmbedBatch {
        req_id: "in-flight".into(),
        model_ref,
        pooling: WorkerPooling::Cls,
        normalize: true,
        items,
    };
    let mut guard = channel.stream.lock().await;
    let stream = &mut guard.as_mut().unwrap().stream;
    write_json(stream, &request, DEFAULT_MAX_FRAME_BYTES)
        .await
        .unwrap();
    write_raw(stream, &raw, DEFAULT_MAX_FRAME_BYTES)
        .await
        .unwrap();
    std::fs::write(root.join("ready.tmp"), serde_json::to_vec(&json!({"pids":factory.pids(), "resident":supervisor.resident_shapes(), "in_flight_sequences":256})).unwrap()).unwrap();
    std::fs::rename(root.join("ready.tmp"), root.join("ready.json")).unwrap();
    // The parent suspends the worker before killing this holder. The
    // blocked response keeps the real request and shape lease in flight.
    let _: WorkerResponse = read_json(stream, DEFAULT_MAX_FRAME_BYTES).await.unwrap();
    panic!("holder completed before parent killed it");
}
#[tokio::test]
#[ignore = "requires the real worker, pinned weights and macOS ANE"]
async fn killed_holder_with_resident_work_keeps_lane_busy_until_old_worker_exits() {
    let root = PathBuf::from(format!("../../target/ane-holder-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut holder = synapse_core::without_launch_nonce_tokio(tokio::process::Command::new(
        std::env::current_exe().unwrap(),
    ))
    .args([
        "--ignored",
        "--exact",
        "worker_host::ane_residency::hardware_tests::real_lane_holder_process",
        "--nocapture",
    ])
    .env("ANE_HOLDER_ROOT", &root)
    .kill_on_drop(true)
    .spawn()
    .unwrap();
    let ready = tokio::time::timeout(Duration::from_secs(120), async {
        loop {
            if let Ok(bytes) = std::fs::read(root.join("ready.json")) {
                break serde_json::from_slice::<Value>(&bytes).unwrap();
            }
            if let Some(status) = holder.try_wait().unwrap() {
                panic!("holder exited before readiness: {status}");
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert!(ready["resident"]
        .as_object()
        .unwrap()
        .values()
        .any(|shapes| shapes == &json!([128])));
    assert_eq!(ready["in_flight_sequences"], 256);
    let pid = ready["pids"][0].as_u64().unwrap() as u32;
    signal(pid, 17);
    let mut stopped = StoppedWorker(Some(pid));
    holder.kill().await.unwrap();
    holder.wait().await.unwrap();
    assert_eq!(
        AneDirectLaneLock::acquire(&root.join("lane.lock"))
            .err()
            .unwrap()
            .code(),
        Some(ERR_ANE_LANE_BUSY)
    );
    signal(pid, 19);
    let replacement = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            match AneDirectLaneLock::acquire(&root.join("lane.lock")) {
                Ok(lock) => break lock,
                Err(error) => assert_eq!(error.code(), Some(ERR_ANE_LANE_BUSY)),
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    // Acquiring the inherited flock proves the old worker closed its
    // descriptor after observing supervisor EOF, not merely holder death.
    println!("KILLED_HOLDER old_worker={pid} resident_shapes=1 in_flight_sequences=256 replacement=ane_lane_busy_then_acquired");
    stopped.0 = None;
    drop(replacement);
    std::fs::remove_dir_all(root).unwrap();
}
