#![cfg(test)]

use super::test_support::*;
use super::*;
use std::collections::HashMap;
use std::time::Duration;
use synapse_core::{
    decode_f32_frame, encode_f32_frame, encode_i32_frame, AneExecutable, WorkerPooling,
    WorkerTokenItem, DEFAULT_MAX_FRAME_BYTES,
};
use tokio::io::DuplexStream;

const LAYERS: u32 = 4;
#[test]
#[cfg(unix)]
fn module_tests_reject_the_production_lock_path_without_opening_it() {
    let production = AneDirectLaneLock::default_path().expect("test HOME is set");
    assert!(
        std::panic::catch_unwind(|| assert_test_ane_lock_path(&production)).is_err(),
        "production lock guard must reject the machine-wide path before any file open"
    );
}

// This v3 peer accepts ordinary requests but has no packed request tags.
// Short calls can finish without progress frames; longer calls still
// use the v3 completed-work watchdog. Unknown tags fail deserialization,
// so accidentally sending packed work closes the actual framed peer.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
enum V3WithoutPackedRequest {
    Load {},
    EmbedBatch {},
    Rerank {},
    RerankSequences {},
    AneAdmitShape {},
    AneEvictShape {},
    Generate {},
    Unload {},
    Ping {},
    Shutdown {},
}

#[derive(Default)]
struct PackedPeer {
    requests: Vec<WorkerRequest>,
    crashed: bool,
    refuse_admission: bool,
    refuse_execution: bool,
    corrupt: bool,
    disconnect_qualification: bool,
    admission_gate: Option<(Arc<Notify>, Arc<Notify>)>,
    eviction_gate: Option<(Arc<Notify>, Arc<Notify>)>,
    inference_gates: VecDeque<(Arc<Notify>, Arc<Notify>)>,
}

const PACKED_MODEL: &str = "ane-direct:qwen3-embedding-0.6b.ane-direct-worker:pinned";
const WITHOUT_PACKED_HELLO: &[u8] = br#"{"v":5,"nonce":"frozen","engine":{"engine":"ane-direct-worker","version":"0.1.0","build_flags":{"kernel_revision":"ane-direct-graph-v1","precision":"f16"}},"pid":42,"max_frame":16777216,"manifest_digest":"frozen-manifest","kernel_revision":"ane-direct-graph-v1"}"#;

async fn packed_peer(legacy: bool, peer: Arc<Mutex<PackedPeer>>) -> Arc<AneServing<DuplexStream>> {
    let connector: AneWorkerConnector<DuplexStream> = Box::new(move || {
        let peer = peer.clone();
        Box::pin(async move {
            let (mut host, mut worker) = tokio::io::duplex(1 << 16);
            let task = tokio::spawn(async move {
                let max = DEFAULT_MAX_FRAME_BYTES;
                let mut hello: synapse_core::WorkerHello =
                    serde_json::from_slice(WITHOUT_PACKED_HELLO).unwrap();
                assert_eq!(serde_json::to_vec(&hello).unwrap(), WITHOUT_PACKED_HELLO);
                if !legacy {
                    hello.packed = Some(synapse_core::PackedCapability::tight256());
                }
                write_json(&mut worker, &hello, max).await.unwrap();
                let _: synapse_core::WorkerHelloAck = read_json(&mut worker, max).await.unwrap();
                let mut resident = BTreeSet::new();
                while let Ok(bytes) = read_raw(&mut worker, max).await {
                    if legacy && serde_json::from_slice::<V3WithoutPackedRequest>(&bytes).is_err() {
                        peer.lock().unwrap().crashed = true;
                        break;
                    }
                    let request: WorkerRequest = serde_json::from_slice(&bytes).unwrap();
                    let raw = if request.carries_raw_frame() {
                        Some(read_raw(&mut worker, max).await.unwrap())
                    } else {
                        None
                    };
                    peer.lock().unwrap().requests.push(request.clone());
                    let program = AneProgram::Packed {
                        program_revision: synapse_core::PACKED_PROGRAM_REVISION,
                    };
                    let mut output = None;
                    let response = match &request {
                        WorkerRequest::AneAdmitShape { req_id, shape, .. } => {
                            resident.insert((AneProgram::Single, *shape));
                            WorkerResponse::Admitted {
                                req_id: req_id.clone(),
                                inventory: packed_inventory("single"),
                                cache_hit_layers: None,
                                compiled_layers: None,
                            }
                        }
                        WorkerRequest::AneAdmitPacked { req_id, .. } => {
                            let gate = peer.lock().unwrap().admission_gate.take();
                            if let Some((started, release)) = gate {
                                started.notify_one();
                                release.notified().await;
                            }
                            if peer.lock().unwrap().refuse_admission {
                                WorkerResponse::unsupported_request(&request)
                            } else {
                                resident.insert((program, 256));
                                WorkerResponse::Admitted {
                                    req_id: req_id.clone(),
                                    inventory: packed_inventory("packed"),
                                    cache_hit_layers: None,
                                    compiled_layers: None,
                                }
                            }
                        }
                        WorkerRequest::AneEvictShape { req_id, shape, .. } => {
                            resident.remove(&(AneProgram::Single, *shape));
                            WorkerResponse::Evicted {
                                req_id: req_id.clone(),
                            }
                        }
                        WorkerRequest::AneEvictPacked { req_id, .. } => {
                            let gate = peer.lock().unwrap().eviction_gate.take();
                            if let Some((started, release)) = gate {
                                started.notify_one();
                                release.notified().await;
                            }
                            resident.remove(&(program, 256));
                            WorkerResponse::Evicted {
                                req_id: req_id.clone(),
                            }
                        }
                        WorkerRequest::EmbedBatch { req_id, items, .. }
                        | WorkerRequest::EmbedPacked { req_id, items, .. } => {
                            let gate = peer.lock().unwrap().inference_gates.pop_front();
                            if let Some((started, release)) = gate {
                                started.notify_one();
                                release.notified().await;
                            }
                            let packed = matches!(request, WorkerRequest::EmbedPacked { .. });
                            if packed
                                && std::mem::take(
                                    &mut peer.lock().unwrap().disconnect_qualification,
                                )
                            {
                                break;
                            }
                            let admitted = if packed {
                                resident.contains(&(program, 256))
                            } else {
                                items.iter().all(|i| {
                                    resident.contains(&(
                                        AneProgram::Single,
                                        ladder_rung(i.n_tokens).unwrap(),
                                    ))
                                })
                            };
                            if packed && peer.lock().unwrap().refuse_execution {
                                WorkerResponse::unsupported_request(&request)
                            } else if !admitted {
                                WorkerResponse::Err {
                                    req_id: Some(req_id.clone()),
                                    code: "shape_not_admitted".into(),
                                    msg: "nonresident dispatch".into(),
                                    memory_admission: None,
                                }
                            } else {
                                if let WorkerRequest::EmbedPacked { passes, .. } = &request {
                                    synapse_core::validate_packed_passes(
                                        &items.iter().map(|i| i.n_tokens).collect::<Vec<_>>(),
                                        passes,
                                    )
                                    .unwrap();
                                }
                                let ids =
                                    synapse_core::decode_i32_frame(raw.as_ref().unwrap()).unwrap();
                                let mut offset = 0;
                                let values: Vec<f32> = items
                                    .iter()
                                    .map(|i| {
                                        let value = ids[offset] as f32;
                                        offset += i.n_tokens;
                                        value
                                            + if packed && peer.lock().unwrap().corrupt {
                                                1.0
                                            } else {
                                                0.0
                                            }
                                    })
                                    .collect();
                                assert_eq!(offset, ids.len());
                                output = Some(encode_f32_frame(&values));
                                WorkerResponse::Vectors {
                                    req_id: req_id.clone(),
                                    dims: 1,
                                    n: items.len(),
                                }
                            }
                        }
                        WorkerRequest::Ping { req_id } => WorkerResponse::Pong {
                            req_id: req_id.clone(),
                            rss_mb: 0,
                            models_loaded: 1,
                            placement_share: None,
                            buckets: None,
                            ane_resident_shapes: None,
                        },
                        _ => WorkerResponse::unsupported_request(&request),
                    };
                    if write_json(&mut worker, &response, max).await.is_err() {
                        break;
                    }
                    if let Some(output) = output {
                        if write_raw(&mut worker, &output, max).await.is_err() {
                            break;
                        }
                    }
                }
            });
            let hello = synapse_core::worker_transport::handshake_on_stream_with_hello(
                &mut host,
                "frozen",
                DEFAULT_MAX_FRAME_BYTES,
                Duration::from_secs(2),
                Some("ane-direct-worker"),
                None,
                None,
            )
            .await?;
            Ok(AneWorkerSession {
                pid: None,
                stream: host,
                packed: hello.packed,
                max_frame: None,
                confirm_exit: Box::pin(async move {
                    task.await
                        .map_err(|e| AneResidencyError::Channel(e.to_string()))?;
                    Ok(())
                }),
            })
        })
    });
    let channel = Arc::new(
        AneWorkerChannel::connect("packed-peer", DEFAULT_MAX_FRAME_BYTES, connector)
            .await
            .unwrap(),
    );
    Arc::new(
        AneServing::new(
            channel,
            AneResidencySupervisor::new(AneResidencyLimits::default()),
            AneServingMetadata {
                model_ref: PACKED_MODEL.into(),
                buckets: ANE_SHAPE_LADDER.to_vec(),
                dims: 1,
                pooling: synapse_core::WorkerPooling::Last,
                normalize: true,
                timeout: Duration::from_secs(2),
            },
        )
        .unwrap(),
    )
}

fn packed_inventory(prefix: &str) -> AnePlacementInventory {
    AnePlacementInventory {
        executables: (0..28)
            .map(|layer| AneExecutable {
                id: format!("{prefix}-{layer}"),
                layers: vec![layer],
            })
            .collect(),
        cpu_stages: vec!["cpu_tail".into()],
    }
}

fn is_packed_request(request: &WorkerRequest) -> bool {
    matches!(
        request,
        WorkerRequest::EmbedPacked { .. }
            | WorkerRequest::AneAdmitPacked { .. }
            | WorkerRequest::AneEvictPacked { .. }
    )
}

async fn notified(notify: &Notify) {
    tokio::time::timeout(Duration::from_secs(3), notify.notified())
        .await
        .unwrap();
}

#[tokio::test]
async fn cancelled_queued_eviction_restores_residency_without_wire_dispatch() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let short = serving
        .supervisor
        .lease(&worker, PACKED_MODEL, 128)
        .await
        .unwrap();
    drop(
        serving
            .supervisor
            .lease(&worker, PACKED_MODEL, 256)
            .await
            .unwrap(),
    );
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    peer.lock()
        .unwrap()
        .inference_gates
        .push_back((started.clone(), release.clone()));
    let packed = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_packed(vec![vec![41; 127], vec![42; 129]])
                .await
        }
    });
    notified(&started).await;
    let before = peer.lock().unwrap().requests.len();
    let victim = ShapeKey {
        program: AneProgram::Single,
        ..AneResidencySupervisor::packed_key(&worker, PACKED_MODEL)
    };
    let queued = tokio::spawn({
        let serving = serving.clone();
        async move { serving.infer(vec![vec![43; 257]], false).await }
    });
    tokio::time::timeout(Duration::from_secs(3), async {
        while serving.supervisor.inner.lock().slots[&victim].state != SlotState::Evicting {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    queued.abort();
    let _ = queued.await;
    tokio::time::timeout(Duration::from_secs(3), async {
        while serving.active_requests.load(Ordering::Acquire) != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("an abandoned queued eviction must stop before another request releases the stream");
    assert_eq!(
        serving.supervisor.inner.lock().slots[&victim].state,
        SlotState::Resident
    );
    assert_eq!(serving.supervisor.inner.lock().reserved_executables(), 84);
    assert_eq!(peer.lock().unwrap().requests.len(), before);
    release.notify_one();
    assert_eq!(packed.await.unwrap().unwrap(), vec![vec![41.0], vec![42.0]]);
    assert_eq!(
        peer.lock().unwrap().requests.len(),
        before,
        "no eviction or admission may reach the wire after its caller abandons queued work"
    );
    drop(short);
}

#[tokio::test]
async fn packed_qualification_disconnect_recovers_before_next_standalone() {
    let peer = Arc::new(Mutex::new(PackedPeer {
        disconnect_qualification: true,
        ..Default::default()
    }));
    let serving = packed_peer(false, peer.clone()).await;
    let qualification = tokio::time::timeout(Duration::from_secs(3), serving.prepare_packed())
        .await
        .expect("qualification recovery must not wait on its own lease");
    assert!(matches!(qualification, Err(AneResidencyError::Channel(_))));
    let standalone = serving.infer(vec![vec![41; 1]], false).await;
    assert!(standalone.is_ok(), "qualification transport failure must recover before the next standalone request: {standalone:?}");
    assert_eq!(standalone.unwrap(), vec![vec![41.0]]);
    assert_eq!(serving.channel.generation(), 1);
    let state = serving.supervisor.inner.lock();
    assert!(state.slots.iter().all(|(key, slot)| key.program == AneProgram::Single && slot.generation == 1), "failed qualification must release its lease before recovery retires the unqualified reservation");
}

#[tokio::test]
async fn packed_fast_path_yields_to_starved_admission_and_serves_singles() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let short = serving
        .supervisor
        .lease(&worker, PACKED_MODEL, 128)
        .await
        .unwrap();
    let medium = serving
        .supervisor
        .lease(&worker, PACKED_MODEL, 256)
        .await
        .unwrap();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    peer.lock()
        .unwrap()
        .inference_gates
        .push_back((started.clone(), release.clone()));
    let packed = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_packed(vec![vec![41; 127], vec![42; 129]])
                .await
        }
    });
    notified(&started).await;
    let long = tokio::spawn({
        let serving = serving.clone();
        let worker = worker.clone();
        async move { serving.supervisor.lease(&worker, PACKED_MODEL, 512).await }
    });
    tokio::time::timeout(Duration::from_secs(3), async {
        while serving.supervisor.inner.lock().starved_head.is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(serving.supervisor.inner.lock().reserved_executables(), 84);
    assert!(
        serving
            .supervisor
            .try_packed_lease(&worker, PACKED_MODEL, QueueClass::Bulk)
            .unwrap()
            .is_none(),
        "new packed leases must not keep the starved head's only eviction victim busy"
    );
    let before = peer.lock().unwrap().requests.len();
    let mut arrivals = Vec::new();
    for _ in 0..2 {
        arrivals.push(tokio::spawn({
            let serving = serving.clone();
            async move {
                serving
                    .infer_packed(vec![vec![51; 127], vec![52; 129]])
                    .await
            }
        }));
    }
    tokio::time::timeout(Duration::from_secs(3), async {
        while serving.supervisor.inner.lock().waiters.len() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let key = AneResidencySupervisor::packed_key(&worker, PACKED_MODEL);
    assert_eq!(serving.supervisor.inner.lock().slots[&key].leases, 1);
    release.notify_one();
    let long_lease = tokio::time::timeout(Duration::from_secs(3), long)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(packed.await.unwrap().unwrap(), vec![vec![41.0], vec![42.0]]);
    for arrival in arrivals {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(3), arrival)
                .await
                .unwrap()
                .unwrap()
                .unwrap(),
            vec![vec![51.0], vec![52.0]]
        );
    }
    assert!(
        peer.lock().unwrap().requests[before..]
            .iter()
            .all(|request| !matches!(request, WorkerRequest::EmbedPacked { .. })),
        "calls arriving behind a starved head must execute standalone"
    );
    drop(long_lease);
    drop(short);
    drop(medium);
}

#[tokio::test]
async fn packed_preparation_skips_full_leased_budget_and_retries_idle() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let mut serving = packed_peer(false, peer.clone()).await;
    let supervisor = budget_supervisor(30, Duration::from_secs(1));
    Arc::get_mut(&mut serving).unwrap().supervisor = supervisor.clone();
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("other-worker", &ledger).await;
    let mut held = Vec::new();
    for i in 0..7 {
        held.push(
            supervisor
                .lease(&worker, &format!("other-model-{i}"), 128)
                .await
                .unwrap(),
        );
    }
    assert!(!serving.prepare_packed().await.unwrap());
    assert!(
        peer.lock().unwrap().requests.is_empty(),
        "budget refusal must precede reference execution or packed admission"
    );
    drop(held);
    assert!(serving.prepare_packed().await.unwrap());
    assert_eq!(supervisor.inner.lock().reserved_executables(), 28);
}

#[tokio::test]
async fn packed_evicted_between_plan_and_lease_replans_without_compiling() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let key = AneResidencySupervisor::packed_key(&worker, PACKED_MODEL);
    let planned = Arc::new(Notify::new());
    let continue_lease = Arc::new(Notify::new());
    *serving.supervisor.inner.lease_decision_gate.lock().unwrap() =
        Some((planned.clone(), continue_lease.clone()));
    let infer = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_packed(vec![vec![41; 127], vec![42; 129]])
                .await
        }
    });
    notified(&planned).await;
    let id = {
        let mut state = serving.supervisor.inner.lock();
        let slot = state.slots.get_mut(&key).unwrap();
        slot.state = SlotState::Evicting;
        slot.id
    };
    assert!(serving.supervisor.evict(worker, key, id).await);
    let before = peer.lock().unwrap().requests.len();
    continue_lease.notify_one();
    assert_eq!(infer.await.unwrap().unwrap(), vec![vec![41.0], vec![42.0]]);
    assert!(
        peer.lock().unwrap().requests[before..]
            .iter()
            .all(|r| !is_packed_request(r)),
        "request must not re-admit an evicted packed key"
    );
}

/// Once the lane is closed (the compile scheduler stopped), a request
/// whose rows are all served by the resident packed program is refused
/// like any other (`SchedulerStopped`, which the wire reports as
/// `engine_crashed`), and nothing reaches the worker. The slot table
/// is left as it was, so only the packed lease's own check of the
/// closed flag can refuse it.
#[tokio::test]
async fn packed_requests_are_refused_after_the_scheduler_stops() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    serving
        .supervisor
        .inner
        .closed
        .store(true, Ordering::Release);
    let before = peer.lock().unwrap().requests.len();
    let result = serving
        .infer_packed(vec![vec![41; 127], vec![42; 129]])
        .await;
    assert!(
        matches!(result, Err(AneResidencyError::SchedulerStopped)),
        "a packed request was served after the lane closed: {result:?}"
    );
    assert_eq!(
        peer.lock().unwrap().requests.len(),
        before,
        "a packed request reached the worker after the lane closed"
    );
}

#[tokio::test]
async fn packed_cancelled_mixed_call_drains_with_one_lease_at_a_time() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    let before = peer.lock().unwrap().requests.len();
    let packed_started = Arc::new(Notify::new());
    let packed_release = Arc::new(Notify::new());
    peer.lock()
        .unwrap()
        .inference_gates
        .push_back((packed_started.clone(), packed_release.clone()));
    let execution = Arc::new(tokio::sync::Semaphore::new(1));
    let permits: PermitSource = Arc::new({
        let execution = execution.clone();
        move |_| {
            let execution = execution.clone();
            Box::pin(async move {
                Ok(Box::new(execution.acquire_owned().await.unwrap()) as ExchangePermit)
            })
        }
    });
    let infer = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_packed_permitted(
                    vec![vec![41; 127], vec![42; 129], vec![43; 257]],
                    QueueClass::Bulk,
                    None,
                    (),
                    Some(permits),
                )
                .await
        }
    });
    notified(&packed_started).await;
    infer.abort();
    let _ = infer.await;
    assert_eq!(execution.available_permits(), 0, "the real execution permit must survive caller cancellation until the dispatched reply drains");
    {
        let state = serving.supervisor.inner.lock();
        assert_eq!(state.slots.values().map(|s| s.leases).sum::<u32>(), 1);
        assert!(state
            .slots
            .iter()
            .any(
                |(key, slot)| matches!(key.program, AneProgram::Packed { .. }) && slot.leases == 1
            ));
    }
    packed_release.notify_one();
    tokio::time::timeout(Duration::from_secs(3), async {
        while serving.active_requests.load(Ordering::Acquire) != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(execution.available_permits(), 1);
    let requests = peer.lock().unwrap();
    assert_eq!(
        requests.requests[before..].len(),
        1,
        "an abandoned mixed call must not admit or dispatch its undispatched standalone rungs"
    );
    assert!(matches!(
        requests.requests[before],
        WorkerRequest::EmbedPacked { .. }
    ));
    assert_eq!(
        serving
            .supervisor
            .inner
            .lock()
            .slots
            .values()
            .map(|s| s.leases)
            .sum::<u32>(),
        0
    );
    assert_eq!(serving.channel.generation(), 0);
}

#[tokio::test]
async fn packed_preparation_stream_contention_keeps_shape_compiling_meaning() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    peer.lock().unwrap().admission_gate = Some((started.clone(), release.clone()));
    let prepare = tokio::spawn({
        let serving = serving.clone();
        async move { serving.prepare_packed().await }
    });
    notified(&started).await;
    let before = peer.lock().unwrap().requests.len();
    let error = serving
        .infer_packed_permitted(
            vec![vec![41; 1]],
            QueueClass::Bulk,
            Some(tokio::time::Instant::now() + Duration::from_millis(50)),
            (),
            None,
        )
        .await
        .unwrap_err();
    assert_eq!(error.code(), Some(ERR_ANE_SHAPE_COMPILING));
    assert_eq!(
        peer.lock().unwrap().requests.len(),
        before,
        "expired single waits for the stream, not for packed residency"
    );
    release.notify_one();
    assert!(prepare.await.unwrap().unwrap());
    assert_eq!(
        serving.infer_packed(vec![vec![41; 1]]).await.unwrap(),
        vec![vec![41.0]]
    );
}

#[tokio::test]
async fn packed_nonresident_requests_are_singles_and_preserve_order() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    let rows = vec![vec![41; 257], vec![42; 127], vec![43; 129], vec![42; 127]];
    assert_eq!(
        serving.infer_packed(rows.clone()).await.unwrap(),
        vec![vec![41.0], vec![42.0], vec![43.0], vec![42.0]]
    );
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .all(|r| !is_packed_request(r)));
    assert!(serving.prepare_packed().await.unwrap());
    let prepared = peer.lock().unwrap().requests.len();
    assert_eq!(
        serving.infer_packed(rows).await.unwrap(),
        vec![vec![41.0], vec![42.0], vec![43.0], vec![42.0]]
    );
    assert!(
        peer.lock().unwrap().requests[prepared..]
            .iter()
            .any(|request| matches!(request, WorkerRequest::EmbedPacked { .. })),
        "a prepared resident packed program must actually execute packing"
    );
}

#[tokio::test]
async fn packed_pending_layers_and_single_keys_are_distinct() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    drop(
        serving
            .supervisor
            .lease(&worker, PACKED_MODEL, 128)
            .await
            .unwrap(),
    );
    drop(
        serving
            .supervisor
            .lease(&worker, PACKED_MODEL, 256)
            .await
            .unwrap(),
    );
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    peer.lock().unwrap().admission_gate = Some((started.clone(), release.clone()));
    let prepare = tokio::spawn({
        let serving = serving.clone();
        let worker = worker.clone();
        async move {
            serving
                .supervisor
                .prepare_packed_lease(&worker, PACKED_MODEL)
                .await
        }
    });
    notified(&started).await;
    let key = AneResidencySupervisor::packed_key(&worker, PACKED_MODEL);
    let single = ShapeKey {
        program: AneProgram::Single,
        ..key.clone()
    };
    {
        let state = serving.supervisor.inner.lock();
        assert_eq!(state.slots.len(), 3);
        assert_eq!(state.slots[&key].state, SlotState::Admitting);
        assert_eq!(state.slots[&single].state, SlotState::Resident);
        assert_eq!(state.slots[&key].executables, 28);
        assert_eq!(state.reserved_executables(), 84);
        assert!(!state.is_pinned(&key));
    }
    release.notify_one();
    drop(prepare.await.unwrap().unwrap().unwrap());
}

#[tokio::test]
async fn packed_budget_charge_waits_for_eviction_ack() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(serving.prepare_packed().await.unwrap());
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let short = serving
        .supervisor
        .lease(&worker, PACKED_MODEL, 128)
        .await
        .unwrap();
    let single256 = serving
        .supervisor
        .lease(&worker, PACKED_MODEL, 256)
        .await
        .unwrap();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    peer.lock().unwrap().eviction_gate = Some((started.clone(), release.clone()));
    let request = tokio::spawn({
        let serving = serving.clone();
        let worker = worker.clone();
        async move { serving.supervisor.lease(&worker, PACKED_MODEL, 512).await }
    });
    notified(&started).await;
    let key = AneResidencySupervisor::packed_key(&worker, PACKED_MODEL);
    {
        let state = serving.supervisor.inner.lock();
        assert_eq!(state.slots[&key].state, SlotState::Evicting);
        assert_eq!(
            state.reserved_executables(),
            84,
            "evicting programs remain charged until the peer ACK"
        );
        assert!(state.slots.keys().all(|key| key.shape != 512));
    }
    release.notify_one();
    drop(request.await.unwrap().unwrap());
    drop(short);
    drop(single256);
    assert!(!serving.supervisor.inner.lock().slots.contains_key(&key));
}

#[tokio::test]
async fn packed_v3_peer_without_capability_never_receives_packed_and_stays_framed() {
    let peer = Arc::new(Mutex::new(PackedPeer::default()));
    let serving = packed_peer(true, peer.clone()).await;
    assert!(!serving.prepare_packed().await.unwrap());
    for _ in 0..2 {
        assert_eq!(
            serving
                .infer_packed(vec![vec![41; 127], vec![42; 129]])
                .await
                .unwrap(),
            vec![vec![41.0], vec![42.0]]
        );
        let (response, _) = serving
            .channel
            .exchange(
                &WorkerRequest::Ping {
                    req_id: "after-raw-frame".into(),
                },
                None,
            )
            .await
            .unwrap();
        assert!(matches!(response, WorkerResponse::Pong { .. }));
    }
    let peer = peer.lock().unwrap();
    assert!(!peer.crashed);
    assert!(peer.requests.iter().all(|r| !is_packed_request(r)));
    assert_eq!(
        peer.requests
            .iter()
            .filter(|r| matches!(r, WorkerRequest::EmbedBatch { .. }))
            .count(),
        4
    );
    assert_eq!(serving.channel.generation(), 0);
}

#[tokio::test]
async fn packed_capable_unsupported_disables_and_falls_back() {
    for admission in [true, false] {
        let peer = Arc::new(Mutex::new(PackedPeer {
            refuse_admission: admission,
            ..Default::default()
        }));
        let serving = packed_peer(false, peer.clone()).await;
        assert_eq!(serving.prepare_packed().await.unwrap(), !admission);
        if !admission {
            peer.lock().unwrap().refuse_execution = true;
        }
        let rows = vec![vec![41; 127], vec![42; 129], vec![43; 257]];
        assert_eq!(
            serving.infer_packed(rows.clone()).await.unwrap(),
            vec![vec![41.0], vec![42.0], vec![43.0]]
        );
        let packed_count = peer
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter(|r| is_packed_request(r))
            .count();
        assert_eq!(
            serving.infer_packed(rows).await.unwrap(),
            vec![vec![41.0], vec![42.0], vec![43.0]]
        );
        assert_eq!(
            peer.lock()
                .unwrap()
                .requests
                .iter()
                .filter(|r| is_packed_request(r))
                .count(),
            packed_count
        );
        assert!(!serving.channel.packing_available());
        assert_eq!(
            serving.channel.generation(),
            0,
            "unsupported packing must not restart standalone service"
        );
    }
}

#[tokio::test]
async fn packed_qualification_mismatch_disables_only_packing() {
    let peer = Arc::new(Mutex::new(PackedPeer {
        corrupt: true,
        ..Default::default()
    }));
    let serving = packed_peer(false, peer.clone()).await;
    assert!(!serving.prepare_packed().await.unwrap());
    let before = peer.lock().unwrap().requests.len();
    assert_eq!(
        serving
            .infer_packed(vec![vec![51; 128], vec![52; 128]])
            .await
            .unwrap(),
        vec![vec![51.0], vec![52.0]]
    );
    assert!(peer.lock().unwrap().requests[before..]
        .iter()
        .all(|r| !is_packed_request(r)));
    assert_eq!(serving.channel.generation(), 0);
}

#[tokio::test]
async fn retirement_during_exit_confirmation_never_connects_replacement() {
    let ledger = SharedLedger::default();
    let exiting = Arc::new(Notify::new());
    let allow_exit = Arc::new(Notify::new());
    ledger.lock().unwrap().exit_gate = Some((exiting.clone(), allow_exit.clone()));
    let channel = mock_channel("worker", &ledger).await;
    let restart = tokio::spawn({
        let channel = channel.clone();
        async move { channel.restart().await }
    });
    tokio::time::timeout(Duration::from_secs(2), exiting.notified())
        .await
        .unwrap();
    channel.begin_retirement();
    allow_exit.notify_one();
    let result = tokio::time::timeout(Duration::from_secs(2), restart)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ledger.lock().unwrap().connects["worker"],
        1,
        "retirement must stop a replacement after owner exit"
    );
    assert!(result.is_err());
    channel.shutdown().await.unwrap();
}

#[tokio::test]
async fn replacement_never_starts_before_owner_exit_confirmation() {
    let starts = Arc::new(AtomicU64::new(0));
    let old_closed = Arc::new(Notify::new());
    let confirm_allowed = Arc::new(Notify::new());
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let connector: AneWorkerConnector<DuplexStream> = Box::new({
        let starts = starts.clone();
        let old_closed = old_closed.clone();
        let confirm_allowed = confirm_allowed.clone();
        move || {
            let epoch = starts.fetch_add(1, Ordering::SeqCst);
            let old_closed = old_closed.clone();
            let confirm_allowed = confirm_allowed.clone();
            let ledger = ledger.clone();
            Box::pin(async move {
                let (host, worker) = tokio::io::duplex(1 << 16);
                let task = tokio::spawn(serve_mock(worker, ledger));
                Ok(AneWorkerSession {
                    pid: None,
                    packed: None,
                    stream: host,
                    max_frame: None,
                    confirm_exit: Box::pin(async move {
                        task.await
                            .map_err(|error| AneResidencyError::Channel(error.to_string()))?;
                        if epoch == 0 {
                            old_closed.notify_one();
                            confirm_allowed.notified().await;
                        }
                        Ok(())
                    }),
                })
            })
        }
    });
    let channel = Arc::new(
        AneWorkerChannel::connect("worker", DEFAULT_MAX_FRAME_BYTES, connector)
            .await
            .unwrap(),
    );
    let restart = tokio::spawn({
        let channel = channel.clone();
        async move { channel.restart().await }
    });
    tokio::time::timeout(Duration::from_secs(1), old_closed.notified())
        .await
        .unwrap();
    let starts_before_confirmation = starts.load(Ordering::SeqCst);
    confirm_allowed.notify_one();
    tokio::time::timeout(Duration::from_secs(1), restart)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        starts_before_confirmation, 1,
        "replacement must not be spawned while old-owner exit is unconfirmed"
    );
    assert_eq!(starts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn restart_reloads_pinned_models_before_returning_ready() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let channel = mock_channel("worker", &ledger).await;
    let request = WorkerRequest::Load {
        req_id: "initial-load".into(),
        artifact_path: "pinned.safetensors".into(),
        artifact_digest: "sha256:pinned".into(),
        format: "safetensors-package".into(),
        runtime_config: BTreeMap::from([("profile".into(), "pinned-worker-profile".into())]),
    };
    channel.exchange(&request, None).await.unwrap();
    channel.restart().await.unwrap();
    let data = ledger.lock().unwrap();
    assert_eq!(
        data.loads.len(),
        2,
        "replacement must reload the pinned package"
    );
    match (&data.loads[0], &data.loads[1]) {
        (
            WorkerRequest::Load {
                req_id: old,
                artifact_path: a,
                artifact_digest: b,
                format: c,
                runtime_config: d,
            },
            WorkerRequest::Load {
                req_id: new,
                artifact_path: aa,
                artifact_digest: bb,
                format: cc,
                runtime_config: dd,
            },
        ) => {
            assert_ne!(old, new);
            assert_eq!((a, b, c, d), (aa, bb, cc, dd));
        }
        _ => panic!("expected load records"),
    }
    assert_eq!(data.connects["worker"], 2);
}

fn budget_supervisor(budget: usize, wait: Duration) -> AneResidencySupervisor {
    let mut supervisor = AneResidencySupervisor::new(AneResidencyLimits::default());
    let inner = Arc::get_mut(&mut supervisor.inner).unwrap();
    inner.executable_budget = budget;
    inner.wait_timeout = wait;
    supervisor
}

include!("../admission_tests.rs");
include!("../compile_queue_tests.rs");
include!("../compile_queue_fault_tests.rs");
include!("../compile_cache_prewarm_tests.rs");
include!("../search_priority_tests.rs");

// These 20 ms admission waits run on tokio's paused clock. The mock worker
// answers in process, so the first compile takes no virtual time, and only the
// wait under test reaches the limit. On the wall clock, a loaded CI machine
// can need more than 20 ms for that first compile and refuse it.
#[tokio::test(start_paused = true)]
async fn executable_budget_refuses_before_hardware_limit() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(7, Duration::from_millis(20));
    let protected = supervisor.lease(&worker, "model", 128).await.unwrap();
    let result = supervisor.lease(&worker, "model", 256).await;
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("budget sent an over-budget shape to hardware"),
    };
    assert_eq!(error.code(), Some(ERR_ANE_RESOURCES_EXHAUSTED));
    let data = ledger.lock().unwrap();
    assert_eq!(data.admit_attempts.len(), 1);
    assert!(!data.admit_attempts.contains_key(&("model".into(), 256)));
    assert_eq!(supervisor.inner.lock().reserved_executables(), 4);
    drop(data);
    drop(protected);
}

#[tokio::test]
async fn pending_compiles_reserve_full_executable_budget() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(7, Duration::from_secs(1));
    let first = ShapeKey {
        worker_id: worker.worker_id().to_owned(),
        model_ref: "model".into(),
        shape: 128,
        program: AneProgram::Single,
    };
    let (started, release) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let compiling = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 128).await }
    });
    notified(&started).await;
    assert_eq!(
        supervisor.inner.lock().slots[&first].state,
        SlotState::Admitting
    );
    let second = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 256).await }
    });
    until(|| supervisor.inner.lock().waiters.len() == 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !second.is_finished(),
        "pending compile's four layers must prevent another four-layer reservation"
    );
    assert_eq!(supervisor.inner.lock().reserved_executables(), 4);
    assert!(!ledger
        .lock()
        .unwrap()
        .admit_attempts
        .contains_key(&("model".into(), 256)));
    release.notify_one();
    drop(compiling.await.unwrap().unwrap());
    second.abort();
}

#[tokio::test]
async fn executable_budget_waits_then_succeeds_when_lease_releases() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(7, Duration::from_secs(1));
    let protected = supervisor.lease(&worker, "model", 128).await.unwrap();
    let task = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 256).await }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        while supervisor.inner.lock().waiters.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(!task.is_finished());
    assert!(!ledger
        .lock()
        .unwrap()
        .admit_attempts
        .contains_key(&("model".into(), 256)));
    drop(protected);
    let lease = tokio::time::timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let data = ledger.lock().unwrap();
    assert!(data.events.contains(&"evict model 128".into()));
    assert!(data.resident.contains(&("model".into(), 256)));
    assert_eq!(data.leased_evicts, 0);
    drop(data);
    drop(lease);
}

#[tokio::test]
async fn compile_rpc_measurement_observes_the_actual_worker_exchange() {
    let ledger = SharedLedger::default();
    ledger.lock().unwrap().admit_delay = Duration::from_millis(20);
    let channel = mock_channel("worker", &ledger).await;
    let elapsed = Arc::new(Mutex::new(None));
    COMPILE_RPC_MS
        .scope(elapsed.clone(), channel.admit_shape("model", 128))
        .await
        .unwrap();
    assert!(
        elapsed.lock().unwrap().unwrap() >= 20.0,
        "the compile sample must include the delayed worker response, not a proxy"
    );
}

#[tokio::test(start_paused = true)]
async fn admission_wait_measurement_covers_success_and_deadline_refusal() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(4, Duration::from_millis(20));
    let waits = AdmissionWaits::default();
    ADMISSION_WAITS
        .scope(waits.clone(), async {
            let held = supervisor.lease(&worker, "model", 128).await.unwrap();
            assert!(supervisor.lease(&worker, "model", 256).await.is_err());
            drop(held);
        })
        .await;
    let waits = waits.lock().unwrap();
    assert_eq!(waits.len(), 2);
    assert_eq!(waits[0].shape, 128);
    assert!(waits[0].admitted);
    assert_eq!(waits[1].shape, 256);
    assert!(!waits[1].admitted);
    assert!(
        waits[1].elapsed_ms >= 20.0,
        "measure the actual admission future, including its wait deadline"
    );
}

/// The worker cannot answer an inference while it compiles, so a
/// request for a resident shape waits on the stream for the whole
/// compile. That wait must not count against the exchange I/O timeout:
/// a timeout there is a transport fault, and fault recovery restarts
/// the worker, dropping every compiled shape.
#[tokio::test]
async fn inference_waiting_behind_a_compile_longer_than_its_exchange_timeout_does_not_restart_the_worker(
) {
    let ledger = SharedLedger::default();
    let mut serving = serving_fixture(&ledger).await;
    Arc::get_mut(&mut serving).unwrap().metadata.timeout = Duration::from_millis(100);
    serving.infer(vec![vec![1]], false).await.unwrap();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let compile = tokio::spawn({
        let serving = serving.clone();
        async move { serving.infer(vec![vec![1; 600]], false).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let waiting = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_guarded(
                    vec![vec![1]],
                    false,
                    Some(tokio::time::Instant::now() + Duration::from_secs(5)),
                    (),
                )
                .await
        }
    });
    // Hold the compile for four exchange timeouts.
    tokio::time::sleep(Duration::from_millis(400)).await;
    release.notify_one();
    let waited = tokio::time::timeout(Duration::from_secs(5), waiting)
        .await
        .unwrap()
        .unwrap();
    let compiled = tokio::time::timeout(Duration::from_secs(5), compile)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(waited.unwrap(), vec![vec![128.0]]);
    assert_eq!(compiled.unwrap(), vec![vec![1024.0]]);
    assert_eq!(serving.supervisor.stats().restarts, 0);
    assert!(!serving.channel.faulted.load(Ordering::Relaxed));
    assert_eq!(ledger.lock().unwrap().connects["serving"], 1);
}

fn notify_pair() -> (Arc<Notify>, Arc<Notify>) {
    (Arc::new(Notify::new()), Arc::new(Notify::new()))
}

async fn until(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("condition never held");
}

fn gate_classification(serving: &AneServing<DuplexStream>) -> Arc<ClassifyGate> {
    let gate = ClassifyGate::new();
    *serving.channel.classify_gate.lock().unwrap() = Some(gate.clone());
    gate
}

async fn acknowledged(notify: &Notify) {
    tokio::time::timeout(Duration::from_secs(2), notify.notified())
        .await
        .expect("acknowledgement never arrived");
}

/// Both the caller and the serving task have expired and are held
/// before classifying.
async fn both_expired(gate: &ClassifyGate) {
    tokio::time::timeout(Duration::from_secs(2), async {
        gate.reached(GateSite::Caller, 1).await;
        gate.reached(GateSite::Inner, 1).await;
    })
    .await
    .expect("the request never expired");
}

fn spawn_infer(
    serving: &Arc<AneServing<DuplexStream>>,
    tokens: usize,
    deadline: Option<tokio::time::Instant>,
) -> tokio::task::JoinHandle<Result<Vec<Vec<f32>>, AneResidencyError>> {
    let serving = serving.clone();
    tokio::spawn(async move {
        serving
            .infer_permitted(
                vec![vec![1; tokens]],
                false,
                QueueClass::Bulk,
                deadline,
                (),
                None,
            )
            .await
    })
}

fn in_150_ms() -> Option<tokio::time::Instant> {
    Some(tokio::time::Instant::now() + Duration::from_millis(150))
}

fn embed_request(serving: &AneServing<DuplexStream>, tokens: usize) -> (WorkerRequest, Vec<u8>) {
    let request = WorkerRequest::EmbedBatch {
        req_id: serving.channel.next_req_id("embed"),
        model_ref: serving.metadata.model_ref.clone(),
        pooling: synapse_core::WorkerPooling::Mean,
        normalize: true,
        items: vec![synapse_core::WorkerTokenItem {
            id: "0".into(),
            n_tokens: tokens,
        }],
    };
    (request, encode_i32_frame(&vec![1; tokens]))
}

/// A request holding the stream while it waits for an execution
/// permit gives up at its deadline; a queued compile then takes the
/// stream before the caller's expiry is classified. The serving task's
/// own classification is held back, so the caller's is the one tested.
/// The expired wait was the permit, so the answer is deadline_exceeded.
#[tokio::test]
async fn expired_permit_wait_stays_deadline_exceeded_when_a_compile_starts_before_classification() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (started, release) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let never: PermitSource = Arc::new(|_| {
        Box::pin(std::future::pending::<
            Result<ExchangePermit, AneResidencyError>,
        >())
    });
    let waiting = tokio::spawn({
        let serving = serving.clone();
        async move {
            serving
                .infer_permitted(
                    vec![vec![1]],
                    false,
                    QueueClass::Bulk,
                    in_150_ms(),
                    (),
                    Some(never),
                )
                .await
        }
    });
    until(|| serving.channel.stream.try_lock().is_err()).await;
    let compile = spawn_infer(&serving, 600, None);
    both_expired(&gate).await;
    acknowledged(&started).await;
    let compiling_at_classification = serving.channel.compiling_shape();
    gate.release(GateSite::Caller);
    let answered = waiting.await.unwrap();
    gate.release(GateSite::Inner);
    release.notify_one();
    compile.await.unwrap().unwrap();
    assert_eq!(compiling_at_classification, Some(1024));
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
}

/// A request waiting for budget (no evictable shape) expires while an
/// admission holds the stream; the caller classifies first. It was not
/// waiting for that compile.
#[tokio::test]
async fn expired_budget_wait_stays_deadline_exceeded_while_an_admit_holds_the_stream() {
    let ledger = SharedLedger::default();
    // Room for two shapes of the fixture's 22-layer model.
    let supervisor = budget_supervisor(44, Duration::from_secs(5));
    let serving = serving_fixture_for(&ledger, "serving", supervisor.clone()).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let held_128 = supervisor
        .lease(&worker, &serving.metadata.model_ref, 128)
        .await
        .unwrap();
    let gate = gate_classification(&serving);
    let (started, release) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let compile = spawn_infer(&serving, 200, None);
    acknowledged(&started).await;
    let waiting = spawn_infer(&serving, 400, in_150_ms());
    both_expired(&gate).await;
    let compiling_at_classification = serving.channel.compiling_shape();
    gate.release(GateSite::Caller);
    let answered = waiting.await.unwrap();
    gate.release(GateSite::Inner);
    release.notify_one();
    compile.await.unwrap().unwrap();
    drop(held_128);
    assert_eq!(compiling_at_classification, Some(256));
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
}

/// The request's own shape is Admitting, but its admit is still queued
/// behind an inference holding the stream when the deadline expires.
/// The request is blocked on that compile even though no admit holds
/// the stream yet.
#[tokio::test]
async fn deadline_on_an_own_admit_queued_behind_inference_is_shape_compiling() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (started, release) = notify_pair();
    ledger.lock().unwrap().inference_gate = Some((started.clone(), release.clone()));
    let inference = spawn_infer(&serving, 1, None);
    acknowledged(&started).await;
    let waiting = spawn_infer(&serving, 600, in_150_ms());
    // Its own admit is not a deadline-bounded wait, so only the caller expires.
    tokio::time::timeout(Duration::from_secs(2), gate.reached(GateSite::Caller, 1))
        .await
        .expect("the request never expired");
    let compiling_at_classification = serving.channel.compiling_shape();
    gate.release(GateSite::Caller);
    let answered = waiting.await.unwrap();
    gate.release(GateSite::Inner);
    release.notify_one();
    inference.await.unwrap().unwrap();
    // The caller was told shape_compiling, so the compile it was told
    // to wait for still runs once the stream is free.
    let model_ref = serving.metadata.model_ref.clone();
    until(|| {
        ledger
            .lock()
            .unwrap()
            .resident
            .contains(&(model_ref.clone(), 1024))
    })
    .await;
    assert_eq!(
        compiling_at_classification, None,
        "the admit must still be queued"
    );
    assert!(
        matches!(
            answered,
            Err(AneResidencyError::ShapeCompiling { shape: 1024, .. })
        ),
        "{answered:?}"
    );
}

/// A request joins another request's compile of the same shape and its
/// deadline expires during that compile.
#[tokio::test]
async fn single_flight_joiner_expiring_during_the_compile_is_shape_compiling() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (started, release) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let compile = spawn_infer(&serving, 600, None);
    acknowledged(&started).await;
    let joiner = spawn_infer(&serving, 600, in_150_ms());
    both_expired(&gate).await;
    gate.release(GateSite::Caller);
    let answered = joiner.await.unwrap();
    gate.release(GateSite::Inner);
    release.notify_one();
    compile.await.unwrap().unwrap();
    assert!(
        matches!(
            answered,
            Err(AneResidencyError::ShapeCompiling { shape: 1024, .. })
        ),
        "{answered:?}"
    );
    let model_ref = serving.metadata.model_ref.clone();
    assert_eq!(ledger.lock().unwrap().admit_attempts[&(model_ref, 1024)], 1);
}

/// A joiner whose shared admit fails waits on the Failed slot while
/// recovery restarts the worker; its deadline expires there. That is
/// not a compile in progress.
#[tokio::test]
async fn expiry_after_a_failed_admit_is_deadline_exceeded() {
    let ledger = SharedLedger::default();
    // A worker process captures the exit hold when it starts.
    let (exiting, exit) = notify_pair();
    ledger.lock().unwrap().exit_gate = Some((exiting.clone(), exit.clone()));
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let model_ref = serving.metadata.model_ref.clone();
    let (started, release) = notify_pair();
    {
        let mut ledger = ledger.lock().unwrap();
        ledger.fail_admit.insert((model_ref.clone(), 1024));
        ledger.admit_gate = Some((started.clone(), release.clone()));
    }
    let failing = spawn_infer(&serving, 600, None);
    acknowledged(&started).await;
    let deadline = Some(tokio::time::Instant::now() + Duration::from_millis(400));
    let joiner = spawn_infer(&serving, 600, deadline);
    until(|| !serving.supervisor.inner.lock().waiters.is_empty()).await;
    release.notify_one();
    // Recovery is confirming the old worker's exit: the failed slot is
    // kept until then (Rejected: the worker answered with an error).
    acknowledged(&exiting).await;
    let slot_failed = serving
        .supervisor
        .inner
        .lock()
        .slots
        .values()
        .any(|slot| matches!(slot.state, SlotState::Failed | SlotState::Rejected));
    let answered = tokio::time::timeout(Duration::from_secs(2), joiner)
        .await
        .unwrap()
        .unwrap();
    exit.notify_one();
    let failed = tokio::time::timeout(Duration::from_secs(5), failing)
        .await
        .unwrap()
        .unwrap();
    assert!(slot_failed);
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
    assert!(failed.is_err(), "{failed:?}");
}

/// (a) An inference holds the stream through the deadline; after the
/// deadline a compile takes the stream, before classification. No
/// compile held the stream during the wait.
#[tokio::test]
async fn caller_classifies_a_stream_wait_behind_inference_as_deadline_exceeded_even_if_a_compile_follows(
) {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (inferring, finish_inference) = notify_pair();
    ledger.lock().unwrap().inference_gate = Some((inferring.clone(), finish_inference.clone()));
    let inference = spawn_infer(&serving, 1, None);
    acknowledged(&inferring).await;
    let waiting = spawn_infer(&serving, 1, in_150_ms());
    both_expired(&gate).await;
    let (compiling, finish_compile) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((compiling.clone(), finish_compile.clone()));
    let compile = spawn_infer(&serving, 600, None);
    finish_inference.notify_one();
    acknowledged(&compiling).await;
    let compiling_at_classification = serving.channel.compiling_shape();
    // Only the caller classifies: the serving task's own
    // classification stays held until the caller has answered.
    gate.release(GateSite::Caller);
    let answered = waiting.await.unwrap();
    gate.release(GateSite::Inner);
    finish_compile.notify_one();
    inference.await.unwrap().unwrap();
    compile.await.unwrap().unwrap();
    assert_eq!(compiling_at_classification, Some(1024));
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
}

/// (b) A compile holds the stream through the deadline; after the
/// deadline an inference takes the stream, before classification.
#[tokio::test]
async fn caller_classifies_a_stream_wait_behind_a_compile_as_shape_compiling_even_if_inference_follows(
) {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (compiling, finish_compile) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((compiling.clone(), finish_compile.clone()));
    let compile = spawn_infer(&serving, 600, None);
    acknowledged(&compiling).await;
    let waiting = spawn_infer(&serving, 1, in_150_ms());
    both_expired(&gate).await;
    let (inferring, finish_inference) = notify_pair();
    ledger.lock().unwrap().inference_gate = Some((inferring.clone(), finish_inference.clone()));
    finish_compile.notify_one();
    // The compiling request's own inference now holds the stream.
    acknowledged(&inferring).await;
    let compiling_at_classification = serving.channel.compiling_shape();
    // Only the caller classifies: the serving task's own
    // classification stays held until the caller has answered.
    gate.release(GateSite::Caller);
    let answered = waiting.await.unwrap();
    gate.release(GateSite::Inner);
    finish_inference.notify_one();
    compile.await.unwrap().unwrap();
    assert_eq!(compiling_at_classification, None);
    assert!(
        matches!(
            answered,
            Err(AneResidencyError::ShapeCompiling { shape: 1024, .. })
        ),
        "{answered:?}"
    );
}

/// The serving task's own stream wait (no caller involved) expires
/// behind an inference; a compile takes the stream before the wait is
/// classified. No compile held the stream during the wait.
#[tokio::test]
async fn serving_task_classifies_a_stream_wait_behind_inference_as_deadline_exceeded_even_if_a_compile_follows(
) {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (inferring, finish_inference) = notify_pair();
    ledger.lock().unwrap().inference_gate = Some((inferring.clone(), finish_inference.clone()));
    let inference = spawn_infer(&serving, 1, None);
    acknowledged(&inferring).await;
    let (request, raw) = embed_request(&serving, 1);
    let deadline = tokio::time::Instant::now() + Duration::from_millis(150);
    let ready = async { Ok(Box::new(()) as ExchangePermit) };
    let waiting = serving.channel.exchange_inference(
        &request,
        Some(&raw),
        Some(deadline),
        Duration::from_secs(1),
        ready,
    );
    let (compiling, finish_compile) = notify_pair();
    let mut compile = None;
    let switch_holder = async {
        tokio::time::timeout(Duration::from_secs(2), gate.reached(GateSite::Inner, 1))
            .await
            .expect("the wait never expired");
        ledger.lock().unwrap().admit_gate = Some((compiling.clone(), finish_compile.clone()));
        compile = Some(spawn_infer(&serving, 600, None));
        finish_inference.notify_one();
        acknowledged(&compiling).await;
        let compiling_at_classification = serving.channel.compiling_shape();
        gate.release(GateSite::Inner);
        compiling_at_classification
    };
    let (answered, compiling_at_classification) = tokio::join!(waiting, switch_holder);
    finish_compile.notify_one();
    inference.await.unwrap().unwrap();
    compile.unwrap().await.unwrap().unwrap();
    assert_eq!(compiling_at_classification, Some(1024));
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
}

/// The serving task's own stream wait (no caller involved) expires
/// behind a compile; an inference takes the stream before the wait is
/// classified.
#[tokio::test]
async fn serving_task_classifies_a_stream_wait_behind_a_compile_as_shape_compiling_even_if_inference_follows(
) {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let gate = gate_classification(&serving);
    let (compiling, finish_compile) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((compiling.clone(), finish_compile.clone()));
    let compile = spawn_infer(&serving, 600, None);
    acknowledged(&compiling).await;
    let (request, raw) = embed_request(&serving, 1);
    let deadline = tokio::time::Instant::now() + Duration::from_millis(150);
    let ready = async { Ok(Box::new(()) as ExchangePermit) };
    let waiting = serving.channel.exchange_inference(
        &request,
        Some(&raw),
        Some(deadline),
        Duration::from_secs(1),
        ready,
    );
    let (inferring, finish_inference) = notify_pair();
    let switch_holder = async {
        tokio::time::timeout(Duration::from_secs(2), gate.reached(GateSite::Inner, 1))
            .await
            .expect("the wait never expired");
        ledger.lock().unwrap().inference_gate = Some((inferring.clone(), finish_inference.clone()));
        finish_compile.notify_one();
        // The compiling request's own inference now holds the stream.
        acknowledged(&inferring).await;
        let compiling_at_classification = serving.channel.compiling_shape();
        gate.release(GateSite::Inner);
        compiling_at_classification
    };
    let (answered, compiling_at_classification) = tokio::join!(waiting, switch_holder);
    finish_inference.notify_one();
    compile.await.unwrap().unwrap();
    assert_eq!(compiling_at_classification, None);
    assert!(
        matches!(
            answered,
            Err(AneResidencyError::ShapeCompiling { shape: 1024, .. })
        ),
        "{answered:?}"
    );
}

/// (c) A compile holds the stream through the deadline, then an
/// inference queued ahead of the request runs, and only then is the
/// request granted the stream (arrival order). The compile it waited
/// behind decides, not the inference that released the stream last.
#[tokio::test]
async fn stream_granted_after_a_compile_and_an_inference_is_shape_compiling() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let (compiling, finish_compile) = notify_pair();
    ledger.lock().unwrap().admit_gate = Some((compiling.clone(), finish_compile.clone()));
    let compile = spawn_infer(&serving, 600, None);
    acknowledged(&compiling).await;
    let ready = || async { Ok(Box::new(()) as ExchangePermit) };
    let (inference_request, inference_raw) = embed_request(&serving, 1);
    let ahead = serving.channel.exchange_inference(
        &inference_request,
        Some(&inference_raw),
        None,
        Duration::from_secs(1),
        ready(),
    );
    tokio::pin!(ahead);
    assert!(tokio::time::timeout(Duration::ZERO, &mut ahead)
        .await
        .is_err());
    let (request, raw) = embed_request(&serving, 1);
    let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
    let behind = serving.channel.exchange_inference(
        &request,
        Some(&raw),
        Some(deadline),
        Duration::from_secs(1),
        ready(),
    );
    tokio::pin!(behind);
    assert!(tokio::time::timeout(Duration::ZERO, &mut behind)
        .await
        .is_err());
    tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
    finish_compile.notify_one();
    ahead.await.unwrap();
    let answered = behind.await;
    compile.await.unwrap().unwrap();
    assert!(
        matches!(
            answered,
            Err(AneResidencyError::ShapeCompiling { shape: 1024, .. })
        ),
        "{answered:?}"
    );
    let received = ledger.lock().unwrap().inference_ids.clone();
    assert!(received
        .iter()
        .any(|id| Some(id.as_str()) == inference_request.req_id()));
    assert!(!received
        .iter()
        .any(|id| Some(id.as_str()) == request.req_id()));
}

/// An expired stream wait that began before the oldest admit still in
/// the history cannot be classified from that history, so it counts as
/// a compile.
#[test]
fn a_stream_wait_older_than_the_admit_history_counts_as_a_compile() {
    let t0 = tokio::time::Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let mut holder = StreamHolder::default();
    let compile = holder.begin_admit(512, at(10));
    holder.end_admit(compile, at(15));
    // A wait from 0 to 20 overlapped the 512 compile; one from 30 to
    // 40 overlapped nothing.
    assert_eq!(holder.compile_during(at(0), at(20)), Some(512));
    assert_eq!(holder.compile_during(at(30), at(40)), None);
    for index in 0..ADMIT_HISTORY as u64 {
        let later = holder.begin_admit(128, at(1_000 + index * 10));
        holder.end_admit(later, at(1_005 + index * 10));
    }
    // The 512 hold has been forgotten, yet a wait that began before it
    // ended still counts as a compile; the quiet wait stays clean.
    assert!(holder.admits.iter().all(|hold| hold.shape == 128));
    assert_eq!(holder.compile_during(at(0), at(20)), Some(512));
    assert_eq!(holder.compile_during(at(30), at(40)), None);
}

/// The stream is granted to a queued inference only after its deadline,
/// in the same poll as the expired timer. It must give the stream back
/// without even asking for an execution permit.
#[tokio::test]
async fn inference_granted_the_stream_after_its_deadline_never_asks_for_a_permit() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let frames_before = ledger.lock().unwrap().inference_frames;
    let (request, raw) = embed_request(&serving, 1);
    let permits_asked = Arc::new(AtomicU64::new(0));
    let held = serving.channel.stream.lock().await;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
    let exchange = serving.channel.exchange_inference(
        &request,
        Some(&raw),
        Some(deadline),
        Duration::from_secs(1),
        {
            let permits_asked = permits_asked.clone();
            async move {
                permits_asked.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(()) as ExchangePermit)
            }
        },
    );
    tokio::pin!(exchange);
    // One poll queues the exchange for the stream.
    assert!(tokio::time::timeout(Duration::ZERO, &mut exchange)
        .await
        .is_err());
    tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
    // Released after the deadline: the lock goes to the queued exchange.
    drop(held);
    let answered = exchange.await;
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
    assert_eq!(permits_asked.load(Ordering::SeqCst), 0);
    assert_eq!(ledger.lock().unwrap().inference_frames, frames_before);
    assert!(!serving.channel.faulted.load(Ordering::Relaxed));
}

/// The stream is free, but the execution permit is granted only after
/// the deadline, in the same poll as the expired timer. Nothing may be
/// written.
#[tokio::test]
async fn inference_granted_its_permit_after_its_deadline_is_never_written() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let frames_before = ledger.lock().unwrap().inference_frames;
    let (request, raw) = embed_request(&serving, 1);
    let (grant, granted) = tokio::sync::oneshot::channel::<()>();
    // On a busy computer, 50 real milliseconds can pass before the first poll.
    tokio::time::pause();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
    let exchange = serving.channel.exchange_inference(
        &request,
        Some(&raw),
        Some(deadline),
        Duration::from_secs(1),
        async move {
            granted.await.unwrap();
            Ok(Box::new(()) as ExchangePermit)
        },
    );
    tokio::pin!(exchange);
    // One poll takes the free stream and waits for the permit.
    assert!(tokio::time::timeout(Duration::ZERO, &mut exchange)
        .await
        .is_err());
    assert!(serving.channel.stream.try_lock().is_err());
    tokio::time::advance(Duration::from_millis(70)).await;
    grant.send(()).unwrap();
    let answered = exchange.await;
    assert!(
        matches!(answered, Err(AneResidencyError::DeadlineExceeded)),
        "{answered:?}"
    );
    assert_eq!(ledger.lock().unwrap().inference_frames, frames_before);
    assert!(!serving.channel.faulted.load(Ordering::Relaxed));
}

/// An admit or evict that queues for the stream longer than its RPC
/// watchdog, but whose RPC alone is short, must not fault the channel
/// or restart the worker.
#[tokio::test]
async fn queued_admit_and_evict_do_not_spend_their_rpc_watchdog_waiting_for_the_stream() {
    let ledger = SharedLedger::default();
    ledger.lock().unwrap().admit_delay = Duration::from_millis(50);
    let mut channel = mock_channel("worker", &ledger).await;
    Arc::get_mut(&mut channel).unwrap().0.shape_rpc_timeout = Duration::from_millis(200);
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let supervisor = AneResidencySupervisor::new(Default::default());
    let held = channel.0.stream.lock().await;
    let admitted = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 128).await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(held);
    let lease = tokio::time::timeout(Duration::from_secs(2), admitted)
        .await
        .unwrap()
        .unwrap();
    let admit_faulted = channel.0.faulted.load(Ordering::Relaxed);
    assert!(lease.is_ok(), "the queued admit failed");
    drop(lease);
    let held = channel.0.stream.lock().await;
    let evicted = tokio::spawn({
        let channel = channel.clone();
        async move { channel.evict_shape("model", 128).await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(held);
    let evicted = tokio::time::timeout(Duration::from_secs(2), evicted)
        .await
        .unwrap()
        .unwrap();
    assert!(!admit_faulted);
    assert!(evicted.is_ok(), "{evicted:?}");
    assert!(!channel.0.faulted.load(Ordering::Relaxed));
    assert_eq!(supervisor.stats().restarts, 0);
    assert_eq!(ledger.lock().unwrap().connects["worker"], 1);
}

async fn run_rung(supervisor: &AneResidencySupervisor, worker: &Channel, tokens: usize) {
    let worker: Arc<dyn AneShapeWorker> = worker.clone();
    supervisor
        .run_by_published_rung(
            &worker,
            "model",
            &[tokens],
            &ANE_SHAPE_LADDER,
            |_, indices| async move { Ok(vec![(); indices.len()]) },
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn admitting_a_larger_shape_evicts_the_smallest_rung_last() {
    let ledger = SharedLedger::default();
    let worker = mock_channel("worker", &ledger).await;
    // The mock worker charges 4 executables per shape, so a budget of
    // 12 holds three shapes.
    let supervisor = budget_supervisor(12, Duration::from_secs(1));
    for tokens in [100, 200, 400] {
        run_rung(&supervisor, &worker, tokens).await;
    }
    // Shapes 128, 256 and 512 are resident; 128 was used first, so it
    // is the least recently used.
    run_rung(&supervisor, &worker, 1000).await;
    let events = ledger.lock().unwrap().events.clone();
    assert!(events.contains(&"evict model 256".into()), "{events:?}");
    assert!(!events.contains(&"evict model 128".into()), "{events:?}");
    assert_eq!(supervisor.resident_shapes()["model"], vec![128, 512, 1024]);
}

#[tokio::test]
async fn the_smallest_rung_is_evicted_when_it_is_the_only_candidate() {
    let ledger = SharedLedger::default();
    let worker = mock_channel("worker", &ledger).await;
    let shape_worker: Arc<dyn AneShapeWorker> = worker.clone();
    let supervisor = budget_supervisor(12, Duration::from_secs(1));
    for tokens in [100, 200, 400] {
        run_rung(&supervisor, &worker, tokens).await;
    }
    let held_256 = supervisor.lease(&shape_worker, "model", 256).await.unwrap();
    let held_512 = supervisor.lease(&shape_worker, "model", 512).await.unwrap();
    let lease = tokio::time::timeout(
        Duration::from_secs(2),
        supervisor.lease(&shape_worker, "model", 1024),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(ledger
        .lock()
        .unwrap()
        .events
        .contains(&"evict model 128".into()));
    drop((lease, held_256, held_512));
}

/// A request whose shape is already resident needs no budget, so it
/// must not queue behind a request that is waiting for another
/// request's compile of a different shape. Exactly one compile runs
/// for the shape both of the other requests need.
#[tokio::test]
async fn resident_lease_does_not_wait_behind_a_single_flight_waiter() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = AneResidencySupervisor::new(Default::default());
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().admit_gate = Some((started.clone(), release.clone()));
    let lease_1024 = |supervisor: &AneResidencySupervisor| {
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        tokio::spawn(async move { supervisor.lease(&worker, "model", 1024).await })
    };
    let compiling = lease_1024(&supervisor);
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let joining = lease_1024(&supervisor);
    tokio::time::timeout(Duration::from_secs(1), async {
        while supervisor.inner.lock().waiters.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let resident = tokio::time::timeout(
        Duration::from_secs(1),
        supervisor.lease(&worker, "model", 128),
    )
    .await;
    release.notify_one();
    let compiled = compiling.await.unwrap().unwrap();
    let joined = joining.await.unwrap().unwrap();
    assert!(
        resident.is_ok_and(|lease| lease.is_ok()),
        "a resident shape must lease while another shape compiles"
    );
    assert_eq!(
        ledger.lock().unwrap().admit_attempts[&("model".into(), 1024)],
        1
    );
    drop((compiled, joined));
}

/// When the request at the head of the budget queue is waiting for a
/// victim, later requests stop leasing resident shapes out of turn, so
/// a steady stream of short leases cannot starve it.
#[tokio::test]
async fn a_budget_head_waiting_for_a_victim_is_not_overtaken_by_resident_leases() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(8, Duration::from_secs(2));
    let held_128 = supervisor.lease(&worker, "model", 128).await.unwrap();
    let held_256 = supervisor.lease(&worker, "model", 256).await.unwrap();
    let head = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 512).await }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        while supervisor.inner.lock().starved_head.is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let overtaking = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 256).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !overtaking.is_finished(),
        "a resident lease overtook the starved budget head"
    );
    drop(held_256);
    let admitted = tokio::time::timeout(Duration::from_secs(2), head)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(admitted.shape(), 512);
    drop((admitted, held_128));
    drop(overtaking.await.unwrap().unwrap());
}

async fn serving_fixture(ledger: &SharedLedger) -> Arc<AneServing<DuplexStream>> {
    serving_fixture_for(
        ledger,
        "serving",
        AneResidencySupervisor::new(Default::default()),
    )
    .await
}

async fn serving_fixture_for(
    ledger: &SharedLedger,
    id: &str,
    supervisor: AneResidencySupervisor,
) -> Arc<AneServing<DuplexStream>> {
    let mock = mock_channel(id, ledger).await;
    let channel = Arc::new(Arc::try_unwrap(mock).ok().unwrap().0);
    let request = WorkerRequest::Load {
        req_id: channel.next_req_id("load"),
        artifact_path: "mock.safetensors".into(),
        artifact_digest: "sha256:test".into(),
        format: "safetensors-package".into(),
        runtime_config: BTreeMap::from([
            (
                "profile".into(),
                "gte-modernbert-base.ane-direct-worker".into(),
            ),
            ("operation".into(), "embed".into()),
        ]),
    };
    let (response, _) = channel.exchange(&request, None).await.unwrap();
    let WorkerResponse::Loaded {
        model_ref,
        dims,
        buckets: Some(buckets),
        ..
    } = response
    else {
        panic!("mock LOAD failed")
    };
    Arc::new(
        AneServing::new(
            channel,
            supervisor,
            AneServingMetadata {
                model_ref,
                dims,
                buckets,
                pooling: synapse_core::WorkerPooling::Mean,
                normalize: true,
                timeout: Duration::from_secs(1),
            },
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn identical_models_in_distinct_workers_each_admit_their_own_shape() {
    let ledger = SharedLedger::default();
    let supervisor = AneResidencySupervisor::new(Default::default());
    let a = serving_fixture_for(&ledger, "A", supervisor.clone()).await;
    let b = serving_fixture_for(&ledger, "B", supervisor.clone()).await;
    assert_eq!(a.metadata.model_ref, b.metadata.model_ref);
    assert_eq!(
        a.infer(vec![vec![1]], false).await.unwrap(),
        vec![vec![128.0]]
    );
    assert_eq!(
        b.infer(vec![vec![1]], false).await.unwrap(),
        vec![vec![128.0]]
    );
    assert_eq!(
        ledger.lock().unwrap().admit_attempts[&(a.metadata.model_ref.clone(), 128)],
        2
    );
    assert_eq!(supervisor.inner.lock().reserved_executables(), 44);
    a.retire().await.unwrap();
    assert_eq!(supervisor.inner.lock().reserved_executables(), 22);
    assert_eq!(
        b.infer(vec![vec![1]], false).await.unwrap(),
        vec![vec![128.0]]
    );
    b.retire().await.unwrap();
}

#[tokio::test]
async fn serving_embed_and_composed_rerank_admit_before_exchange_and_preserve_order() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    let sequences = vec![vec![1; 300], vec![2; 1], vec![3; 200], vec![4; 8192]];
    let expected = vec![vec![512.0], vec![128.0], vec![256.0], vec![8192.0]];
    assert_eq!(
        serving.infer(sequences.clone(), false).await.unwrap(),
        expected
    );
    assert_eq!(serving.infer(sequences, true).await.unwrap(), expected);
    let before = serving.channel.request_count();
    assert!(matches!(
        serving.infer(vec![vec![1], vec![1; 8193]], false).await,
        Err(AneResidencyError::SequenceTooLong { .. })
    ));
    assert_eq!(serving.channel.request_count(), before);
    assert_eq!(ledger.lock().unwrap().shape_not_admitted, 0);
    serving.retire().await.unwrap();
}

#[tokio::test]
async fn stale_serving_fault_after_recovery_does_not_restart_restored_owner() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let fault_generation = worker.generation();
    assert!(serving.supervisor.recover(&worker).await.is_ok());
    assert!(serving
        .supervisor
        .recover_at_generation(&worker, fault_generation)
        .await
        .is_ok());
    assert_eq!(serving.supervisor.stats().restarts, 1);
    assert_eq!(ledger.lock().unwrap().connects["serving"], 2);
    serving.retire().await.unwrap();
}

#[tokio::test]
async fn serving_admission_channel_fault_restarts_exactly_once() {
    let ledger = SharedLedger::default();
    let mut serving = serving_fixture(&ledger).await;
    Arc::get_mut(&mut Arc::get_mut(&mut serving).unwrap().channel)
        .unwrap()
        .shape_rpc_timeout = Duration::from_millis(20);
    ledger
        .lock()
        .unwrap()
        .no_reply_admit
        .insert((serving.metadata.model_ref.clone(), 128));
    assert!(serving.infer(vec![vec![1]], false).await.is_err());
    assert_eq!(serving.supervisor.stats().restarts, 1);
    assert_eq!(ledger.lock().unwrap().connects["serving"], 2);
}

#[tokio::test]
async fn serving_caller_cancellation_drains_reply_without_restart() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().inference_gate = Some((started.clone(), release.clone()));
    let task = tokio::spawn({
        let serving = serving.clone();
        async move { serving.infer(vec![vec![1]], false).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("inference must start before caller cancellation");
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    release.notify_one();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), serving.infer(vec![vec![2]], false))
            .await
            .expect("cancelled caller must not strand subsequent inference")
            .expect("caller cancellation must drain the reply without restarting"),
        vec![vec![128.0]]
    );
    // Cancelling the caller must neither break the next request nor
    // restart the worker: the detached task drains the reply instead.
    assert_eq!(
        serving.supervisor.stats().restarts,
        0,
        "caller cancellation must drain the reply without restarting the worker"
    );
    assert_eq!(serving.supervisor.stats().admitted, 1);
    assert_eq!(ledger.lock().unwrap().connects["serving"], 1);
}

/// A serving caller that goes away while its compile is reserved but
/// still waits for the worker stream leaves nothing on the wire: its
/// serving task stops waiting, and the scheduler withdraws the compile
/// because nobody else waits for it and nothing was promised.
#[tokio::test]
async fn cancelled_serving_owner_withdraws_its_undispatched_compile() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    let busy = serving.channel.stream.lock().await;
    let cancelled = tokio::time::timeout(
        Duration::from_millis(200),
        serving.infer(vec![vec![1]], false),
    )
    .await;
    assert!(cancelled.is_err(), "the caller was meant to give up first");
    let key = ShapeKey {
        worker_id: "serving".into(),
        model_ref: serving.metadata.model_ref.clone(),
        shape: 128,
        program: AneProgram::Single,
    };
    tokio::time::timeout(Duration::from_secs(2), async {
        while serving.supervisor.inner.lock().slots.contains_key(&key) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the cancelled owner's undispatched compile was not withdrawn");
    drop(busy);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        ledger.lock().unwrap().admit_attempts.is_empty(),
        "a compile nobody waited for reached the worker"
    );
    assert_eq!(serving.supervisor.inner.lock().reserved_executables(), 0);
}

#[tokio::test]
async fn retirement_between_precheck_and_grant_leaves_no_phantom_reservation() {
    let ledger = SharedLedger::default();
    let channel = mock_channel("worker", &ledger).await;
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let supervisor = budget_supervisor(7, Duration::from_secs(1));
    let checked = Arc::new(Notify::new());
    let continue_grant = Arc::new(Notify::new());
    *supervisor.inner.lease_decision_gate.lock().unwrap() =
        Some((checked.clone(), continue_grant.clone()));
    let pending = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 128).await }
    });
    tokio::time::timeout(Duration::from_secs(2), checked.notified())
        .await
        .unwrap();
    supervisor
        .retire(&worker, channel.shutdown())
        .await
        .unwrap();
    assert_eq!(supervisor.inner.lock().reserved_executables(), 0);
    continue_grant.notify_one();
    assert!(pending.await.unwrap().is_err());
    assert_eq!(
        supervisor.inner.lock().reserved_executables(),
        0,
        "retired owner must not acquire an Admitting reservation"
    );
    assert!(supervisor.inner.lock().slots.is_empty());
    assert!(ledger.lock().unwrap().admit_attempts.is_empty());
}

#[tokio::test]
async fn retirement_refuses_queued_leases_without_waiting_for_admission_deadline() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let mut held = vec![];
    for rung in [128, 256, 512, 1024] {
        held.push(
            serving
                .supervisor
                .lease(&worker, &serving.metadata.model_ref, rung)
                .await
                .unwrap(),
        );
    }
    let pending = serving
        .supervisor
        .lease(&worker, &serving.metadata.model_ref, 2048);
    tokio::pin!(pending);
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(pending.as_mut().poll(cx)))
            .await
            .is_pending()
    );
    let retire = serving.retire();
    tokio::pin!(retire);
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(retire.as_mut().poll(cx)))
            .await
            .is_pending()
    );
    drop(held);
    retire.await.unwrap();
    assert!(tokio::time::timeout(Duration::from_millis(50), pending)
        .await
        .unwrap()
        .is_err());
    assert_eq!(serving.supervisor.stats().restarts, 0);
}

#[tokio::test]
async fn serving_io_fault_recovers_and_retire_refunds_only_after_exit() {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    ledger.lock().unwrap().fail_inference = true;
    assert!(serving.infer(vec![vec![1]], false).await.is_err());
    assert_eq!(serving.supervisor.stats().restarts, 1);
    assert_eq!(ledger.lock().unwrap().connects["serving"], 2);
    assert_eq!(
        serving.infer(vec![vec![1]], false).await.unwrap(),
        vec![vec![128.0]]
    );
    serving.retire().await.unwrap();
    let ledger = SharedLedger::default();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().exit_gate = Some((started.clone(), release.clone()));
    let serving = serving_fixture(&ledger).await;
    serving.infer(vec![vec![1]], false).await.unwrap();
    let task = tokio::spawn({
        let serving = serving.clone();
        async move { serving.retire().await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    assert!(!serving.supervisor.resident_shapes().is_empty());
    release.notify_one();
    task.await.unwrap().unwrap();
    assert!(serving.supervisor.resident_shapes().is_empty());
}

async fn rejected_serving_output_is_second_fault(invalid: InvalidInference) {
    let ledger = SharedLedger::default();
    let serving = serving_fixture(&ledger).await;
    ledger.lock().unwrap().fail_inference = true;
    assert!(matches!(
        serving.infer(vec![vec![1]], false).await,
        Err(AneResidencyError::Channel(_))
    ));
    assert_eq!(serving.channel.faults.lock().unwrap().strikes, 1);
    ledger.lock().unwrap().invalid_inference = Some(invalid);
    assert!(matches!(
        serving.infer(vec![vec![1]], false).await,
        Err(AneResidencyError::Channel(_))
    ));
    assert_eq!(
        serving.channel.faults.lock().unwrap().strikes,
        2,
        "a correctly framed but rejected serving result must strike, never clear history"
    );
    assert_eq!(
        ledger.lock().unwrap().connects["serving"],
        2,
        "quarantine must not replace the second faulty generation"
    );
    assert!(matches!(
        serving.infer(vec![vec![1]], false).await,
        Err(AneResidencyError::Quarantined { .. })
    ));
    serving.retire().await.unwrap();
}

#[tokio::test]
async fn ane_disconnect_then_nan_result_quarantines() {
    rejected_serving_output_is_second_fault(InvalidInference::Nonfinite).await;
}

#[tokio::test]
async fn ane_disconnect_then_dimension_mismatch_quarantines() {
    rejected_serving_output_is_second_fault(InvalidInference::Dimensions).await;
}

#[tokio::test]
async fn published_ladder_controls_admission_and_rejects_oversize_before_exchange() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(8, Duration::from_secs(1));
    let out =
        supervisor
            .run_by_published_rung(
                &worker,
                "model",
                &[1, 300, 200],
                &[128, 512, 8192],
                |rung, indices| async move {
                    Ok(indices.into_iter().map(|index| (index, rung)).collect())
                },
            )
            .await
            .unwrap();
    assert_eq!(out, vec![(0, 128), (1, 512), (2, 512)]);
    let before = ledger.lock().unwrap().events.clone();
    assert!(matches!(
        supervisor
            .run_by_published_rung(&worker, "model", &[8193], &[128, 512, 8192], |_, _| async {
                Ok::<Vec<usize>, AneResidencyError>(vec![])
            })
            .await,
        Err(AneResidencyError::SequenceTooLong { .. })
    ));
    assert_eq!(ledger.lock().unwrap().events, before);
}

#[tokio::test]
async fn observations_off_retains_no_admitted_events() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(4, Duration::from_secs(1));
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    assert_eq!(supervisor.stats().admitted, 1);
    assert!(supervisor.observations().is_none());
    assert!(supervisor.inner.lock().inventory_sink.is_none());
}

#[tokio::test]
async fn observations_survive_eviction_restart_and_re_admission() {
    let ledger = SharedLedger::default();
    let channel = mock_channel("worker", &ledger).await;
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let mut supervisor = budget_supervisor(4, Duration::from_secs(1));
    supervisor.enable_observations();
    assert_eq!(channel.request_count(), 0);
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    assert_eq!(channel.request_count(), 1);
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
    assert_eq!(channel.request_count(), 3);
    assert!(recover_worker(&supervisor.inner, &worker).await);
    assert!(supervisor.resident_shapes().is_empty());
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
    assert_eq!(channel.request_count(), 4);
    let (inventories, admitted) = supervisor.observations().unwrap();
    assert_eq!(admitted, supervisor.stats().admitted);
    assert_eq!(admitted, 3);
    assert_eq!(inventories.len(), 3);
    assert_eq!(inventories[0].executables[0].id, "model-128");
    assert_eq!(inventories[1].executables[0].id, "model-256");
    assert_eq!(inventories[2], inventories[1]);
    assert_eq!(supervisor.stats().evicted, 1);
    assert_eq!(supervisor.stats().restarts, 1);
    assert_eq!(ledger.lock().unwrap().connects["worker"], 2);
    assert_eq!(supervisor.resident_shapes()["model"], vec![256]);
}

#[tokio::test]
async fn dropping_retained_inventory_refuses_certify_placement_gate() {
    struct SnapshotRunner(synapse_certify::RunEvidence);
    impl synapse_certify::Runner for SnapshotRunner {
        fn probe_floor(&mut self, _: &str, _: &str) -> synapse_certify::Result<String> {
            Ok("ok".into())
        }
        fn observe(
            &mut self,
            _: &str,
            _: &str,
        ) -> synapse_certify::Result<synapse_certify::RunEvidence> {
            Ok(self.0.clone())
        }
    }
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let mut supervisor = budget_supervisor(4, Duration::from_secs(1));
    supervisor.enable_observations();
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
    let evidence = |supervisor: &AneResidencySupervisor| {
        let (inventories, admitted) = supervisor.observations().unwrap();
        serde_json::from_value(serde_json::json!({
                    "source_commit": "1".repeat(40), "machine": {}, "artifacts": [],
                    "operation": "embed", "profile_id": "test", "fingerprint": "test",
                    "fixture_set_id": "test", "expected_fixtures": 1, "tolerance_class": "test",
                    "parity": null, "admission": {
                        "tokens_8192": {"outcome":"processed", "truncated":false, "diverted":false, "worker_requests":1},
                        "tokens_8193": {"outcome":"sequence_too_long", "truncated":false, "diverted":false, "worker_requests":0}
                    }, "layer_count": LAYERS, "inventories": inventories,
                    "admitted_count": admitted
                })).unwrap()
    };
    let run = |runner: &mut SnapshotRunner| {
        synapse_certify::produce(
            runner,
            std::path::Path::new("."),
            "ane-m5",
            "gte-modernbert-base",
        )
        .unwrap_err()
        .to_string()
    };
    // All admitted inventories are present, so the placement check passes.
    // This fixture intentionally has no parity output and fails that next check.
    assert!(run(&mut SnapshotRunner(evidence(&supervisor))).contains("parity gate failed"));
    supervisor
        .inner
        .lock()
        .inventory_sink
        .as_mut()
        .unwrap()
        .pop();
    assert_eq!(supervisor.stats().admitted, 2);
    assert!(run(&mut SnapshotRunner(evidence(&supervisor))).contains("placement inventory failed"));
}

#[tokio::test]
async fn eviction_refunds_executables_only_after_completed_ack() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(7, Duration::from_secs(1));
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().evict_gate = Some((started.clone(), release.clone()));
    let task = tokio::spawn({
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        async move { supervisor.lease(&worker, "model", 256).await }
    });
    tokio::time::timeout(Duration::from_secs(1), started.notified())
        .await
        .unwrap();
    assert_eq!(
        supervisor.inner.lock().reserved_executables(),
        4,
        "eviction in flight must retain its reservation"
    );
    assert!(!task.is_finished());
    assert!(ledger
        .lock()
        .unwrap()
        .resident
        .contains(&("model".into(), 128)));
    release.notify_one();
    let lease = tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        supervisor.inner.lock().reserved_executables(),
        4,
        "completed eviction must permit a new four-layer shape within budget7"
    );
    assert_eq!(supervisor.resident_shapes()["model"], vec![256]);
    let data = ledger.lock().unwrap();
    assert_eq!(data.admit_attempts[&("model".into(), 256)], 1);
    assert!(!data.resident.contains(&("model".into(), 128)));
    assert_eq!(data.connects["worker"], 1);
    drop(data);
    drop(lease);
}

// The 20 ms admission wait runs on tokio's paused clock: the mock worker
// answers over an in-process duplex, so the first compile finishes at
// virtual time zero and only the leased-budget wait reaches the bound.
// On the wall clock a loaded CI runner can miss 20 ms for the first
// compile and refuse it with shape_compiling.
#[tokio::test(start_paused = true)]
async fn admission_wait_deadline_is_transient_and_cleans_queue() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(4, Duration::from_millis(20));
    let protected = supervisor.lease(&worker, "model", 128).await.unwrap();
    let error = match supervisor.lease(&worker, "model", 256).await {
        Err(error) => error,
        Ok(_) => panic!("leased budget must time out"),
    };
    let mapped = error.to_engine_error(synapse_core::EngineErrorStage::Load);
    assert_eq!(mapped.retry_after_ms, Some(250));
    assert!(mapped.safe_to_retry_same_request);
    assert!(supervisor.inner.lock().waiters.is_empty());
    assert_eq!(supervisor.resident_shapes()["model"], vec![128]);
    assert_eq!(supervisor.stats().restarts, 0);
    drop(protected);
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
}

#[tokio::test]
async fn pinned_layer_counts_charge_gte_and_qwen_before_admission() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let channel = mock_channel("worker", &ledger).await;
    for (slug, count) in [
        ("gte-modernbert-base", 22),
        ("gte-reranker-modernbert-base", 22),
        ("qwen3-embedding-0.6b", 28),
        ("qwen3-reranker-0.6b", 28),
    ] {
        assert_eq!(
            channel
                .0
                .executable_count(&format!(
                    "ane-direct:{slug}.ane-direct-worker:sha256:placeholder"
                ))
                .unwrap(),
            count
        );
    }
    assert_eq!(
        channel.0.executable_count("unknown").unwrap_err().code(),
        Some("model_unsupported")
    );
    assert!(ledger.lock().unwrap().admit_attempts.is_empty());
}

#[tokio::test]
async fn resource_exhaustion_evicts_cross_worker_lru_and_retries_once_without_restart() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let a = mock_channel("a", &ledger).await;
    let b = mock_channel("b", &ledger).await;
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits::default());
    let wa: Arc<dyn AneShapeWorker> = a;
    let wb: Arc<dyn AneShapeWorker> = b;
    drop(supervisor.lease(&wa, "old", 128).await.unwrap());
    drop(supervisor.lease(&wb, "new", 256).await.unwrap());
    ledger
        .lock()
        .unwrap()
        .exhaust_admit
        .insert(("new".into(), 512), 1);
    let lease = supervisor.lease(&wb, "new", 512).await.unwrap();
    let data = ledger.lock().unwrap();
    assert_eq!(data.admit_attempts[&("new".into(), 512)], 2);
    assert_eq!(
        data.events
            .iter()
            .filter(|event| event.starts_with("evict "))
            .cloned()
            .collect::<Vec<_>>(),
        vec!["evict old 128"]
    );
    assert_eq!(data.connects["a"], 1);
    assert_eq!(data.connects["b"], 1);
    assert_eq!(supervisor.stats().restarts, 0);
    assert!(data.max_per_model <= 4 && data.max_total <= 8);
    drop(data);
    drop(lease);
}

#[tokio::test(start_paused = true)]
async fn exit_confirmation_timeout_retains_reservations_and_never_spawns_replacement() {
    let ledger = SharedLedger::default();
    ledger.lock().unwrap().exit_gate = Some((Arc::new(Notify::new()), Arc::new(Notify::new())));
    let mut channel = mock_channel("worker", &ledger).await;
    Arc::get_mut(&mut channel).unwrap().0.owner_exit_timeout = Duration::from_millis(20);
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let supervisor = budget_supervisor(4, Duration::from_millis(20));
    let held = supervisor.lease(&worker, "model", 128).await.unwrap();
    assert!(!tokio::time::timeout(
        Duration::from_millis(200),
        recover_worker(&supervisor.inner, &worker)
    )
    .await
    .expect("unconfirmed exit must produce a bounded failure"));
    assert!(channel.exit_unconfirmed.load(Ordering::Relaxed));
    assert_eq!(supervisor.inner.lock().reserved_executables(), 4);
    assert_eq!(ledger.lock().unwrap().connects["worker"], 1);
    assert!(supervisor.lease(&worker, "model", 256).await.is_err());
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn unconfirmed_exit_keeps_worker_closed_and_budget_charged() {
    let ledger = SharedLedger::default();
    ledger.lock().unwrap().fail_confirm_exit = true;
    let channel = mock_channel("worker", &ledger).await;
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let supervisor = budget_supervisor(8, Duration::from_millis(20));
    let held = supervisor.lease(&worker, "model", 128).await.unwrap();
    assert!(!recover_worker(&supervisor.inner, &worker).await);
    assert!(channel.exit_unconfirmed.load(Ordering::Relaxed));
    assert!(supervisor.inner.lock().recovering.contains("worker"));
    assert_eq!(supervisor.inner.lock().reserved_executables(), 4);
    assert_eq!(ledger.lock().unwrap().connects["worker"], 1);
    drop(held);
}

async fn unacknowledged_shape_operation(execute_eviction: bool) {
    let ledger = SharedLedger::default();
    let started = Arc::new(Notify::new());
    let confirm = Arc::new(Notify::new());
    ledger.lock().unwrap().exit_gate = Some((started.clone(), confirm.clone()));
    let mut channel = mock_channel("worker", &ledger).await;
    Arc::get_mut(&mut channel).unwrap().0.shape_rpc_timeout = Duration::from_millis(20);
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let supervisor = budget_supervisor(4, Duration::from_secs(3));
    let shape = if execute_eviction {
        drop(supervisor.lease(&worker, "model", 128).await.unwrap());
        ledger
            .lock()
            .unwrap()
            .no_reply_evict
            .insert(("model".into(), 128));
        256
    } else {
        ledger
            .lock()
            .unwrap()
            .no_reply_admit
            .insert(("model".into(), 128));
        128
    };
    let waiting_supervisor = supervisor.clone();
    let waiting_worker = worker.clone();
    let task = tokio::spawn(async move {
        waiting_supervisor
            .lease(&waiting_worker, "model", shape)
            .await
    });
    tokio::time::timeout(Duration::from_millis(200), started.notified())
        .await
        .expect("unacknowledged shape RPC must time out and request owner exit confirmation");
    assert!(channel.faulted.load(Ordering::Relaxed));
    assert_eq!(
        supervisor.inner.lock().reserved_executables(),
        4,
        "timeout alone must not refund capacity"
    );
    assert_eq!(ledger.lock().unwrap().connects["worker"], 1);
    confirm.notify_one();
    let result = task.await.unwrap();
    if execute_eviction {
        drop(result.expect("confirmed eviction recovery may resume the waiting admission"));
    } else {
        assert!(result.is_err());
    }
    // The failed request is answered at once; the worker's recovery
    // finishes on the scheduler.
    until(|| supervisor.stats().restarts == 1).await;
    drop(supervisor.lease(&worker, "model", shape).await.unwrap());
}

#[tokio::test]
async fn unacknowledged_admission_times_out_without_refunding_before_exit() {
    unacknowledged_shape_operation(false).await;
}
#[tokio::test]
async fn unacknowledged_eviction_times_out_without_refunding_before_exit() {
    unacknowledged_shape_operation(true).await;
}

#[tokio::test]
async fn cancelled_exchange_faults_channel_before_a_later_request_reads_stale_reply() {
    let ledger = SharedLedger::default();
    let channel = mock_channel("worker", &ledger).await;
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    ledger.lock().unwrap().evict_gate = Some((started.clone(), release.clone()));
    let cancelling = channel.clone();
    let task = tokio::spawn(async move { cancelling.evict_shape("model", 128).await });
    started.notified().await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    release.notify_one();
    let response = channel
        .exchange(
            &WorkerRequest::Ping {
                req_id: "later".into(),
            },
            None,
        )
        .await;
    assert!(response.is_err(),"cancelled exchange must fault the stream instead of returning the abandoned eviction response to Ping");
    assert!(channel.faulted.load(Ordering::Relaxed));
    channel.restart().await.unwrap();
    assert!(channel
        .exchange(
            &WorkerRequest::Ping {
                req_id: "fresh".into()
            },
            None
        )
        .await
        .is_ok());
}

#[tokio::test]
async fn queued_eviction_from_old_owner_is_refused_after_restart() {
    let ledger = SharedLedger::default();
    let channel = mock_channel("worker", &ledger).await;
    let old_generation = channel.generation();
    let guard = channel.stream.lock().await;
    let mut restart = channel.restart();
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
            restart.as_mut(),
            cx
        )))
        .await
        .is_pending()
    );
    let mut eviction = channel.evict_shape("model", 128);
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
            eviction.as_mut(),
            cx
        )))
        .await
        .is_pending()
    );
    drop(guard);
    restart.await.unwrap();
    assert_eq!(ledger.lock().unwrap().connects["worker"], 2);
    assert!(
        eviction.await.is_err(),
        "an eviction queued for the retired owner must not reach its replacement"
    );
    assert!(!ledger
        .lock()
        .unwrap()
        .events
        .iter()
        .any(|event| event.starts_with("evict")));
    let supervisor = budget_supervisor(8, Duration::from_secs(1));
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let held = supervisor.lease(&worker, "model", 128).await.unwrap();
    assert!(channel
        .evict_shape_at_generation(old_generation, "model", 128)
        .await
        .is_err());
    assert!(ledger
        .lock()
        .unwrap()
        .resident
        .contains(&("model".into(), 128)));
    assert_eq!(ledger.lock().unwrap().connects["worker"], 2);
    drop(held);
}

#[tokio::test]
async fn drain_timeout_forces_confirmed_exit_and_reopens_worker() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(8, Duration::from_millis(20));
    let held = supervisor.lease(&worker, "model", 128).await.unwrap();
    assert!(tokio::time::timeout(Duration::from_millis(200),recover_worker(&supervisor.inner,&worker)).await.unwrap(),"bounded drain timeout must escalate to confirmed owner exit, not permanently close a live worker");
    assert_eq!(supervisor.stats().restarts, 1);
    assert!(supervisor.inner.lock().recovering.is_empty());
    assert!(supervisor.inner.lock().slots.is_empty());
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
    drop(held);
}

#[tokio::test]
async fn failed_resource_victim_eviction_recovers_without_waiting_on_its_own_admission() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(8, Duration::from_secs(3));
    drop(supervisor.lease(&worker, "model", 128).await.unwrap());
    {
        let mut ledger = ledger.lock().unwrap();
        ledger.exhaust_admit.insert(("model".into(), 256), 1);
        ledger.fail_evict.insert(("model".into(), 128));
    }
    let refusal = tokio::time::timeout(
        Duration::from_millis(200),
        supervisor.lease(&worker, "model", 256),
    )
    .await
    .expect("recovery must not wait for the triggering admission's own slot");
    assert!(matches!(
        refusal,
        Err(AneResidencyError::ResourcesExhausted { .. })
    ));
    assert_eq!(supervisor.stats().restarts, 1);
    assert!(supervisor.inner.lock().recovering.is_empty());
    assert!(supervisor.inner.lock().slots.is_empty());
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
}

#[tokio::test]
async fn persistent_exhaustion_after_eviction_restarts_and_refuses_transiently() {
    let ledger = SharedLedger::default();
    let channel = mock_channel("worker", &ledger).await;
    let load = WorkerRequest::Load {
        req_id: "load".into(),
        artifact_path: "pinned.safetensors".into(),
        artifact_digest: "sha256:pinned".into(),
        format: "safetensors-package".into(),
        runtime_config: BTreeMap::from([("profile".into(), "pinned-worker-profile".into())]),
    };
    let (response, _) = channel.exchange(&load, None).await.unwrap();
    let WorkerResponse::Loaded { model_ref, .. } = response else {
        panic!("expected load");
    };
    let worker: Arc<dyn AneShapeWorker> = channel;
    let supervisor = budget_supervisor(100, Duration::from_secs(1));
    for rung in [128, 256] {
        drop(supervisor.lease(&worker, &model_ref, rung).await.unwrap());
    }
    ledger
        .lock()
        .unwrap()
        .exhaust_admit
        .insert((model_ref.clone(), 512), 2);
    let error = supervisor
        .lease(&worker, &model_ref, 512)
        .await
        .err()
        .unwrap();
    let refusal = error.to_engine_error(synapse_core::EngineErrorStage::Load);
    assert_eq!(refusal.retry_after_ms, Some(ANE_RESOURCES_RETRY_AFTER_MS));
    assert!(refusal.safe_to_retry_same_request);
    {
        let data = ledger.lock().unwrap();
        assert_eq!(data.admit_attempts[&(model_ref.clone(), 512)], 2);
        assert_eq!(
            data.events
                .iter()
                .filter(|event| event.starts_with("evict "))
                .count(),
            1
        );
        assert_eq!(data.connects["worker"], 2);
        assert_eq!(
            data.loads.len(),
            2,
            "persistent exhaustion must restore pinned models after confirmed owner exit"
        );
        assert!(data.resident.is_empty());
        assert!(supervisor.resident_shapes().is_empty());
        assert_eq!(supervisor.inner.lock().reserved_executables(), 0);
        assert_eq!(supervisor.stats().restarts, 1);
    }
    drop(supervisor.lease(&worker, &model_ref, 512).await.unwrap());
}

#[tokio::test]
async fn persistent_exhaustion_drains_existing_leases_before_restart() {
    let ledger = SharedLedger::default();
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &ledger).await;
    let supervisor = budget_supervisor(100, Duration::from_secs(2));
    let held = supervisor.lease(&worker, "model", 128).await.unwrap();
    drop(supervisor.lease(&worker, "model", 256).await.unwrap());
    ledger
        .lock()
        .unwrap()
        .exhaust_admit
        .insert(("model".into(), 512), 2);
    let task = tokio::spawn({
        let worker = worker.clone();
        let supervisor = supervisor.clone();
        async move { supervisor.lease(&worker, "model", 512).await }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if supervisor.inner.lock().recovering.contains("worker") {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        ledger.lock().unwrap().connects["worker"],
        1,
        "restart must not interrupt an existing lease"
    );
    assert_eq!(
        supervisor.inner.lock().reserved_executables(),
        8,
        "retain held and failed-admission reservations during recovery"
    );
    assert!(ledger
        .lock()
        .unwrap()
        .resident
        .contains(&("model".into(), 128)));
    assert_eq!(
        supervisor.inner.lock().slots[&ShapeKey {
            worker_id: worker.worker_id().to_owned(),
            model_ref: "model".into(),
            shape: 512,
            program: AneProgram::Single,
        }]
            .state,
        // The worker refused the retry outright: nothing is compiling,
        // but the reservation stays charged until recovery.
        SlotState::Rejected
    );
    drop(held);
    assert!(tokio::time::timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap()
        .is_err());
    // The refused request was answered at once; the restart follows
    // once the held lease drains.
    until(|| ledger.lock().unwrap().connects["worker"] == 2).await;
    until(|| supervisor.inner.lock().reserved_executables() == 0).await;
}

#[tokio::test]
async fn resource_exhaustion_never_evicts_a_leased_shape() {
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let channel = mock_channel("worker", &ledger).await;
    let worker: Arc<dyn AneShapeWorker> = channel;
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits::default());
    let protected = supervisor.lease(&worker, "model", 128).await.unwrap();
    ledger
        .lock()
        .unwrap()
        .exhaust_admit
        .insert(("model".into(), 512), 1);
    let error = match supervisor.lease(&worker, "model", 512).await {
        Err(error) => error,
        Ok(_) => panic!("leased-only lane should refuse instead of evicting"),
    };
    assert_eq!(
        error
            .to_engine_error(synapse_core::EngineErrorStage::Load)
            .retry_after_ms,
        Some(250)
    );
    let data = ledger.lock().unwrap();
    assert_eq!(data.admit_attempts[&("model".into(), 512)], 1);
    assert!(data.resident.contains(&("model".into(), 128)));
    assert!(!data.events.iter().any(|e| e.starts_with("evict ")));
    assert_eq!(supervisor.stats().restarts, 0);
    drop(data);
    drop(protected);
}

#[test]
fn typed_worker_resource_error_has_public_retry_delay() {
    let error = super::super::WorkerHostError::WorkerErr {
        code: ERR_ANE_RESOURCES_EXHAUSTED.into(),
        msg: "pressure".into(),
    };
    let mapped = error.to_engine_error(synapse_core::EngineErrorStage::Load);
    assert_eq!(mapped.retry_after_ms, Some(250));
    assert!(mapped.safe_to_retry_same_request);
    let other = super::super::WorkerHostError::WorkerErr {
        code: "compile_failed".into(),
        msg: "bad graph".into(),
    };
    assert_eq!(
        other
            .to_engine_error(synapse_core::EngineErrorStage::Load)
            .retry_after_ms,
        None
    );
}

async fn mock_channel(worker_id: &str, ledger: &SharedLedger) -> Channel {
    let connect_id = worker_id.to_string();
    let connect_ledger = ledger.clone();
    let connect: AneWorkerConnector<DuplexStream> = Box::new(move || {
        let worker_id = connect_id.clone();
        let ledger = connect_ledger.clone();
        Box::pin(async move {
            let (host, worker) = tokio::io::duplex(1 << 16);
            *ledger
                .lock()
                .unwrap()
                .connects
                .entry(worker_id)
                .or_default() += 1;
            let fail_exit = ledger.lock().unwrap().fail_confirm_exit;
            let exit_gate = ledger.lock().unwrap().exit_gate.clone();
            let task = tokio::spawn(serve_mock(worker, ledger));
            Ok(AneWorkerSession {
                pid: None,
                packed: None,
                stream: host,
                max_frame: None,
                confirm_exit: Box::pin(async move {
                    task.await.map_err(|error| {
                        AneResidencyError::Channel(format!("mock owner exit: {error}"))
                    })?;
                    if let Some((started, release)) = exit_gate {
                        started.notify_one();
                        release.notified().await;
                    }
                    if fail_exit {
                        Err(AneResidencyError::Channel(
                            "mock owner exit unconfirmed".into(),
                        ))
                    } else {
                        Ok(())
                    }
                }),
            })
        })
    });
    Arc::new(MockChannel(
        AneWorkerChannel::connect(worker_id, DEFAULT_MAX_FRAME_BYTES, connect)
            .await
            .unwrap(),
    ))
}

/// One embed request over sequences of `lengths` tokens, run rung by
/// rung. The mock answers each sequence with its rung, so the result
/// also shows that outputs come back in sequence order.
async fn embed(
    supervisor: AneResidencySupervisor,
    channel: Channel,
    model_ref: String,
    lengths: Vec<usize>,
    ledger: SharedLedger,
) -> Result<Vec<f32>, AneResidencyError> {
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    let lengths_ref = &lengths;
    supervisor
        .run_by_rung(&worker, &model_ref, &lengths, |rung, indices| {
            let channel = channel.clone();
            let ledger = ledger.clone();
            let model_ref = model_ref.clone();
            async move {
                let key = (model_ref.clone(), rung);
                *ledger
                    .lock()
                    .unwrap()
                    .in_flight
                    .entry(key.clone())
                    .or_default() += 1;
                // Keep the lease a little while so leases overlap
                // with other requests' admissions and evictions.
                tokio::time::sleep(Duration::from_millis(1)).await;
                let items: Vec<WorkerTokenItem> = indices
                    .iter()
                    .map(|index| WorkerTokenItem {
                        id: index.to_string(),
                        n_tokens: lengths_ref[*index],
                    })
                    .collect();
                let total: usize = items.iter().map(|item| item.n_tokens).sum();
                let request = WorkerRequest::EmbedBatch {
                    req_id: channel.next_req_id("embed"),
                    model_ref,
                    pooling: WorkerPooling::Cls,
                    normalize: true,
                    items,
                };
                let result = channel
                    .exchange(&request, Some(&encode_i32_frame(&vec![7; total])))
                    .await;
                *ledger.lock().unwrap().in_flight.get_mut(&key).unwrap() -= 1;
                match result? {
                    (WorkerResponse::Vectors { .. }, Some(raw)) => {
                        Ok(decode_f32_frame(&raw).unwrap())
                    }
                    (WorkerResponse::Err { code, msg, .. }, _) => {
                        Err(AneResidencyError::WorkerErr { code, msg })
                    }
                    (other, _) => Err(AneResidencyError::Channel(format!("{other:?}"))),
                }
            }
        })
        .await
}

fn expected_rungs(lengths: &[usize]) -> Vec<f32> {
    lengths
        .iter()
        .map(|length| ladder_rung(*length).unwrap() as f32)
        .collect()
}

#[test]
fn ladder_rung_is_the_smallest_shape_that_fits() {
    assert_eq!(ladder_rung(1), Some(128));
    assert_eq!(ladder_rung(128), Some(128));
    assert_eq!(ladder_rung(129), Some(256));
    assert_eq!(ladder_rung(8192), Some(8192));
    assert_eq!(ladder_rung(8193), None);
}

/// Every request is submitted at once: each of the 7 shapes for each
/// of 4 models, eight two-rung embeds (rungs 128 and 256) and one
/// rerank-sized pool spanning rungs 128, 512 and 2048.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eight_concurrent_two_rung_requests_complete_within_the_budget() {
    let ledger = SharedLedger::default();
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits::default());
    let models = ["gte-embed", "gte-rerank", "qwen-embed", "qwen-rerank"];
    let mut channels = HashMap::new();
    for model in models {
        channels.insert(
            model,
            mock_channel(&format!("worker-{model}"), &ledger).await,
        );
    }
    let mut requests: Vec<(&str, Vec<usize>)> = Vec::new();
    for model in models {
        for shape in ANE_SHAPE_LADDER {
            requests.push((model, vec![shape]));
        }
    }
    for _ in 0..8 {
        requests.push(("gte-embed", vec![100, 200, 90, 250]));
    }
    requests.push(("gte-rerank", vec![100, 400, 1500, 120, 2000]));
    let mut tasks = Vec::new();
    for (model, lengths) in requests {
        let task = tokio::spawn(embed(
            supervisor.clone(),
            channels[model].clone(),
            model.to_string(),
            lengths.clone(),
            ledger.clone(),
        ));
        tasks.push((task, lengths));
    }
    for (task, lengths) in tasks {
        let output = tokio::time::timeout(Duration::from_secs(60), task)
            .await
            .expect("no request waits forever")
            .unwrap()
            .expect("request completes");
        assert_eq!(output, expected_rungs(&lengths));
    }

    let ledger = ledger.lock().unwrap();
    assert_eq!(ledger.shape_not_admitted, 0);
    assert_eq!(ledger.leased_evicts, 0, "a leased shape was evicted");
    assert!(ledger.max_per_model <= ANE_RESIDENT_SHAPES_PER_MODEL);
    assert!(ledger.max_total <= ANE_RESIDENT_SHAPES_TOTAL);
    // The workload must actually press on the budget for the bounds
    // above to mean anything.
    assert_eq!(ledger.max_total, ANE_RESIDENT_SHAPES_TOTAL);
    assert!(ledger.events.iter().any(|event| event.starts_with("evict")));
    let stats = supervisor.stats();
    assert!(stats.max_resident_per_model <= ANE_RESIDENT_SHAPES_PER_MODEL);
    assert!(stats.max_resident_total <= ANE_RESIDENT_SHAPES_TOTAL);
    assert_eq!(stats.samples, stats.admitted + stats.evicted);
    assert_eq!(stats.restarts, 0);
}

#[tokio::test]
async fn waiters_are_served_fifo_and_only_the_lru_unleased_shape_is_evicted() {
    let ledger = SharedLedger::default();
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits {
        per_model: 8,
        total: 3,
    });
    let channel = mock_channel("worker-m", &ledger).await;
    let worker: Arc<dyn AneShapeWorker> = channel.clone();
    for shape in [128, 256, 512] {
        drop(supervisor.lease(&worker, "m", shape).await.unwrap());
    }
    // 128 is now the most recently used shape, and leased.
    let held = supervisor.lease(&worker, "m", 128).await.unwrap();
    assert_eq!(
        held.inventory().unwrap().executables[0].layers,
        vec![0, 1, 2, 3]
    );
    drop(supervisor.lease(&worker, "m", 1024).await.unwrap());
    assert_eq!(
        ledger.lock().unwrap().events.last().map(String::as_str),
        Some("admit m 1024")
    );
    assert!(ledger
        .lock()
        .unwrap()
        .events
        .contains(&"evict m 256".to_string()));
    assert!(!ledger
        .lock()
        .unwrap()
        .events
        .contains(&"evict m 128".to_string()));

    // Fill the budget with leased shapes, then queue three requests.
    let held_512 = supervisor.lease(&worker, "m", 512).await.unwrap();
    let held_1024 = supervisor.lease(&worker, "m", 1024).await.unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut waiters = Vec::new();
    for shape in [2048, 4096, 8192] {
        let supervisor = supervisor.clone();
        let worker = worker.clone();
        let order = order.clone();
        waiters.push(tokio::spawn(async move {
            let lease = supervisor.lease(&worker, "m", shape).await.unwrap();
            order.lock().unwrap().push(shape);
            drop(lease);
        }));
        // Let this request reach the queue before the next one.
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        order.lock().unwrap().is_empty(),
        "no slot is free while all are leased"
    );
    drop(held);
    drop(held_512);
    drop(held_1024);
    for waiter in waiters {
        waiter.await.unwrap();
    }
    assert_eq!(*order.lock().unwrap(), vec![2048, 4096, 8192]);
    assert_eq!(ledger.lock().unwrap().leased_evicts, 0);
}

#[tokio::test]
async fn err_ack_restarts_the_worker_drops_its_shapes_and_resumes_waiters() {
    let ledger = SharedLedger::default();
    let supervisor = AneResidencySupervisor::new(AneResidencyLimits {
        per_model: 4,
        total: 2,
    });
    let channel_a = mock_channel("worker-a", &ledger).await;
    let channel_b = mock_channel("worker-b", &ledger).await;
    let worker_a: Arc<dyn AneShapeWorker> = channel_a.clone();
    let worker_b: Arc<dyn AneShapeWorker> = channel_b.clone();
    drop(supervisor.lease(&worker_a, "a", 128).await.unwrap());
    let held_b = supervisor.lease(&worker_b, "b", 128).await.unwrap();
    {
        let mut ledger = ledger.lock().unwrap();
        ledger.fail_admit.insert(("a".to_string(), 256));
        ledger.admit_delay = Duration::from_millis(50);
    }

    let failing = {
        let supervisor = supervisor.clone();
        let worker_a = worker_a.clone();
        tokio::spawn(async move { supervisor.lease(&worker_a, "a", 256).await.map(drop) })
    };
    tokio::time::sleep(Duration::from_millis(10)).await;
    // Queued behind the failing admission with the budget full.
    let waiting = {
        let supervisor = supervisor.clone();
        let worker_b = worker_b.clone();
        tokio::spawn(async move { supervisor.lease(&worker_b, "b", 512).await.map(drop) })
    };

    let error = failing
        .await
        .unwrap()
        .expect_err("the injected ERR reaches the request");
    assert_eq!(error.code(), Some("compile_failed"));
    waiting
        .await
        .unwrap()
        .expect("the queued request resumes after the restart");

    assert_eq!(
        ledger.lock().unwrap().connects["worker-a"],
        2,
        "worker a restarted"
    );
    assert_eq!(ledger.lock().unwrap().connects["worker-b"], 1);
    let resident = supervisor.resident_shapes();
    assert!(
        !resident.contains_key("a"),
        "worker a's shapes are dropped: {resident:?}"
    );
    assert_eq!(resident["b"], vec![128, 512]);
    assert_eq!(supervisor.stats().restarts, 1);
    drop(held_b);
    // The restarted worker admits again.
    drop(supervisor.lease(&worker_a, "a", 256).await.unwrap());
}

#[cfg(unix)]
#[test]
fn second_holder_is_busy_until_the_holder_and_its_workers_exit() {
    const CHILD: &str = "SYNAPSE_ANE_LANE_LOCK_TEST_CHILD";
    const TEST: &str = "worker_host::ane_residency::tests::second_holder_is_busy_until_the_holder_and_its_workers_exit";
    if std::env::var_os(CHILD).is_none() {
        // A sibling test can fork with our locked description open. CLOEXEC
        // closes that copy only at exec, not when our worker is reaped.
        // Run the lifetime assertion without other test threads spawning.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains(&format!("test {TEST} ... ok")),
            "isolated lane-lock test did not pass: {}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let dir = std::env::temp_dir().join(format!(
        "synapse-ane-lock-{}-{}",
        std::process::id(),
        super::super::nonce_hex16()
    ));
    let path = dir.join("ane-direct.lock");
    let holder = AneDirectLaneLock::acquire(&path).unwrap();
    let mut worker = std::process::Command::new("sleep")
        .arg("30")
        .stdin(inheritable_lock_stdio(&holder.inheritable()).unwrap())
        .spawn()
        .unwrap();

    // Each acquire opens the file anew, so it contends exactly like a
    // second module process would.
    let busy = AneDirectLaneLock::acquire(&path).expect_err("holder is alive");
    assert_eq!(busy.code(), Some(ERR_ANE_LANE_BUSY));
    drop(holder);
    let busy = AneDirectLaneLock::acquire(&path).expect_err("its worker is alive");
    assert_eq!(busy.code(), Some(ERR_ANE_LANE_BUSY));
    worker.kill().unwrap();
    worker.wait().unwrap();
    let replacement = AneDirectLaneLock::acquire(&path)
        .expect("the lock is free once the holder and its workers exited");
    assert_eq!(replacement.path(), path.as_path());
    drop(replacement);
    let _ = std::fs::remove_dir_all(dir);
}
