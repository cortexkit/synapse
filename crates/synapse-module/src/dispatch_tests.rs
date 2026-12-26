#![cfg(test)]

use super::*;

/// Builds a bind whose scope is decoded from the daemon's wire JSON, so the
/// test also checks that the linked subc-protocol accepts a scope carrying
/// `flow_id` (protocols before 0.29 refuse that unknown field).
fn bind_with_scope(channel: u16, flow_id: Option<&str>) -> RouteBindRequest {
    let mut attributes = json!({"agent_id": "agent-1"});
    if let Some(flow_id) = flow_id {
        attributes["flow_id"] = json!(flow_id);
    }
    let stamp: subc_protocol::scope::ScopeStamp = serde_json::from_value(json!({
        "owner": {"kind": "reserved", "module_id": "prefrontal-core"},
        "ref": "head-1",
        "scope_epoch": 3,
        "kind": "worker",
        "attributes": attributes,
        "owner_authorized": true
    }))
    .expect("decode a scope stamp from wire JSON");
    RouteBindRequest::new(
        RouteHandle::detached(channel, 1),
        subc_protocol::RouteTarget::ManagementSurface {
            module_id: "synapse".into(),
        },
        subc_protocol::BindIdentity::new("synapse-test", "session-1"),
    )
    .with_scope(stamp)
}

pub(crate) fn refusal_code(outcome: Option<HandlerOutcome>) -> Option<String> {
    match outcome {
        Some(HandlerOutcome::Error { code, .. }) => Some(code),
        Some(_) => Some("non-error outcome".into()),
        None => None,
    }
}

#[tokio::test(start_paused = true)]
async fn acknowledging_cached_quarantine_notifies_findings_release() {
    let spec = stuck_model_spec();
    let id = spec.model_id.clone();
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), vec![spec]).unwrap();
    set_model_slot_state(
        &runtime,
        &id,
        ModelRuntimeState::Failed(WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            "worker is quarantined",
        )),
    );
    assert!(tokio::time::timeout(
        Duration::from_millis(1),
        runtime.findings_changed.notified()
    )
    .await
    .is_ok());
    // Its retry delay was right only when the load was refused. A fresh request
    // gets none and tries a new load, which knows the delay that is left.
    assert!(catalog_failed_load(&runtime, &id, true).is_none());
    assert!(tokio::time::timeout(
        Duration::from_millis(1),
        runtime.findings_changed.notified()
    )
    .await
    .is_ok());
    assert!(catalog_failed_load(&runtime, &id, true).is_none());
    assert!(tokio::time::timeout(
        Duration::from_millis(1),
        runtime.findings_changed.notified()
    )
    .await
    .is_err());
}

#[test]
fn flow_routes_serve_diagnostics_and_event_bodies_only() {
    let handler = SynapseHandler::new("synapse".into());
    let inner = &handler.inner;
    let flow = bind_with_scope(1, Some("flow-7"));
    let plain = bind_with_scope(2, None);
    inner.record_bind_scope(&flow);
    inner.record_bind_scope(&plain);

    let operations = management_operations();
    let manifest = manifest("synapse");
    assert_eq!(
        manifest.flow_operations,
        Some(vec!["diagnostics.findings".into(), "events_get".into()])
    );
    assert_eq!(
        manifest.capabilities.as_ref().unwrap().provides,
        vec![
            "flow-scopes/v1",
            "media-provider/v1",
            "local-embed-rerank/v1",
            "doctor/v1",
            "bind-no-project/v1"
        ]
    );
    manifest.validate_flow_operations().unwrap();
    assert!(operations
        .iter()
        .any(|op| op.name == "diagnostics.findings" && op.kind == ManagementOperationKind::Query));
    assert!(operations
        .iter()
        .any(|op| op.name == "events_get" && op.kind == ManagementOperationKind::Query));
    assert_eq!(
        manifest.events,
        Some(vec![
            subc_protocol::manifest::EventDeclaration::new("findings_changed", 1)
                .with_headers(vec!["event_key".into()])
                .with_summary(Some(
                    "the result of the Local AI Engine's own check changes".into()
                )),
            subc_protocol::manifest::EventDeclaration::new("models_changed", 1)
                .with_headers(vec!["event_key".into()])
                .with_summary(Some(
                    "a model of the Local AI Engine was installed, removed or checked".into()
                )),
        ])
    );
    assert!(operations.iter().any(|op| op.name == "embed.query"));
    for op in &operations {
        let on_flow = refusal_code(inner.flow_refusal(&flow.handle, &op.name));
        if matches!(op.name.as_str(), "diagnostics.findings" | "events_get") {
            assert_eq!(
                on_flow, None,
                "diagnosis and event bodies must be served to a flow"
            );
        } else {
            assert_eq!(
                on_flow.as_deref(),
                Some("flow_scope_refused"),
                "{} must be refused on a flow route, even if it is a query",
                op.name
            );
        }
        assert_eq!(
            refusal_code(inner.flow_refusal(&plain.handle, &op.name)),
            None,
            "{} on a route without flow_id must be unaffected",
            op.name
        );
    }
    // Undeclared names, including the short decode aliases dispatch also
    // accepts, are refused on a flow route rather than served by default.
    for undeclared in ["decode", "admit_session", "no.such.method"] {
        assert_eq!(
            refusal_code(inner.flow_refusal(&flow.handle, undeclared)).as_deref(),
            Some("flow_scope_refused"),
            "{undeclared}"
        );
    }
    let mut head = bind_with_scope(3, None);
    head.scope.as_mut().unwrap().kind = subc_protocol::scope::ScopeKind::Head;
    let mut unauthorized_flow = bind_with_scope(4, Some("flow-8"));
    unauthorized_flow.scope.as_mut().unwrap().owner_authorized = false;
    inner.record_bind_scope(&head);
    inner.record_bind_scope(&unauthorized_flow);
    let routes = inner.diagnostics_routes.lock().unwrap();
    assert_eq!(routes.get(&flow.handle), Some(&true));
    assert_eq!(
        routes.get(&plain.handle),
        Some(&false),
        "bare workers cannot read diagnostics"
    );
    assert_eq!(routes.get(&head.handle), Some(&true));
    assert_eq!(routes.get(&unauthorized_flow.handle), Some(&false));
}

#[tokio::test]
async fn authorized_flow_can_fetch_committed_findings_body() {
    let (root, descriptor) = test_storage_descriptor("flow-events-get");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    store
        .record_findings_digest("stale", "error", 1700000000000)
        .unwrap();
    let key: String = store
        .sqlite()
        .with_conn(|c| c.query_row("SELECT event_id FROM event_outbox", [], |r| r.get(0)))
        .unwrap();
    let profile = test_machine_profile("test-os");
    store.observe_profile(&profile, 1, 1).unwrap();
    let state = test_module_state(store.clone(), profile);
    let handler = SynapseHandler::new("synapse".into());
    assert!(handler.inner.state.set(state.clone()).is_ok());
    let route = bind_with_scope(5, Some("findings-flow"));
    handler.on_bind(&route).await;
    assert!(handler
        .inner
        .flow_refusal(&route.handle, "events_get")
        .is_none());
    assert_eq!(
        handler
            .inner
            .diagnostics_routes
            .lock()
            .unwrap()
            .get(&route.handle),
        Some(&true)
    );
    let response = response_result(
        dispatch_request(
            state.clone(),
            MethodEnvelope {
                method: "events_get".into(),
                params: json!({"event_key":key,"event_name":"findings_changed","version":1}),
            },
        )
        .await,
        "events_get",
    );
    let body: Value = serde_json::from_str(response["body"].as_str().unwrap()).unwrap();
    assert_eq!(body["event_id"], key);
    assert_eq!(body["worst_severity"], "error");
    drop(handler);
    drop(state);
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_flow_refusal_names_the_method_and_the_flow() {
    let handler = SynapseHandler::new("synapse".into());
    let flow = bind_with_scope(3, Some("flow-9"));
    handler.inner.record_bind_scope(&flow);
    match handler.inner.flow_refusal(&flow.handle, "model.unload") {
        Some(HandlerOutcome::Error { code, message }) => {
            assert_eq!(code, "flow_scope_refused");
            assert!(message.contains("model.unload"), "{message}");
            assert!(message.contains("flow-9"), "{message}");
        }
        _ => panic!("model.unload on a flow route must be refused"),
    }
    // A rebind of the same handle without flow_id clears the record.
    handler.inner.record_bind_scope(&bind_with_scope(3, None));
    assert!(handler
        .inner
        .flow_refusal(&flow.handle, "model.unload")
        .is_none());
}

#[test]
fn wire_contract_documents_every_management_operation() {
    const CONTRACT: &str = include_str!("../../../docs/wire-contract-v1.md");
    // The contract lists the registry as one backticked paragraph that
    // starts with this sentence. Normalise CRLF so a Windows checkout
    // still ends the paragraph at the blank line.
    let contract = CONTRACT.replace("\r\n", "\n");
    let documented = contract
        .split("The management registry in this snapshot is ")
        .nth(1)
        .expect("wire contract keeps its management registry inventory")
        .split("\n\n")
        .next()
        .unwrap()
        .split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    let registered = management_operations()
        .into_iter()
        .map(|operation| operation.name)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        registered, documented,
        "the registered management operations and the wire contract's inventory differ"
    );
}

#[test]
fn manifest_provenance_declares_only_facts_this_binary_knows() {
    // Print the compiled inputs so a reader of the test log sees the
    // artifact's stamp rather than the checkout's current git status.
    println!(
        "SYNAPSE_BUILD_REV={}; SYNAPSE_BUILD_TREE={}",
        option_env!("SYNAPSE_BUILD_REV").unwrap_or("absent"),
        option_env!("SYNAPSE_BUILD_TREE").unwrap_or("absent")
    );
    let provenance = manifest("synapse")
        .provenance
        .expect("an SDK module always has at least one honest provenance fact");

    // The referent is the linked subc-protocol crate -- the fleet's shared
    // wire vocabulary -- never synapse's own version, which would be a
    // real number from the wrong numbering space and would read as correct
    // to any check that inspects shape rather than meaning.
    assert_eq!(
        provenance.wire_crate_version.as_deref(),
        Some(subc_client_rs::SUBC_PROTOCOL_CRATE_VERSION),
        "wire_crate_version must name the linked SDK crate"
    );

    // The commit is declared only for a clean tree; a dirty tree or a
    // build without git declares it absent, with the reason. A sentinel
    // string like "unknown" would be a well-formed lie.
    match build_git_sha_source() {
        BuildGitShaSource::Git {
            revision,
            tree_state: GitTreeState::Clean,
        } => {
            assert_eq!(provenance.build_git_sha.as_deref(), Some(revision));
            assert_eq!(provenance.build_git_sha_absence_reason, None);
        }
        BuildGitShaSource::Git { .. } => {
            assert_eq!(provenance.build_git_sha, None);
            assert_eq!(
                provenance.build_git_sha_absence_reason,
                Some(subc_protocol::manifest::BuildGitShaAbsenceReason::DeclinedDirty)
            );
        }
        _ => {
            assert_eq!(provenance.build_git_sha, None);
            assert!(provenance.build_git_sha_absence_reason.is_some());
        }
    }
    assert_eq!(provenance.build_lock_digest, None);

    // Deliberately NOT asserting the number itself: restating a derived
    // value here would make this test agree with the code by construction
    // and pass whatever the migration list said. Shape and presence are
    // what this can check honestly; the derivation is what keeps the value
    // true.
    let schema_version = provenance
        .store_schema_version
        .as_deref()
        .expect("a module with a migration list can state its newest migration");
    assert!(
        schema_version
            .parse::<u32>()
            .is_ok_and(|version| version > 0),
        "store_schema_version must be a real migration number, got {schema_version:?}"
    );

    provenance
        .validate()
        .expect("declared provenance must satisfy the wire contract");
}
