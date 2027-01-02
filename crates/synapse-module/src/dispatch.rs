use super::*;

pub(crate) async fn dispatch_request(
    state: Arc<ModuleState>,
    request: MethodEnvelope,
) -> HandlerOutcome {
    // Diagnostics, pauses and maintenance must not start probes of their own.
    if ["models.", "embed.", "rerank.", "microllm."]
        .iter()
        .any(|family| request.method.starts_with(family))
    {
        backend_availability::look_again(&state);
    }
    match request.method.as_str() {
        "diagnostics.findings" => diagnostics_findings::handle(&state, request.params),
        "lanes.pause" => lane_pause::pause(state, request.params).await,
        "lanes.resume" => lane_pause::resume(state).await,
        "lanes.status" => result_outcome(lane_pause::status(&state.runtime)),
        "models.catalog" => models_catalog(state, request.params).await,
        "models.download" => models_download(state, request.params).await,
        "models.download.cancel" => models_download_cancel(state, request.params).await,
        "models.remove" => models_remove(state, request.params).await,
        "models.list" => models_list_with_params(&state, request.params),
        "page.read" => page_read::handle(state, request.params).await,
        "page.layout" => page_read::handle_layout(state, request.params).await,
        "events_get" => event_outbox::events_get(&state, request.params),
        "certify.observations" => certify_observations::handle(state, request.params).await,
        "embed.query" => embed_query(state, request.params).await,
        "embed.batch" => embed_batch(state, request.params).await,
        "embed.result" => embed_result(state, request.params).await,
        "rerank.score" => rerank_score(state, request.params).await,
        "microllm.oneshot" => microllm_oneshot(state, request.params).await,
        "model.unload" => model_unload(state, request.params).await,
        "cache.gc" => cache_gc(state, request.params).await,
        "admission.status" => admission_status(state).await,
        "model.status" => model_status(state, request.params).await,
        other => channel_error(
            "unknown_method",
            format!("unknown method '{other}' for synapse management surface"),
        ),
    }
}

pub(crate) fn error_payload(state: &ModuleState, error: WireOperationError) -> Value {
    json!({
        "module_generation": state.module_generation,
        "error": error,
    })
}

pub(crate) fn result_outcome(result: impl Serialize) -> HandlerOutcome {
    #[derive(Serialize)]
    struct Reply<T> {
        result: T,
    }
    match serde_json::to_vec(&Reply { result }) {
        Ok(body) => HandlerOutcome::Response(body),
        Err(error) => channel_error("encode_failed", error.to_string()),
    }
}

pub(crate) fn channel_error(code: impl Into<String>, message: impl Into<String>) -> HandlerOutcome {
    HandlerOutcome::Error {
        code: code.into(),
        message: message.into(),
    }
}

pub(crate) fn management_operations() -> Vec<ManagementOperation> {
    use ManagementOperationKind::{Mutate, Query};

    let op = |name: &str, kind| ManagementOperation {
        name: name.to_string(),
        kind,
        // Wire descriptions are deliberately unset: the operation names are the
        // documented surface, and the daemon treats the field as optional
        // discovery metadata.
        description: None,
    };

    vec![
        op("diagnostics.findings", Query),
        op("events_get", Query),
        op("certify.observations", Query),
        op("certify.transcribe_observation", Query),
        op("certify.transcribe_measurements", Query),
        op("certify.transcribe_observe_rerun", Mutate),
        op("role.describe", Query),
        op("media.submit", Mutate),
        op("media.prepare", Query),
        op("media.status", Query),
        op("media.result", Query),
        op("media.cancel", Mutate),
        op("media.upload_begin", Mutate),
        op("media.upload_append", Mutate),
        op("media.upload_status", Query),
        op("media.upload_commit", Mutate),
        op("media.read", Query),
        op("lanes.pause", Mutate),
        op("lanes.resume", Mutate),
        op("lanes.status", Query),
        op("embed.query", Query),
        op("embed.batch", Query),
        op("embed.result", Query),
        op("rerank.score", Query),
        op("microllm.oneshot", Query),
        op("model.status", Query),
        op("model.unload", Mutate),
        op("models.list", Query),
        op("models.catalog", Query),
        op("page.read", Query),
        op("page.layout", Query),
        op("models.download", Mutate),
        op("models.download.cancel", Mutate),
        op("models.remove", Mutate),
        op("cache.gc", Mutate),
        op("admission.status", Query),
    ]
}

const DISPLAY_NAME: &str = "Local AI Engine";

pub(crate) fn manifest(module_id: &str) -> ModuleManifest {
    // ModuleManifest went #[non_exhaustive] in subc-protocol 0.15 so additive
    // wire fields stop breaking every constructor; the builder is the one
    // sanctioned construction path. Every deliberate claim below keeps its
    // reasoning from the literal-construction era.
    //
    // Trust tier and bindings are left undeclared: subc-protocol 0.19 made
    // them optional because the daemon reads neither on any production path,
    // and a declaration nothing consumes only drifts from the truth unnoticed.
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), Vec::new()).ok();
    let media = media_jobs::declaration(runtime.as_ref());
    ModuleManifest::builder(module_id, env!("CARGO_PKG_VERSION"))
        // The plain name people see in the apps and in `ck`, instead of the id.
        .display_name(Some(DISPLAY_NAME.to_string()))
        .expect("the display name is valid manifest text")
        .module_name(Some("Synapse".into()))
        .expect("the module name is valid manifest text")
        // A Lucide icon name; the desktop draws it beside the module in Settings.
        .icon("cpu")
        .expect("the icon is a valid Lucide name")
        // Synapse runs only code that it ships; models are data. Without this
        // statement the daemon doesn't recognise a release as CortexKit's own.
        .hosts_third_party_code(false)
        .role_declarations(BTreeMap::from([(
            "media-provider/v1".into(),
            media.as_object().expect("media declaration").clone(),
        )]))
        .protocol_ver(PROTOCOL_VERSION)
        .provides(vec![ProviderRole::ManagementSurface {
            operations: management_operations(),
            config_schema: settings::schema().normalized().clone(),
            observability: Vec::new(),
            identity_scope: vec![IdentityScope::Project, IdentityScope::Session],
            // A deliberate claim, not the enum default: synapse accepts
            // concurrent calls (machine-wide admission exists precisely to
            // absorb many clients at once) and owns all execution ordering
            // internally via the admission semaphore and the fair-share
            // scheduler. Serial would break concurrent embed traffic;
            // StatelessParallel would discard per-channel FIFO, which job
            // paging relies on.
            concurrency: Concurrency::ModuleManaged,
        }])
        // Unattended flows may read diagnoses, never infer or change serving state.
        // Bind handling uses the principal and daemon-stamped scope, not project identity.
        // `local-embed-rerank/v1` tells other modules' settings (via `x-ck-requires`)
        // that this computer runs the local engine for embedding and reranking.
        // Whether a model is installed is a runtime fact: read `models.list`.
        .capabilities(Some(subc_protocol::manifest::CapabilityDeclarations {
            provides: vec![
                "flow-scopes/v1".to_string(),
                "media-provider/v1".to_string(),
                "local-embed-rerank/v1".to_string(),
                "doctor/v1".to_string(),
                subc_protocol::scope::BIND_NO_PROJECT_CAPABILITY.to_string(),
            ],
            requires: Vec::new(),
            must_never_reach: Vec::new(),
        }))
        .flow_operations(Some(vec![
            "diagnostics.findings".to_string(),
            "events_get".to_string(),
        ]))
        // Apps read it after "When ".
        .events(Some(vec![
            subc_protocol::manifest::EventDeclaration::new("findings_changed", 1)
                .with_headers(vec!["event_key".to_string()])
                .with_summary(Some(
                    "the result of the Local AI Engine's own check changes".into(),
                )),
            subc_protocol::manifest::EventDeclaration::new("models_changed", 1)
                .with_headers(vec!["event_key".to_string()])
                .with_summary(Some(
                    "a model of the Local AI Engine was installed, removed or checked".into(),
                )),
        ]))
        // Examined and none declarable (Some([]) is the wire form of that claim;
        // None would mean the vocabulary is un-adopted): synapse mutates nothing
        // outside its own store and models directory, and observation-anchored
        // signals would claim watch points we do not maintain.
        .self_signals(Some(Vec::new()))
        // Declare the provenance facts this build actually has: the linked
        // subc-protocol crate version, the commit when the source tree was
        // clean (omitted with a reason when it was dirty or git was
        // unavailable), and the newest store migration this binary carries,
        // which a daemon can compare with the store's version to spot a stale
        // binary.
        .provenance(Some(declared_provenance()))
        .build()
}

/// Serialize the manifest with this binary's source revision, if available.
/// This lets placement check the build without connecting to the daemon.
pub fn manifest_json() -> String {
    serde_json::to_string(&manifest("synapse")).expect("the SDK module manifest is serializable")
}

/// Where this build's commit came from, as embedded by `build.rs`.
pub(crate) fn build_git_sha_source() -> BuildGitShaSource<'static> {
    match (
        option_env!("SYNAPSE_BUILD_REV"),
        option_env!("SYNAPSE_BUILD_TREE"),
    ) {
        (Some(revision), Some(tree)) => BuildGitShaSource::Git {
            revision,
            tree_state: if tree == "clean" {
                GitTreeState::Clean
            } else {
                GitTreeState::Dirty
            },
        },
        _ => BuildGitShaSource::NoGitDir,
    }
}

fn declared_provenance() -> subc_protocol::manifest::ManifestProvenance {
    build_provenance_from_source(
        build_git_sha_source(),
        None,
        Some(&store::newest_schema_version().to_string()),
    )
    // The only inputs the helper validates are the commit, which build.rs
    // emits as a full 40-character hex string, and the Cargo.lock digest, which
    // is passed as absent. A validation failure here would mean build.rs
    // emitted something malformed, not a runtime condition.
    .expect("build.rs emits a canonical commit, so provenance form validation passes")
}
