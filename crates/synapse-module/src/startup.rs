use super::*;

const SYNAPSE_OS_BUILD_OVERRIDE_ENV: &str = "SYNAPSE_OS_BUILD_OVERRIDE";

pub(crate) const SYNAPSE_SINGLETON_LEASE_SCOPE: &str = "singleton";

pub(crate) struct SynapseSingletonLease {
    _handle: Box<dyn LeaseHandle>,
}

/// This process's hold on "only one synapse module per machine".
#[derive(Default)]
pub(crate) enum Singleton {
    /// Not a served module process: tests build handlers without the lease.
    #[default]
    NotNeeded,
    /// Taking the lease failed for another reason than a live holder.
    Wanted,
    Held(#[allow(dead_code)] SynapseSingletonLease),
}

/// Restore the owner-approved trust set from an Engram scratch database.
///
/// An explicit directory supports isolated drills. Production callers omit it
/// so the target is resolved by the same storage path function used when a
/// daemon acknowledgment does not provide a descriptor at module boot.
pub fn restore_import(
    capture_path: &Path,
    store_directory: Option<&Path>,
) -> Result<RestoreImportReport, ModuleError> {
    let descriptor = match store_directory {
        Some(directory) => StorageDescriptor {
            module_id: DEFAULT_MODULE_ID.to_string(),
            storage_namespace: "default".to_string(),
            isolation: Isolation::Module,
            backend: StorageBackend::Sqlite {
                path: directory.join("store.db").to_string_lossy().into_owned(),
            },
        },
        None => resolve_storage_descriptor(&None, DEFAULT_MODULE_ID)?,
    };
    SynapseStore::restore_from_capture(&descriptor, capture_path).map_err(ModuleError::Store)
}

pub async fn run_from_env() -> Result<(), ModuleError> {
    // This is the process's first read of the launch nonce, and it happens
    // before anything is spawned: the SDK reads the nonce pipe the daemon left
    // on descriptor 3 once, closes it and caches the value, so no worker this
    // module starts later can inherit the pipe. HELLO reuses the cached value.
    let module_id =
        module_id_from_environment(|key| env::var_os(key), LaunchNonceState::from_sdk())?;
    // Under supervision the daemon injects SUBC_MODULE_ID plus the retention
    // knobs (CK_LOG_MAX_AGE_DAYS, CK_LOG_ALARM_SEGMENT_MB) from its `log` config
    // block, and from_env reads all of them. Outside supervision it refuses for a
    // missing SUBC_MODULE_ID, while module_id_from_environment above deliberately
    // falls back to the default id for local runs -- so taking from_env's answer
    // unconditionally would turn a supported unsupervised launch into a startup
    // panic. That one typed error is answered with the id already resolved here;
    // every other arm, and the knob reading itself, stays the crate's.
    let logger_config = match cortexkit_log::Config::from_env() {
        Ok(config) => config,
        Err(cortexkit_log::InitError::ModuleIdNotInEnvironment) => {
            cortexkit_log::Config::for_module(&module_id)
        }
        Err(error) => {
            return Err(ModuleError::Config(format!(
                "initialize fleet logger: {error}"
            )))
        }
    };
    let _logger = cortexkit_log::init(logger_config)
        .map_err(|error| ModuleError::Config(format!("initialize fleet logger: {error}")))?;
    if let Err(error) = write_startup_engram_catalog(&module_id) {
        tracing::warn!(
            target: "lifecycle",
            module = %module_id,
            error = %error,
            "failed to write Engram catalog; startup continues"
        );
    }
    let singleton = match acquire_synapse_singleton_lease(&module_id) {
        Ok(lease) => Singleton::Held(lease),
        Err(error @ ModuleError::SingletonHeld(_)) => return Err(error),
        // Taking the lease writes a few bytes, which a full disk refuses. The
        // start takes it before it touches anything, and says why it can't.
        Err(error) => {
            tracing::warn!(target: "lifecycle", module = %module_id, %error,
                "could not take the synapse singleton lease; the engine start tries again");
            Singleton::Wanted
        }
    };
    let connection_file = subc_connection_file_from_args()?;
    let handler = SynapseHandler::new(module_id.clone());
    *handler.inner.singleton.lock().expect("singleton lease") = singleton;
    // On the registration-channel launch path the SDK exits the process from
    // inside `on_connection_end` and never returns from `serve`, so the stop line
    // is written in that hook. This slot tells the code after `serve` whether the
    // hook already wrote it.
    let connection_end = Arc::clone(&handler.inner.connection_end);
    // One line when serving starts and one when it ends, so a restart that the
    // daemon or an operator caused can be read from this log alone. Without them
    // a module that restarts and serves nothing leaves no trace at all, and a
    // shutdown can't be told apart from a process that was killed outright:
    // only the second leaves no "stopped" line.
    let started = std::time::Instant::now();
    tracing::info!(
        target: "lifecycle",
        module = %module_id,
        pid = std::process::id(),
        version = env!("CARGO_PKG_VERSION"),
        "synapse started"
    );
    let outcome =
        match subc_client_rs::serve_from_env_with_handle(manifest(&module_id), handler.clone())
            .await
        {
            Ok((handle, serving)) => {
                handler
                    .serve_with_settings(handle, serving, connection_file)
                    .await
            }
            Err(error) => Err(ModuleError::Serve(error)),
        };
    let uptime_s = started.elapsed().as_secs();
    match &outcome {
        // `reason` tells a planned stop (`goodbye`) from a daemon that vanished
        // (`eof`, `reset`) and from this module closing the connection itself
        // (`closed`), which the bare stop line could not. On the error arm the
        // SDK reports no reason; the error itself says why.
        // The hook already logged the stop; only a return without one is logged here.
        Ok(()) if connection_end.get().is_some() => {}
        Ok(()) => tracing::info!(
            target: "lifecycle",
            module = %module_id,
            uptime_s,
            reason = connection_end_reason(None),
            "synapse stopped: serve loop returned"
        ),
        Err(error) => tracing::warn!(
            target: "lifecycle",
            module = %module_id,
            uptime_s,
            error = %error,
            "synapse stopped: serve loop failed"
        ),
    }
    outcome
}

/// The name the `synapse stopped` line gives for how the daemon connection
/// ended. `unknown` only if the SDK returned without reporting an end, which
/// it does not do on a clean return.
pub(crate) fn connection_end_reason(end: Option<ConnectionEnd>) -> &'static str {
    end.map_or("unknown", ConnectionEnd::as_str)
}

/// What this process's launch nonce says about how it was started. The daemon
/// gives a nonce to every module it spawns, so its presence is what marks a
/// supervised launch; a local development run has none.
#[derive(Debug)]
pub(crate) enum LaunchNonceState {
    /// No nonce anywhere: an unsupervised local run.
    Absent,
    /// A nonce was read, from the descriptor or from the environment copy.
    Present,
    /// The daemon named a nonce descriptor that could not be read. The launch
    /// was still meant to be supervised, so it is treated like `Present`.
    Unreadable(String),
}

impl LaunchNonceState {
    /// Reads the nonce through the SDK's single reader. It takes descriptor 3
    /// when the daemon handed the nonce over that way and falls back to the
    /// `SUBC_LAUNCH_NONCE` environment copy otherwise (always, on Windows,
    /// where the daemon has no descriptor handoff). A second reader here would
    /// be wrong, not just redundant: the first read closes the descriptor, and
    /// a later independent read could take whatever reuses that number.
    fn from_sdk() -> Self {
        match subc_client_rs::launch_nonce() {
            Ok(Some(_)) => Self::Present,
            Ok(None) => Self::Absent,
            Err(error) => Self::Unreadable(error.to_string()),
        }
    }
}

pub(crate) fn module_id_from_environment(
    mut env_var: impl FnMut(&str) -> Option<OsString>,
    launch_nonce: LaunchNonceState,
) -> Result<String, ModuleError> {
    let module_id = env_var(SUBC_MODULE_ID_ENV)
        .and_then(|value| value.into_string().ok())
        .filter(|value| !value.trim().is_empty());
    if let Some(module_id) = module_id {
        return Ok(module_id);
    }
    // Under supervision, falling back to DEFAULT_MODULE_ID (even though it is
    // currently the true id) would make a missing daemon-supplied identity look valid.
    // The launch nonce distinguishes supervised launches from local development.
    match launch_nonce {
        LaunchNonceState::Absent => Ok(DEFAULT_MODULE_ID.to_string()),
        LaunchNonceState::Present => Err(ModuleError::Config(format!(
            "{SUBC_MODULE_ID_ENV} is required when a launch nonce is present"
        ))),
        LaunchNonceState::Unreadable(error) => Err(ModuleError::Config(format!(
            "{SUBC_MODULE_ID_ENV} is required when a launch nonce is present \
             (the launch nonce descriptor could not be read: {error})"
        ))),
    }
}

fn subc_connection_file_from_args() -> Result<PathBuf, ModuleError> {
    let mut args = env::args_os().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--subc" {
            return args.next().map(PathBuf::from).ok_or_else(|| {
                ModuleError::Config("--subc requires a connection file path".to_string())
            });
        }
    }
    Err(ModuleError::Config(
        "missing required --subc connection file path".to_string(),
    ))
}

fn acquire_synapse_singleton_lease(module_id: &str) -> Result<SynapseSingletonLease, ModuleError> {
    let lease_root = synapse_lease_root()?;
    let store = FileLeaseStore::new(lease_root);
    let key = LeaseKey::new(module_id, "file", SYNAPSE_SINGLETON_LEASE_SCOPE);
    match store.acquire(&key) {
        Ok(handle) => Ok(SynapseSingletonLease { _handle: handle }),
        Err(cortexkit_lease::LeaseError::Held { .. }) => {
            let message = format!(
                "synapse singleton lease held: only one synapse module may run machine-wide \
                 (module={module_id}, scope={SYNAPSE_SINGLETON_LEASE_SCOPE})"
            );
            // A refused start comes from outside the daemon's own launch, so
            // name who started it: this process, its arguments and its parent.
            let (parent_pid, parent_command) = refused_start_parent();
            tracing::warn!(
                target: "admission",
                module = %module_id,
                scope = SYNAPSE_SINGLETON_LEASE_SCOPE,
                pid = std::process::id(),
                argv = ?env::args_os().collect::<Vec<_>>(),
                parent_pid = ?parent_pid,
                parent_command = ?parent_command,
                "synapse singleton lease held: only one synapse module may run machine-wide"
            );
            Err(ModuleError::SingletonHeld(message))
        }
        Err(cortexkit_lease::LeaseError::Io(error)) => {
            Err(ModuleError::Config(format!("singleton lease io: {error}")))
        }
    }
}

/// Best-effort parent pid and command line for the singleton refusal log.
/// Windows exposes no parent pid in std, so both are `None` there.
fn refused_start_parent() -> (Option<u32>, Option<String>) {
    #[cfg(unix)]
    {
        let parent = std::os::unix::process::parent_id();
        let command = synapse_core::without_launch_nonce(std::process::Command::new("ps"))
            .args(["-o", "command=", "-p", &parent.to_string()])
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string());
        (Some(parent), command)
    }
    #[cfg(not(unix))]
    {
        (None, None)
    }
}

fn synapse_lease_root() -> Result<PathBuf, ModuleError> {
    synapse_core::resolve_data_root_from_process(synapse_core::DataRoot::Lease)
        .map_err(|error| ModuleError::Config(error.to_string()))
}

#[derive(Debug, Error)]
pub enum ModuleError {
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("storage: {0}")]
    Store(#[from] SynapseStoreError),
    #[error("subc serve: {0}")]
    Serve(#[from] SubcModuleError),
    #[error("tokenization: {0}")]
    Tokenization(#[from] TokenizationError),
    #[error("model cache: {0}")]
    Cache(#[from] ModelCacheError),
    #[error("engine: {0}")]
    Engine(String),
    #[error("config: {0}")]
    Config(String),
    #[error("singleton: {0}")]
    SingletonHeld(String),
    /// A step of the engine's start failed. `reason` completes the sentence
    /// "The Local AI Engine can't start because ..." for people.
    #[error("{error}")]
    StartStep { reason: &'static str, error: String },
}

impl SynapseHandlerInner {
    /// Remembers whether a bound route's scope belongs to a flow. The stamp is
    /// fixed for the route's life, so recording it once at bind is enough.
    pub(crate) fn record_bind_scope(&self, req: &RouteBindRequest) {
        let diagnostics_allowed = req.scope.as_ref().is_none_or(|scope| {
            if scope.attributes.flow_id.is_some() {
                scope.owner_authorized
            } else {
                scope.kind == subc_protocol::scope::ScopeKind::Head
            }
        });
        if let Ok(mut routes) = self.diagnostics_routes.lock() {
            routes.insert(req.handle, diagnostics_allowed);
        }
        let flow_id = req
            .scope
            .as_ref()
            .and_then(|scope| scope.attributes.flow_id.clone());
        if let Ok(mut flows) = self.flow_routes.lock() {
            match flow_id {
                Some(flow_id) => {
                    flows.insert(req.handle, flow_id);
                }
                None => {
                    flows.remove(&req.handle);
                }
            }
        }
    }

    /// A flow acts for its owner without the owner present, so on a flow's
    /// route synapse serves only diagnostics and stored event bodies. Other
    /// queries can load models or run inference, so query classification alone is not a safe
    /// allowlist for unattended diagnosis.
    pub(crate) fn flow_refusal(&self, route: &RouteHandle, method: &str) -> Option<HandlerOutcome> {
        let flow_id = match self.flow_routes.lock() {
            Ok(flows) => flows.get(route).cloned()?,
            // A poisoned map can't say whether this route is a flow's, so
            // refuse rather than serve a mutation unchecked.
            Err(_) => "unknown".to_string(),
        };
        if matches!(method, "diagnostics.findings" | "events_get") {
            return None;
        }
        Some(channel_error(
            "flow_scope_refused",
            format!(
                "{method} is not available on a flow-scoped route (flow {flow_id}): \
                  flows may call only diagnostics.findings and events_get"
            ),
        ))
    }
}

impl SynapseHandler {
    pub(crate) fn new(module_id: String) -> Self {
        Self {
            inner: Arc::new(SynapseHandlerInner {
                module_id,
                state: OnceLock::new(),
                startup: engine_start::Startup::default(),
                singleton: Mutex::default(),
                #[cfg(feature = "test-support")]
                initialize_count: std::sync::atomic::AtomicUsize::new(0),
                media_principals: Mutex::new(HashMap::new()),
                flow_routes: Mutex::new(HashMap::new()),
                diagnostics_routes: Mutex::new(HashMap::new()),
                connection_end: Arc::new(OnceLock::new()),
                started: std::time::Instant::now(),
            }),
        }
    }

    pub(crate) fn state(&self) -> Option<Arc<ModuleState>> {
        self.inner.state.get().cloned()
    }

    /// Takes the machine-wide singleton lease if this process still needs it.
    pub(crate) fn hold_singleton(&self) -> Result<(), ModuleError> {
        let mut singleton = self.inner.singleton.lock().expect("singleton lease");
        if matches!(*singleton, Singleton::Wanted) {
            *singleton = Singleton::Held(acquire_synapse_singleton_lease(&self.inner.module_id)?);
        }
        Ok(())
    }

    pub(crate) fn initialize(
        &self,
        ack: &ModuleHelloAckBody,
        config: ModuleConfig,
    ) -> Result<Arc<ModuleState>, ModuleError> {
        #[cfg(feature = "test-support")]
        self.inner.initialize_count.fetch_add(1, Ordering::SeqCst);
        let descriptor = resolve_storage_descriptor(&ack.storage, &self.inner.module_id)?;
        let store = Arc::new(SynapseStore::open(&descriptor)?);
        let module_generation = store.next_module_generation()?;
        validate_hf_endpoint(&config.hf_endpoint).map_err(ModuleError::Config)?;
        let release_catalog = runtime_release_catalog()?;
        let model_cache = Arc::new(ModelCache::new(ModelCache::default_root()?));
        migrate_compiled_catalog_digests(&store, &model_cache)?;
        let catalog_models =
            sync_and_load_catalog_models(&store, &config, &release_catalog, &model_cache)?;
        // A machine-identity probe that cannot be established fails this start
        // rather than substituting a placeholder. A substituted value would
        // rotate the profile hash, fail every certified lane closed, and rotate
        // back on the next start that happens to succeed -- a silent,
        // self-reverting identity change with nothing in the record to explain
        // it. `engine_start` reports the failure and tries the start again.
        let collected = MachineProfile::collect(
            &SystemMachineProfileCollector,
            catalog_models
                .iter()
                .map(|model| model.engine_identity.clone()),
        )
        .map_err(|error| ModuleError::StartStep {
            reason: "the operating system didn't say in time what kind of computer this is",
            error: error.to_string(),
        })?;
        let machine_profile = machine_profile_with_overrides(collected);
        let (machine_profile_hash, revisioned_machine_profile_hash) =
            module_state_machine_profile_hashes(&machine_profile);
        let legacy_machine_profile_hash = machine_profile_hash.clone();
        let profile_activation =
            store.observe_profile(&machine_profile, now_ms(), module_generation)?;
        let profile_activation_epoch = profile_activation
            .state
            .profile_activation_epoch
            .ok_or_else(|| {
                ModuleError::Config("profile activation epoch is missing".to_string())
            })?;
        let runtime = Arc::new(RuntimeState::from_catalog(config, catalog_models)?);
        reconcile_startup_orphans(&store, module_generation, &runtime.admission_telemetry)?;
        let state = Arc::new(ModuleState {
            module_id: self.inner.module_id.clone(),
            store,
            module_generation,
            machine_profile,
            machine_profile_hash,
            legacy_machine_profile_hash,
            revisioned_machine_profile_hash,
            profile_activation_epoch,
            runtime,
            model_cache,
        });
        media_jobs::startup(&state)?;
        startup_catalog_runtime(&state)?;
        Ok(state)
    }
}

pub(crate) fn reconcile_startup_orphans(
    store: &SynapseStore,
    module_generation: u64,
    telemetry: &AdmissionTelemetry,
) -> Result<usize, SynapseStoreError> {
    let restart_error = WireOperationError::from_stable(
        StableError::module_restarted(),
        "module restarted before the durable job reached a terminal result",
    );
    let count = store.fail_prior_generation_incomplete_jobs(
        module_generation,
        &serde_json::to_value(&restart_error).expect("restart error serializes"),
        now_ms(),
    )?;
    if count > 0 {
        telemetry.record_jobs_inherited(count as u64);
        telemetry.record_jobs_failed(count as u64);
    }
    Ok(count)
}

impl RuntimeState {
    pub(crate) fn from_catalog(
        config: ModuleConfig,
        models: Vec<StoredModelConfig>,
    ) -> Result<Self, ModuleError> {
        validate_hf_endpoint(&config.hf_endpoint).map_err(ModuleError::Config)?;
        let release_catalog = runtime_release_catalog()?;
        let (runnable_backends, backend_reasons) = detected_catalog_backends(&config);
        let backend_floor_observed = catalog_floor_observations(&config, &runnable_backends);
        let hf_endpoint = config.hf_endpoint;
        let inline = config.inline;
        let jobs = config.jobs;
        let log = config.log;
        let microllm_max_tokens = config.microllm_max_tokens;
        let cache_max_bytes = config.cache_max_bytes;
        let scheduler = Arc::new(Mutex::new(InlineScheduler { in_flight_bytes: 0 }));
        let execution = Arc::new(Semaphore::new(inline.max_concurrent_workers.max(1)));
        let execution_stats = Arc::new(Mutex::new(InlineExecutionStats {
            waiters: 0,
            in_flight: 0,
            wait_samples_ms: VecDeque::new(),
        }));
        let catalog = models
            .into_iter()
            .map(|spec| {
                (
                    spec.model_id.clone(),
                    ModelSlot {
                        spec,
                        loaded: None,
                        state: ModelRuntimeState::Unloaded,
                        notify: Arc::new(Notify::new()),
                        last_cold_load_ms: None,
                    },
                )
            })
            .collect();
        Ok(Self {
            certify_observation: config.certify_observation,
            findings_changed: Arc::new(Notify::new()),
            findings_recompute: Mutex::new(()),
            media: media_jobs::Runtime::default(),
            ane_direct: config.ane_direct,
            hf_endpoint,
            release_catalog,
            certified_lanes: lane_certification::CertifiedLanes::for_os_arch(
                lane_certification::current_os_arch(),
            ),
            runnable_backends,
            backend_floor_observed,
            backend_reasons,
            catalog_locks: Mutex::new(BTreeMap::new()),
            serving_gates: Mutex::new(BTreeMap::new()),
            lane_execution_locks: Mutex::new(BTreeMap::new()),
            lane_checks: Mutex::new(BTreeMap::new()),
            validated_readiness: Mutex::new(ValidatedReadinessCache::default()),
            #[cfg(test)]
            profile_check_passes_for_test: Mutex::new(false),
            #[cfg(test)]
            resolver_ready_delay: Mutex::new(None),
            #[cfg(test)]
            lane_check_tasks: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            model_load_tasks: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            fast_path_gate: Mutex::new(None),
            download_locks: Mutex::new(BTreeMap::new()),
            download_bytes: Mutex::new(BTreeMap::new()),
            download_timing: catalog_fetch::Timing::from_env(),
            catalog_disk: Mutex::new(()),
            catalog_loads: Mutex::new(BTreeMap::new()),
            catalog_preparations: Mutex::new(BTreeMap::new()),
            self_check_holders: Mutex::new(BTreeMap::new()),
            catalog_jobs: Mutex::new(BTreeMap::new()),
            embed_digest_writers: Default::default(),
            inline,
            jobs,
            log,
            microllm_max_tokens,
            cache_max_bytes,
            scheduler,
            execution,
            execution_stats,
            ane_supervisor: Mutex::new(None),
            #[cfg(all(unix, not(test)))]
            ane_lane_lock_path: worker_host::ane_residency::AneDirectLaneLock::default_path(),
            #[cfg(all(test, unix))]
            ane_lane_lock_path: None,
            #[cfg(all(test, unix))]
            ane_lane_test_root: None,
            lane_pause: lane_pause::LanePause::default(),
            control_loads: Arc::new(Semaphore::new(1)),
            catalog: Arc::new(Mutex::new(catalog)),
            admission_telemetry: Arc::new(AdmissionTelemetry::default()),
            activity_telemetry: Arc::new(ActivityTelemetry::default()),
        })
    }
}

fn machine_profile_with_overrides(mut machine_profile: MachineProfile) -> MachineProfile {
    if let Ok(os_build) = env::var(SYNAPSE_OS_BUILD_OVERRIDE_ENV) {
        let os_build = os_build.trim();
        if !os_build.is_empty() {
            machine_profile.os_build = os_build.to_string();
        }
    }
    machine_profile
}

/// Run storage maintenance from the host's periodic health cadence. Keeping
/// this work on an existing heartbeat avoids a second timer loop in the module.
fn run_background_maintenance(state: &ModuleState) {
    if let Err(error) = state.store.purge_expired_jobs(now_ms()) {
        tracing::warn!(target: "maintenance", error = %error, "job purge sweep failed");
    }
}

#[async_trait]
impl ModuleHandler for SynapseHandler {
    async fn on_hello_ack(&self, ack: &ModuleHelloAckBody) {
        let _ = self.inner.startup.ack.set(ack.clone());
    }

    fn config_declaration(&self) -> Option<ConfigDeclareRequest> {
        Some(settings::declaration(&self.inner.module_id))
    }

    async fn config_review(&self, request: ConfigReviewRequest) -> ConfigReviewReply {
        settings::review(&self.inner.module_id, request)
    }

    async fn config_apply(&self, view: ConfigView) -> Result<(), Vec<String>> {
        self.apply_settings(view).await
    }

    async fn config_files(&self) {
        self.apply_legacy_settings().await;
    }

    async fn on_config_state(&self, state: ConfigState) {
        self.inner.startup.observe(state);
    }

    async fn on_bind(&self, req: &RouteBindRequest) -> BindDecision {
        if self.state().is_none() {
            return self.inner.startup.refusal().bind();
        }
        if let Some(principal) = req.principal.as_ref() {
            let owner = match principal {
                Principal::Direct => "principal:direct".to_string(),
                Principal::Reserved { module_id } => format!("principal:reserved:{module_id}"),
                Principal::Unverified => "principal:unverified".to_string(),
            };
            self.inner
                .media_principals
                .lock()
                .expect("media principals")
                .insert(req.handle, owner);
        }
        self.inner.record_bind_scope(req);
        BindDecision::accept()
    }

    async fn on_route_gone(&self, handle: &RouteHandle) {
        self.inner
            .media_principals
            .lock()
            .expect("media principals")
            .remove(handle);
        if let Ok(mut flows) = self.inner.flow_routes.lock() {
            flows.remove(handle);
        }
        if let Ok(mut routes) = self.inner.diagnostics_routes.lock() {
            routes.remove(handle);
        }
    }

    /// Writes the `synapse stopped` line. On the registration-channel launch path
    /// the SDK exits the process right after this hook returns, so code after
    /// `serve` never runs there. The SDK calls this at most once per connection,
    /// and this module serves exactly one connection per process.
    async fn on_connection_end(&self, end: ConnectionEnd) {
        if self.inner.connection_end.set(end).is_ok() {
            tracing::info!(
                target: "lifecycle",
                module = %self.inner.module_id,
                uptime_s = self.inner.started.elapsed().as_secs(),
                reason = connection_end_reason(Some(end)),
                "synapse stopped: connection ended"
            );
        }
    }

    async fn health(&self) -> HealthReport {
        let Some(state) = self.state() else {
            return self.inner.startup.health();
        };
        run_background_maintenance(&state);
        let health = module_health(&state);
        HealthReport {
            status: subc_client_rs::HealthStatus::Ok,
            detail: Some("ok".to_string()),
            metrics: Some(serde_json::to_value(&health).expect("module health should serialize")),
            summary: None,
        }
    }

    async fn handle(&self, ctx: RequestCtx, body: Vec<u8>) -> HandlerOutcome {
        let Some(state) = self.state() else {
            return self.inner.startup.refusal().request();
        };

        let handle_started = Instant::now();
        let envelope: MethodEnvelope = match serde_json::from_slice(&body) {
            Ok(envelope) => envelope,
            Err(error) => {
                return channel_error(
                    "invalid_request",
                    format!("route request body is not decodable: {error}"),
                )
            }
        };
        // Only embedding batches are profiled here: the stage log describes the
        // embedding lane, and other methods would interleave unrelated rows.
        // The model is not resolved yet, so these two records carry the method
        // name in their `model_id` field.
        let profiled = envelope.method == "embed.batch";
        if profiled {
            ane_lane_timing("request_decode", "embed.batch", None, handle_started);
        }

        if let Some(refusal) = self
            .inner
            .flow_refusal(&ctx.route_handle(), &envelope.method)
        {
            return refusal;
        }
        if matches!(
            envelope.method.as_str(),
            "diagnostics.findings" | "events_get"
        ) && !self
            .inner
            .diagnostics_routes
            .lock()
            .ok()
            .and_then(|routes| routes.get(&ctx.route_handle()).copied())
            .unwrap_or(false)
        {
            return channel_error(
                "permission_refused",
                format!(
                    "{} requires a head, authorized flow, or unscoped management route",
                    envelope.method
                ),
            );
        }
        if envelope.method.starts_with("media.")
            || envelope.method == "role.describe"
            || envelope.method == "certify.transcribe_observation"
            || envelope.method == "certify.transcribe_measurements"
            || envelope.method == "certify.transcribe_observe_rerun"
        {
            let principal = self
                .inner
                .media_principals
                .lock()
                .expect("media principals")
                .get(&ctx.route_handle())
                .cloned();
            return media_jobs::handle(
                state,
                principal.as_deref(),
                &envelope.method,
                envelope.params,
            )
            .await;
        }
        let request_span = tracing::debug_span!("synapse_request", request_id = ctx.corr(),
            method = %envelope.method);
        let outcome = dispatch_request(state, envelope)
            .instrument(request_span.clone())
            .await;
        if let HandlerOutcome::Error { code, .. } = &outcome {
            // A request refused before admission (bad params, unknown op) leaves
            // no job line, so log its code here. The message is left out because
            // it can echo request content.
            let _span = request_span.enter();
            tracing::info!(target: "admission", code = code.as_str(), "request refused");
        }
        if profiled {
            ane_lane_timing("handle_total", "embed.batch", None, handle_started);
        }
        outcome
    }
}

pub(crate) fn resolve_storage_descriptor(
    ack_storage: &Option<Value>,
    module_id: &str,
) -> Result<StorageDescriptor, ModuleError> {
    if let Some(value) = ack_storage {
        return serde_json::from_value(value.clone()).map_err(ModuleError::Json);
    }

    default_storage_descriptor_with_environment(module_id, |key| env::var_os(key))
}

fn write_startup_engram_catalog(module_id: &str) -> Result<(), String> {
    let descriptor = default_storage_descriptor_with_environment(module_id, |key| env::var_os(key))
        .map_err(|error| error.to_string())?;
    let StorageBackend::Sqlite { path } = descriptor.backend else {
        return Err("native store resolver did not select SQLite".to_string());
    };
    let data_root = Path::new(&path)
        .parent()
        .ok_or_else(|| format!("store path has no parent: {path}"))?;
    engram_catalog::write(data_root)
        .map(|_| ())
        .map_err(|error| format!("{}: {error}", data_root.display()))
}

pub(crate) fn default_storage_descriptor_with_environment(
    module_id: &str,
    env_var: impl FnMut(&str) -> Option<OsString>,
) -> Result<StorageDescriptor, ModuleError> {
    let data_home = synapse_core::resolve_data_root(
        synapse_core::DataRoot::Store,
        synapse_core::Platform::current(),
        env_var,
    )
    .map_err(|error| ModuleError::Config(error.to_string()))?;
    let path = sqlite_store_path(&data_home.to_string_lossy(), module_id);
    Ok(StorageDescriptor {
        module_id: module_id.to_string(),
        storage_namespace: "default".to_string(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite { path },
    })
}
