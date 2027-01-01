//! Synapse startup settings and daemon configuration hooks.

#[cfg(test)]
mod tests;

use super::*;
use subc_client_rs::config::{
    ApplyKind, ConfigDeclareRequest, ConfigReviewRefusal, ConfigReviewReply, ConfigReviewRequest,
    ConfigView, FieldChange, Layer, LayerValue, RecordedValue, Schema, ValidationContext,
};

pub(super) const SYNAPSE_CONFIG_PATH_ENV: &str = "SYNAPSE_CONFIG_PATH";

// Every setting carries a `title`: the desktop's settings page uses it as the
// field's label, and falls back to the raw key when it is missing.
fn field(kind: &str, title: &str, description: &str, default: impl Into<Value>) -> Value {
    json!({"type": kind, "title": title, "description": description, "default": default.into(),
        "x-ck-apply": "module_restart", "x-ck-layers": ["user"]})
}

fn unsigned(title: &str, description: &str, default: impl Into<Value>) -> Value {
    let mut field = field("integer", title, description, default);
    field["minimum"] = json!(0);
    field
}

fn u32_field(title: &str, description: &str, default: u32) -> Value {
    let mut field = unsigned(title, description, default);
    field["maximum"] = json!(u32::MAX);
    field
}

fn inline_max_items_field() -> Value {
    let mut field = unsigned(
        "Texts per request",
        "The most texts in one request that is answered at once.",
        DEFAULT_INLINE_MAX_ITEMS,
    );
    field["maximum"] = json!(INLINE_MAX_ITEMS_LIMIT);
    field
}

/// A setting that counts at once. `apply_settings` has to pass it on.
fn live(mut schema: Value) -> Value {
    schema["x-ck-apply"] = json!("live");
    schema
}

fn section(title: &str, description: &str, properties: Value) -> Value {
    let defaults = properties
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, schema)| (name.clone(), schema["default"].clone()))
        .collect::<serde_json::Map<_, _>>();
    let mut schema = field("object", title, description, defaults);
    schema["unevaluatedProperties"] = json!(false);
    schema["properties"] = properties;
    schema
}

// Settings that only matter on some systems carry `x-ck-platforms`, so the
// desktop's settings page leaves them off elsewhere. The value is still
// accepted everywhere; the mark only shapes the page. subc-config refuses the
// mark inside list entries, so the CUDA fields of a startup model stay unmarked.
fn on_platforms(mut schema: Value, platforms: &[&str]) -> Value {
    schema["x-ck-platforms"] = json!(platforms);
    schema
}

fn preload_schema() -> Value {
    // Defaults on item properties are annotations only: the gate replaces the
    // whole array without merging item defaults. Omitted options stay omitted.
    let text = |title, description| field("string", title, description, "");
    let required_text = |title, description| {
        let mut schema = text(title, description);
        schema["x-ck-required"] = json!(true);
        schema
    };
    let mut schema = field(
        "array",
        "Startup models",
        "Extra models from files on this computer, ready when the engine starts.",
        json!([]),
    );
    schema["items"] = json!({
        "type": "object", "title": "Startup model", "unevaluatedProperties": false,
        "properties": {
            "engine": required_text("Engine", "Engine that serves the model."),
            "model_path": required_text("Model path", "Path to the model artifact."),
            "tokenizer_path": required_text("Tokenizer path", "Path to the tokenizer artifact."),
            "model_id": text("Model ID", "Model identifier; if omitted, derived from the engine and list position."),
            "profile": text("Profile", "Manifest profile; required for embedding and reranking preloads."),
            "prompt_template": text("Prompt template", "This setting has no effect and is kept so that existing settings files stay valid."),
            "task": text("Task", "Model task; if omitted, inferred from the engine."),
            "artifact_digest": text("Artifact digest", "Expected digest of the model artifact."),
            "format": text("Format", "Model artifact format."),
            "pooling": text("Pooling", "Embedding pooling strategy."),
            "normalize": field("boolean", "Normalize vectors", "Normalize embedding vectors.", false),
            "max_tokens": unsigned("Longest text (tokens)", "The most tokens the model takes in one text.", 0),
            "quant": text("Quantization", "Model quantization label."),
            "backend": text("Backend", "Backend name for the model."),
            "family": text("Architecture family", "Model architecture family."),
            "dtype": text("Data type", "Numerical data type."),
            "kernel_revision": text("Kernel revision", "Kernel revision for the model."),
            "ptx_virtual_arch": text("CUDA PTX architecture", "CUDA PTX virtual architecture."),
            "minimum_device_cc": field("number", "Minimum CUDA compute capability", "Minimum CUDA compute capability.", 0),
            "minimum_cuda_driver_api": u32_field("Minimum CUDA driver", "Minimum CUDA driver API version.", 0),
            "execution": text("Execution mode", "Execution mode for the model."),
            "attention_units": unsigned("Attention units", "Attention unit count for the model.", 0),
            "worker_bin": text("Program that runs the model", "Path to the program that runs the model in a process of its own."),
            "worker_runtime_dir": text("Folder for the program's temporary files", "Path to the folder in which that program keeps its temporary files.")
        }
    });
    schema
}

/// A setting whose change can't let anything do more, reach more, spend more or
/// send data elsewhere. A person saves it without confirming who they are.
fn harmless(schema: Value) -> Value {
    guards(schema, false)
}

/// Whether Settings protection asks before a change of this setting counts.
/// Every setting says it, so that a new one can't be forgotten.
fn guards(mut schema: Value, asks: bool) -> Value {
    schema["x-ck-guards"] = json!(asks);
    schema
}

fn hidden(mut schema: Value) -> Value {
    schema["x-ck-hidden"] = json!(true);
    schema
}

pub(super) fn schema() -> &'static Schema {
    static SCHEMA: OnceLock<Schema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Local AI Engine",
            "type": "object", "unevaluatedProperties": false, "x-ck-layers": ["user"],
            "properties": {
                "hf_endpoint": guards(field("string", "Model download address", "Where models are downloaded from. Change it only to use a mirror of Hugging Face.", default_hf_endpoint()), true),
                "cache_max_bytes": harmless(unsigned("Space for downloaded models (bytes)", "When the files of downloaded models take more space than this, files that no model needs any more are removed.", DEFAULT_CACHE_MAX_BYTES)),
                "microllm_max_tokens": harmless(u32_field("Longest generated text (tokens)", "A request for generated text can't ask for more than this.", DEFAULT_MICROLLM_MAX_TOKENS)),
                "inline": section("Direct requests", "Limits for requests that are answered at once. Larger ones become background jobs.", json!({
                    "max_items": harmless(inline_max_items_field()),
                    "max_tokens": harmless(unsigned("Tokens per request", "The most tokens in all texts of one request that is answered at once.", DEFAULT_INLINE_MAX_TOKENS)),
                    "byte_budget": harmless(unsigned("RAM for requests in progress (bytes)", "A new request is refused while its texts don't fit into this space beside the others.", DEFAULT_INLINE_BYTE_BUDGET)),
                    "max_queue_ms": harmless(unsigned("Longest expected wait (milliseconds)", "A request that would probably wait longer than this for its turn is refused at once.", DEFAULT_MAX_QUEUE_MS)),
                    "deadline_ms": harmless(unsigned("Time limit for a request (milliseconds)", "Counts when the program that asks sets no limit of its own.", DEFAULT_DEADLINE_MS)),
                    "estimated_execution_ms": harmless(unsigned("Expected run time (milliseconds)", "How long a request usually takes. The engine uses it to tell whether a new request can finish in time.", DEFAULT_ESTIMATED_EXECUTION_MS)),
                    "max_concurrent_workers": harmless(unsigned("Models running at the same time", "A lower number takes less memory of the graphics card.", DEFAULT_MAX_CONCURRENT_WORKERS))
                })),
                "jobs": section("Background jobs", "Limits for large requests, and how long their results are kept.", json!({
                    "execution_ttl_ms": harmless(unsigned("Time limit for a job (milliseconds)", "A job that runs longer ends without the rest of its results.", DEFAULT_JOB_EXECUTION_TTL_MS)),
                    "result_retention_ttl_ms": harmless(unsigned("Keep results for (milliseconds)", "How long the program that asked can read the results of a finished job.", DEFAULT_JOB_RESULT_RETENTION_TTL_MS)),
                    "result_page_bytes": harmless(unsigned("Size of a page of results (bytes)", "A job hands over its results in pages of about this size.", DEFAULT_JOB_RESULT_PAGE_BYTES)),
                    "bulk_quantum_tokens": harmless(unsigned("Tokens per step of a job", "A waiting search goes first after each step, so smaller steps make searches wait less.", DEFAULT_JOB_BULK_QUANTUM_TOKENS))
                })),
                "log": section("Logging", "What the engine writes into its log.", json!({
                    "perf_interval_secs": harmless(unsigned("Time between performance summaries (seconds)", "0 turns them off.", 0)),
                    "worker_forward_lines_per_sec": harmless(u32_field("Log lines per second from a process", "The most lines that one of the engine's own processes may add to the log in a second.", DEFAULT_WORKER_FORWARD_LINES_PER_SEC))
                })),
                "ane_direct": on_platforms(section("Apple Neural Engine", "How models run on the Neural Engine.", json!({
                    "tight_packing": harmless(field("boolean", "Several short texts at once", "Calculates several short texts in one go on the Neural Engine. Faster on some Macs for large requests; the results stay the same.", false))
                })), &["macos"]),
                "speech": live(section("Speech to text", "How speech is turned into text.", json!({
                    "keep_loaded": harmless(live(field("boolean", "Keep the speech model loaded", "Voice messages never wait for the speech model to load. It takes 3 to 4 GB of memory all the time. When this is off, the model loads when it is needed and leaves memory after ten quiet minutes.", false)))
                }))),
                "pause_on_battery": harmless(live(on_platforms(field("boolean", "Pause background work on battery", "On a laptop without a usable graphics card, work that nobody is waiting for rests until the laptop is plugged in, such as preparing old chats for search. Searches and new texts always work at once.", true), &["linux", "windows"]))),
                // Only the release certification runner sets this, in its own
                // isolated daemon, so the settings page never shows it.
                "certify_observation": guards(hidden(field("boolean", "Certification observations", "Disclose engine-bound observations for the release certification runner only.", false)), true),
                // It names programs to run and files to read.
                "preload_models": guards(preload_schema(), true)
            }
        });
        Schema::new(raw).expect("Synapse settings schema must be valid")
    })
}

fn user_config_path(module_id: &str) -> PathBuf {
    PathBuf::from(cortexkit_store_types::resolve_config_home())
        .join("cortexkit")
        .join(format!("{module_id}.jsonc"))
}

pub(super) fn declaration(module_id: &str) -> ConfigDeclareRequest {
    ConfigDeclareRequest::new(
        schema().normalized().clone(),
        user_config_path(module_id).to_string_lossy(),
        vec![],
    )
}

pub(super) fn load_legacy_config() -> Result<ModuleConfig, ModuleError> {
    // Isolated certification and test daemons do not advertise config.gate.
    if let Some(path) = env::var_os(SYNAPSE_CONFIG_PATH_ENV) {
        return load_config_file(Path::new(&path));
    }
    let path = user_config_path(DEFAULT_MODULE_ID);
    if !path.is_absolute() {
        return Err(ModuleError::Config(format!(
            "config path {} is relative; set XDG_CONFIG_HOME to an absolute path (or provide an absolute HOME / Windows APPDATA or USERPROFILE)",
            path.display()
        )));
    }
    match fs::read_to_string(&path) {
        Ok(contents) => parse_module_config_json(&contents, &path.to_string_lossy()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(ModuleConfig::default()),
        Err(error) => Err(ModuleError::Config(format!(
            "read {}: {error}",
            path.display()
        ))),
    }
}

fn load_config_file(path: &Path) -> Result<ModuleConfig, ModuleError> {
    let contents = fs::read_to_string(path)
        .map_err(|error| ModuleError::Config(format!("read {}: {error}", path.display())))?;
    parse_module_config_json(&contents, &path.to_string_lossy())
}

pub(super) fn parse_module_config_json(
    contents: &str,
    source: &str,
) -> Result<ModuleConfig, ModuleError> {
    let value = serde_json::from_str(&strip_json_comments(contents))?;
    decode_config(value, source)
}

fn retired_setting(value: &Value) -> Option<(String, String)> {
    if value.get("knob").is_some() {
        return Some((
            "/knob".into(),
            "knob was removed; embed and rerank requests without a model use the catalog default"
                .into(),
        ));
    }
    if value.get("remote_providers").is_some() {
        return Some((
            "/remote_providers".into(),
            "remote_providers were removed; modules should call providers directly".into(),
        ));
    }
    for (prefix, object) in [("", value), ("/dev", &value["dev"])] {
        for key in [
            "alias_admin_enabled",
            "dev_alias_admin",
            "enable_alias_admin",
        ] {
            if object.get(key).is_some() {
                return Some((format!("{prefix}/{key}"), format!(
                    "alias_admin_enabled was removed (found '{key}'); aliases are no longer supported"
                )));
            }
        }
    }
    for key in ["grammar_enabled", "sidecar_spec", "decode_chain_k"] {
        if value.get(key).is_some() {
            return Some((
                format!("/{key}"),
                format!("{key} was removed; owned decode serving was retired"),
            ));
        }
    }
    if let Some(preloads) = value.get("preload_models").and_then(Value::as_array) {
        for (index, preload) in preloads.iter().enumerate() {
            let Some(engine) = preload.get("engine").and_then(Value::as_str) else {
                continue;
            };
            if canonical_engine_name(engine) == "owned-metal-decode" {
                let model_id = preload
                    .get("model_id")
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("{engine}-{index}"), str::to_owned);
                return Some((
                    format!("/preload_models/{index}/engine"),
                    format!("preload model_id '{model_id}': owned decode serving was retired"),
                ));
            }
        }
    }
    None
}

fn decode_config(value: Value, source: &str) -> Result<ModuleConfig, ModuleError> {
    if let Some((_, reason)) = retired_setting(&value) {
        return Err(ModuleError::Config(reason));
    }
    let config: ModuleConfig = serde_json::from_value(value).map_err(|error| {
        if let Some(field) = unknown_field_from_json_error(&error) {
            ModuleError::Config(format!(
                "unknown config field '{field}' in {source} (deny_unknown_fields)"
            ))
        } else {
            ModuleError::Json(error)
        }
    })?;
    if config.inline.max_items > INLINE_MAX_ITEMS_LIMIT {
        return Err(ModuleError::Config(format!(
            "inline.max_items is {} in {source}; the most that one request can hold is {INLINE_MAX_ITEMS_LIMIT}",
            config.inline.max_items
        )));
    }
    for (index, preload) in config.preload_models.iter().enumerate() {
        let engine = canonical_engine_name(&preload.engine);
        let model_id = preload
            .model_id
            .clone()
            .unwrap_or_else(|| format!("{}-{index}", preload.engine));
        if preload.profile.is_none()
            && matches!(
                parse_model_task(preload.task.as_deref(), &engine, &model_id)?,
                ModelTask::Embed | ModelTask::Rerank
            )
        {
            return Err(ModuleError::Config(format!(
                "preload model_id '{model_id}': free-form preloads for embed and rerank were removed; specify a profile"
            )));
        }
    }
    check_preload_entries(&config)?;
    Ok(config)
}

pub(super) fn review(module_id: &str, request: ConfigReviewRequest) -> ConfigReviewReply {
    let layers = review_layers(&request).and_then(|layers| {
        schema()
            .review_tuple(&layers, &ValidationContext::new(module_id, None))
            .map_err(|refusal| {
                let code = serde_json::to_value(refusal.code).expect("refusal code serializes");
                let reason = format!("invalid Synapse configuration at {}", refusal.path);
                refuse(
                    code.as_str().expect("refusal code is a string"),
                    refusal.path,
                    reason,
                )
            })
    });
    let fields = layers.and_then(|tuple| {
        let config =
            decode_config(tuple.effective.clone(), "managed settings").map_err(|error| {
                let path = if matches!(error, ModuleError::Config(_)) {
                    "/preload_models"
                } else {
                    ""
                };
                refuse("value_invalid", path, error.to_string())
            })?;
        validate_hf_endpoint(&config.hf_endpoint).map_err(|_| {
            refuse(
                "value_invalid",
                "/hf_endpoint",
                "invalid Hugging Face endpoint URL",
            )
        })?;
        Ok(field_changes(
            module_id,
            request.base.as_ref(),
            &tuple.effective,
            &tuple.sources,
        ))
    });
    match fields {
        Ok(fields) => ConfigReviewReply::new(fields, vec![]),
        Err(refusal) => ConfigReviewReply::new(vec![], vec![refusal]),
    }
}

fn refuse(code: &str, path: impl Into<String>, reason: impl Into<String>) -> ConfigReviewRefusal {
    ConfigReviewRefusal::new(code, vec![path.into()], vec![reason.into()])
}

fn review_layers(request: &ConfigReviewRequest) -> Result<Vec<LayerValue>, ConfigReviewRefusal> {
    request
        .layers
        .iter()
        .filter_map(|layer| layer.bytes.as_deref().map(|bytes| (layer, bytes)))
        .map(|(snapshot, bytes)| {
            let layer = snapshot
                .layer
                .known_layer()
                .ok_or_else(|| refuse("layer_forbidden", "", "unknown configuration layer"))?;
            // The daemon normalizes the user JSONC before supplying the snapshot.
            let value = serde_json::from_slice(bytes)
                .map_err(|_| refuse("value_invalid", "", "invalid Synapse settings JSON"))?;
            if let Some((path, reason)) = retired_setting(&value) {
                return Err(refuse("value_invalid", path, reason));
            }
            Ok(LayerValue::new(layer, value))
        })
        .collect()
}

fn field_changes(
    module_id: &str,
    base: Option<&ConfigView>,
    effective: &Value,
    sources: &BTreeMap<String, Layer>,
) -> Vec<FieldChange> {
    let old_effective = base.map(|view| &view.effective);
    let source = |sources: &BTreeMap<String, Layer>, path: &str| {
        sources.get(path).copied().unwrap_or(Layer::Default)
    };
    leaf_paths(old_effective, effective)
        .into_iter()
        .filter_map(|path| {
            let old = old_effective.and_then(|value| value.pointer(&path));
            let new = effective.pointer(&path);
            let old_source = base.map_or(Layer::Default, |view| source(&view.sources, &path));
            let new_source = source(sources, &path);
            if old == new && old_source == new_source {
                return None;
            }
            let record =
                |value: Option<&Value>| RecordedValue::new(value.cloned().unwrap_or(Value::Null));
            let mut field = FieldChange::new(
                module_id,
                &path,
                record(old),
                record(new),
                ApplyKind::ModuleRestart,
            );
            field.old_source = old_source;
            field.new_source = new_source;
            Some(field)
        })
        .collect()
}

fn leaf_paths(old: Option<&Value>, new: &Value) -> BTreeSet<String> {
    // Match the gate's changeset boundary: descend through objects, but a
    // preload array is one setting and is replaced as a unit.
    fn visit(value: &Value, path: &str, paths: &mut BTreeSet<String>) {
        if let Some(object) = value.as_object().filter(|object| !object.is_empty()) {
            for (key, value) in object {
                visit(
                    value,
                    &format!("{path}/{}", key.replace('~', "~0").replace('/', "~1")),
                    paths,
                );
            }
        } else if !path.is_empty() {
            paths.insert(path.to_owned());
        }
    }
    let mut paths = BTreeSet::new();
    if let Some(old) = old {
        visit(old, "", &mut paths);
    }
    visit(new, "", &mut paths);
    paths
}

/// The settings that count without a restart.
#[derive(Clone, Copy, Default)]
pub(super) struct LiveSettings {
    keep_speech_loaded: bool,
    pause_on_battery: bool,
}

impl LiveSettings {
    fn of(config: &ModuleConfig) -> Self {
        Self {
            keep_speech_loaded: config.speech.keep_loaded,
            pause_on_battery: config.pause_on_battery,
        }
    }

    pub(super) fn put_into(self, state: &Arc<ModuleState>) {
        media_jobs::set_keep_loaded(state, self.keep_speech_loaded);
        state.runtime.battery.set_pause(self.pause_on_battery);
    }
}

impl SynapseHandler {
    /// Accepts the delivered settings unless they themselves are wrong. The
    /// daemon never delivers refused settings again, so whether the engine then
    /// starts is not part of the answer: `engine_start` reports and retries that.
    pub(super) async fn apply_settings(&self, view: ConfigView) -> Result<(), Vec<String>> {
        if view.project_id.is_some() {
            return Err(vec!["Synapse has no project settings".into()]);
        }
        let config = decode_config(view.effective.clone(), "managed settings").map_err(
            |error| match error {
                ModuleError::Config(reason) => vec![reason],
                _ => vec!["invalid Synapse settings in delivered effective view".into()],
            },
        )?;
        validate_hf_endpoint(&config.hf_endpoint)
            .map_err(|_| vec!["/hf_endpoint: invalid Hugging Face endpoint URL".into()])?;
        let live_settings = LiveSettings::of(&config);
        let chosen = self.begin_start(Some(view.effective.clone()), move || Ok(config));
        // After this process restarts, the SDK can still replay the old active
        // view before it delivers the pending one. Until it delivers pending
        // first, refuse a change rather than acknowledge unapplied settings.
        let changes = chosen
            .as_ref()
            .map(|chosen| restart_required(chosen, &view.effective))
            .unwrap_or_default();
        if changes.is_empty() {
            self.put_live_settings(live_settings);
            Ok(())
        } else {
            Err(changes)
        }
    }

    fn put_live_settings(&self, settings: LiveSettings) {
        let mut latest = self.inner.live_settings.lock().expect("live settings");
        *latest = settings;
        if let Some(state) = self.state() {
            settings.put_into(&state);
        }
    }

    pub(super) async fn apply_legacy_settings(&self) {
        let handler = self.clone();
        self.begin_start(None, move || {
            let config = load_legacy_config()?;
            handler.put_live_settings(LiveSettings::of(&config));
            Ok(config)
        });
        let _ = self.inner.startup.settled().await;
    }

    pub(super) async fn serve_with_settings(
        &self,
        handle: subc_client_rs::ModuleHandle,
        mut serving: subc_client_rs::ModuleServeFuture,
        connection_file: PathBuf,
    ) -> Result<(), ModuleError> {
        tokio::select! {
            result = &mut serving => return result.map_err(ModuleError::Serve),
            // With managed settings this waits through failed attempts, so the
            // publisher also starts after a late success.
            settled = self.inner.startup.settled() => match settled {
                Ok(()) => event_outbox::start(&self.state().expect("boot installed state"), handle, connection_file),
                Err(error) => return Err(ModuleError::Config(error)),
            }
        }
        serving.await.map_err(ModuleError::Serve)
    }
}

fn restart_required(old: &Value, new: &Value) -> Vec<String> {
    leaf_paths(Some(old), new)
        .into_iter()
        .filter(|path| old.pointer(path) != new.pointer(path) && !counts_at_once(path))
        .map(|path| format!("{path}: setting requires a Synapse restart"))
        .collect()
}

fn counts_at_once(path: &str) -> bool {
    let schema: String = path
        .split('/')
        .skip(1)
        .map(|name| format!("/properties/{name}"))
        .collect();
    self::schema()
        .normalized()
        .pointer(&schema)
        .is_some_and(|field| field["x-ck-apply"] == "live")
}

fn unknown_field_from_json_error(error: &serde_json::Error) -> Option<String> {
    let message = error.to_string();
    let marker = "unknown field `";
    let start = message.find(marker)? + marker.len();
    let rest = &message[start..];
    let end = rest.find('`')?;
    Some(rest[..end].to_string())
}

fn strip_json_comments(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut in_string = false;
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if in_string {
            output.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            output.push(ch);
            continue;
        }
        if ch == '/' {
            match chars.peek().copied() {
                Some('/') => {
                    let _ = chars.next();
                    for next in chars.by_ref() {
                        if next == '\n' {
                            output.push('\n');
                            break;
                        }
                    }
                    continue;
                }
                Some('*') => {
                    let _ = chars.next();
                    let mut previous = '\0';
                    for next in chars.by_ref() {
                        if previous == '*' && next == '/' {
                            break;
                        }
                        previous = next;
                    }
                    continue;
                }
                _ => {}
            }
        }
        output.push(ch);
    }
    output
}
