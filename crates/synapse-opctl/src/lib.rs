#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::PathBuf,
    time::Duration,
};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use subc_client_rs::{discover, CallError, CallOptions, ConsumerOptions, SubcConsumer};
use subc_protocol::{BindIdentity, RouteTarget};

mod embed_batch;
mod job;
mod model_cancel;
mod model_download;
mod output;

pub use output::print_line;
use output::print_note;

const MODULE_ID: &str = "synapse";
const DEFAULT_COMPONENTS: usize = 8;

/// How long a call waits for its answer. The engine itself ends a batch at its
/// deadline, and the settings can put that far beyond a minute. So the limit for
/// a batch only catches an answer that never comes.
fn answer_limit(method: &str) -> Duration {
    Duration::from_secs(if method == "embed.batch" { 10 * 60 } else { 60 })
}

#[derive(Debug, Parser)]
#[command(
    name = "ck synapse",
    bin_name = "ck synapse",
    about = "Manage the Local AI Engine that runs on this computer"
)]
pub struct Cli {
    /// Connection file of the CortexKit service, if it is not found automatically.
    #[arg(long, global = true)]
    connection: Option<PathBuf>,

    /// Print compact JSON instead of the readable view.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Pause and resume the Neural Engine on a Mac with Apple silicon.
    Lanes {
        #[command(subcommand)]
        command: LanesCommand,
    },
    /// List, download and remove models.
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// Show how busy each loaded model is.
    Admission {
        #[command(subcommand)]
        command: AdmissionCommand,
    },
    /// Turn texts into search vectors.
    Embed {
        #[command(subcommand)]
        command: EmbedCommand,
    },
    /// Read a background job and its results.
    Job {
        #[command(subcommand)]
        command: JobCommand,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    /// List every model with its size, state and lanes on this computer.
    List {
        /// Include preview models.
        #[arg(long)]
        preview: bool,
    },
    /// Download a model and watch until it is installed.
    Download {
        catalog_id: String,
        /// Install only the files for this backend.
        #[arg(long)]
        backend: Option<String>,
    },
    /// Stop the running download of a model.
    Cancel { catalog_id: String },
    /// Remove an installed model.
    Remove { catalog_id: String },
}

#[derive(Debug, Subcommand)]
enum LanesCommand {
    /// Free the Neural Engine for other work, after running requests finish.
    Pause {
        /// Length of the pause, 1 to 120 minutes. It ends by itself.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=120))]
        minutes: u64,
        /// Why, for whoever meets the pause.
        #[arg(long)]
        reason: String,
    },
    /// End the pause early.
    Resume,
    /// Show the pause. "hardware_free": true means the Neural Engine is free.
    Status,
}

fn lane_request(command: &LanesCommand) -> (&'static str, Value) {
    match command {
        LanesCommand::Pause { minutes, reason } => (
            "lanes.pause",
            json!({
                "scope": "neural_engine", "duration_ms": minutes * 60_000, "reason": reason,
            }),
        ),
        LanesCommand::Resume => ("lanes.resume", json!({})),
        LanesCommand::Status => ("lanes.status", json!({})),
    }
}

#[cfg(test)]
mod lane_command_tests {
    use super::*;

    #[test]
    fn pause_resume_status_encode_management_operations() {
        for (args, method, params) in [
            (
                vec![
                    "opctl",
                    "lanes",
                    "pause",
                    "--minutes",
                    "45",
                    "--reason",
                    "measurement",
                ],
                "lanes.pause",
                json!({"scope":"neural_engine","duration_ms":2_700_000,"reason":"measurement"}),
            ),
            (vec!["opctl", "lanes", "resume"], "lanes.resume", json!({})),
            (vec!["opctl", "lanes", "status"], "lanes.status", json!({})),
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            let Command::Lanes { command } = cli.command else {
                panic!("not a lanes command")
            };
            assert_eq!(lane_request(&command), (method, params));
        }
    }

    #[test]
    fn pause_minutes_have_a_hard_cli_cap() {
        for duration in ["0", "121", "18446744073709551615"] {
            assert!(Cli::try_parse_from([
                "opctl",
                "lanes",
                "pause",
                "--minutes",
                duration,
                "--reason",
                "measurement"
            ])
            .is_err());
        }
    }
}

#[derive(Debug, Subcommand)]
enum AdmissionCommand {
    /// Show running and waiting requests, wait times and refusals.
    Status,
}

#[derive(Debug, Subcommand)]
enum EmbedCommand {
    /// Embed texts. Many texts become a background job.
    Batch(EmbedBatchArgs),
}

#[derive(Debug, Args)]
struct EmbedBatchArgs {
    /// Model id or lane id, as `ck synapse models list` shows them.
    #[arg(long)]
    model: String,

    /// JSON Lines file with strings, or objects with `id` and `text`.
    #[arg(long)]
    texts_file: Option<PathBuf>,

    /// One text. Repeat the option for more.
    #[arg(long, action = clap::ArgAction::Append)]
    text: Vec<String>,

    /// How many numbers of each vector the readable view shows.
    #[arg(long, default_value_t = DEFAULT_COMPONENTS)]
    components: usize,
}

#[derive(Debug, Subcommand)]
enum JobCommand {
    /// Show the state of a job, and its first page of results if there is one.
    Status { id: String },
    /// Print every page of results that is ready.
    Pages { id: String },
}

#[derive(Clone, Debug)]
struct SubmittedItem {
    id: String,
    text: String,
}

/// Send the command to the selected daemon and print its response.
pub async fn run(cli: Cli) -> Result<()> {
    let subc = discover(cli.connection.as_deref())
        .context("discover subc daemon connection file")?
        .path;
    let consumer = SubcConsumer::connect(&subc, ConsumerOptions::default())
        .await
        .with_context(|| format!("connect to subc through {}", subc.display()))?;
    let identity = BindIdentity::new("opctl", format!("opctl-{}", std::process::id()));

    let result = execute(&consumer, &identity, &cli.command, cli.json).await;
    consumer.close().await;
    result
}

async fn execute(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    command: &Command,
    raw_json: bool,
) -> Result<()> {
    let output = match command {
        Command::Lanes { command } => {
            let (method, params) = lane_request(command);
            call(consumer, identity, method, params).await
        }
        Command::Models { command } => match command {
            ModelsCommand::List { preview } if !raw_json => {
                return models_list_view(consumer, identity, *preview).await;
            }
            ModelsCommand::List { preview } => {
                call(consumer, identity, "models.list", preview_params(*preview)).await
            }
            ModelsCommand::Download {
                catalog_id,
                backend,
            } => {
                return model_download::run(
                    consumer,
                    identity,
                    catalog_id,
                    backend.as_deref(),
                    raw_json,
                )
                .await;
            }
            ModelsCommand::Cancel { catalog_id } => {
                return model_cancel::run(consumer, identity, catalog_id, raw_json).await;
            }
            ModelsCommand::Remove { catalog_id } if !raw_json => {
                return models_remove_view(consumer, identity, catalog_id).await;
            }
            ModelsCommand::Remove { catalog_id } => {
                call(
                    consumer,
                    identity,
                    "models.remove",
                    json!({ "catalog_id": catalog_id }),
                )
                .await
            }
        },
        Command::Admission {
            command: AdmissionCommand::Status,
        } => call(consumer, identity, "admission.status", json!({})).await,
        Command::Embed {
            command: EmbedCommand::Batch(args),
        } => {
            let items = read_submitted_items(args)?;
            let mut response = embed_batch::submit(&args.model, &items, async |params| {
                call(consumer, identity, "embed.batch", params).await
            })
            .await?;
            if response_error(response.primary()).is_none() {
                verify_embedding_response(response.primary(), &items)?;
            }
            response.embedding_components = Some(args.components);
            Ok(response)
        }
        Command::Job { command } => {
            job::read(command, async |params| {
                call(consumer, identity, "embed.result", params).await
            })
            .await
        }
    }?;
    emit_output(&output, raw_json)?;
    ensure_no_error_envelope(&output)
}

#[derive(Debug)]
struct CommandOutput {
    responses: Vec<Value>,
    embedding_components: Option<usize>,
}

impl CommandOutput {
    fn one(response: Value) -> Self {
        Self {
            responses: vec![response],
            embedding_components: None,
        }
    }

    fn primary(&self) -> &Value {
        &self.responses[0]
    }

    fn json_value(&self) -> Value {
        if self.responses.len() == 1 {
            self.responses[0].clone()
        } else {
            Value::Array(self.responses.clone())
        }
    }
}

async fn call(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    method: &str,
    params: Value,
) -> Result<CommandOutput> {
    let request = serde_json::to_vec(&json!({ "method": method, "params": params }))
        .context("encode Synapse request")?;
    let options = CallOptions {
        timeout: answer_limit(method),
        ..CallOptions::default()
    };
    let bytes = consumer
        .call(
            RouteTarget::ManagementSurface {
                module_id: MODULE_ID.to_string(),
            },
            identity.clone(),
            request,
            options,
        )
        .await
        .map_err(format_call_error)?;
    let response = serde_json::from_slice(&bytes)
        .with_context(|| format!("decode {method} response as JSON"))?;
    Ok(CommandOutput::one(response))
}

/// A call that got no answer from the engine, or only that it is starting.
/// The same call can work in a moment, for example after a restart.
#[derive(Debug)]
struct EngineAway(String);

impl std::fmt::Display for EngineAway {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for EngineAway {}

fn format_call_error(error: CallError) -> anyhow::Error {
    match error {
        CallError::Module(body) => {
            let message = format!("code={} layer=module message={}", body.code, body.message);
            if matches!(
                body.code.as_str(),
                "module_warming" | "module_reloading" | "target_unavailable"
            ) {
                EngineAway(message).into()
            } else {
                anyhow!(message)
            }
        }
        error
        @ (CallError::NotSent(_) | CallError::OutcomeUnknown(_) | CallError::RouteDead(_)) => {
            EngineAway(format!("code=subc_call_failed layer=subc message={error}")).into()
        }
        other => anyhow!("code=subc_call_failed layer=subc message={other}"),
    }
}

fn emit_output(output: &CommandOutput, raw_json: bool) -> Result<()> {
    if raw_json {
        print_line(serde_json::to_string(&output.json_value())?);
        return Ok(());
    }
    if let Some(components) = output.embedding_components {
        print_embedding_view(output.primary(), components);
    } else {
        print_line(serde_json::to_string_pretty(&output.json_value())?);
    }
    Ok(())
}

/// Size in decimal units (1 KB = 1000 bytes), so catalog download totals match
/// the documented MB/GB figures. Keeps one decimal for KB and above.
fn human_bytes(bytes: u64) -> String {
    const KB: f64 = 1000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    const TB: f64 = 1_000_000_000_000.0;
    let size = bytes as f64;
    if size >= TB {
        format!("{:.1} TB", size / TB)
    } else if size >= GB {
        format!("{:.1} GB", size / GB)
    } else if size >= MB {
        format!("{:.1} MB", size / MB)
    } else if size >= KB {
        format!("{:.1} KB", size / KB)
    } else {
        format!("{bytes} B")
    }
}

const INSTALLED_IN_PART: &str = "installed in part";

/// One row per catalog model. Lanes are the backends runnable here; the lane
/// that `models.list` marks with `default_for_task` gets a `(default)` tag.
/// Lanes without reference hardware coverage get an `(experimental)` tag.
/// `download` holds the `model.status` of a running download.
fn render_models_list(catalog: &Value, list: &Value) -> String {
    let mut defaults = HashSet::new();
    if let Some(models) = list.pointer("/result/models").and_then(Value::as_array) {
        for row in models {
            if row
                .get("default_for_task")
                .and_then(Value::as_str)
                .is_some()
            {
                if let Some(lane) = row.get("model_id").and_then(Value::as_str) {
                    defaults.insert(lane.to_string());
                }
            }
        }
    }
    struct TableRow {
        id: String,
        task: String,
        size: String,
        state: String,
        lanes: String,
    }
    let mut rows = Vec::new();
    if let Some(models) = catalog.pointer("/result/models").and_then(Value::as_array) {
        for model in models {
            let id = model
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("<missing>")
                .to_string();
            let task = match model.get("task").and_then(Value::as_str) {
                Some("read_page") => "read page",
                Some(task) => task,
                None => "<missing>",
            }
            .to_string();
            let size = model
                .get("download_bytes")
                .and_then(Value::as_u64)
                // Nothing would be downloaded here, because no backend of it runs.
                .map(|bytes| match bytes {
                    0 => "-".to_string(),
                    bytes => human_bytes(bytes),
                })
                .unwrap_or_else(|| "<missing>".to_string());
            let download = model.get("download").and_then(model_download::short_state);
            let state = match model.get("install_state").and_then(Value::as_str) {
                _ if download.is_some() => download.unwrap_or_default(),
                Some("installed") => "installed".to_string(),
                Some("not_installed") if installed_partly(model) => INSTALLED_IN_PART.to_string(),
                Some("not_installed") => "not installed".to_string(),
                Some("stale") => "stale".to_string(),
                Some(other) => other.to_string(),
                None => "<missing>".to_string(),
            };
            let mut lanes = Vec::new();
            if let Some(backends) = model.get("backends").and_then(Value::as_array) {
                for backend in backends {
                    if backend.get("runnable").and_then(Value::as_bool) != Some(true) {
                        continue;
                    }
                    if let Some(lane) = backend.get("lane_id").and_then(Value::as_str) {
                        let mut label = lane.to_string();
                        if defaults.contains(lane) {
                            label.push_str(" (default)");
                        }
                        if backend.get("experimental").and_then(Value::as_bool) == Some(true) {
                            label.push_str(" (experimental)");
                        }
                        lanes.push(label);
                    }
                }
            }
            let lanes = if lanes.is_empty() {
                "-".to_string()
            } else {
                lanes.join(", ")
            };
            rows.push(TableRow {
                id,
                task,
                size,
                state,
                lanes,
            });
        }
    }
    rows.sort_by(|left, right| left.id.cmp(&right.id));
    let mut id_width = "id".len();
    let mut task_width = "task".len();
    let mut size_width = "size".len();
    let mut state_width = "state".len();
    for row in &rows {
        id_width = id_width.max(row.id.len());
        task_width = task_width.max(row.task.len());
        size_width = size_width.max(row.size.len());
        state_width = state_width.max(row.state.len());
    }
    let mut lines = Vec::with_capacity(rows.len() + 1);
    lines.push(format!(
        "{:id_width$}  {:task_width$}  {:size_width$}  {:state_width$}  lanes",
        "id", "task", "size", "state",
    ));
    for row in &rows {
        lines.push(format!(
            "{:id_width$}  {:task_width$}  {:size_width$}  {:state_width$}  {}",
            row.id, row.task, row.size, row.state, row.lanes,
        ));
    }
    for row in rows.iter().filter(|row| row.state == INSTALLED_IN_PART) {
        lines.push(format!(
            "{0} is installed, but not for every lane that runs here. Run `ck synapse models \
             download {0}` to add the others; files that are already here aren't loaded again.",
            row.id
        ));
    }
    lines.join("\n")
}

/// A new driver, for example, can make a lane runnable after the download.
fn installed_partly(model: &Value) -> bool {
    let backends = model.get("backends").and_then(Value::as_array);
    backends.into_iter().flatten().any(|backend| {
        backend["runnable"].as_bool() == Some(true) && backend["installed"].as_bool() == Some(true)
    })
}

/// Short confirmation for a removed model, e.g. `gte-modernbert-base removed;
/// freed 301.6 MB`. Error responses never reach here; the caller prints them
/// as pretty JSON instead.
fn render_models_remove(response: &Value) -> String {
    let result = response.get("result").unwrap_or(response);
    match (
        result.get("catalog_id").and_then(Value::as_str),
        result.get("freed_bytes").and_then(Value::as_u64),
    ) {
        (Some(id), Some(freed)) => format!("{id} removed; freed {}", human_bytes(freed)),
        (Some(id), None) => format!("{id} removed"),
        _ => serde_json::to_string_pretty(response).unwrap_or_else(|_| response.to_string()),
    }
}

fn preview_params(preview: bool) -> Value {
    if preview {
        json!({"include_preview":true})
    } else {
        json!({})
    }
}

async fn models_list_view(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    preview: bool,
) -> Result<()> {
    let mut catalog = call(
        consumer,
        identity,
        "models.catalog",
        preview_params(preview),
    )
    .await?;
    if response_error(catalog.primary()).is_some() {
        print_line(serde_json::to_string_pretty(&catalog.json_value())?);
        return ensure_no_error_envelope(&catalog);
    }
    let list = call(consumer, identity, "models.list", preview_params(preview)).await?;
    if response_error(list.primary()).is_some() {
        print_line(serde_json::to_string_pretty(&list.json_value())?);
        return ensure_no_error_envelope(&list);
    }
    let models = catalog.responses[0]
        .pointer_mut("/result/models")
        .and_then(Value::as_array_mut);
    for model in models.into_iter().flatten() {
        // Only a model whose download is running has this job.
        if let Some(job) = model.get("download_job_id").cloned() {
            let status = call(consumer, identity, "model.status", json!({ "job_id": job })).await?;
            model["download"] = status.primary()["result"].clone();
        }
    }
    print_line(render_models_list(catalog.primary(), list.primary()));
    ensure_no_error_envelope(&catalog)?;
    ensure_no_error_envelope(&list)
}

async fn models_remove_view(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    catalog_id: &str,
) -> Result<()> {
    let output = call(
        consumer,
        identity,
        "models.remove",
        json!({ "catalog_id": catalog_id }),
    )
    .await?;
    if response_error(output.primary()).is_some() {
        print_line(serde_json::to_string_pretty(&output.json_value())?);
    } else {
        print_line(render_models_remove(output.primary()));
    }
    ensure_no_error_envelope(&output)
}

fn print_embedding_view(response: &Value, components: usize) {
    let result = response.get("result").unwrap_or(response);
    if let Some(view) = embed_batch::job_view(response) {
        print_line(view);
        return;
    }
    if response_error(response).is_some() || result.get("vectors").is_none() {
        print_line(serde_json::to_string_pretty(response).unwrap_or_else(|_| response.to_string()));
        return;
    }

    print_line(format_args!(
        "fingerprint={} table_epoch={} dims={}",
        display_field(result.get("fingerprint")),
        display_field(result.get("table_epoch")),
        display_field(result.get("dims"))
    ));
    if let Some(vectors) = result.get("vectors").and_then(Value::as_array) {
        for item in vectors {
            let shown = item
                .get("vector")
                .and_then(Value::as_array)
                .map(|vector| {
                    vector
                        .iter()
                        .take(components)
                        .map(Value::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            print_line(format_args!(
                "id={} content_sha256={} vector[0..{}]=[{}]",
                display_field(item.get("id")),
                display_field(item.get("content_sha256")),
                components.min(
                    item.get("vector")
                        .and_then(Value::as_array)
                        .map(Vec::len)
                        .unwrap_or(0)
                ),
                shown
            ));
        }
    }
}

fn display_field(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(value) => value.to_string(),
        None => "<missing>".to_string(),
    }
}

fn ensure_no_error_envelope(output: &CommandOutput) -> Result<()> {
    for response in &output.responses {
        if let Some(error) = response_error(response) {
            let code = error
                .get("code")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let layer = error
                .get("layer")
                .and_then(Value::as_str)
                .unwrap_or("application");
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("error envelope omitted a message");
            let class = error
                .get("class")
                .and_then(Value::as_str)
                .map(|class| format!(" class={class}"))
                .unwrap_or_default();
            bail!("code={code} layer={layer}{class} message={message}");
        }
    }
    Ok(())
}

fn response_error(response: &Value) -> Option<&Map<String, Value>> {
    response.pointer("/result/error").and_then(Value::as_object)
}

fn read_submitted_items(args: &EmbedBatchArgs) -> Result<Vec<SubmittedItem>> {
    let mut items = Vec::new();
    let mut ids = HashSet::new();
    if let Some(path) = &args.texts_file {
        let contents = fs::read_to_string(path)
            .with_context(|| format!("read embedding texts from {}", path.display()))?;
        for (line_index, line) in contents.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(line).with_context(|| {
                format!(
                    "parse JSONL line {} from {}",
                    line_index + 1,
                    path.display()
                )
            })?;
            let generated_id = format!("item-{:04}", items.len());
            let item = match value {
                Value::String(text) => SubmittedItem {
                    id: generated_id,
                    text,
                },
                Value::Object(object) => {
                    let text = object
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            anyhow!(
                                "JSONL line {} in {} needs a string `text` field",
                                line_index + 1,
                                path.display()
                            )
                        })?
                        .to_string();
                    let id = match object.get("id") {
                        None => generated_id,
                        Some(Value::String(id)) => id.clone(),
                        Some(other) => bail!(
                            "JSONL line {} in {}: `id` is {other}, but it has to be text in \
                             quotes, such as \"42\"; or leave `id` out to get one by position",
                            line_index + 1,
                            path.display()
                        ),
                    };
                    SubmittedItem { id, text }
                }
                _ => bail!(
                    "JSONL line {} in {} must be a string or an object",
                    line_index + 1,
                    path.display()
                ),
            };
            if !ids.insert(item.id.clone()) {
                bail!("duplicate embedding item id '{}'", item.id);
            }
            items.push(item);
        }
    }
    for text in &args.text {
        let id = format!("item-{:04}", items.len());
        ids.insert(id.clone());
        items.push(SubmittedItem {
            id,
            text: text.clone(),
        });
    }
    if items.is_empty() {
        bail!("embed batch requires --texts-file, at least one --text, or both");
    }
    Ok(items)
}

fn verify_embedding_response(response: &Value, submitted: &[SubmittedItem]) -> Result<()> {
    let Some(vectors) = response
        .pointer("/result/vectors")
        .and_then(Value::as_array)
    else {
        // A job response has no vectors yet; `job pages` retrieves and displays them.
        return Ok(());
    };
    let fingerprint = response
        .pointer("/result/fingerprint")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .context("embedding response omitted a non-empty fingerprint")?;
    let _table_epoch = response
        .pointer("/result/table_epoch")
        .and_then(Value::as_u64)
        .context("embedding response omitted numeric table_epoch")?;
    let dims = response
        .pointer("/result/dims")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .context("embedding response omitted positive numeric dims")?;
    let by_id = submitted
        .iter()
        .map(|item| (item.id.as_str(), item.text.as_str()))
        .collect::<HashMap<_, _>>();
    if vectors.len() != submitted.len() {
        bail!(
            "embedding response item count {} does not match submitted count {}",
            vectors.len(),
            submitted.len()
        );
    }
    let disclosures = response
        .pointer("/result/truncation_disclosures")
        .and_then(Value::as_array);
    let mut seen = HashSet::with_capacity(vectors.len());
    for (index, item) in vectors.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .context("embedding response item omitted string id")?;
        if !seen.insert(id) {
            bail!("embedding response repeated item id '{id}'");
        }
        let text = by_id
            .get(id)
            .with_context(|| format!("embedding response returned unknown item id '{id}'"))?;
        let submitted_echo = item
            .get("submitted_sha256")
            .and_then(Value::as_str)
            .with_context(|| format!("embedding response item '{id}' omitted submitted_sha256"))?;
        let content_echo = item
            .get("content_sha256")
            .and_then(Value::as_str)
            .with_context(|| format!("embedding response item '{id}' omitted content_sha256"))?;

        verify_submitted_echo(text, submitted_echo)
            .with_context(|| format!("embedding response item '{id}' diverged"))?;

        if content_echo != submitted_echo {
            let disclosure = disclosures.and_then(|d| d.get(index));
            let is_truncated = disclosure
                .and_then(|d| d.get("truncated"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !is_truncated {
                bail!(
                    "embedding response item '{id}' diverged: content_sha256 differs from submitted_sha256 but truncation disclosure was not set"
                );
            }
            print_note(format_args!("embedding response item '{id}' truncated (submitted_sha256={submitted_echo}, content_sha256={content_echo})"));
        } else if let Some(disclosure) = disclosures.and_then(|d| d.get(index)) {
            let is_truncated = disclosure
                .get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if is_truncated {
                bail!(
                    "embedding response item '{id}' diverged: truncation disclosure reported truncation but content_sha256 matches submitted_sha256"
                );
            }
        }

        let vector = item
            .get("vector")
            .and_then(Value::as_array)
            .with_context(|| format!("embedding response item '{id}' omitted vector"))?;
        if vector.len() != dims {
            bail!(
                "embedding response item '{id}' has {} components but envelope fingerprint {fingerprint} declares {dims}",
                vector.len()
            );
        }
        let mut nonzero = false;
        for (index, component) in vector.iter().enumerate() {
            let component = component.as_f64().with_context(|| {
                format!("embedding response item '{id}' component {index} is not numeric")
            })?;
            if !component.is_finite() {
                bail!("embedding response item '{id}' component {index} is not finite");
            }
            nonzero |= component != 0.0;
        }
        if !nonzero {
            bail!("embedding response item '{id}' vector is all zero");
        }
    }
    Ok(())
}

fn verify_submitted_echo(text: &str, echoed: &str) -> Result<String> {
    let expected = hex::encode(Sha256::digest(text.as_bytes()));
    if echoed != expected {
        bail!("submitted_sha256 mismatch: submitted={expected} echoed={echoed}");
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_models_list_with_json_before_or_after_subcommands() {
        for args in [
            ["ck-synapse", "--json", "models", "list"],
            ["ck-synapse", "models", "list", "--json"],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert!(cli.json);
            assert!(matches!(
                cli.command,
                Command::Models {
                    command: ModelsCommand::List { preview: false }
                }
            ));
        }
        let preview = Cli::try_parse_from(["ck-synapse", "models", "list", "--preview"]).unwrap();
        assert!(matches!(
            preview.command,
            Command::Models {
                command: ModelsCommand::List { preview: true }
            }
        ));
        assert_eq!(preview_params(true), json!({"include_preview":true}));
        assert_eq!(preview_params(false), json!({}));
    }

    #[test]
    fn parses_models_download_with_global_json_flag() {
        let cli =
            Cli::try_parse_from(["opctl", "models", "download", "embedding", "--json"]).unwrap();
        assert!(cli.json);
        assert!(matches!(
            cli.command,
            Command::Models { command: ModelsCommand::Download { catalog_id, backend: None } }
                if catalog_id == "embedding"
        ));
    }

    #[test]
    fn parses_models_download_with_an_explicit_backend() {
        let cli = Cli::try_parse_from([
            "opctl",
            "models",
            "download",
            "embedding",
            "--backend",
            "cpu",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Command::Models { command: ModelsCommand::Download { catalog_id, backend: Some(backend) } }
                if catalog_id == "embedding" && backend == "cpu"
        ));
    }

    #[test]
    fn help_offers_only_what_the_engine_understands() {
        let batch = |extra: &[&str]| {
            let mut args = vec!["opctl", "embed", "batch", "--model", "m", "--text", "a"];
            args.extend(extra);
            Cli::try_parse_from(args)
        };
        assert!(batch(&[]).is_ok());
        assert!(batch(&["--input-type", "query"]).is_err());
    }

    #[test]
    fn a_batch_may_take_longer_than_other_calls() {
        assert_eq!(answer_limit("embed.batch"), Duration::from_secs(600));
        assert_eq!(answer_limit("models.list"), Duration::from_secs(60));
    }

    #[test]
    fn an_id_that_is_not_text_is_refused_with_its_line() {
        let path = std::env::temp_dir().join(format!("opctl-texts-{}.jsonl", std::process::id()));
        let read = |id: &str| {
            let lines = format!("{{\"text\": \"a\"}}\n{{\"id\": {id}, \"text\": \"b\"}}\n");
            fs::write(&path, lines).unwrap();
            read_submitted_items(&EmbedBatchArgs {
                model: "m".into(),
                texts_file: Some(path.clone()),
                text: Vec::new(),
                components: DEFAULT_COMPONENTS,
            })
        };
        let named = read("\"42\"");
        let refused = ["42", "null"].map(|id| read(id).unwrap_err().to_string());
        fs::remove_file(&path).unwrap();
        let ids: Vec<_> = named.unwrap().into_iter().map(|item| item.id).collect();
        assert_eq!(ids, ["item-0000", "42"]);
        for error in refused {
            assert!(
                error.contains("line 2") && error.contains("`id`"),
                "{error}"
            );
        }
    }

    #[test]
    fn parses_models_remove() {
        let cli = Cli::try_parse_from(["opctl", "models", "remove", "embedding"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Models { command: ModelsCommand::Remove { catalog_id } }
                if catalog_id == "embedding"
        ));
    }

    #[test]
    fn verify_embedding_response_accepts_truncated_row_with_disclosure() {
        let submitted = vec![
            SubmittedItem {
                id: "w100".to_string(),
                text: "over cap long text".to_string(),
            },
            SubmittedItem {
                id: "w101".to_string(),
                text: "short".to_string(),
            },
        ];
        let w100_submitted_sha = hex::encode(Sha256::digest(b"over cap long text"));
        let w100_content_sha = hex::encode(Sha256::digest(b"over cap"));
        let w101_sha = hex::encode(Sha256::digest(b"short"));
        let response = json!({
            "result": {
                "fingerprint": "fp1",
                "table_epoch": 0,
                "dims": 2,
                "vectors": [
                    {
                        "id": "w100",
                        "vector": [1.0, 2.0],
                        "submitted_sha256": w100_submitted_sha,
                        "content_sha256": w100_content_sha,
                    },
                    {
                        "id": "w101",
                        "vector": [3.0, 4.0],
                        "submitted_sha256": w101_sha,
                        "content_sha256": w101_sha,
                    }
                ],
                "truncation_disclosures": [
                    {
                        "submitted_tokens": 10,
                        "effective_tokens": 5,
                        "truncated": true,
                    },
                    {
                        "submitted_tokens": 1,
                        "effective_tokens": 1,
                        "truncated": false,
                    }
                ]
            }
        });
        assert!(verify_embedding_response(&response, &submitted).is_ok());
    }

    #[test]
    fn verify_embedding_response_rejects_diverged_submitted_sha256() {
        let submitted = vec![SubmittedItem {
            id: "w100".to_string(),
            text: "real text".to_string(),
        }];
        let response = json!({
            "result": {
                "fingerprint": "fp1",
                "table_epoch": 0,
                "dims": 2,
                "vectors": [
                    {
                        "id": "w100",
                        "vector": [1.0, 2.0],
                        "submitted_sha256": "wrong_hash",
                        "content_sha256": "wrong_hash",
                    }
                ],
                "truncation_disclosures": [
                    {
                        "submitted_tokens": 2,
                        "effective_tokens": 2,
                        "truncated": false,
                    }
                ]
            }
        });
        let error = verify_embedding_response(&response, &submitted).unwrap_err();
        assert!(error.to_string().contains("diverged"));
    }

    #[test]
    fn verify_embedding_response_rejects_undisclosed_content_sha256_difference() {
        let submitted = vec![SubmittedItem {
            id: "w100".to_string(),
            text: "test text".to_string(),
        }];
        let submitted_sha = hex::encode(Sha256::digest(b"test text"));
        let response = json!({
            "result": {
                "fingerprint": "fp1",
                "table_epoch": 0,
                "dims": 2,
                "vectors": [
                    {
                        "id": "w100",
                        "vector": [1.0, 2.0],
                        "submitted_sha256": submitted_sha,
                        "content_sha256": "different_hash",
                    }
                ],
                "truncation_disclosures": [
                    {
                        "submitted_tokens": 2,
                        "effective_tokens": 2,
                        "truncated": false,
                    }
                ]
            }
        });
        let error = verify_embedding_response(&response, &submitted).unwrap_err();
        assert!(error.to_string().contains("diverged"));
    }

    #[test]
    fn models_list_table_labels_only_runnable_experimental_lanes() {
        let catalog = json!({"result":{"models":[{
            "id":"model", "task":"embed", "download_bytes":100, "install_state":"installed",
            "backends":[
                {"lane_id":"model-vulkan", "runnable":true, "experimental":true},
                {"lane_id":"model-cuda", "runnable":true},
                {"lane_id":"model-metal", "runnable":false, "experimental":true}
            ]
        }]}});
        let list =
            json!({"result":{"models":[{"model_id":"model-vulkan", "default_for_task":"embed"}]}});
        let table = render_models_list(&catalog, &list);
        assert!(table.contains("model-vulkan (default) (experimental), model-cuda"));
        assert!(!table.contains("models download"));
        assert_eq!(table.matches("experimental").count(), 1);
        assert!(!table.contains("model-metal"));
    }

    #[test]
    fn models_list_says_how_to_add_a_lane_that_runs_since_the_download() {
        let catalog = json!({"result":{"models":[{
            "id":"model", "task":"embed", "download_bytes":100, "install_state":"not_installed",
            "backends":[
                {"lane_id":"model-cuda", "runnable":true, "installed":false},
                {"lane_id":"model-vulkan", "runnable":true, "installed":true}
            ]
        }]}});
        let table = render_models_list(&catalog, &json!({"result":{"models":[]}}));
        assert!(table.contains("installed in part"), "{table}");
        assert!(
            table.contains("`ck synapse models download model`"),
            "{table}"
        );
    }

    #[test]
    fn models_list_table_renders_human_sizes_states_and_default_lane() {
        let sample: Value = serde_json::from_str(include_str!(
            "../../synapse-module/tests/samples/models-list-default-v1/both-tasks-marked.json"
        ))
        .expect("list sample is JSON");
        let list = &sample["response"];
        let catalog = json!({
            "result": {
                "catalog_revision": 2,
                "models": [
                    {
                        "id": "paddleocr-vl-1.8",
                        "task": "read_page",
                        "download_bytes": 0,
                        "install_state": "not_installed",
                        "backends": [
                            {"backend": "metal", "lane_id": "paddleocr-vl-1.8-metal", "runnable": false}
                        ]
                    },
                    {
                        "id": "parakeet-tdt-0.6b-v3",
                        "task": "transcribe",
                        "install_state": "not_installed",
                        "download": {"state": "downloading", "bytes_done": 1839u64, "bytes_total": 2508u64}
                    },
                    {
                        "id": "gte-reranker-modernbert-base",
                        "task": "rerank",
                        "download_bytes": 602021540u64,
                        "install_state": "not_installed",
                        "backends": [
                            {"backend": "metal", "lane_id": "gte-reranker-modernbert-base-metal", "runnable": true},
                            {"backend": "cuda", "lane_id": "gte-reranker-modernbert-base-cuda", "runnable": false}
                        ]
                    },
                    {
                        "id": "qwen3-embedding-0.6b",
                        "task": "embed",
                        "download_bytes": 1203010121u64,
                        "install_state": "installed",
                        "backends": [
                            {"backend": "metal", "lane_id": "qwen3-embedding-0.6b-metal", "runnable": true},
                            {"backend": "cuda", "lane_id": "qwen3-embedding-0.6b-cuda", "runnable": true}
                        ]
                    }
                ]
            }
        });
        let table = render_models_list(&catalog, list);
        let header = table.lines().next().expect("table has a header");
        assert!(header.contains("id"));
        assert!(header.contains("lanes"));
        let page = table
            .lines()
            .find(|row| row.starts_with("paddleocr-vl-1.8"))
            .unwrap();
        assert!(
            page.split_whitespace()
                .skip(1)
                .eq(["read", "page", "-", "not", "installed", "-"]),
            "{page}"
        );
        assert!(table.contains("1.2 GB"), "qwen size renders in GB: {table}");
        assert!(
            table.contains("not installed"),
            "not_installed renders with a space: {table}"
        );
        assert!(
            table.contains("downloading, 73 %"),
            "a running download shows its progress: {table}"
        );
        assert!(
            table.contains("qwen3-embedding-0.6b-metal (default)"),
            "default lane is marked: {table}"
        );
        assert!(
            !table.contains("download_bytes"),
            "table replaces raw JSON: {table}"
        );
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(1203010121), "1.2 GB");
        let removed = render_models_remove(&json!({
            "result": {"catalog_id": "gte-modernbert-base", "freed_bytes": 301624796u64}
        }));
        assert_eq!(removed, "gte-modernbert-base removed; freed 301.6 MB");
    }
}
