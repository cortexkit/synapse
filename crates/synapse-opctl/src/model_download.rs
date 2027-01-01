use std::{ops::AsyncFnMut, time::Duration};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use subc_client_rs::SubcConsumer;
use subc_protocol::BindIdentity;

use crate::{
    call, emit_output, ensure_no_error_envelope, human_bytes, print_line, response_error,
    CommandOutput, EngineAway,
};

const POLL_INTERVAL: Duration = Duration::from_secs(1);
/// How long the command waits for the engine to come back after a restart.
const RESTART_LIMIT: Duration = Duration::from_secs(10 * 60);

pub(super) async fn run(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    catalog_id: &str,
    backend: Option<&str>,
    raw_json: bool,
) -> Result<()> {
    let download = async {
        let mut last_progress = String::new();
        let (output, outcome) = download_and_watch(
            catalog_id,
            backend,
            async |method, params| call(consumer, identity, method, params).await,
            POLL_INTERVAL,
            |line| {
                if !raw_json && line != last_progress {
                    // Not on standard error: PowerShell shows everything there in
                    // red, like a fault.
                    print_line(format_args!("{catalog_id}: {line}"));
                    last_progress = line;
                }
            },
        )
        .await?;

        if raw_json {
            emit_output(&output, true)?;
        }
        match outcome {
            Outcome::Committed => {
                if !raw_json {
                    let lanes = installed_lanes(consumer, identity, catalog_id).await;
                    match lanes {
                        Ok(lanes) => {
                            print_line(format_args!("{catalog_id} is installed; lanes: {lanes}"))
                        }
                        Err(error) => print_line(format_args!(
                            "{catalog_id} is installed; could not list lanes: {error:#}"
                        )),
                    }
                }
                Ok(())
            }
            Outcome::Failed => {
                let status = &output.primary()["result"];
                let code = status["error"]["code"].as_str().unwrap_or("unknown");
                let message = status["error"]["message"]
                    .as_str()
                    .unwrap_or("no failure message returned");
                bail!("{catalog_id}: download failed (code={code}): {message}");
            }
            Outcome::Cancelled => bail!("{catalog_id}: download cancelled"),
            Outcome::Refused => ensure_no_error_envelope(&output),
        }
    };

    tokio::select! {
        biased;
        signal = tokio::signal::ctrl_c() => {
            signal.context("listen for Ctrl-C")?;
            let backend = backend.map(|backend| format!(" --backend {backend}")).unwrap_or_default();
            bail!("stopped watching {catalog_id}. An accepted download continues in the background. \
                   Run `ck synapse models download {catalog_id}{backend}` again to resume watching, \
                   or `ck synapse models cancel {catalog_id}` to stop the download.");
        }
        result = download => result,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Committed,
    Failed,
    Cancelled,
    Refused,
}

async fn download_and_watch(
    catalog_id: &str,
    backend: Option<&str>,
    mut request: impl AsyncFnMut(&'static str, Value) -> Result<CommandOutput>,
    interval: Duration,
    mut progress: impl FnMut(String),
) -> Result<(CommandOutput, Outcome)> {
    // Let Synapse derive the key from the catalog ID and manifest. Asking again
    // attaches to an active job, continues what an ended one left, or checks
    // the files if the model is installed.
    let mut params = json!({ "catalog_id": catalog_id });
    if let Some(backend) = backend {
        params["backend"] = json!(backend);
    }
    let mut output = request("models.download", params.clone()).await?;
    loop {
        let watched = watch(output, &mut request, interval, &mut progress).await;
        match &watched {
            Ok((ended, Outcome::Failed))
                if ended.primary()["result"]["error"]["code"] == "module_restarted" => {}
            Err(error) if error.is::<EngineAway>() => {}
            _ => return watched,
        }
        progress("the Local AI Engine restarted; waiting for it to continue the download".into());
        let since = tokio::time::Instant::now();
        output = loop {
            tokio::time::sleep(interval).await;
            match request("models.download", params.clone()).await {
                Err(error) if error.is::<EngineAway>() && since.elapsed() < RESTART_LIMIT => {}
                answer => break answer?,
            }
        };
    }
}

/// Follows the job named in a `models.download` reply to its end.
async fn watch(
    mut output: CommandOutput,
    request: &mut impl AsyncFnMut(&'static str, Value) -> Result<CommandOutput>,
    interval: Duration,
    progress: &mut impl FnMut(String),
) -> Result<(CommandOutput, Outcome)> {
    if refused(&output) {
        return Ok((output, Outcome::Refused));
    }
    let job_id = output.primary()["result"]["job_id"]
        .as_str()
        .context("models.download reply omitted job_id")?
        .to_owned();

    loop {
        if refused(&output) {
            return Ok((output, Outcome::Refused));
        }
        let status = &output.primary()["result"];
        let outcome = match status["state"].as_str() {
            Some("committed") => Outcome::Committed,
            Some("failed") => Outcome::Failed,
            Some("cancelled") => Outcome::Cancelled,
            Some("queued" | "downloading" | "verifying") => {
                progress(progress_line(status));
                tokio::time::sleep(interval).await;
                output = request("model.status", json!({ "job_id": job_id })).await?;
                continue;
            }
            state => bail!("download job {job_id} returned an unrecognized state: {state:?}"),
        };
        return Ok((output, outcome));
    }
}

/// A failed job also carries an error, but beside its state.
fn refused(output: &CommandOutput) -> bool {
    let reply = output.primary();
    response_error(reply).is_some() && reply["result"]["state"].is_null()
}

fn progress_line(status: &Value) -> String {
    let state = short_state(status).unwrap_or_default();
    match status["bytes_total"].as_u64() {
        Some(total) if state.ends_with('%') => format!("{state} of {}", human_bytes(total)),
        _ => state,
    }
}

/// What a running download is doing, such as "downloading, 73 %", from its
/// `model.status`. None if it has ended.
pub(super) fn short_state(status: &Value) -> Option<String> {
    let state = match status["state"].as_str()? {
        "queued" => return Some("waiting to download".into()),
        "downloading" => "downloading",
        "verifying" => "checking",
        _ => return None,
    };
    let percent = status["bytes_done"]
        .as_u64()
        .zip(status["bytes_total"].as_u64().filter(|&total| total > 0))
        .map(|(done, total)| u128::from(done) * 100 / u128::from(total));
    Some(match percent {
        Some(percent) => format!("{state}, {percent} %"),
        None => state.into(),
    })
}

async fn installed_lanes(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    catalog_id: &str,
) -> Result<String> {
    // Job status has no lane IDs; the catalog reports current installs per backend.
    let catalog = call(
        consumer,
        identity,
        "models.catalog",
        json!({ "query": catalog_id, "include_preview": true }),
    )
    .await?;
    ensure_no_error_envelope(&catalog)?;
    let backends = catalog
        .primary()
        .pointer("/result/models")
        .and_then(Value::as_array)
        .and_then(|models| models.iter().find(|model| model["id"] == catalog_id))
        .and_then(|model| model["backends"].as_array())
        .context("catalog reply omitted the requested model's backends")?;
    let lanes: Vec<_> = backends
        .iter()
        .filter(|backend| backend["installed"] == true && backend["runnable"] == true)
        .filter_map(|backend| backend["lane_id"].as_str())
        .collect();
    if lanes.is_empty() {
        bail!("no runnable installed lanes reported by the catalog");
    }
    Ok(lanes.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn watches_model_download_until_commit_and_accepts_committed_replay() {
        let catalog_id = "gte-modernbert-base";
        let job_id = "download-job-1";
        let status_params = json!({ "job_id": job_id });
        let download_params = json!({ "catalog_id": catalog_id });
        let committed =
            json!({ "kind": "models.download", "job_id": job_id, "state": "committed" });
        let replay = json!({ "job_id": job_id, "state": "committed" });
        let mut replies = [
            ("models.download", download_params.clone(), json!({ "job_id": job_id, "state": "queued" })),
            ("model.status", status_params.clone(), json!({ "kind": "models.download", "job_id": job_id, "state": "downloading", "bytes_done": 2, "bytes_total": 3 })),
            ("model.status", status_params.clone(), json!({ "kind": "models.download", "job_id": job_id, "state": "verifying" })),
            ("model.status", status_params, committed.clone()),
            ("models.download", download_params, replay.clone()),
        ]
        .into_iter();
        let mut request = async |method, params| {
            let (expected_method, expected_params, reply) =
                replies.next().expect("unexpected extra call");
            assert_eq!(method, expected_method);
            assert_eq!(params, expected_params);
            Ok(CommandOutput::one(json!({ "result": reply })))
        };
        let mut progress = Vec::new();

        let (output, outcome) =
            download_and_watch(catalog_id, None, &mut request, Duration::ZERO, |line| {
                progress.push(line)
            })
            .await
            .unwrap();
        assert_eq!(outcome, Outcome::Committed);
        assert_eq!(output.primary(), &json!({ "result": committed }));
        assert_eq!(
            progress,
            [
                "waiting to download",
                "downloading, 66 % of 3 B",
                "checking"
            ]
        );

        let (output, outcome) =
            download_and_watch(catalog_id, None, &mut request, Duration::ZERO, |_| {
                panic!("committed replay should not emit progress")
            })
            .await
            .unwrap();
        assert_eq!(outcome, Outcome::Committed);
        assert_eq!(output.primary(), &json!({ "result": replay }));
        assert!(replies.next().is_none());
    }

    /// The engine restarts twice: once so quickly that only the ended job tells,
    /// and once while the command asks, which gets no answer for a while.
    #[tokio::test]
    async fn an_engine_restart_makes_the_command_ask_again() {
        let failed = |code: &str| {
            Ok(json!({"job_id": "one", "state": "failed", "error": {"code": code, "message": ""}}))
        };
        let running = |job: &str| Ok(json!({"job_id": job, "state": "downloading"}));
        let away = || Err(EngineAway("not reachable".into()).into());
        let mut replies = [
            ("models.download", running("one")),
            ("model.status", failed("module_restarted")),
            ("models.download", running("two")),
            ("model.status", away()),
            ("models.download", away()),
            ("models.download", away()),
            ("models.download", running("three")),
            (
                "model.status",
                Ok(json!({"job_id": "three", "state": "committed"})),
            ),
        ]
        .into_iter();
        let mut waits = 0;
        let (output, outcome) = download_and_watch(
            "gte-modernbert-base",
            Some("metal"),
            async |method, params| {
                let (expected, reply): (_, Result<Value>) =
                    replies.next().expect("unexpected extra call");
                assert_eq!(method, expected);
                if method == "models.download" {
                    assert_eq!(
                        params,
                        json!({"catalog_id":"gte-modernbert-base","backend":"metal"})
                    );
                }
                reply.map(|reply| CommandOutput::one(json!({ "result": reply })))
            },
            Duration::ZERO,
            |line| waits += usize::from(line.contains("restarted")),
        )
        .await
        .unwrap();
        assert_eq!(outcome, Outcome::Committed);
        assert_eq!(output.primary()["result"]["job_id"], "three");
        assert_eq!(waits, 2);
        assert!(replies.next().is_none());
    }

    #[tokio::test]
    async fn an_engine_that_does_not_run_at_all_is_an_error_at_once() {
        let error = download_and_watch(
            "gte-modernbert-base",
            None,
            async |_, _| Err(EngineAway("not reachable".into()).into()),
            Duration::ZERO,
            |_| panic!("no progress without an answer"),
        )
        .await
        .unwrap_err();
        assert!(error.is::<EngineAway>());
    }
}
