use std::ops::AsyncFnMut;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use subc_client_rs::SubcConsumer;
use subc_protocol::BindIdentity;

use crate::{call, emit_output, ensure_no_error_envelope, print_line, CommandOutput};

pub(super) async fn run(
    consumer: &SubcConsumer,
    identity: &BindIdentity,
    catalog_id: &str,
    raw_json: bool,
) -> Result<()> {
    let (output, message) = cancel(catalog_id, async |method, params| {
        call(consumer, identity, method, params).await
    })
    .await?;
    if raw_json {
        return emit_output(&output, true);
    }
    print_line(message);
    Ok(())
}

async fn cancel(
    catalog_id: &str,
    mut request: impl AsyncFnMut(&'static str, Value) -> Result<CommandOutput>,
) -> Result<(CommandOutput, String)> {
    let catalog = request(
        "models.catalog",
        json!({ "query": catalog_id, "include_preview": true }),
    )
    .await?;
    ensure_no_error_envelope(&catalog)?;
    let model = catalog
        .primary()
        .pointer("/result/models")
        .and_then(Value::as_array)
        .and_then(|models| models.iter().find(|model| model["id"] == catalog_id));
    let Some(model) = model else {
        bail!("there is no model {catalog_id}; run `ck synapse models list` to see the model ids");
    };
    let Some(job_id) = model["download_job_id"].as_str() else {
        let idle = json!({ "result": { "catalog_id": catalog_id, "state": "not_running" } });
        return Ok((
            CommandOutput::one(idle),
            format!("No download of {catalog_id} is running."),
        ));
    };
    let output = request("models.download.cancel", json!({ "job_id": job_id })).await?;
    ensure_no_error_envelope(&output)?;
    let state = output.primary()["result"]["state"]
        .as_str()
        .context("the cancel reply omitted the state of the download")?;
    // The download may have ended after the catalog was read.
    let message = match state {
        "cancelled" => format!("The download of {catalog_id} is cancelled."),
        "committed" => format!(
            "The download of {catalog_id} had already finished, so the model is installed. \
             Run `ck synapse models remove {catalog_id}` to remove it."
        ),
        "failed" => format!("The download of {catalog_id} had already failed."),
        other => bail!("the download of {catalog_id} is still {other}; try again"),
    };
    Ok((output, message))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn answer(job: Option<&str>, state: &str) -> Result<(CommandOutput, String)> {
        cancel("model", async |method, params| {
            let result = match method {
                "models.catalog" => {
                    assert_eq!(params, json!({ "query": "model", "include_preview": true }));
                    // The query is a substring search, so other models match too.
                    let mut row = json!({ "id": "model" });
                    if let Some(job) = job {
                        row["download_job_id"] = json!(job);
                    }
                    json!({ "models": [
                        { "id": "model-large", "download_job_id": "other" }, row
                    ] })
                }
                "models.download.cancel" => {
                    assert_eq!(params, json!({ "job_id": job.expect("no job to cancel") }));
                    json!({ "job_id": job, "state": state })
                }
                other => panic!("unexpected call {other}"),
            };
            Ok(CommandOutput::one(json!({ "result": result })))
        })
        .await
    }

    #[tokio::test]
    async fn cancels_the_download_of_exactly_this_model() {
        let (output, message) = answer(Some("job-1"), "cancelled").await.unwrap();
        assert_eq!(output.primary()["result"]["job_id"], "job-1");
        assert_eq!(message, "The download of model is cancelled.");
    }

    #[tokio::test]
    async fn says_plainly_when_nothing_was_left_to_cancel() {
        let (_, message) = answer(None, "").await.unwrap();
        assert_eq!(message, "No download of model is running.");
        let (_, message) = answer(Some("job-1"), "committed").await.unwrap();
        assert!(message.contains("had already finished"), "{message}");

        let error = cancel("missing", async |_, _| {
            Ok(CommandOutput::one(json!({ "result": { "models": [] } })))
        })
        .await
        .unwrap_err()
        .to_string();
        assert!(error.contains("there is no model missing"), "{error}");
    }
}
