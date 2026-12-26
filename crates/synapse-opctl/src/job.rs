use std::ops::AsyncFnMut;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::{response_error, CommandOutput, JobCommand};

/// Reads what the engine has of a job. `request` sends one `embed.result`.
pub(super) async fn read(
    command: &JobCommand,
    mut request: impl AsyncFnMut(Value) -> Result<CommandOutput>,
) -> Result<CommandOutput> {
    let (id, mut output) = match command {
        JobCommand::Status { id } => (id, request(json!({ "job_id": id })).await?),
        JobCommand::Pages { id } => (id, pages(id, &mut request).await?),
    };
    add_failure(id, &mut output, &mut request).await;
    Ok(output)
}

async fn pages(
    job_id: &str,
    request: &mut impl AsyncFnMut(Value) -> Result<CommandOutput>,
) -> Result<CommandOutput> {
    let first = single_response(request(json!({ "job_id": job_id, "page": 0 })).await?)?;
    if response_error(&first).is_some() {
        return Ok(CommandOutput::one(first));
    }
    let available = first
        .pointer("/result/pages_available")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if available == 0 {
        return Ok(CommandOutput::one(first));
    }

    let mut pages = vec![first];
    for page in 1..available {
        let page = u32::try_from(page).context("job has more pages than the wire can address")?;
        let response = single_response(request(json!({ "job_id": job_id, "page": page })).await?)?;
        let failed = response_error(&response).is_some();
        pages.push(response);
        if failed {
            break;
        }
    }
    Ok(CommandOutput {
        responses: pages,
        embedding_components: None,
    })
}

/// The pages that a failed job left have rows and the state, but not the reason.
/// The engine tells that only in answer to the index after the last page. It goes
/// into the last page read, so that the command prints it and ends as failed.
async fn add_failure(
    job_id: &str,
    output: &mut CommandOutput,
    request: &mut impl AsyncFnMut(Value) -> Result<CommandOutput>,
) {
    let Some(last) = output.responses.last_mut() else {
        return;
    };
    let failed = last["result"]["state"]
        .as_str()
        .is_some_and(|state| state.starts_with("failed"));
    if !failed || response_error(last).is_some() {
        return;
    }
    let next = last["result"]["pages_available"].clone();
    // The rows are worth printing even if this question gets no answer.
    let status = request(json!({ "job_id": job_id, "page": next })).await;
    let reason = status
        .ok()
        .and_then(|status| response_error(status.primary()).cloned());
    last["result"]["error"] = reason.map_or_else(
        || json!({ "code": "unknown", "message": "the job failed, but its reason could not be read" }),
        Value::Object,
    );
}

fn single_response(output: CommandOutput) -> Result<Value> {
    output
        .responses
        .into_iter()
        .next()
        .context("Synapse call returned no response envelope")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_job_that_failed_after_some_pages_keeps_its_rows_and_ends_with_the_reason() {
        let id = || "job-1".to_owned();
        for (command, rows) in [
            (JobCommand::Status { id: id() }, 1),
            (JobCommand::Pages { id: id() }, 2),
        ] {
            let output = read(&command, async |params: Value| {
                assert_eq!(params["job_id"], "job-1");
                let page = params["page"].as_u64().unwrap_or(0);
                let mut result = json!({ "state": "failed_transient", "pages_available": 2 });
                if page < 2 {
                    result["vectors"] = json!([{ "id": format!("row-{page}") }]);
                } else {
                    result["error"] =
                        json!({ "code": "engine_crashed", "message": "the worker stopped" });
                }
                Ok(CommandOutput::one(json!({ "result": result })))
            })
            .await
            .unwrap();
            assert_eq!(output.responses.len(), rows);
            let printed = output.json_value().to_string();
            for row in 0..rows {
                assert!(printed.contains(&format!("row-{row}")), "{printed}");
            }
            let error = crate::ensure_no_error_envelope(&output).unwrap_err();
            assert!(error.to_string().contains("the worker stopped"), "{error}");
        }
    }
}
