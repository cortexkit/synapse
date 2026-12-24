use std::ops::AsyncFnMut;

use anyhow::Result;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{response_error, CommandOutput, SubmittedItem};

/// Keys tried before a conflict is reported.
const KEYS: usize = 4;

/// Send the texts with a key made from the model and the texts, so that the same
/// command finds the job that it started before.
pub(super) async fn submit(
    model: &str,
    items: &[SubmittedItem],
    mut request: impl AsyncFnMut(Value) -> Result<CommandOutput>,
) -> Result<CommandOutput> {
    let wire_items = items
        .iter()
        .map(|item| json!({ "id": item.id, "text": item.text }))
        .collect::<Vec<_>>();
    let mut params = json!({ "model": model, "items": wire_items });
    let digest = hex::encode(Sha256::digest(serde_json::to_vec(&params)?));
    let mut attempt = 0;
    loop {
        params["request_key"] = json!(format!("ck-synapse-embed:{digest}:{attempt}"));
        let output = request(params.clone()).await?;
        attempt += 1;
        // The engine keeps a finished job for a day. If the model name has since
        // come to mean another lane, or the lane's fingerprint has changed, the
        // engine refuses the old key, and the person has no way to choose a new one.
        let conflict = response_error(output.primary())
            .is_some_and(|error| error["code"] == "idempotency_conflict");
        if !conflict || attempt == KEYS {
            return Ok(output);
        }
    }
}

/// What to tell a person whose texts became a background job.
pub(super) fn job_view(response: &Value) -> Option<String> {
    let result = response.get("result")?;
    let id = result["job_id"].as_str()?;
    let state = result["state"].as_str()?;
    Some(format!(
        "job {id} is {state}\nRun `ck synapse job status {id}` to see its progress, \
         and `ck synapse job pages {id}` to print the vectors that are ready."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items(texts: &[&str]) -> Vec<SubmittedItem> {
        texts
            .iter()
            .enumerate()
            .map(|(index, text)| SubmittedItem {
                id: format!("item-{index:04}"),
                text: (*text).to_owned(),
            })
            .collect()
    }

    async fn sent_keys(texts: &[&str], conflicts: usize) -> (Vec<String>, CommandOutput) {
        let mut keys = Vec::new();
        let output = submit("model", &items(texts), async |params: Value| {
            assert_eq!(params["model"], "model");
            assert_eq!(params["items"].as_array().unwrap().len(), texts.len());
            keys.push(params["request_key"].as_str().unwrap().to_owned());
            let result = if keys.len() <= conflicts {
                json!({ "error": { "code": "idempotency_conflict" } })
            } else {
                json!({ "job_id": "job-1", "state": "queued" })
            };
            Ok(CommandOutput::one(json!({ "result": result })))
        })
        .await
        .unwrap();
        (keys, output)
    }

    #[tokio::test]
    async fn the_same_texts_get_the_same_key_and_the_job_is_shown() {
        let (first, output) = sent_keys(&["a", "b"], 0).await;
        assert_eq!(first.len(), 1);
        assert_eq!(sent_keys(&["a", "b"], 0).await.0, first);
        assert_ne!(sent_keys(&["ab"], 0).await.0, first);
        let view = job_view(output.primary()).unwrap();
        assert!(view.starts_with("job job-1 is queued\n"), "{view}");
        assert!(view.contains("`ck synapse job pages job-1`"), "{view}");
    }

    #[tokio::test]
    async fn a_key_kept_for_older_results_is_replaced_the_same_way_every_time() {
        let (keys, output) = sent_keys(&["a"], 1).await;
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);
        assert!(job_view(output.primary()).is_some());
        assert_eq!(sent_keys(&["a"], 1).await.0, keys);

        let (keys, output) = sent_keys(&["a"], usize::MAX).await;
        assert_eq!(keys.len(), KEYS);
        assert!(response_error(output.primary()).is_some());
    }
}
