#![cfg(test)]

use super::*;

#[test]
fn embed_query_ignores_retired_accept_declared() {
    let params: EmbedQueryParams = serde_json::from_value(json!({
        "text": "query", "accept_declared": false
    }))
    .expect("published callers still send accept_declared on embed.query");
    assert_eq!(params.text, "query");
}

#[test]
fn embed_batch_ignores_retired_accept_declared() {
    let params: EmbedBatchParams = serde_json::from_value(json!({
        "texts": ["query"], "accept_declared": false
    }))
    .expect("published callers still send accept_declared on embed.batch");
    assert_eq!(params.texts, ["query"]);
}

#[test]
fn rerank_score_ignores_retired_accept_declared() {
    let params: RerankScoreParams = serde_json::from_value(json!({
        "query": "query", "candidates": ["document"], "accept_declared": false
    }))
    .expect("published callers still send accept_declared on rerank.score");
    assert_eq!(params.query, "query");
    assert_eq!(params.candidates, ["document"]);
}
