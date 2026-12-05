use serde_json::{json, Map};

use super::{
    error_payload, result_outcome, HandlerOutcome, ModuleState, StableError, WireOperationError,
};

pub(super) fn refuse_rerank(
    state: &ModuleState,
    candidates: usize,
    tokens: Option<u64>,
) -> HandlerOutcome {
    let inline = &state.runtime.inline;
    let message = if let Some(tokens) = tokens {
        format!(
            "rerank.score token budget {tokens} exceeds inline budget {}",
            inline.max_tokens
        )
    } else {
        format!(
            "rerank.score candidate count {candidates} exceeds inline budget {}",
            inline.max_items
        )
    };
    refuse(state, "rerank.score", tokens, Some(candidates), message)
}

pub(super) fn refuse_microllm(state: &ModuleState, tokens: u64) -> HandlerOutcome {
    let message = format!(
        "microllm.oneshot token budget {tokens} exceeds inline budget {}",
        state.runtime.inline.max_tokens
    );
    refuse(state, "microllm.oneshot", Some(tokens), None, message)
}

fn refuse(
    state: &ModuleState,
    method: &str,
    tokens: Option<u64>,
    candidates: Option<usize>,
    message: String,
) -> HandlerOutcome {
    let max_tokens = state.runtime.inline.max_tokens;
    let max_candidates = candidates.map(|_| state.runtime.inline.max_items);
    let mut details = Map::from_iter([("max_tokens".into(), json!(max_tokens))]);
    if let Some(tokens) = tokens {
        details.insert("tokens".into(), json!(tokens));
    }
    if let Some((candidates, max_candidates)) = candidates.zip(max_candidates) {
        details.insert("candidates".into(), json!(candidates));
        details.insert("max_candidates".into(), json!(max_candidates));
    }

    let error = WireOperationError::from_stable(
        StableError::request_too_large().with_details(details),
        message,
    );
    state
        .runtime
        .admission_telemetry
        .record_refusal(&error.code);
    tracing::info!(
        target: "admission",
        method,
        code = error.code.as_str(),
        tokens,
        max_tokens,
        candidates,
        max_candidates,
        "request refused"
    );
    result_outcome(error_payload(state, error))
}
