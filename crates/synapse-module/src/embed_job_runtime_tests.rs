#![cfg(test)]

use super::*;

#[test]
fn request_digest_is_canonical_and_binds_order_and_content() {
    let items = vec![
        ("a".to_string(), sha256_hex(b"first")),
        ("b".to_string(), sha256_hex(b"second")),
    ];
    let constraints_a: Value = serde_json::from_str(r#"{"z":1,"a":true}"#).unwrap();
    let constraints_b: Value = serde_json::from_str(r#"{"a":true,"z":1}"#).unwrap();
    let local = compute_request_digest("embed.batch", "model", &constraints_a, &items);
    assert_eq!(
        local,
        compute_request_digest("embed.batch", "model", &constraints_b, &items)
    );
    let mut reordered = items.clone();
    reordered.reverse();
    assert_ne!(
        local,
        compute_request_digest("embed.batch", "model", &constraints_a, &reordered)
    );
    let mut changed = items;
    changed[0].1 = sha256_hex(b"changed");
    assert_ne!(
        local,
        compute_request_digest("embed.batch", "model", &constraints_a, &changed)
    );
}

#[test]
fn batch_token_cost_tracks_actual_token_id_chunks() {
    let batch = TokenBatch {
        items: vec![vec![1, 2, 3], Vec::new(), vec![4, 5]],
    };

    assert_eq!(batch_token_cost(&batch), 6);
}

#[test]
fn engine_batch_plan_sorts_and_caps_uninterruptible_work() {
    let batch = TokenBatch {
        items: (0..16).map(|index| vec![index as u32; 300]).collect(),
    };
    let planned = plan_embedding_engine_batches(&batch, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);

    assert_eq!(planned.iter().map(Vec::len).collect::<Vec<_>>(), [8, 8]);
    let flattened = planned.into_iter().flatten().collect::<Vec<_>>();
    assert_eq!(flattened, (0..16).collect::<Vec<_>>());
}

#[test]
fn engine_batch_plan_respects_token_budget_before_row_cap() {
    let batch = TokenBatch {
        items: (0..8).map(|index| vec![index as u32; 512]).collect(),
    };
    let planned = plan_embedding_engine_batches(&batch, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);

    assert_eq!(planned.iter().map(Vec::len).collect::<Vec<_>>(), [6, 2]);
}
