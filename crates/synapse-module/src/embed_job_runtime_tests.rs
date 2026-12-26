#![cfg(test)]

use super::*;

#[test]
fn request_digest_names_the_lane_the_constraints_and_the_ordered_content() {
    let item = |id: &str, text: &str| EmbedBatchItem {
        id: id.into(),
        text: text.into(),
    };
    let digest =
        |lane: &str, fingerprint: &str, required: Option<&str>, items: &[EmbedBatchItem]| {
            let constraints = EmbedConstraints {
                required_fingerprint: required.map(str::to_owned),
                ..EmbedConstraints::default()
            };
            compute_request_digest("embed.batch", lane, fingerprint, &constraints, items)
        };
    let items = [item("a", "first"), item("b", "second")];
    let same = digest("lane", "fp", None, &items);
    assert_eq!(same, digest("lane", "fp", None, &items));
    for other in [
        digest("other-lane", "fp", None, &items),
        digest("lane", "other-fp", None, &items),
        digest("lane", "fp", Some("fp"), &items),
        digest("lane", "fp", Some(""), &items),
        digest(
            "lane",
            "fp",
            None,
            &[item("b", "second"), item("a", "first")],
        ),
        digest(
            "lane",
            "fp",
            None,
            &[item("a", "changed"), item("b", "second")],
        ),
    ] {
        assert_ne!(same, other);
    }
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
