use super::*;
use std::collections::VecDeque;
use std::time::Duration;

struct Stub {
    replies: VecDeque<Value>,
    calls: Vec<String>,
    params: Vec<Value>,
}

impl Client for Stub {
    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.calls.push(method.into());
        self.params.push(params);
        Ok(self.replies.pop_front().expect("unexpected request"))
    }
}

fn pin() -> Pin {
    Pin {
        lane_id: "qwen3-asr-1.7b-metal".into(),
        fingerprint: "pinned".into(),
        engine_revision: "rev".into(),
        limits: parity::Limits {
            duration_ms: 600_000,
            resident_device_bytes: 1,
            resident_host_bytes: 1,
            peak_device_bytes: 1,
        },
    }
}

#[tokio::test]
async fn served_submission_waits_out_a_cold_lane() {
    let loading = json!({"error":{"code":"model_loading","class":"transient","retry_after_ms":1}});
    let mut client = Stub {
        replies: VecDeque::from([
            loading,
            json!({"job_id":"job"}),
            json!({"status":"done"}),
            json!({"status":"done"}),
            json!({"text":"Venice.","words":[],"no_speech":false}),
        ]),
        calls: vec![],
        params: vec![],
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let output = served(
        &mut client,
        &pin(),
        "clip",
        &json!({}),
        &json!({"terms":[]}),
        false,
        deadline,
    )
    .await
    .unwrap();
    assert_eq!(output["text"], "Venice.");
    assert_eq!(output["words"], json!([]));
    assert!(client.params[0]["input"].get("words").is_none());
    assert_eq!(
        client.calls,
        [
            "media.submit",
            "media.submit",
            "media.status",
            "media.status",
            "media.result"
        ]
    );
}

#[tokio::test]
async fn served_in_limit_refusal_names_the_error() {
    let refused = json!({"error":{"code":"unsupported","class":"permanent","detail":{"field":"input.language"}}});
    let mut client = Stub {
        replies: VecDeque::from([refused]),
        calls: vec![],
        params: vec![],
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let error = served(
        &mut client,
        &pin(),
        "clip",
        &json!({}),
        &json!({"terms":[]}),
        false,
        deadline,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("unsupported"), "{error}");
}

#[test]
fn full_name_list_joins_the_cases_without_repeating_a_name() {
    let cases = [
        json!({"id":"none","terms":[]}),
        json!({"id":"a","terms":["Venice","Oslo"]}),
        json!({"id":"b","terms":["Oslo","Lima","Quito"]}),
    ];
    assert_eq!(
        full_name_list(&cases, 3).unwrap(),
        [json!("Venice"), json!("Oslo"), json!("Lima")]
    );
    assert!(full_name_list(&cases, 5).is_err());
}

#[tokio::test]
async fn served_bias_terms_carry_the_contract_weight() {
    let mut client = Stub {
        replies: VecDeque::from([
            json!({"job_id":"job"}),
            json!({"status":"done"}),
            json!({"status":"done"}),
            json!({"text":"Venice.","words":[],"no_speech":false,
                "bias_applied":{"terms_used":1,"terms_dropped":0,"prompt_used":false}}),
        ]),
        calls: vec![],
        params: vec![],
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    served(
        &mut client,
        &pin(),
        "clip",
        &json!({}),
        &json!({"terms":["Venice"]}),
        false,
        deadline,
    )
    .await
    .unwrap();
    assert_eq!(
        client.params[0]["input"]["bias"]["terms"],
        json!([{"text":"Venice","weight":1.0}])
    );
}

#[tokio::test]
async fn served_empty_result_counts_only_where_the_reference_is_empty() {
    let failed =
        json!({"status":"failed","failure":{"code":"engine_empty_result","class":"transient"}});
    for (reference_empty, expect_ok) in [(true, true), (false, false)] {
        let mut client = Stub {
            replies: VecDeque::from([json!({"job_id":"job"}), failed.clone(), failed.clone()]),
            calls: vec![],
            params: vec![],
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let result = served(
            &mut client,
            &pin(),
            "noise-03",
            &json!({}),
            &json!({"terms":[]}),
            reference_empty,
            deadline,
        )
        .await;
        assert_eq!(result.is_ok(), expect_ok, "{result:?}");
        if expect_ok {
            assert_eq!(result.unwrap()["text"], "");
        }
    }
}

#[test]
fn only_a_present_empty_reference_counts_as_empty() {
    assert!(reference_is_empty(&json!({"text":" "})));
    assert!(!reference_is_empty(&json!({"text":"Venice."})));
    // Over-limit refusal traces carry no text.
    assert!(!reference_is_empty(
        &json!({"id":"over-limit","refusal":"input_too_large"})
    ));
}

#[tokio::test]
async fn served_over_limit_audio_fails_the_admitted_job() {
    let failure =
        json!({"code":"input_too_large","class":"permanent","detail":{"field":"input.audio"}});
    let mut client = Stub {
        replies: VecDeque::from([
            json!({"job_id":"job"}),
            json!({"status":"failed","failure":failure.clone()}),
        ]),
        calls: vec![],
        params: vec![],
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let case = json!({"terms":[],"refusal":"input_too_large"});
    let output = served(
        &mut client,
        &pin(),
        "over-limit",
        &json!({}),
        &case,
        false,
        deadline,
    )
    .await
    .unwrap();
    assert_eq!(output, failure);
}
