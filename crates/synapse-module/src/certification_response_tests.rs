#![cfg(test)]

use super::*;

#[test]
fn certify_observation_off_preserves_response_bytes() {
    let mut response = serde_json::json!({"payload": {"vectors": [[1.0]]}});
    let before = serde_json::to_vec(&response).unwrap();
    attach_certify_observation(&mut response, None);
    assert_eq!(serde_json::to_vec(&response).unwrap(), before);
    assert!(!ModuleConfig::default().certify_observation);
}

#[tokio::test]
async fn certify_observation_query_refuses_when_disabled() {
    let (root, descriptor) = test_storage_descriptor("certify-disabled");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("certify-disabled-os");
    store.observe_profile(&profile, 10, 1).unwrap();
    let state = test_module_state(store, profile);
    let HandlerOutcome::Error { code, .. } =
        certify_observations::handle(state, serde_json::json!({})).await
    else {
        panic!("disabled observation must refuse");
    };
    assert_eq!(code, "certify_observation_disabled");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn certify_observation_on_discloses_engine_ids() {
    let mut response = serde_json::json!({"payload": {"scores": [0.5]}});
    let observation = serde_json::json!({"input_ids": [[1, 2, 3]], "readout_ids": [9693, 2152]});
    attach_certify_observation(&mut response, Some(observation.clone()));
    assert_eq!(response["observation"], observation);
    let config: ModuleConfig =
        serde_json::from_value(serde_json::json!({"certify_observation": true})).unwrap();
    assert!(config.certify_observation);
}
