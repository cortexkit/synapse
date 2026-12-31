use super::*;

#[test]
fn cpu_download_uses_its_own_weight_source_and_the_shared_tokenizer() {
    let (root, state) =
        crate::catalog_runtime_tests::isolated_catalog_state("download-file-upstream", false);
    let entry = state
        .runtime
        .release_catalog
        .entry("bekko-embedding-a25m")
        .unwrap();
    let sources = |backend: &str| {
        let plan = plan_files(&state, entry, Some(&[json!(backend)]));
        plan.files
            .into_iter()
            .map(|member| {
                (
                    member.file.path,
                    member.upstream.hf_repo,
                    member.upstream.revision,
                )
            })
            .collect::<Vec<_>>()
    };
    let shared: (String, String, String) = (
        "tokenizer.json".into(),
        entry.upstream.hf_repo.clone(),
        entry.upstream.revision.clone(),
    );
    assert_eq!(
        sources("cpu"),
        [
            shared.clone(),
            (
                "bekko-embedding-v1-a25m-Q8_0.gguf".into(),
                "hotchpotch/bekko-embedding-v1-a25m-GGUF".into(),
                "e66a79ccc629ecce20a9c54c55bf3d5a8d7a4b13".into()
            ),
        ]
    );
    assert_eq!(
        sources("metal"),
        [
            (
                "model.safetensors".into(),
                entry.upstream.hf_repo.clone(),
                entry.upstream.revision.clone()
            ),
            shared,
        ]
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
