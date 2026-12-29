use std::{fs, path::Path};

use synapse_speech::qwen::NAME_LIST_LIMIT;

#[test]
fn name_list_limit_matches_sealed_profile() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/parity/reference/qwen3-asr-quant-profile.json");
    let profile: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(profile["bias_limit_unit"], "names");
    assert_eq!(profile["bias_limit"].as_u64(), Some(NAME_LIST_LIMIT as u64));
}

#[cfg(feature = "qwen")]
mod trimming {
    use cortexkit_role_media::bias::{Bias, BiasTerm};
    use synapse_speech::qwen::{trim_name_list, Tokenizer, NAME_LIST_TOKENS};

    fn names(count: usize) -> Bias {
        Bias::new(
            (0..count)
                .map(|index| BiasTerm::new(format!("Name {index}"), index as f64 / count as f64))
                .collect(),
        )
    }

    #[test]
    fn keeps_ranked_prefix_and_returns_the_entire_suffix() {
        // Later terms have higher weights; weight must never override array rank.
        for (submitted, kept) in [(0, 0), (12, 12), (100, 100), (101, 100), (300, 100)] {
            let bias = names(submitted).with_prompt("Not a name".into());
            let trimmed = trim_name_list(&bias).unwrap();
            assert_eq!(trimmed.kept, &bias.terms[..kept], "{submitted} submitted");
            assert_eq!(
                trimmed.dropped,
                &bias.terms[kept..],
                "{submitted} submitted"
            );
        }
    }

    #[test]
    fn long_names_are_cut_where_the_engines_stop_taking_the_prompt() {
        let bias = Bias::new(
            (0..100)
                .map(|index| BiasTerm::new(format!("{index} {}", "長".repeat(200)), 1.0))
                .collect(),
        );
        let tokens = |count: usize| {
            let names: Vec<_> = bias.terms[..count].iter().map(|t| &t.text).collect();
            Tokenizer::pinned().context_tokens(&names, None).unwrap()
        };
        let trimmed = trim_name_list(&bias).unwrap();
        let used = trimmed.kept.len();
        assert_eq!(used + trimmed.dropped.len(), 100);
        assert!(used > 0 && tokens(used) <= NAME_LIST_TOKENS);
        assert!(tokens(used + 1) > NAME_LIST_TOKENS);
    }

    #[test]
    fn preserves_nonempty_terms_without_normalizing_or_deduplicating() {
        let bias = Bias::new(vec![
            BiasTerm::new(" ".into(), 0.0),
            BiasTerm::new("é".repeat(256), 1.0),
            BiasTerm::new("é".repeat(256), 1.0),
        ]);
        let trimmed = trim_name_list(&bias).unwrap();
        assert_eq!(trimmed.kept, bias.terms.as_slice());
        assert!(trimmed.dropped.is_empty());
    }

    #[test]
    fn rejects_invalid_terms_even_in_the_dropped_suffix() {
        let valid = "Valid term";
        for malformed in [
            BiasTerm::new(String::new(), 0.5),
            BiasTerm::new("é".repeat(257), 0.5),
            BiasTerm::new(valid.into(), f64::NAN),
            BiasTerm::new(valid.into(), f64::INFINITY),
            BiasTerm::new(valid.into(), -0.01),
            BiasTerm::new(valid.into(), 1.01),
        ] {
            for index in [0, 100] {
                let mut bias = names(101);
                bias.terms[index] = malformed.clone();
                let err = trim_name_list(&bias).unwrap_err();
                assert_eq!(err.code, "invalid_params", "{malformed:?} at {index}");
                assert_eq!(err.field.as_deref(), Some("terms"));
            }
        }
    }
}
