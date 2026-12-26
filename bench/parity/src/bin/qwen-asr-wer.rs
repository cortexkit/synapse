//! JSON bridge to the same grouped speech error scorer used by certification.
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeSet,
    io::{self, Read},
};
use synapse_parity::{canonical::sha256_hex, qwen_asr_certification::ErrorCounts};

#[derive(Deserialize)]
struct Row {
    id: String,
    split: String,
    listed: bool,
    truth: String,
    baseline: String,
    actual: String,
}

fn score(rows: Vec<Row>) -> Result<serde_json::Value, &'static str> {
    let mut ids = BTreeSet::new();
    let mut counts = ErrorCounts::default();
    for row in rows {
        if !ids.insert(row.id) {
            return Err("duplicate speech error fixture");
        }
        counts.record(
            &row.split,
            row.listed,
            &row.truth,
            &row.baseline,
            &row.actual,
        );
    }
    let (groups, languages) = counts.into_rates();
    Ok(json!({"error_rates": groups, "errors_by_language": languages}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut request = Vec::new();
    io::stdin().lock().read_to_end(&mut request)?;
    let mut output = score(serde_json::from_slice(&request)?)?;
    output["request_sha256"] = json!(sha256_hex(&request));
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Row {
        Row {
            id: "fixture".into(),
            split: "librispeech-test-other".into(),
            listed: false,
            truth: "Straße Ａ, café!".into(),
            baseline: "STRASSE a café".into(),
            actual: "strasse a wrong extra".into(),
        }
    }

    #[test]
    fn canonical_normalization_and_raw_counts() {
        let score = score(vec![row()]).unwrap();
        let rate = &score["error_rates"]["librispeech"];
        assert_eq!(rate["units"], 3);
        assert_eq!(rate["fp32_edits"], 0);
        assert_eq!(rate["engine_edits"], 2);
        assert_eq!(score["errors_by_language"]["en"], *rate);
    }

    #[test]
    fn duplicate_fixture_is_not_silently_overwritten() {
        assert_eq!(
            score(vec![row(), row()]).unwrap_err(),
            "duplicate speech error fixture"
        );
    }

    #[test]
    fn fleurs_group_sums_character_and_word_counts_and_reports_each_language() {
        let output = score(vec![
            Row {
                id: "mandarin".into(),
                split: "fleurs-zh-test".into(),
                listed: false,
                truth: "你好，世界。".into(),
                baseline: "你好世界".into(),
                actual: "你好世人".into(),
            },
            Row {
                id: "dutch".into(),
                split: "fleurs-nl-test".into(),
                listed: false,
                truth: "Hallo wereld".into(),
                baseline: "Hallo wereld".into(),
                actual: "Hallo wereld".into(),
            },
        ])
        .unwrap();
        assert_eq!(output["error_rates"]["fleurs"]["units"], 6);
        assert_eq!(output["error_rates"]["fleurs"]["engine_edits"], 1);
        assert_eq!(output["errors_by_language"]["zh"]["units"], 4);
        assert_eq!(output["errors_by_language"]["nl"]["units"], 2);
    }
}
