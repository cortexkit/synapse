//! Sealed short Q8 teacher cases for the direct ASR engine check.

use serde::Deserialize;
use synapse_parity::{canonical::sha256_hex, speech::normalize_words};

use crate::{refuse, Result};

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../bench/parity/fixtures/qwen3-asr-1.7b/",
            $name
        ))
    };
}

const SUBSET: &[u8] = fixture!("self-check.json");
const SUBSET_SHA256: &str = "935987afc1a986fe8ab1b53df65597b93447b03b176f94b4556ae50677afbef2";
const BIASED: (&[u8], &[u8]) = (
    fixture!("self-check/biased.wav"),
    fixture!("self-check/biased.teacher.json"),
);
const HINTED: (&[u8], &[u8]) = (
    fixture!("self-check/hinted.wav"),
    fixture!("self-check/hinted.teacher.json"),
);
const NEAR_SILENCE: (&[u8], &[u8]) = (
    fixture!("self-check/near-silence.wav"),
    fixture!("self-check/near-silence.teacher.json"),
);
pub const COMPILED_BYTES: usize = SUBSET.len()
    + BIASED.0.len()
    + BIASED.1.len()
    + HINTED.0.len()
    + HINTED.1.len()
    + NEAR_SILENCE.0.len()
    + NEAR_SILENCE.1.len();
const _: () = assert!(COMPILED_BYTES <= 256 * 1024);

#[derive(Deserialize)]
struct Subset {
    schema: String,
    tau: f64,
    cases: [Seal; 3],
}

#[derive(Deserialize)]
struct Seal {
    id: String,
    wav_sha256: String,
    teacher_sha256: String,
    terms: Vec<String>,
    language_hint: Option<String>,
}

#[derive(Deserialize)]
pub struct Teacher {
    id: String,
    mode: String,
    stop_reason: String,
    generated_ids: Vec<u32>,
    top_two_margins: Vec<f64>,
    pub audio_sha256: String,
    pub cap: usize,
    pub prompt_ids: Vec<u32>,
    pub span: Span,
    pub text: String,
    pub language: Option<String>,
}

#[derive(Deserialize)]
pub struct Span {
    pub start: usize,
    pub len: usize,
}

pub struct Case {
    pub id: String,
    pub language_hint: Option<String>,
    pub terms: Vec<String>,
    pub wav: &'static [u8],
    pub teacher: Teacher,
    pub near_silence: bool,
}

pub fn revision() -> String {
    // Hash even invalid bytes so a failed seal has its own persistent key.
    sha256_hex(SUBSET)
}

pub fn stopped(ids: &[u32], cap: usize) -> bool {
    let stop = |id| matches!(id, 151645 | 151643);
    ids.len() <= cap
        && ids
            .split_last()
            .is_some_and(|(&last, prefix)| stop(last) && !prefix.iter().copied().any(stop))
}

pub fn load() -> Result<Vec<Case>> {
    if revision() != SUBSET_SHA256 {
        return Err(refuse(
            "Qwen3-ASR self-check manifest differs from its seal",
        ));
    }
    let subset: Subset =
        serde_json::from_slice(SUBSET).map_err(|error| refuse(error.to_string()))?;
    if subset.schema != "synapse-qwen3-asr-self-check-v1" || subset.tau != 0.1 {
        return Err(refuse(
            "Qwen3-ASR self-check schema or tau differs from its seal",
        ));
    }
    subset
        .cases
        .into_iter()
        .zip([BIASED, HINTED, NEAR_SILENCE])
        .enumerate()
        .map(|(index, (case, fixture))| checked_case(case, fixture, index, subset.tau))
        .collect()
}

fn checked_case(
    seal: Seal,
    (wav, bytes): (&'static [u8], &[u8]),
    index: usize,
    tau: f64,
) -> Result<Case> {
    let invalid = || {
        refuse(format!(
            "Qwen3-ASR self-check reference invalid for {}",
            seal.id
        ))
    };
    if sha256_hex(wav) != seal.wav_sha256 || sha256_hex(bytes) != seal.teacher_sha256 {
        return Err(invalid());
    }
    let teacher: Teacher = serde_json::from_slice(bytes).map_err(|_| invalid())?;
    let role_valid = match index {
        0 => {
            seal.language_hint.is_none()
                && !seal.terms.is_empty()
                && !teacher.text.is_empty()
                && teacher.language.is_some()
        }
        1 => {
            seal.language_hint.as_deref() == Some("en")
                && seal.terms.is_empty()
                && !teacher.text.is_empty()
                && teacher.language.as_deref() == Some("English")
        }
        2 => {
            seal.language_hint.is_none()
                && !seal.terms.is_empty()
                && !has_listed_name(&teacher.text, &seal.terms)
        }
        _ => false,
    };
    if !role_valid
        || seal.id != teacher.id
        || teacher.mode != "q8-cpu-teacher"
        || teacher.stop_reason != "stop"
        || !stopped(&teacher.generated_ids, teacher.cap)
        || teacher.generated_ids.len() != teacher.top_two_margins.len()
        || teacher
            .top_two_margins
            .iter()
            .any(|&margin| !margin.is_finite() || margin <= tau)
    {
        return Err(invalid());
    }
    Ok(Case {
        id: seal.id,
        language_hint: seal.language_hint,
        terms: seal.terms,
        wav,
        teacher,
        near_silence: index == 2,
    })
}

pub fn has_listed_name(text: &str, terms: &[String]) -> bool {
    let words = normalize_words(text);
    terms
        .iter()
        .map(|term| normalize_words(term))
        .any(|term| !term.is_empty() && words.windows(term.len()).any(|phrase| phrase == term))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_asr_loads_sealed_teacher_subset() {
        let cases = load().unwrap();
        assert_eq!(cases[0].terms.len(), 30);
        assert_eq!(cases[0].terms[0], "VENICE");
        assert_eq!(cases[0].teacher.text, "Venice.");
        assert_eq!(cases[0].teacher.language.as_deref(), Some("English"));
        assert_eq!(cases[1].teacher.text, "He knows them both.");
        assert!(cases[2].near_silence);
        assert_eq!(cases[2].terms.len(), 30);
        assert!(cases.iter().all(|case| !case.wav.is_empty()));
    }

    #[test]
    fn qwen_asr_near_silence_catches_complete_listed_names() {
        let case = load().unwrap().pop().unwrap();
        assert!(has_listed_name("Qevora Transit.", &case.terms));
        assert!(has_listed_name("sorval!", &case.terms));
        assert!(!has_listed_name("Sorvalin, Transit.", &case.terms));
    }

    #[test]
    fn qwen_asr_requires_a_terminal_stop_at_or_before_cap() {
        assert!(stopped(&[1, 151645], 2));
        assert!(!stopped(&[1, 2], 2));
        assert!(!stopped(&[1, 2, 151645], 2));
        assert!(!stopped(&[151643, 151645], 2));
    }
}
