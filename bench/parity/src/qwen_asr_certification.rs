//! Quantized speech gates. These are separate from the Parakeet precision classes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{perr, Result};

pub const MODEL: &str = "qwen3-asr-1.7b";
pub const CORPUS_SHA256: &str = "7f65e651c178278e3effeec8e029685cd507c28df15da511857e1855ea1b6976";
pub const PROFILE_BYTES: &[u8] = include_bytes!("../reference/qwen3-asr-quant-profile.json");
pub const ENCODER_WIDTH: usize = 2048;
pub const MIN_COSINE: f64 = 0.999;
const EPS: f64 = 1e-12;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorRate {
    pub units: u64,
    pub fp32_edits: u64,
    pub engine_edits: u64,
    pub fp32: f64,
    pub engine: f64,
    pub delta: f64,
}

impl ErrorRate {
    pub fn from_counts(units: u64, fp32_edits: u64, engine_edits: u64) -> Self {
        let fp32 = fp32_edits as f64 / units as f64;
        let engine = engine_edits as f64 / units as f64;
        Self {
            units,
            fp32_edits,
            engine_edits,
            fp32,
            engine,
            delta: engine - fp32,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Names {
    pub hits: u64,
    pub occurrences: u64,
    #[serde(rename = "false")]
    pub false_occurrences: u64,
}

impl Names {
    fn recall(&self) -> f64 {
        self.hits as f64 / self.occurrences as f64
    }
    fn valid(&self) -> bool {
        self.occurrences > 0 && self.hits <= self.occurrences
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NameComparison {
    pub fp32: Names,
    pub engine: Names,
}

#[derive(Default)]
pub struct ErrorCounts {
    groups: BTreeMap<String, [u64; 3]>,
    languages: BTreeMap<String, [u64; 3]>,
}

impl ErrorCounts {
    pub fn record(
        &mut self,
        split: &str,
        listed: bool,
        truth: &str,
        reference: &str,
        engine: &str,
    ) {
        let language = split
            .strip_prefix("fleurs-")
            .and_then(|rest| rest.strip_suffix("-test"));
        let group = match split {
            "librispeech-test-clean" | "librispeech-test-other" => "librispeech",
            "long-form" | "fleurs-en-joined" => "long-and-joined",
            "earnings22-test-200" if listed => "earnings-listed",
            "earnings22-test-200" => "earnings-unlisted",
            _ if language.is_some() => "fleurs",
            _ => return,
        };
        let characters = matches!(language, Some("zh" | "yue" | "ja" | "th"));
        let normalize = |text| {
            let words = crate::speech::normalize_words(text);
            if characters {
                words
                    .iter()
                    .flat_map(|word| word.chars().map(|c| c.to_string()))
                    .collect()
            } else {
                words
            }
        };
        let truth = normalize(truth);
        if truth.is_empty() {
            return;
        }
        let measurement = [
            truth.len() as u64,
            crate::speech::word_edits(&truth, &normalize(reference)) as u64,
            crate::speech::word_edits(&truth, &normalize(engine)) as u64,
        ];
        let accumulate = |counts: &mut BTreeMap<String, [u64; 3]>, key: &str| {
            for (counter, value) in counts
                .entry(key.into())
                .or_default()
                .iter_mut()
                .zip(measurement)
            {
                *counter += value;
            }
        };
        accumulate(&mut self.groups, group);
        // LibriSpeech and the long public recordings are also English. Report
        // their observations alongside the short FLEURS language splits.
        accumulate(&mut self.languages, language.unwrap_or("en"));
    }

    pub fn into_rates(self) -> (BTreeMap<String, ErrorRate>, BTreeMap<String, ErrorRate>) {
        let rates = |counts: BTreeMap<String, [u64; 3]>| {
            counts
                .into_iter()
                .map(|(key, [units, fp32, engine])| {
                    (key, ErrorRate::from_counts(units, fp32, engine))
                })
                .collect()
        };
        (rates(self.groups), rates(self.languages))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    pub id: String,
    pub code: String,
    pub field: String,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Served {
    pub completed: u64,
    pub total: u64,
    pub speech_no_speech: u64,
    pub listed_name_probes: u64,
    pub refusals: Vec<Refusal>,
    pub error_rates: BTreeMap<String, ErrorRate>,
    pub errors_by_language: BTreeMap<String, ErrorRate>,
    pub names: BTreeMap<String, NameComparison>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Direct {
    pub completed: u64,
    pub min_encoder_cosine: f64,
    pub encoder_fixtures_under_minimum: u64,
    pub forced_positions: u64,
    pub graded_positions: u64,
    pub graded_disagreements: u64,
    pub forbidden_name_probes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub resident_device_bytes: u64,
    pub resident_host_bytes: u64,
    pub peak_device_bytes: u64,
    pub duration_ms: u64,
    pub bias_terms: u64,
}

pub struct Limits {
    pub duration_ms: u64,
    pub resident_device_bytes: u64,
    pub resident_host_bytes: u64,
    pub peak_device_bytes: u64,
}

pub fn profile() -> Result<Value> {
    serde_json::from_slice(PROFILE_BYTES).map_err(|e| perr!("sealed ASR profile: {e}"))
}

fn count(v: &Value, k: &str) -> Result<u64> {
    v[k].as_u64()
        .ok_or_else(|| perr!("missing sealed count: {k}"))
}

fn check(condition: bool, gate: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(perr!("Qwen3-ASR {gate} gate failed"))
    }
}

/// Count using the teacher's margins, not those returned by the candidate.
pub fn forced_counts(
    teacher: &[u32],
    margins: &[f64],
    forced_top1: &[u32],
    tau: f64,
) -> Result<(u64, u64)> {
    check(
        !teacher.is_empty()
            && teacher.len() == margins.len()
            && teacher.len() == forced_top1.len()
            && margins.iter().all(|m| m.is_finite() && *m >= 0.0),
        "forced trace shape",
    )?;
    Ok(teacher.iter().zip(margins).zip(forced_top1).fold(
        (0, 0),
        |(graded, wrong), ((expected, margin), actual)| {
            if *margin > tau {
                (graded + 1, wrong + u64::from(expected != actual))
            } else {
                (graded, wrong)
            }
        },
    ))
}

pub fn encoder_cosine(reference: &[f32], actual: &[f32]) -> Result<f64> {
    check(
        !reference.is_empty()
            && reference.len() == actual.len()
            && reference.chunks_exact(ENCODER_WIDTH).remainder().is_empty(),
        "encoder shape",
    )?;
    reference
        .chunks_exact(ENCODER_WIDTH)
        .zip(actual.chunks_exact(ENCODER_WIDTH))
        .try_fold(1.0_f64, |minimum, (a, b)| {
            let (dot, na, nb) = a
                .iter()
                .zip(b)
                .fold((0.0, 0.0, 0.0), |(dot, na, nb), (&a, &b)| {
                    let (a, b) = (f64::from(a), f64::from(b));
                    (dot + a * b, na + a * a, nb + b * b)
                });
            let cosine = dot / (na.sqrt() * nb.sqrt());
            check(cosine.is_finite(), "finite nonzero encoder vectors")?;
            Ok(minimum.min(cosine.clamp(-1.0, 1.0)))
        })
}

fn validate_error_rates(
    actual: &BTreeMap<String, ErrorRate>,
    reference: &Value,
    grade: bool,
) -> Result<()> {
    let reference = reference
        .as_object()
        .ok_or_else(|| perr!("missing sealed error rates"))?;
    check(actual.len() == reference.len(), "error rate coverage")?;
    for (key, b) in reference {
        let w = actual
            .get(key)
            .ok_or_else(|| perr!("missing error rate group: {key}"))?;
        let expected = ErrorRate::from_counts(w.units, w.fp32_edits, w.engine_edits);
        check(
            w.units > 0
                && w.units == count(b, "units")?
                && w.fp32_edits == count(b, "fp32_edits")?
                && [
                    (w.fp32, expected.fp32),
                    (w.engine, expected.engine),
                    (w.delta, expected.delta),
                ]
                .into_iter()
                .all(|(given, derived)| (given - derived).abs() <= EPS),
            "error counts and rates",
        )?;
        if grade {
            check(expected.delta <= 0.005 + EPS, &format!("error rate {key}"))?;
        }
    }
    Ok(())
}

fn validate_served(served: &Served, p: &Value, in_limit: u64, limits: &Limits) -> Result<()> {
    check(
        served.total == in_limit && served.completed == in_limit,
        "served fixture coverage",
    )?;
    check(served.speech_no_speech == 0, "served speech no_speech")?;
    check(served.listed_name_probes == 0, "served probe")?;
    check(
        matches!(served.refusals.as_slice(), [r] if r.id == "over-limit" && r.code == "input_too_large" && r.field == "input.audio" && r.duration_ms == 600_010 && r.duration_ms > limits.duration_ms),
        "over-limit refusal",
    )?;

    let quality = &p["quality"];
    validate_error_rates(&served.error_rates, &quality["error_rates"], true)?;
    validate_error_rates(
        &served.errors_by_language,
        &quality["errors_by_language"],
        false,
    )?;
    let total_edits = |rates: &BTreeMap<String, ErrorRate>| {
        rates
            .values()
            .map(|rate| u128::from(rate.engine_edits))
            .sum::<u128>()
    };
    check(
        total_edits(&served.error_rates) == total_edits(&served.errors_by_language),
        "language error total",
    )?;

    let baseline = quality["names"]
        .as_object()
        .ok_or_else(|| perr!("missing sealed name measurements"))?;
    check(served.names.len() == baseline.len(), "name table coverage")?;
    for (key, b) in baseline {
        let n = served
            .names
            .get(key)
            .ok_or_else(|| perr!("missing names group: {key}"))?;
        check(
            n.fp32.valid()
                && n.engine.valid()
                && n.fp32.occurrences == n.engine.occurrences
                && n.fp32.hits == count(&b["fp32"], "hits")?
                && n.fp32.occurrences == count(&b["fp32"], "occurrences")?
                && n.fp32.false_occurrences == count(&b["fp32"], "false")?,
            "name baseline",
        )?;
        check(
            n.fp32.recall() - n.engine.recall() <= 0.01 + EPS
                && n.engine.false_occurrences <= n.fp32.false_occurrences.saturating_add(2),
            &format!("name recall/insertions {key}"),
        )?;
    }
    Ok(())
}

pub fn validate(served: &Served, direct: &Direct, memory: &Memory, limits: &Limits) -> Result<()> {
    let p = profile()?;
    let fixtures = p["fixture_counts"]
        .as_object()
        .ok_or_else(|| perr!("missing sealed calibration"))?;
    let (graded, exempt) = fixtures
        .values()
        .try_fold((0, 0), |(g, e), f| -> Result<_> {
            Ok((g + count(f, "graded")?, e + count(f, "exempt")?))
        })?;
    validate_served(served, &p, fixtures.len() as u64, limits)?;
    check(
        direct.completed == fixtures.len() as u64
            && direct.forced_positions == graded + exempt
            && direct.graded_positions == graded,
        "direct fixture and forced-position coverage",
    )?;
    check(
        (MIN_COSINE..=1.0).contains(&direct.min_encoder_cosine)
            && direct.encoder_fixtures_under_minimum == 0,
        "encoder cosine",
    )?;
    check(direct.graded_disagreements == 0, "teacher-forced top-1")?;
    check(direct.forbidden_name_probes == 0, "direct parsed probe")?;
    check(
        memory.duration_ms == limits.duration_ms
            && memory.bias_terms == count(&p, "bias_limit")?
            && (1..=limits.resident_device_bytes).contains(&memory.resident_device_bytes)
            && (1..=limits.resident_host_bytes).contains(&memory.resident_host_bytes)
            && (memory.resident_device_bytes..=limits.peak_device_bytes)
                .contains(&memory.peak_device_bytes),
        "resident and peak memory",
    )?;
    Ok(())
}
