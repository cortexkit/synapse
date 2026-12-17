//! Quantized speech gates. These are separate from the Parakeet precision classes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{perr, Result};

pub const MODEL: &str = "qwen3-asr-1.7b";
pub const CORPUS_SHA256: &str = "8e5a4f2bd7190562c782d0e67bb2d997c610cbc77b261251d32cbd10cc519198";
pub const PROFILE_BYTES: &[u8] = include_bytes!("../reference/qwen3-asr-quant-profile.json");
pub const ENCODER_WIDTH: usize = 2048;
pub const MIN_COSINE: f64 = 0.999;
const EPS: f64 = 1e-12;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Wer {
    pub words: u64,
    pub fp32_edits: u64,
    pub engine_edits: u64,
    pub fp32: f64,
    pub engine: f64,
    pub delta: f64,
}

impl Wer {
    pub fn from_counts(words: u64, fp32_edits: u64, engine_edits: u64) -> Self {
        let fp32 = fp32_edits as f64 / words as f64;
        let engine = engine_edits as f64 / words as f64;
        Self {
            words,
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

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TierComparison {
    pub global: Names,
    pub tier_names: Names,
    pub global_false: u64,
    pub tier_false: u64,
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
    pub wer: BTreeMap<String, Wer>,
    pub names: BTreeMap<String, NameComparison>,
    pub control_pairs: u64,
    pub control_insertions: u64,
    pub tier_vs_global: TierComparison,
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

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Voice {
    pub clips: u64,
    pub correct: u64,
    pub total: u64,
    pub false_occurrences: u64,
    pub no_speech: u64,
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

fn exact_exception(profile: &Value, gate: &str, counts: Value) -> bool {
    profile["accepted_exceptions"]
        .as_array()
        .is_some_and(|exceptions| {
            exceptions.iter().any(|e| {
                e["gate"] == gate
                    && e["ruling"].as_str().is_some_and(|r| !r.is_empty())
                    && counts
                        .as_object()
                        .is_some_and(|fields| fields.iter().all(|(k, v)| e.get(k) == Some(v)))
            })
        })
}

/// An accepted WER exception records the sealed 8-bit run's counts. An engine
/// is held to that accepted result with the same 0.5-point limit every other
/// split uses against FP32, since engines on other hardware differ from the
/// recorded run by a word or two (ruling ask_0c7450576198f4e1). The FP32 side
/// is the sealed reference and must still match exactly.
fn accepted_wer(
    p: &Value,
    split: &str,
    arm: &str,
    words: u64,
    fp32_edits: u64,
    edits: u64,
) -> bool {
    p["accepted_exceptions"]
        .as_array()
        .is_some_and(|exceptions| {
            exceptions.iter().any(|e| {
                e["gate"] == "wer-delta"
                    && e["ruling"].as_str().is_some_and(|r| !r.is_empty())
                    && e["split"] == split
                    && e["arm"] == arm
                    && e["tier"].is_null()
                    && e["words"] == words
                    && e["fp32_edits"] == fp32_edits
                    && e["q8_edits"].as_u64().is_some_and(|accepted| {
                        (edits as f64 - accepted as f64) / words as f64 <= 0.005 + EPS
                    })
            })
        })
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

    let baseline = p["quality"]["measurements"]
        .as_object()
        .ok_or_else(|| perr!("missing sealed quality measurements"))?;
    check(
        served.wer.len() + served.names.len() == baseline.len(),
        "WER and name table coverage",
    )?;
    for (key, b) in baseline {
        if key.starts_with("earnings/") {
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
        } else {
            let w = served
                .wer
                .get(key)
                .ok_or_else(|| perr!("missing WER group: {key}"))?;
            let expected = Wer::from_counts(w.words, w.fp32_edits, w.engine_edits);
            check(
                w.words > 0
                    && w.words == count(b, "words")?
                    && w.fp32_edits == count(b, "fp32_edits")?
                    && [
                        (w.fp32, expected.fp32),
                        (w.engine, expected.engine),
                        (w.delta, expected.delta),
                    ]
                    .into_iter()
                    .all(|(given, derived)| (given - derived).abs() <= EPS),
                "WER counts and rates",
            )?;
            let mut arm = key.split('/');
            let (split, list) = (arm.next().unwrap_or(""), arm.next().unwrap_or(""));
            let waived = arm.next() == Some("tier-None")
                && accepted_wer(p, split, list, w.words, w.fp32_edits, w.engine_edits);
            check(
                expected.delta <= 0.005 + EPS || waived,
                &format!("WER {key}"),
            )?;
            if list.starts_with("control-30-") {
                let unlisted = served
                    .wer
                    .get(&format!("{split}/none/tier-None"))
                    .ok_or_else(|| perr!("missing control baseline"))?;
                let delta = (w.engine_edits as f64 - unlisted.engine_edits as f64) / w.words as f64;
                check(
                    delta <= 0.005 + EPS
                        || exact_exception(
                            p,
                            "unrelated-list-wer",
                            json!({
                                "tier":30, "list":list, "split":split, "words":w.words, "listed":w.engine_edits, "unlisted":unlisted.engine_edits
                            }),
                        ),
                    &format!("unrelated list WER {key}"),
                )?;
            }
        }
    }
    check(
        served.control_pairs == count(&p["quality"]["tiers"]["30"], "pairs")?
            && u128::from(served.control_insertions) * 1000 <= u128::from(served.control_pairs),
        "control insertions",
    )?;
    let t = &served.tier_vs_global;
    let names = |n: &Names, sealed: &Value| {
        sealed["hits"] == n.hits
            && sealed["occurrences"] == n.occurrences
            && sealed["false"] == n.false_occurrences
    };
    let exact_tier = p["accepted_exceptions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|e| e["gate"] == "tier-vs-global" && e["tier"] == 30);
    check(
        t.global.valid()
            && t.tier_names.valid()
            && t.global.occurrences == t.tier_names.occurrences
            && exact_tier.and_then(|e| e["global"]["occurrences"].as_u64())
                == Some(t.global.occurrences),
        "retained names coverage",
    )?;
    let waived = exact_tier.is_some_and(|e| {
        names(&t.global, &e["global"])
            && names(&t.tier_names, &e["tier_names"])
            && e["global_false"] == t.global_false
            && e["tier_false"] == t.tier_false
    });
    check(
        (t.global.recall() - t.tier_names.recall() <= 0.02 + EPS
            && t.tier_false <= t.global_false.saturating_add(2))
            || waived,
        "tier vs global",
    )
}

pub fn validate(
    served: &Served,
    direct: &Direct,
    memory: &Memory,
    voice: Option<&Voice>,
    voice_allowed: bool,
    limits: &Limits,
) -> Result<()> {
    let p = profile()?;
    let fixtures = p["calibration"]["fixtures"]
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
    if let Some(v) = voice {
        let accepted = p["accepted_exceptions"].as_array().into_iter().flatten().any(|e| e["gate"] == "private-voice-set" && e["status"] == "accepted"
            && e["expected_counts"] == json!({"clips":v.clips,"correct":v.correct,"total":v.total,"false_occurrences":v.false_occurrences}));
        check(
            voice_allowed
                && v.clips > 0
                && v.total > 0
                && v.correct <= v.total
                && v.no_speech == 0
                && v.false_occurrences == 0
                && (u128::from(v.correct) * 10 >= u128::from(v.total) * 9 || accepted),
            "owner voice set",
        )?;
    }
    Ok(())
}
