#![cfg(target_os = "macos")]

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use synapse_core::{
    AsrAudioSpan, AsrEngineError, AsrProgress, AsrTranscribeEngine, AsrTranscribeOutput,
    AsrTranscribeRequest, ASR_ENCODER_WIDTH, ASR_MEL_BINS,
};
use synapse_engine_owned::qwen3_asr::MetalAsrEngine;

const FIXTURES: &str = "../../bench/parity/fixtures/qwen3-asr-1.7b";
const PROFILE: &str = include_str!("../../../bench/parity/reference/qwen3-asr-quant-profile.json");
const INDEX: &str = include_str!("../../../bench/parity/fixtures/qwen3-asr-1.7b/reference.json");
const AUDIO_PAD: u32 = 151676;
const PREFILL_CHUNK: usize = 512;

#[derive(Deserialize)]
struct Profile {
    status: String,
    engine_slices_allowed: bool,
    tau: f64,
    teacher_sha256: String,
    fixture_counts: BTreeMap<String, Grades>,
}

#[derive(Deserialize)]
struct Grades {
    graded: usize,
    exempt: usize,
}

#[derive(Deserialize)]
struct Index {
    cases: BTreeMap<String, Blob>,
}

#[derive(Deserialize)]
struct Blob {
    #[serde(alias = "cache_path")]
    path: String,
    sha256: String,
    bytes: usize,
}

impl Blob {
    fn read(&self, root: &Path) -> Result<Vec<u8>> {
        let path = root.join(&self.path);
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            bytes.len() == self.bytes && digest(&bytes) == self.sha256,
            "bad sealed blob {}",
            path.display()
        );
        Ok(bytes)
    }

    fn floats(&self, root: &Path) -> Result<Vec<f32>> {
        ensure!(self.bytes.is_multiple_of(4), "misaligned sealed f32 tensor");
        Ok(self
            .read(root)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&row| f32::from_le_bytes(row))
            .collect())
    }
}

#[derive(Deserialize)]
struct Baseline {
    id: String,
    mel_frames: usize,
    valid_mel_frames: usize,
    mel: Blob,
    encoder: Blob,
    prompt_ids: Vec<u32>,
    span: AsrAudioSpan,
    model_input_audio_sha256: String,
}

#[derive(Deserialize)]
struct Teacher {
    id: String,
    cap: usize,
    span: AsrAudioSpan,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    top_two_margins: Vec<f64>,
    audio_sha256: String,
}

struct Gate {
    engine: MetalAsrEngine,
    fixtures: PathBuf,
    mirror: PathBuf,
    teachers: PathBuf,
    profile: Profile,
    index: Index,
}

impl Gate {
    fn load() -> Result<Self> {
        ensure!(
            env::var("SYNAPSE_ASR_METAL_GPU").as_deref() == Ok("1"),
            "explicit Metal opt-in required"
        );
        let profile: Profile = serde_json::from_str(PROFILE)?;
        ensure!(
            profile.status == "sealed" && profile.engine_slices_allowed,
            "quantization gate is not sealed"
        );
        let teachers = path("SYNAPSE_ASR_TEACHER")?;
        // The pinned hash covers one canonical JSON object keyed by fixture ID.
        // The bundle's members are already canonical JSON; keep their number bytes.
        let mut hash = Sha256::new();
        hash.update(b"{");
        for (i, id) in profile.fixture_counts.keys().enumerate() {
            if i != 0 {
                hash.update(b",");
            }
            hash.update(serde_json::to_vec(id)?);
            hash.update(b":");
            hash.update(fs::read(teachers.join(format!("{id}.json")))?);
        }
        hash.update(b"}");
        ensure!(
            format!("{:x}", hash.finalize()) == profile.teacher_sha256,
            "teacher bundle differs from sealed profile"
        );
        let engine = MetalAsrEngine::load(
            &path("SYNAPSE_ASR_CHECKPOINT")?,
            &path("SYNAPSE_ASR_ARTIFACT_CACHE")?,
            "qwen3-asr-1.7b-metal",
            // Catalog Metal lane's asr.resident_device.bound_bytes.
            3_758_096_384,
            &synapse_quant::q8asr::hash_file,
        )?;
        eprintln!("post_load={:?}", engine.load_memory());
        Ok(Self {
            engine,
            fixtures: Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES),
            mirror: path("SYNAPSE_ASR_TENSOR_MIRROR")?,
            teachers,
            profile,
            index: serde_json::from_str(INDEX)?,
        })
    }

    fn fixture(&self, id: &str) -> Result<(Baseline, Teacher, Vec<f32>)> {
        let baseline: Baseline = serde_json::from_slice(
            &self
                .index
                .cases
                .get(id)
                .context("no sealed baseline for fixture")?
                .read(&self.fixtures)?,
        )?;
        let teacher: Teacher =
            serde_json::from_slice(&fs::read(self.teachers.join(format!("{id}.json")))?)?;
        ensure!(
            baseline.id == id
                && teacher.id == id
                && baseline.prompt_ids == teacher.prompt_ids
                && baseline.span == teacher.span
                && baseline.model_input_audio_sha256 == teacher.audio_sha256,
            "teacher and baseline input identities differ for {id}"
        );
        let mel = baseline.mel.floats(&self.mirror)?;
        Ok((baseline, teacher, mel))
    }
}

fn path(name: &str) -> Result<PathBuf> {
    Ok(env::var_os(name)
        .with_context(|| format!("set {name}"))?
        .into())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl Teacher {
    fn request<'a>(&'a self, frames: &Baseline, mel: &'a [f32]) -> AsrTranscribeRequest<'a> {
        AsrTranscribeRequest {
            mel,
            mel_frames: frames.mel_frames,
            valid_mel_frames: frames.valid_mel_frames,
            prompt_ids: &self.prompt_ids,
            span: self.span,
            max_new_tokens: self.cap,
            observe: true,
            forced_ids: Some(&self.generated_ids[..self.generated_ids.len() - 1]),
        }
    }
}

fn grade_teacher(
    actual: &AsrTranscribeOutput,
    teacher: &Teacher,
    tau: f64,
    counts: &Grades,
) -> Result<()> {
    let positions = actual
        .tokens
        .observations
        .as_ref()
        .context("missing observed positions")?;
    let n = teacher.generated_ids.len();
    ensure!(
        positions.len() == n && actual.tokens.ids.len() == n && teacher.top_two_margins.len() == n,
        "forced trace length differs from teacher"
    );
    let mut graded = 0;
    for (i, position) in positions.iter().enumerate() {
        ensure!(
            position.margin.is_finite()
                && position.margin >= 0.0
                && position.top1_id == actual.tokens.ids[i],
            "invalid Metal observation at position {i}"
        );
        let margin = teacher.top_two_margins[i];
        if margin > tau {
            graded += 1;
            ensure!(position.top1_id == teacher.generated_ids[i],
                "forced position {i}: Metal id {}, teacher id {}, teacher margin {margin}, Metal margin {}",
                position.top1_id, teacher.generated_ids[i], position.margin);
        }
    }
    ensure!(
        (graded, n - graded) == (counts.graded, counts.exempt),
        "graded population differs from seal"
    );
    Ok(())
}

fn min_cosine(actual: &[f32], expected: &[f32]) -> Result<f64> {
    ensure!(
        !actual.is_empty()
            && actual.len() == expected.len()
            && actual.len().is_multiple_of(ASR_ENCODER_WIDTH),
        "encoder shape differs from sealed reference"
    );
    let mut worst = 1.0_f64;
    let (a_rows, _) = actual.as_chunks::<ASR_ENCODER_WIDTH>();
    let (b_rows, _) = expected.as_chunks::<ASR_ENCODER_WIDTH>();
    for (row, (a, b)) in a_rows.iter().zip(b_rows).enumerate() {
        let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f64::from(a), f64::from(b));
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        let cosine = ab / (aa * bb).sqrt();
        ensure!(
            cosine >= 0.999,
            "encoder row {row}: cosine {cosine:.9} < 0.999"
        );
        worst = worst.min(cosine);
    }
    Ok(worst)
}

fn check_progress(
    events: &[AsrProgress],
    request: AsrTranscribeRequest<'_>,
    positions: usize,
) -> Result<()> {
    let mut expected = Vec::new();
    for layers in (4..=24).step_by(4) {
        expected.push(AsrProgress::Encoder { layers });
    }
    let end = request.span.start + request.span.len;
    for (from, to) in [
        (0, request.span.start),
        (request.span.start, end),
        (end, request.prompt_ids.len()),
    ] {
        for i in (from..to).step_by(PREFILL_CHUNK) {
            expected.push(AsrProgress::Prefill {
                positions: (i + PREFILL_CHUNK).min(to),
            });
        }
    }
    for i in (16..=positions).step_by(16) {
        expected.push(AsrProgress::Decode { positions: i });
    }
    ensure!(
        events == expected,
        "progress mismatch: expected {} callbacks, got {}",
        expected.len(),
        events.len()
    );
    Ok(())
}

fn log_stage_timing(engine: &MetalAsrEngine, id: &str, positions: usize) -> Result<()> {
    let timing = engine
        .stage_timing()
        .context("missing Metal ASR stage timing")?;
    let incremental_tokens = positions.saturating_sub(1);
    let decode_ms = timing.decode.as_secs_f64() * 1_000.0;
    let per_token = if incremental_tokens == 0 {
        "n/a".to_owned()
    } else {
        format!("{:.2}", decode_ms / incremental_tokens as f64)
    };
    eprintln!(
        "timing={id} encoder_ms={:.2} prefill_ms={:.2} decode_ms={decode_ms:.2} positions={positions} incremental_tokens={incremental_tokens} decode_ms_per_token={per_token}",
        timing.encoder.as_secs_f64() * 1_000.0,
        timing.prefill.as_secs_f64() * 1_000.0,
    );
    Ok(())
}

#[test]
#[ignore = "requires a Metal GPU and the pinned public reference, teacher, and weight files"]
fn qwen3_asr_metal_stage_profile() -> Result<()> {
    let mut gate = Gate::load()?;
    let cases =
        env::var("SYNAPSE_ASR_CASES").context("set SYNAPSE_ASR_CASES for stage profiling")?;
    for id in cases.split(',') {
        let (baseline, teacher, mel) = gate.fixture(id)?;
        let request = teacher.request(&baseline, &mel);
        let prompt = request.prompt_ids.len();
        let incremental = teacher.generated_ids.len() - 1;
        let cuts = [incremental / 3, 2 * incremental / 3];
        let mut prefilled = None;
        let mut samples = [(0, Duration::ZERO); 4];
        let output = gate.engine.transcribe_asr(request, &mut |event| {
            match event {
                AsrProgress::Prefill { positions } if positions == prompt => {
                    prefilled = Some(Instant::now());
                }
                AsrProgress::Decode { positions } => {
                    let elapsed = prefilled.expect("decode must follow prefill").elapsed();
                    for (i, &cut) in cuts.iter().enumerate() {
                        if positions - 1 <= cut {
                            samples[i + 1] = (positions - 1, elapsed);
                        }
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        ensure!(output.tokens.ids.len() == incremental + 1);
        log_stage_timing(&gate.engine, id, output.tokens.ids.len())?;
        let timing = gate.engine.stage_timing().context("missing stage timing")?;
        samples[3] = (incremental, timing.decode);
        for (i, label) in ["early", "middle", "late"].into_iter().enumerate() {
            let (start, before) = samples[i];
            let (end, after) = samples[i + 1];
            ensure!(end > start, "not enough decode callbacks to profile {id}");
            let per_token = (after - before).as_secs_f64() * 1_000.0 / (end - start) as f64;
            eprintln!(
                "timing={id} window={label} kv_positions={}..={} incremental_tokens={} decode_ms_per_token={per_token:.2}",
                prompt + start + 1,
                prompt + end,
                end - start,
            );
        }
    }
    Ok(())
}

fn divergence_before_graded(
    free_ids: &[u32],
    teacher: &Teacher,
    tau: f64,
) -> Option<(usize, usize)> {
    let first = free_ids
        .iter()
        .zip(&teacher.generated_ids)
        .position(|(a, b)| a != b)?;
    let later =
        ((first + 1)..teacher.generated_ids.len()).find(|&i| teacher.top_two_margins[i] > tau)?;
    Some((first, later))
}

#[test]
fn qwen3_asr_metal_grades_forced_predictions_after_free_divergence() -> Result<()> {
    use synapse_core::{AsrTokenFrame, AsrTokenObservation};

    let teacher = Teacher {
        id: "divergent".into(),
        cap: 3,
        span: AsrAudioSpan { start: 0, len: 1 },
        prompt_ids: vec![AUDIO_PAD],
        generated_ids: vec![7, 11, 151645],
        top_two_margins: vec![0.02, 0.8, 12.0],
        audio_sha256: String::new(),
    };
    let output = |ids: [u32; 3]| AsrTranscribeOutput {
        tokens: AsrTokenFrame {
            ids: ids.to_vec(),
            observations: Some(
                ids.into_iter()
                    .map(|top1_id| AsrTokenObservation {
                        top1_id,
                        margin: 0.5,
                    })
                    .collect(),
            ),
        },
        encoder_output: None,
    };
    let free = output([8, 14, 151645]);
    let forced = output([8, 11, 151645]);
    let grades = Grades {
        graded: 2,
        exempt: 1,
    };
    assert_eq!(
        divergence_before_graded(&free.tokens.ids, &teacher, 0.1),
        Some((0, 1))
    );
    assert!(grade_teacher(&free, &teacher, 0.1, &grades)
        .unwrap_err()
        .to_string()
        .contains("forced position 1"));
    grade_teacher(&forced, &teacher, 0.1, &grades)
}

#[test]
#[ignore = "requires a Metal GPU and the pinned public reference, teacher, and weight files"]
fn qwen3_asr_metal_fixture_gate() -> Result<()> {
    let mut gate = Gate::load()?;
    let selection = env::var("SYNAPSE_ASR_CASES").ok();
    let cases: Vec<String> = match &selection {
        Some(ids) => ids.split(',').map(str::to_owned).collect(),
        None => gate.profile.fixture_counts.keys().cloned().collect(),
    };
    let mut failures = 0;
    let mut worst = 1.0_f64;
    let mut witness = false;
    let mut witness_attempts = 0;
    for id in &cases {
        let started = Instant::now();
        let checked = (|| -> Result<f64> {
            let (baseline, teacher, mel) = gate.fixture(id)?;
            let grades = &gate.profile.fixture_counts[id];
            let request = teacher.request(&baseline, &mel);
            let mut events = Vec::new();
            let forced = gate.engine.transcribe_asr(request, &mut |event| {
                events.push(event);
                Ok(())
            })?;
            log_stage_timing(&gate.engine, id, forced.tokens.ids.len())?;
            check_progress(&events, request, forced.tokens.ids.len())?;
            let cosine = min_cosine(
                forced
                    .encoder_output
                    .as_deref()
                    .context("missing encoder observation")?,
                &baseline.encoder.floats(&gate.mirror)?,
            )?;
            grade_teacher(&forced, &teacher, gate.profile.tau, grades)
                .with_context(|| format!("encoder minimum cosine {cosine:.9}"))?;
            // Sample free decode for diagnostics; a perfect engine might never diverge.
            if !witness && witness_attempts < 32 && grades.exempt > 0 {
                witness_attempts += 1;
                let free_request = AsrTranscribeRequest {
                    observe: false,
                    forced_ids: None,
                    ..request
                };
                match gate.engine.transcribe_asr(free_request, &mut |_| Ok(())) {
                    Ok(free) => {
                        if let Some((first, later)) =
                            divergence_before_graded(&free.tokens.ids, &teacher, gate.profile.tau)
                        {
                            eprintln!(
                                "forced_witness={id} free_divergence={first} later_graded={later}"
                            );
                            witness = true;
                        }
                    }
                    Err(error) => eprintln!("free_witness_unavailable={id} {error}"),
                }
            }
            Ok(cosine)
        })();
        match checked {
            Ok(cosine) => {
                worst = worst.min(cosine);
                eprintln!(
                    "pass={id} min_cosine={cosine:.9} seconds={:.2}",
                    started.elapsed().as_secs_f64()
                );
            }
            Err(error) => {
                failures += 1;
                eprintln!("fail={id} {error:#}");
            }
        }
    }
    eprintln!("fixtures={} failures={failures} min_passing_cosine={worst:.9} free_divergence_witness={witness} free_witness_attempts={witness_attempts}", cases.len());
    ensure!(failures == 0, "{failures} Metal fixture gate failures");
    Ok(())
}

#[test]
#[ignore = "requires isolated Metal execution and the pinned public reference and weights"]
fn qwen3_asr_metal_full_list_memory_and_progress() -> Result<()> {
    let mut gate = Gate::load()?;
    let (long, long_teacher, mut mel) = gate.fixture("long-form-570")?;
    let (list_input, list, list_mel) = gate.fixture("earnings22-0002-tier-30")?;
    let capped = AsrTranscribeRequest {
        max_new_tokens: 1,
        observe: false,
        forced_ids: None,
        ..list.request(&list_input, &list_mel)
    };
    ensure!(
        matches!(
            gate.engine.transcribe_asr(capped, &mut |_| Ok(())),
            Err(AsrEngineError::DecodeLimitReached)
        ),
        "non-stopping generation at the cap must fail, not return a prefix"
    );
    eprintln!("max_new_tokens_one=decode_limit_reached");
    // Both sealed prompts omit a language hint. Retain the 30-name fixture's
    // rendered prefix, and rebuild only the audio placeholder span.
    let prefix = &list.prompt_ids[..list.span.start];
    let suffix = &long_teacher.prompt_ids[long.span.start + long.span.len..];
    let mut prompt = prefix.to_vec();
    prompt.extend(std::iter::repeat_n(AUDIO_PAD, long.span.len));
    prompt.extend(suffix);
    let request = AsrTranscribeRequest {
        mel: &mel,
        mel_frames: long.mel_frames,
        valid_mel_frames: long.valid_mel_frames,
        prompt_ids: &prompt,
        span: AsrAudioSpan {
            start: prefix.len(),
            len: long.span.len,
        },
        max_new_tokens: long_teacher.cap,
        observe: false,
        forced_ids: None,
    };
    let mut events = Vec::new();
    let output = gate.engine.transcribe_asr(request, &mut |event| {
        events.push(event);
        Ok(())
    })?;
    log_stage_timing(&gate.engine, "full_list_570s", output.tokens.ids.len())?;
    check_progress(&events, request, output.tokens.ids.len())?;
    eprintln!(
        "full_list_570s callbacks={} generated={}",
        events.len(),
        output.tokens.ids.len()
    );
    // Extend the public mel fixture to 10 minutes and allocate the full decoder
    // key/value cache budget. This case measures memory, not output agreement.
    let frames = 60_000;
    let added = (frames - long.mel_frames) * ASR_MEL_BINS;
    mel.extend_from_within(mel.len() - added..);
    let rows = 7_800;
    prompt.truncate(prefix.len());
    prompt.extend(std::iter::repeat_n(AUDIO_PAD, rows));
    prompt.extend(suffix);
    let request = AsrTranscribeRequest {
        mel: &mel,
        mel_frames: frames,
        valid_mel_frames: frames,
        prompt_ids: &prompt,
        span: AsrAudioSpan {
            start: prefix.len(),
            len: rows,
        },
        max_new_tokens: 15_064,
        observe: false,
        forced_ids: None,
    };
    let peak = AtomicU64::new(MetalAsrEngine::device_allocated_bytes());
    let done = AtomicBool::new(false);
    let result = thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                peak.fetch_max(MetalAsrEngine::device_allocated_bytes(), Ordering::Relaxed);
                thread::sleep(Duration::from_millis(2));
            }
        });
        let result = gate.engine.transcribe_asr(request, &mut |_| {
            peak.fetch_max(MetalAsrEngine::device_allocated_bytes(), Ordering::Relaxed);
            Ok(())
        });
        done.store(true, Ordering::Release);
        result
    });
    let peak = peak.into_inner();
    let resident = gate.engine.load_memory();
    eprintln!(
        "full_list_600s observed_peak_device_bytes={peak} observed_peak_device_delta_bytes={}",
        peak.saturating_sub(resident.device_allocated_before_bytes)
    );
    ensure!(
        peak > resident.device_allocated_after_bytes,
        "device sampler did not observe request allocations"
    );
    log_stage_timing(&gate.engine, "full_list_600s", result?.tokens.ids.len())?;
    Ok(())
}
