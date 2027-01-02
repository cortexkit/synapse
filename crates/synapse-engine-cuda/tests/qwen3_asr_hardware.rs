#![cfg(all(feature = "cuda", not(target_os = "macos")))]

use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use synapse_engine_cuda::qwen3_asr::{
    AsrArtifacts, AsrError, AsrRequest, OwnedCudaQwen3AsrEngine, ENCODER_WIDTH, PREFILL_CHUNK,
};

#[derive(Deserialize)]
struct Seal {
    cache_path: String,
    sha256: String,
    bytes: usize,
}

#[derive(Deserialize)]
struct Span {
    start: usize,
    len: usize,
}

#[derive(Deserialize)]
struct Reference {
    mel_frames: usize,
    valid_mel_frames: usize,
    mel: Seal,
    encoder: Seal,
}

#[derive(Deserialize)]
struct Teacher {
    id: String,
    span: Span,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    top_two_margins: Vec<f64>,
    cap: usize,
}

#[derive(Deserialize)]
struct Count {
    graded: usize,
    exempt: usize,
}

#[derive(Deserialize)]
struct Profile {
    tau: f64,
    fixture_counts: BTreeMap<String, Count>,
}

fn path(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("run tests/qwen3_asr_hardware.py to set {key}"))
        .into()
}

fn floats(root: &Path, seal: &Seal) -> Vec<f32> {
    let path = root.join(&seal.cache_path);
    let raw = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(raw.len(), seal.bytes);
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), seal.sha256);
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}

fn cosine(lhs: &[f32], rhs: &[f32]) -> f64 {
    let [dot, a2, b2] = lhs
        .iter()
        .zip(rhs)
        .fold([0.0; 3], |[dot, a2, b2], (&a, &b)| {
            let (a, b) = (a as f64, b as f64);
            [dot + a * b, a2 + a * a, b2 + b * b]
        });
    dot / (a2.sqrt() * b2.sqrt())
}

fn dump_encoder(id: &str, actual: &[f32], expected: &[f32]) -> std::io::Result<()> {
    let dir = path("SYNAPSE_CUDA_ASR_DUMP_DIR");
    fs::create_dir_all(&dir)?;
    let mut tensor = BufWriter::new(fs::File::create(dir.join(format!("{id}.actual.f32le")))?);
    let mut stats = BufWriter::new(fs::File::create(dir.join(format!("{id}.frames.csv")))?);
    writeln!(
        stats,
        "frame,cosine,actual_norm,expected_norm,max_abs_error"
    )?;
    let norm = |row: &[f32]| {
        row.iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for (frame, (a, b)) in actual
        .chunks_exact(ENCODER_WIDTH)
        .zip(expected.chunks_exact(ENCODER_WIDTH))
        .enumerate()
    {
        let max_abs = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0, f32::max);
        writeln!(
            stats,
            "{frame},{:.10},{:.8},{:.8},{max_abs:.8}",
            cosine(a, b),
            norm(a),
            norm(b)
        )?;
        for &x in a {
            tensor.write_all(&x.to_le_bytes())?;
        }
    }
    tensor.flush()?;
    stats.flush()?;
    println!("wrote {id} encoder diagnostics to {}", dir.display());
    Ok(())
}

#[test]
#[ignore = "needs real NVIDIA hardware and the pinned public reference artifacts"]
fn qwen3_asr_hardware_matches_every_selected_teacher_and_encoder_frame() {
    let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/parity");
    let profile: Profile = serde_json::from_slice(
        &fs::read(parity.join("reference/qwen3-asr-quant-profile.json")).unwrap(),
    )
    .unwrap();
    let references = parity.join("fixtures/qwen3-asr-1.7b/traces");
    let teachers = path("SYNAPSE_CUDA_ASR_TEACHERS");
    let tensors = path("SYNAPSE_CUDA_ASR_TENSORS");
    let weights = path("SYNAPSE_CUDA_ASR_WEIGHTS");
    let timer = Instant::now();
    let engine = OwnedCudaQwen3AsrEngine::load(AsrArtifacts {
        q8_0: &weights.join("weights.q8_0"),
        f16: &weights.join("remaining.f16.safetensors"),
        lineage: &weights.join("lineage.json"),
        checked: &Default::default(),
    })
    .unwrap();
    println!(
        "loaded pinned Qwen3-ASR in {:.3}s",
        timer.elapsed().as_secs_f64()
    );

    let selection = std::env::var("SYNAPSE_CUDA_ASR_SMOKE").ok();
    let dump = std::env::var("SYNAPSE_CUDA_ASR_DUMP_ENCODER").ok();
    let ids: Vec<_> = selection.as_deref().map_or_else(
        || profile.fixture_counts.keys().map(String::as_str).collect(),
        |ids| ids.split(',').collect(),
    );
    println!(
        "grading {} cases (smoke={}, tau={})",
        ids.len(),
        selection.is_some(),
        profile.tau
    );
    let mut kept = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        let name = format!("{id}.json");
        let reference: Reference =
            serde_json::from_slice(&fs::read(references.join(&name)).unwrap()).unwrap();
        let teacher: Teacher =
            serde_json::from_slice(&fs::read(teachers.join(&name)).unwrap()).unwrap();
        assert_eq!(&teacher.id, *id);
        assert!(!teacher.generated_ids.is_empty());
        assert_eq!(teacher.generated_ids.len(), teacher.top_two_margins.len());
        let mel = floats(&tensors, &reference.mel);
        let want_encoder = floats(&tensors, &reference.encoder);
        let forced_ids = &teacher.generated_ids[..teacher.generated_ids.len() - 1];
        let request = || AsrRequest {
            mel: &mel,
            mel_frames: reference.mel_frames,
            valid_mel_frames: reference.valid_mel_frames,
            prompt_ids: &teacher.prompt_ids,
            span: teacher.span.start..teacher.span.start + teacher.span.len,
            max_new_tokens: teacher.cap,
            observe: true,
            forced_ids: Some(forced_ids),
        };

        let mut ticks = 0;
        let mut last_tick = Instant::now();
        let output = engine
            .transcribe_with_progress(request(), &mut || {
                let gap = last_tick.elapsed();
                anyhow::ensure!(
                    gap < Duration::from_secs(120),
                    "{id}: progress gap of {gap:?}"
                );
                ticks += 1;
                last_tick = Instant::now();
                Ok(())
            })
            .unwrap_or_else(|err| panic!("{id}: {err:#}"));
        // A list of names goes through by itself, unless it is still there from the
        // case before.
        let names = Some(teacher.span.start).filter(|&n| n >= 32).unwrap_or(0);
        let list = &teacher.prompt_ids[..names];
        let blocks = if list == kept {
            0
        } else {
            names.div_ceil(PREFILL_CHUNK)
        };
        assert_eq!(
            ticks,
            reference.valid_mel_frames.div_ceil(800)
                + 24
                + blocks
                + (teacher.prompt_ids.len() - names).div_ceil(PREFILL_CHUNK)
                + teacher.generated_ids.len() / 16,
            "{id}"
        );
        let obs = output.observation.unwrap();
        if names > 0 {
            kept = list.to_vec();
            let again = engine
                .transcribe_with_progress(request(), &mut || Ok(()))
                .unwrap_or_else(|err| panic!("{id} with kept names: {err:#}"));
            assert_eq!(again.generated_ids, output.generated_ids, "{id}");
            let bits = |margins: &[f32]| margins.iter().map(|m| m.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&again.observation.unwrap().top_two_margins),
                bits(&obs.top_two_margins),
                "{id}: kept names changed a result"
            );
        }
        assert_eq!(
            obs.encoder_output.len(),
            teacher.span.len * ENCODER_WIDTH,
            "{id}"
        );
        assert_eq!(obs.encoder_output.len(), want_encoder.len(), "{id}");
        if dump.as_deref() == Some(id) {
            // Write all rows before checking the threshold so the first failure
            // does not hide discrepancies later in the sequence.
            dump_encoder(id, &obs.encoder_output, &want_encoder).unwrap();
        }
        let mut min = 1.0_f64;
        for (frame, (actual, expected)) in obs
            .encoder_output
            .chunks_exact(ENCODER_WIDTH)
            .zip(want_encoder.chunks_exact(ENCODER_WIDTH))
            .enumerate()
        {
            let cos = cosine(actual, expected);
            assert!(cos >= 0.999, "{id}: encoder frame {frame} cosine {cos:.8}");
            min = min.min(cos);
        }
        assert_eq!(
            obs.top_two_margins.len(),
            teacher.generated_ids.len(),
            "{id}"
        );
        assert_eq!(
            output.generated_ids.len(),
            teacher.generated_ids.len(),
            "{id}"
        );
        let mut graded = 0;
        for (step, (&actual, (&expected, &margin))) in output
            .generated_ids
            .iter()
            .zip(teacher.generated_ids.iter().zip(&teacher.top_two_margins))
            .enumerate()
        {
            if margin > profile.tau {
                assert_eq!(
                    actual, expected,
                    "{id}: forced step {step}, teacher margin {margin:.8}"
                );
                graded += 1;
            }
        }
        assert_eq!(graded, profile.fixture_counts[*id].graded, "{id}");
        assert_eq!(
            teacher.generated_ids.len() - graded,
            profile.fixture_counts[*id].exempt,
            "{id}"
        );
        // To compare two versions of the engine, which may have to agree bit for bit.
        let mut bits = Sha256::new();
        for value in obs.encoder_output.iter().chain(&obs.top_two_margins) {
            bits.update(value.to_le_bytes());
        }
        println!(
            "{}/{} {id}: min cosine={min:.8}, graded={graded}, progress={ticks}, bits={:.12}",
            i + 1,
            ids.len(),
            format!("{:x}", bits.finalize())
        );
    }

    // At 600.01 seconds the frontend would supply 60,001 valid frames.
    let refuse = AsrRequest {
        mel: &[],
        mel_frames: 60_001,
        valid_mel_frames: 60_001,
        prompt_ids: &[],
        span: 0..0,
        max_new_tokens: 1,
        observe: false,
        forced_ids: None,
    };
    let err = engine
        .transcribe_with_progress(refuse, &mut || panic!("over-limit request reached CUDA"))
        .unwrap_err();
    assert!(matches!(
        err.downcast::<AsrError>().unwrap(),
        AsrError::AudioTooLong
    ));
}
