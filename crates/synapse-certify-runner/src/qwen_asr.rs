//! Executes the quantized certification path against the extracted candidate.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Duration,
};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use synapse_certify::{
    qwen_asr::{self, Pin, Record},
    Artifact, Catalog, Result,
};
use synapse_parity::{canonical::sha256_hex, qwen_asr_certification as parity, speech};
use tokio::time::Instant;

use crate::{
    catalog::{self, Client},
    refuse, transcribe,
};

const PAGE: usize = 512 * 1024;
const FIXTURES: &str = "bench/parity/fixtures/qwen3-asr-1.7b";

fn err(e: impl std::fmt::Display) -> synapse_certify::Error {
    refuse(e.to_string())
}
fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| refuse(format!("{}: {e}", path.display())))
}
fn load(path: &Path) -> Result<Value> {
    serde_json::from_slice(&read(path)?).map_err(err)
}
fn env_path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| refuse(format!("set {name}")))
}
fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v[field]
        .as_str()
        .ok_or_else(|| refuse(format!("missing ASR string {field}")))
}
fn number(v: &Value, field: &str) -> Result<u64> {
    v[field]
        .as_u64()
        .ok_or_else(|| refuse(format!("missing ASR count {field}")))
}
fn fixture_name(s: &str) -> Result<&str> {
    if s.is_empty()
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        || s == "."
        || s == ".."
    {
        return Err(refuse("invalid ASR fixture filename"));
    }
    Ok(s)
}

async fn python(checkout: &Path, mode: &str, paths: &[&Path]) -> Result<()> {
    let exe = std::env::var_os("SYNAPSE_ASR_PYTHON")
        .unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
    let status = synapse_core::without_launch_nonce_tokio(tokio::process::Command::new(exe))
        .env("PYTHONUTF8", "1")
        .arg(checkout.join("bench/parity/certification/qwen_asr_inputs.py"))
        .arg(mode)
        .args(paths)
        .kill_on_drop(true)
        .status()
        .await
        .map_err(err)?;
    if !status.success() {
        return Err(refuse(format!("ASR public input utility failed: {mode}")));
    }
    Ok(())
}

async fn call(
    client: &mut impl Client,
    method: &str,
    params: Value,
    deadline: Instant,
) -> Result<Value> {
    let reply = catalog::bounded(client, method, params, deadline).await?;
    if reply.get("error").is_some() {
        return Err(refuse(format!("{method} refused: {}", reply["error"])));
    }
    Ok(reply)
}

async fn observe(
    client: &mut impl Client,
    pin: &Pin,
    command: Value,
    deadline: Instant,
) -> Result<Value> {
    call(
        client,
        "certify.observations",
        json!({"qwen_asr":{"lane_id":pin.lane_id,"command":command}}),
        deadline,
    )
    .await
}

fn sealed(path: &Path, seal: &Value) -> Result<Vec<u8>> {
    let raw = read(path)?;
    if raw.len() as u64 != number(seal, "bytes")? || sha256_hex(&raw) != string(seal, "sha256")? {
        return Err(refuse(format!("ASR seal mismatch: {}", path.display())));
    }
    Ok(raw)
}

fn tensor(path: &Path, seal: &Value) -> Result<Vec<u8>> {
    let digest = string(seal, "sha256")?;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(refuse("invalid tensor digest"));
    }
    sealed(
        &path.join(parity::MODEL).join(format!("{digest}.f32le")),
        seal,
    )
}

async fn infer(
    client: &mut impl Client,
    pin: &Pin,
    mel: &[u8],
    command: Value,
    deadline: Instant,
) -> Result<Value> {
    for (index, chunk) in mel.chunks(PAGE).enumerate() {
        let out = observe(
            client,
            pin,
            json!({"action":"mel","offset":index * PAGE,"data":STANDARD.encode(chunk)}),
            deadline,
        )
        .await?;
        if number(&out, "received")? as usize != index * PAGE + chunk.len() {
            return Err(refuse("ASR mel upload offset mismatch"));
        }
    }
    observe(client, pin, command, deadline).await
}

async fn encoder(
    client: &mut impl Client,
    pin: &Pin,
    seal: &Value,
    length: usize,
    deadline: Instant,
) -> Result<Vec<f32>> {
    if number(seal, "bytes")? as usize != length {
        return Err(refuse("ASR observed encoder length mismatch"));
    }
    let mut raw = Vec::with_capacity(length);
    for offset in (0..length).step_by(PAGE) {
        let page = observe(
            client,
            pin,
            json!({"action":"encoder","offset":offset}),
            deadline,
        )
        .await?;
        let data = STANDARD.decode(string(&page, "data")?).map_err(err)?;
        if data.len() != (length - offset).min(PAGE) {
            return Err(refuse("ASR encoder page length mismatch"));
        }
        raw.extend(data);
    }
    if sha256_hex(&raw) != string(seal, "sha256")? {
        return Err(refuse("ASR observed encoder seal mismatch"));
    }
    synapse_core::decode_f32_frame(&raw).map_err(err)
}

struct References {
    fixtures: PathBuf,
    index: Value,
    teacher: PathBuf,
    tensors: PathBuf,
    profile: Value,
}

impl References {
    fn trace(&self, id: &str) -> Result<Value> {
        let id = fixture_name(id)?;
        let bytes = sealed(
            &self.fixtures.join("traces").join(format!("{id}.json")),
            &self.index["cases"][id],
        )?;
        serde_json::from_slice(&bytes).map_err(err)
    }

    async fn direct(
        &self,
        client: &mut impl Client,
        pin: &Pin,
        case: &Value,
        trace: &Value,
        totals: &mut parity::Direct,
        deadline: Instant,
    ) -> Result<Value> {
        let id = string(case, "id")?;
        let probe = matches!(
            string(case, "split")?,
            "near-silence" | "noise" | "single-name"
        );
        // Serving trims a name list to its first 30 names, but the seal
        // measured quality with each case's full list. Such cases are graded
        // on a free decode of the teacher's own prompt, so the comparison
        // with the seal stays like for like; the served reply still proves
        // the trimming.
        let trimmed = case["terms"]
            .as_array()
            .is_some_and(|t| t.len() > MAX_SERVED_TERMS);
        let teacher = load(&self.teacher.join(format!("{id}.json")))?;
        let ids: Vec<u32> =
            serde_json::from_value(teacher["generated_ids"].clone()).map_err(err)?;
        let margins: Vec<f64> =
            serde_json::from_value(teacher["top_two_margins"].clone()).map_err(err)?;
        let prefix = ids
            .get(..ids.len().saturating_sub(1))
            .filter(|_| !ids.is_empty())
            .ok_or_else(|| refuse("empty ASR teacher trace"))?;
        let mel = tensor(&self.tensors, &trace["mel"])?;
        let mut command = json!({"action":"run","mel_frames":trace["mel_frames"],"valid_mel_frames":trace["valid_mel_frames"],
            "prompt_ids":teacher["prompt_ids"],"span":teacher["span"],"cap":teacher["cap"],"forced_ids":prefix,"capture_encoder":true});
        let out = infer(client, pin, &mel, command.clone(), deadline).await?;
        let actual: Vec<u32> = serde_json::from_value(out["ids"].clone()).map_err(err)?;
        let tau = self.profile["tau"]
            .as_f64()
            .ok_or_else(|| refuse("sealed tau missing"))?;
        let (graded, disagreements) =
            parity::forced_counts(&ids, &margins, &actual, tau).map_err(err)?;
        if graded != number(&self.profile["calibration"]["fixtures"][id], "graded")?
            || ids.len() as u64 - graded
                != number(&self.profile["calibration"]["fixtures"][id], "exempt")?
        {
            return Err(refuse(format!("teacher-forced calibration mismatch: {id}")));
        }
        let raw = tensor(&self.tensors, &trace["encoder"])?;
        let got = encoder(client, pin, &out["encoder"], raw.len(), deadline).await?;
        let min = parity::encoder_cosine(&synapse_core::decode_f32_frame(&raw).map_err(err)?, &got)
            .map_err(err)?;
        totals.completed += 1;
        totals.min_encoder_cosine = totals.min_encoder_cosine.min(min);
        totals.encoder_fixtures_under_minimum += u64::from(min < parity::MIN_COSINE);
        totals.forced_positions += ids.len() as u64;
        totals.graded_positions += graded;
        totals.graded_disagreements += disagreements;
        if (probe || trimmed) && trace["stop_reason"] == "cap" {
            // The sealed FP32 decode ran into its cap, which the seal accepts
            // for Q8 only on such cases. A free decode here refuses at the cap
            // and returns no text, but when every forced prediction equals the
            // teacher token, a free decode would follow the teacher exactly, so
            // its text is the teacher's.
            return if actual == ids {
                Ok(json!(string(trace, "text")?))
            } else {
                Err(refuse(format!(
                    "capped ASR teacher diverged under forcing; free decode is not reproducible: {id}"
                )))
            };
        }
        if probe || trimmed {
            command["forced_ids"] = Value::Null;
            command["capture_encoder"] = json!(false);
            let free = infer(client, pin, &mel, command, deadline).await?;
            return Ok(json!(string(&free, "text")?));
        }
        Ok(Value::Null)
    }

    async fn peak(
        &self,
        client: &mut impl Client,
        pin: &Pin,
        terms: &[Value],
        deadline: Instant,
    ) -> Result<u64> {
        let trace = self.trace("long-form-570-list")?;
        let mut mel = tensor(&self.tensors, &trace["mel"])?;
        let frame = mel
            .get(mel.len().saturating_sub(512)..)
            .filter(|f| f.len() == 512)
            .ok_or_else(|| refuse("missing certification mel frame"))?
            .to_vec();
        let frames = pin.limits.duration_ms as usize / 10;
        let tokens = (frames / 100) * 13 + (frames % 100).div_ceil(8);
        if mel.len() > frames * 512 {
            return Err(refuse("invalid maximum-duration fixture"));
        }
        let prompt = observe(
            client,
            pin,
            json!({"action":"prompt", "terms":terms,"audio_tokens":tokens}),
            deadline,
        )
        .await?;
        while mel.len() < frames * 512 {
            mel.extend(&frame);
        }
        let out = infer(client, pin, &mel, json!({"action":"run","mel_frames":frames,"valid_mel_frames":frames,
            "prompt_ids":prompt["prompt_ids"],"span":prompt["span"],"cap":64+(pin.limits.duration_ms*25).div_ceil(1000),
            "forced_ids":[],"capture_encoder":false}), deadline).await?;
        if out["ids"].as_array().map(Vec::len) != Some(1) {
            return Err(refuse(
                "maximum-duration ASR empty prefix did not yield one prediction",
            ));
        }
        number(&out, "peak_device_bytes")
    }
}

/// Serving keeps a request's first 30 names and reports the rest as dropped.
const MAX_SERVED_TERMS: usize = 30;

fn wer_group(case: &Value) -> Result<String> {
    let split = string(case, "split")?;
    let tier = case["tier"]
        .as_u64()
        .map_or_else(|| "None".to_owned(), |t| t.to_string());
    let arm = if let Some(list) = case["list_id"].as_str() {
        list.to_owned()
    } else if case["terms"].as_array().is_some_and(Vec::is_empty) {
        "none".into()
    } else if tier == "None" {
        "global".into()
    } else {
        format!("tier-{tier}")
    };
    Ok(format!("{split}/{arm}/tier-{tier}"))
}

fn add_wer(
    counts: &mut BTreeMap<String, [u64; 3]>,
    case: &Value,
    trace: &Value,
    served: &str,
) -> Result<()> {
    let truth = string(case, "ground_truth")?;
    if !truth.is_empty() {
        let truth = speech::normalize_words(truth);
        let [words, before, after] = counts.entry(wer_group(case)?).or_default();
        *words += truth.len() as u64;
        *before +=
            speech::word_edits(&truth, &speech::normalize_words(string(trace, "text")?)) as u64;
        *after += speech::word_edits(&truth, &speech::normalize_words(served)) as u64;
    }
    Ok(())
}

/// True only for a reference trace whose text is present and empty (the noise
/// and near-silence probes). Over-limit refusal fixtures have no text at all.
fn reference_is_empty(trace: &Value) -> bool {
    trace["text"]
        .as_str()
        .is_some_and(|text| text.trim().is_empty())
}

async fn served(
    client: &mut impl Client,
    pin: &Pin,
    id: &str,
    audio: &Value,
    case: &Value,
    reference_empty: bool,
    deadline: Instant,
) -> Result<Value> {
    let terms = case["terms"]
        .as_array()
        .ok_or_else(|| refuse("missing case terms"))?;
    let mut input = json!({"audio": audio});
    if !terms.is_empty() {
        input["bias"] =
            // media-provider/v1 requires a weight on every term; Qwen3-ASR's
            // prompt ignores it, so every term carries the full weight.
            json!({"terms":terms.iter().map(|term| json!({"text":term,"weight":1.0})).collect::<Vec<_>>()});
    }
    // Same submit path as Parakeet: a cold candidate answers `model_loading`
    // while it loads, which is retried until the row deadline.
    let reply = transcribe::request_with_retry(
        client,
        "media.submit",
        json!({
            "client_job_id":format!("asr-certify-{id}"), "model":pin.lane_id, "kind":"transcribe",
            "input":input, "deadline_ms":3600000,
        }),
        deadline,
    )
    .await?;
    if case["refusal"].is_string() {
        if reply.get("error").is_some() {
            return Ok(reply["error"].clone());
        }
        // media-provider/v1 admits audio whose length it learns from the WAV
        // and fails the job before load, as Parakeet's runner expects too.
        let job = string(&reply, "job_id")?;
        let status = transcribe::terminal_status(client, job, deadline).await?;
        return if status["status"] == "failed" {
            Ok(status["failure"].clone())
        } else {
            Err(refuse(format!("over-limit ASR job did not fail: {status}")))
        };
    }
    if reply.get("error").is_some() {
        return Err(refuse(format!(
            "in-limit ASR audio was refused: {}",
            reply["error"]
        )));
    }
    let job = string(&reply, "job_id")?;
    // media-provider/v1 fails a job whose engine returns no text over audio the
    // companion heard as speech. Where the sealed reference is also empty (the
    // noise and near-silence probes), that is the correct served answer.
    let status = transcribe::terminal_status(client, job, deadline).await?;
    if reference_empty
        && status["status"] == "failed"
        && status["failure"]["code"] == "engine_empty_result"
    {
        return Ok(json!({"text":"","words":[],"no_speech":false}));
    }
    let output = transcribe::result(client, job, 8 * 1024 * 1024, deadline).await?;
    if !terms.is_empty() {
        let used = terms.len().min(MAX_SERVED_TERMS);
        if output["bias_applied"]["terms_used"] != used
            || output["bias_applied"]["terms_dropped"] != terms.len() - used
        {
            return Err(refuse(format!(
                "served ASR list trim receipt mismatch: {id}"
            )));
        }
    }
    Ok(output)
}

pub(crate) async fn run(
    options: &crate::live::Options,
    source: &str,
    row: &str,
    floor: Option<&Value>,
    layout: &crate::assets::Layout,
) -> Result<Value> {
    let pin = qwen_asr::pin(row)?;
    let machine = crate::live::machine(row, floor)?;
    qwen_asr::validate_machine(row, &machine)?;
    let owner_voice = std::env::var_os("SYNAPSE_ASR_OWNER_VOICE_AGGREGATE")
        .filter(|s| !s.is_empty())
        .map(|path| -> Result<_> {
            if !matches!(
                row,
                "metal-m5" | "cuda-windows-nvidia" | "vulkan-windows-nvidia"
            ) {
                return Err(refuse("private aggregate not allowed on this row"));
            }
            serde_json::from_slice(&read(Path::new(&path))?)
                .map_err(|_| refuse("invalid owner voice aggregate"))
        })
        .transpose()?;
    let executed_artifacts = layout
        .artifacts
        .iter()
        .map(|a| {
            Ok(Artifact {
                role: a.role.clone(),
                file: a.file.clone(),
                sha256: synapse_certify::digest(&options.assets, &a.file)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    transcribe::verify_shard_binaries(layout, &executed_artifacts)?;
    let evidence = layout.root.join("qwen-asr-public");
    let teacher = dunce::canonicalize(env_path("SYNAPSE_ASR_PUBLIC_TEACHER")?).map_err(err)?;
    let cache = env_path("SYNAPSE_ASR_PUBLIC_AUDIO_CACHE")?;
    let fixtures = options.checkout.join(FIXTURES);
    let corpus = options
        .checkout
        .join("bench/parity/reference/qwen3-asr-corpus.json");
    if sha256_hex(&read(&corpus)?) != parity::CORPUS_SHA256 {
        return Err(refuse("ASR corpus digest mismatch"));
    }
    let references = References {
        index: load(&fixtures.join("reference.json"))?,
        fixtures,
        teacher,
        tensors: env_path("SYNAPSE_ASR_TENSOR_MIRROR")?,
        profile: parity::profile().map_err(err)?,
    };
    if sha256_hex(&read(&references.fixtures.join("reference.json"))?)
        != qwen_asr::reference_sha256()?
    {
        return Err(refuse("ASR FP32 index seal mismatch"));
    }
    python(
        &options.checkout,
        "prepare",
        &[&cache, &references.teacher, &evidence],
    )
    .await?;
    if load(&evidence.join("teacher-sha256.json"))? != references.profile["teacher_sha256"] {
        return Err(refuse("ASR public teacher seal mismatch"));
    }
    let mut cases: Vec<Value> =
        serde_json::from_value(load(&evidence.join("cases.json"))?).map_err(err)?;
    let mut seen = BTreeSet::new();
    if cases.iter().any(|c| {
        !c["id"]
            .as_str()
            .is_some_and(|id| seen.insert(id.to_owned()))
    }) || seen.len() != references.index["cases"].as_object().map_or(0, |v| v.len())
    {
        return Err(refuse("ASR case inventory mismatch"));
    }
    let full_list = cases
        .iter()
        .find(|c| c["id"] == "long-form-570-list")
        .and_then(|c| c["terms"].as_array())
        .and_then(|t| t.get(..30))
        .ok_or_else(|| refuse("missing maximum-duration bias terms"))?
        .to_vec();

    // A rehearsal runs every stage on a few named cases (plus the refusal
    // fixtures) to find runner defects quickly. It never writes a record.
    let rehearsal = std::env::var("SYNAPSE_ASR_REHEARSAL_CASES").ok();
    if let Some(ids) = &rehearsal {
        let ids: BTreeSet<&str> = ids.split(',').map(str::trim).collect();
        cases.retain(|c| {
            c["refusal"].is_string() || c["id"].as_str().is_some_and(|id| ids.contains(id))
        });
    }

    let checkpoint = env_path("SYNAPSE_ASR_CHECKPOINT")?;
    let mirror = crate::mirror::Mirror::start_asr(&options.mirror, &checkpoint).await?;
    let mut client = crate::live::start(layout, &mirror.endpoint).await?;
    let deadline = Instant::now() + Duration::from_secs(3600);
    let installed = catalog::install(&mut client, row, parity::MODEL, deadline).await?;
    if installed.fingerprint != pin.fingerprint || installed.lane_id != pin.lane_id {
        return Err(refuse("installed ASR catalog pin mismatch"));
    }
    let loaded = observe(&mut client, &pin, json!({"action":"load"}), deadline).await?;
    let memory = parity::Memory {
        resident_device_bytes: number(&loaded["residency"], "device_bytes")?,
        resident_host_bytes: number(&loaded["residency"], "host_rss_bytes")?,
        peak_device_bytes: references
            .peak(&mut client, &pin, &full_list, deadline)
            .await?,
        duration_ms: pin.limits.duration_ms,
        bias_terms: full_list.len() as u64,
    };
    let mut direct = parity::Direct {
        completed: 0,
        min_encoder_cosine: 1.0,
        encoder_fixtures_under_minimum: 0,
        forced_positions: 0,
        graded_positions: 0,
        graded_disagreements: 0,
        forbidden_name_probes: 0,
    };
    let (mut text, mut wer) = (BTreeMap::new(), BTreeMap::new());
    let (mut speech_no_speech, mut refusals, mut last_audio) = (0, Vec::new(), None);
    cases.sort_by(|a, b| a["wav"].as_str().cmp(&b["wav"].as_str()));
    for (i, case) in cases.iter().enumerate() {
        let id = string(case, "id")?;
        let trace = references.trace(id)?;
        let deadline = Instant::now() + Duration::from_secs(3600);
        let path = fixture_name(string(case, "wav")?)?;
        if last_audio.as_ref().is_none_or(|(last, _)| *last != path) {
            let raw = read(&evidence.join(path))?;
            if sha256_hex(&raw) != string(case, "wav_sha256")? {
                return Err(refuse("ASR WAV changed after preparation"));
            }
            last_audio = Some((path, transcribe::upload(&mut client, &raw, deadline).await?));
        }
        let output = served(
            &mut client,
            &pin,
            id,
            &last_audio.as_ref().expect("audio uploaded").1,
            case,
            reference_is_empty(&trace),
            deadline,
        )
        .await?;
        if case["refusal"].is_string() {
            refusals.push(parity::Refusal {
                id: id.into(),
                code: string(&output, "code")?.into(),
                field: string(&output["detail"], "field")?.into(),
                duration_ms: number(case, "sample_count")?.div_ceil(16),
            });
        } else {
            let served_text = string(&output, "text")?;
            let no_speech = output["no_speech"]
                .as_bool()
                .ok_or_else(|| refuse("served ASR missing no_speech"))?;
            speech_no_speech += u64::from(no_speech && !string(case, "ground_truth")?.is_empty());
            let direct_text = references
                .direct(&mut client, &pin, case, &trace, &mut direct, deadline)
                .await?;
            let graded = if case["terms"]
                .as_array()
                .is_some_and(|t| t.len() > MAX_SERVED_TERMS)
            {
                direct_text
                    .as_str()
                    .ok_or_else(|| refuse("missing full-list ASR text"))?
            } else {
                served_text
            };
            add_wer(&mut wer, case, &trace, graded)?;
            text.insert(
                id.to_owned(),
                json!({"served":served_text,"direct":direct_text,"graded":graded}),
            );
        }
        if (i + 1) % 50 == 0 {
            eprintln!(
                "ASR certification observed {}/{} public fixtures",
                i + 1,
                cases.len()
            );
        }
    }
    drop(client);
    let text_path = evidence.join("public-text.json");
    let name_path = evidence.join("names.json");
    std::fs::write(&text_path, serde_json::to_vec(&text).map_err(err)?).map_err(err)?;
    python(&options.checkout, "score", &[&name_path, &text_path]).await?;
    let names = load(&name_path)?;
    direct.forbidden_name_probes = number(&names, "forbidden_name_probes")?;
    let served = parity::Served {
        completed: text.len() as u64,
        total: (cases.len() - refusals.len()) as u64,
        speech_no_speech,
        listed_name_probes: number(&names, "listed_name_probes")?,
        refusals,
        wer: wer
            .into_iter()
            .map(|(key, [words, before, after])| {
                (key, parity::Wer::from_counts(words, before, after))
            })
            .collect(),
        names: serde_json::from_value(names["names"].clone()).map_err(err)?,
        control_pairs: number(&names, "control_pairs")?,
        control_insertions: number(&names, "control_insertions")?,
        tier_vs_global: serde_json::from_value(names["tier_vs_global"].clone()).map_err(err)?,
    };
    transcribe::verify_shard_binaries(layout, &executed_artifacts)?;
    let record = Record {
        schema: qwen_asr::SCHEMA,
        row_id: row.into(),
        source_commit: source.into(),
        machine,
        executed_artifacts,
        model: parity::MODEL.into(),
        lane_id: pin.lane_id.clone(),
        operation: "transcribe".into(),
        family: "qwen3-asr".into(),
        precision_class: "quantized".into(),
        fingerprint: pin.fingerprint.clone(),
        engine_revision: pin.engine_revision.clone(),
        quant_profile_sha256: sha256_hex(parity::PROFILE_BYTES),
        teacher_sha256: string(&references.profile, "teacher_sha256")?.into(),
        corpus_sha256: parity::CORPUS_SHA256.into(),
        served,
        direct,
        memory,
        owner_voice,
    };
    let catalog = Catalog {
        lanes: vec![(
            parity::MODEL.into(),
            synapse_certify::row_backend(row).unwrap().into(),
            crate::live::lane(row).into(),
            pin.fingerprint,
        )
            .into()],
        tasks: BTreeMap::from([(parity::MODEL.into(), "transcribe".into())]),
    };
    let bytes = serde_json::to_vec_pretty(&record).map_err(err)?;
    let measurements = evidence.join("measurements.json");
    std::fs::write(&measurements, &bytes).map_err(err)?;
    let validated = record.validate(&options.assets, &catalog);
    if rehearsal.is_some() {
        return Err(refuse(format!(
            "rehearsal of {} cases finished; no record written; validation: {}; measurements: {}",
            cases.len(),
            validated.map_or_else(|error| error.to_string(), |()| "passed".into()),
            measurements.display()
        )));
    }
    validated
        .map_err(|error| refuse(format!("{error}; measurements: {}", measurements.display())))?;
    let path = record.path(&options.checkout);
    std::fs::create_dir_all(path.parent().expect("record directory")).map_err(err)?;
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .map_err(err)?;
    std::io::Write::write_all(&mut file, &bytes).map_err(err)?;
    serde_json::to_value(record).map_err(err)
}

#[cfg(test)]
mod tests;
