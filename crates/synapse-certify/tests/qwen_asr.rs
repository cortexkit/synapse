use std::collections::BTreeMap;

use serde_json::{json, Value};
use synapse_certify::{qwen_asr as certification, Artifact, Catalog};
use synapse_parity::{canonical::sha256_hex, qwen_asr_certification as parity};

fn integer(v: &Value, k: &str) -> u64 {
    v[k].as_u64().unwrap()
}

fn qwen_asr_record() -> certification::Record {
    let profile = parity::profile().unwrap();
    let pin = certification::pin("metal-m5").unwrap();
    let rates = |member| {
        profile["quality"][member]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| {
                let before = integer(value, "fp32_edits");
                (
                    key.clone(),
                    parity::ErrorRate::from_counts(integer(value, "units"), before, before),
                )
            })
            .collect()
    };
    let names = profile["quality"]["names"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let n = &v["fp32"];
            let baseline = parity::Names {
                hits: integer(n, "hits"),
                occurrences: integer(n, "occurrences"),
                false_occurrences: integer(n, "false"),
            };
            (
                k.clone(),
                parity::NameComparison {
                    fp32: baseline.clone(),
                    engine: baseline,
                },
            )
        })
        .collect();
    let fixtures = profile["fixture_counts"].as_object().unwrap();
    let graded = fixtures.values().map(|f| integer(f, "graded")).sum::<u64>();
    let exempt = fixtures.values().map(|f| integer(f, "exempt")).sum::<u64>();
    let total = fixtures.len() as u64;
    certification::Record {
        schema: certification::SCHEMA,
        row_id: "metal-m5".into(),
        source_commit: "a".repeat(40),
        machine: json!({"platform_uuid_sha256":"b".repeat(64)}),
        executed_artifacts: vec![],
        model: parity::MODEL.into(),
        lane_id: pin.lane_id,
        operation: "transcribe".into(),
        family: "qwen3-asr".into(),
        precision_class: "quantized".into(),
        fingerprint: pin.fingerprint,
        engine_revision: pin.engine_revision,
        quant_profile_sha256: sha256_hex(parity::PROFILE_BYTES),
        teacher_sha256: profile["teacher_sha256"].as_str().unwrap().into(),
        corpus_sha256: parity::CORPUS_SHA256.into(),
        served: parity::Served {
            completed: total,
            total,
            speech_no_speech: 0,
            listed_name_probes: 0,
            refusals: vec![parity::Refusal {
                id: "over-limit".into(),
                code: "input_too_large".into(),
                field: "input.audio".into(),
                duration_ms: 600010,
            }],
            error_rates: rates("error_rates"),
            errors_by_language: rates("errors_by_language"),
            names,
        },
        direct: parity::Direct {
            completed: total,
            min_encoder_cosine: 0.999,
            encoder_fixtures_under_minimum: 0,
            forced_positions: graded + exempt,
            graded_positions: graded,
            graded_disagreements: 0,
            forbidden_name_probes: 0,
        },
        memory: parity::Memory {
            resident_device_bytes: pin.limits.resident_device_bytes,
            resident_host_bytes: pin.limits.resident_host_bytes,
            peak_device_bytes: pin.limits.peak_device_bytes,
            duration_ms: pin.limits.duration_ms,
            bias_terms: 100,
        },
    }
}

#[test]
fn qwen_asr_record_round_trips_and_validates() {
    let mut r = qwen_asr_record();
    let root = synapse_parity::repo_root();
    assert_eq!(
        certification::reference_sha256().unwrap(),
        synapse_parity::canonical::sha256_file(
            &root.join("bench/parity/fixtures/qwen3-asr-1.7b/reference.json")
        )
        .unwrap()
    );
    // Validating a stored record needs no programs, only the name of what ran.
    r.executed_artifacts
        .push(executed("darwin-arm64/ck-synapse"));
    let catalog = Catalog {
        lanes: vec![(
            r.model.clone(),
            "metal".into(),
            "owned-metal".into(),
            r.fingerprint.clone(),
        )
            .into()],
        tasks: BTreeMap::from([(r.model.clone(), "transcribe".into())]),
    };
    // The runner's check compares the programs' digests before it writes a record.
    let assets = std::env::temp_dir().join(format!("qwen-asr-assets-{}", std::process::id()));
    std::fs::create_dir_all(assets.join("darwin-arm64")).unwrap();
    std::fs::write(assets.join("darwin-arm64/ck-synapse"), b"another program").unwrap();
    let error = r.validate(&assets, &catalog).unwrap_err();
    std::fs::remove_dir_all(assets).unwrap();
    assert!(
        error
            .to_string()
            .contains("executed artifact digest mismatch"),
        "{error}"
    );
    let raw = serde_json::to_string(&r).unwrap();
    assert!(!raw.contains("\"status\""));
    let r: synapse_certify::CertificationRecord = serde_json::from_str(&raw).unwrap();
    r.validate_claims(&root, &catalog).unwrap();
    assert!(matches!(
        r,
        synapse_certify::CertificationRecord::QuantizedTranscribe(_)
    ));
}

fn executed(file: &str) -> Artifact {
    Artifact {
        role: file.rsplit('/').next().unwrap().into(),
        file: file.into(),
        sha256: "0".repeat(64),
    }
}

/// A Qwen3-ASR result can cover other hardware rows of the same engine, not another engine.
#[test]
fn one_hardware_row_proves_qwen_asr_for_its_engine_only() {
    let row = "cuda-linux-nvidia";
    let pin = certification::pin(row).unwrap();
    let mut record = qwen_asr_record();
    record.row_id = row.into();
    record.lane_id = pin.lane_id;
    record.fingerprint = pin.fingerprint;
    record.engine_revision = pin.engine_revision;
    record.memory = parity::Memory {
        resident_device_bytes: pin.limits.resident_device_bytes,
        resident_host_bytes: pin.limits.resident_host_bytes,
        peak_device_bytes: pin.limits.peak_device_bytes,
        ..record.memory
    };
    record.machine =
        json!({"driver_api": 13020, "gpu": {"uuid_sha256": "b".repeat(64), "vendor_id": 0x10de}});
    record.executed_artifacts = vec![
        executed("linux-x64/ck-synapse"),
        executed("linux-x64/ck-synapse-worker-cuda"),
    ];
    let lane = |backend: &str| -> synapse_certify::CatalogLane {
        let row = format!("{backend}-linux-nvidia");
        let fingerprint = certification::pin(&row).unwrap().fingerprint;
        (
            parity::MODEL.into(),
            backend.into(),
            format!("owned-{backend}"),
            fingerprint,
        )
            .into()
    };
    let mut catalog = Catalog {
        lanes: vec![lane("cuda")],
        tasks: BTreeMap::from([(parity::MODEL.into(), "transcribe".into())]),
    };
    let mut older_profile = record.clone();
    older_profile.quant_profile_sha256 = "0".repeat(64);
    let records = [synapse_certify::CertificationRecord::QuantizedTranscribe(
        record,
    )];
    let root = synapse_parity::repo_root();
    let proven = synapse_certify::validate_records(&records, &root, &catalog).unwrap();
    assert_eq!(proven.len(), 1);
    assert_eq!(proven[0].row_id, row);
    // A result with an older sealed profile is history: neither proof nor an error.
    let history = [synapse_certify::CertificationRecord::QuantizedTranscribe(
        older_profile,
    )];
    let error = synapse_certify::validate_records(&history, &root, &catalog).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing_certification_cell: cuda-"),
        "{error}"
    );
    catalog.lanes.push(lane("vulkan"));
    let error = synapse_certify::validate_records(&records, &root, &catalog).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing_certification_cell: vulkan-"),
        "{error}"
    );
}

#[test]
fn qwen_asr_rejects_each_measurement_failure() {
    type Change = fn(&mut certification::Record);
    let cases: &[(&str, Change)] = &[
        ("fixture coverage", |r| r.served.completed -= 1),
        ("over-limit refusal", |r| {
            r.served.refusals[0].field = "audio".into()
        }),
        ("speech no_speech", |r| r.served.speech_no_speech = 1),
        ("served probe", |r| r.served.listed_name_probes = 1),
        ("name recall/insertions", |r| {
            r.served
                .names
                .get_mut("earnings-listed")
                .unwrap()
                .engine
                .hits = 0
        }),
        ("name recall/insertions", |r| {
            r.served
                .names
                .get_mut("earnings-listed")
                .unwrap()
                .engine
                .false_occurrences += 3
        }),
        ("error counts and rates", |r| {
            r.served.error_rates.get_mut("fleurs").unwrap().delta = 0.05
        }),
        ("error rate fleurs", |r| {
            let rate = r.served.error_rates.get_mut("fleurs").unwrap();
            *rate = parity::ErrorRate::from_counts(
                rate.units,
                rate.fp32_edits,
                rate.fp32_edits + rate.units / 200 + 1,
            );
        }),
        ("encoder cosine", |r| r.direct.min_encoder_cosine = 0.998999),
        ("encoder cosine", |r| {
            r.direct.encoder_fixtures_under_minimum = 1
        }),
        ("forced-position coverage", |r| {
            r.direct.graded_positions -= 1
        }),
        ("teacher-forced top-1", |r| {
            r.direct.graded_disagreements = 1
        }),
        ("direct parsed probe", |r| {
            r.direct.forbidden_name_probes = 1
        }),
        ("resident and peak memory", |r| {
            r.memory.resident_device_bytes += 1
        }),
        ("resident and peak memory", |r| {
            r.memory.resident_host_bytes += 1
        }),
        ("resident and peak memory", |r| {
            r.memory.peak_device_bytes += 1
        }),
        ("resident and peak memory", |r| r.memory.duration_ms -= 1),
    ];
    let pin = certification::pin("metal-m5").unwrap();
    for (gate, change) in cases {
        let mut r = qwen_asr_record();
        change(&mut r);
        let error = r.validate_measurements(&pin).unwrap_err();
        assert!(error.to_string().contains(gate), "{gate}: {error}");
    }
}

#[test]
fn qwen_asr_grades_the_fleurs_group_not_individual_language_rates() {
    let mut r = qwen_asr_record();
    let pin = certification::pin("metal-m5").unwrap();
    let language = r.served.errors_by_language.get_mut("ja").unwrap();
    let increase = language.units / 200 + 1;
    *language = parity::ErrorRate::from_counts(
        language.units,
        language.fp32_edits,
        language.fp32_edits + increase,
    );
    let fleurs = r.served.error_rates.get_mut("fleurs").unwrap();
    *fleurs = parity::ErrorRate::from_counts(
        fleurs.units,
        fleurs.fp32_edits,
        fleurs.fp32_edits + increase,
    );
    assert!(r.served.errors_by_language["ja"].delta > 0.005);
    r.validate_measurements(&pin).unwrap();
}

#[test]
fn qwen_asr_forced_trace_grades_later_positions_independently_of_free_decode() {
    let (graded, wrong) =
        parity::forced_counts(&[1, 2, 3], &[0.05, 0.1, 0.2], &[9, 9, 3], 0.1).unwrap();
    assert_eq!((graded, wrong), (1, 0));
    assert_eq!(
        parity::forced_counts(&[1, 2, 3], &[0.05, 0.1, 0.2], &[9, 9, 9], 0.1).unwrap(),
        (1, 1)
    );
    assert!(parity::forced_counts(&[1], &[0.1], &[], 0.1).is_err());
}

#[test]
fn qwen_asr_vulkan_row_rejects_the_wrong_gpu_vendor() {
    let amd = json!({"gpu":{"vendor_id":"0x1002","uuid_sha256":"a".repeat(64)}});
    certification::validate_machine("vulkan-linux-amd", &amd).unwrap();
    assert!(certification::validate_machine("vulkan-linux-nvidia", &amd).is_err());
    let nvidia = json!({"gpu":{"vendor_id":4318,"uuid_sha256":"b".repeat(64)}});
    certification::validate_machine("cuda-windows-nvidia", &nvidia).unwrap();
}
