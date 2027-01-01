use super::*;

const AUDIO: u32 = 12;
const HIDDEN: usize = 2;

#[test]
fn qwen3_asr_kv_capacity_counts_the_whole_prompt_and_rounds_per_request() {
    let vectors = [0.0; 2];
    for (prompt_len, cap, capacity) in [
        (1, 1, 1024),
        (1023, 1, 1024),
        (1023, 2, 2048),
        (10_573, 3_664, 14_336),
    ] {
        let mut prompt = vec![2; prompt_len];
        prompt[0] = AUDIO;
        let plan = DecodePlan::new(
            DecodeInput {
                prompt_ids: &prompt,
                audio_span: 0..1,
                encoder_vectors: &vectors,
                max_new_tokens: cap,
                forced_ids: None,
            },
            HIDDEN,
            100,
            AUDIO,
            65_536,
        )
        .unwrap();
        assert_eq!(plan.capacity, capacity);
    }
}

#[test]
fn qwen3_asr_prefill_inserts_only_encoder_rows_and_keeps_absolute_positions() {
    let mut prompt = vec![3; 3];
    prompt.extend(std::iter::repeat_n(AUDIO, 513));
    prompt.extend([6, 8]);
    let vectors: Vec<_> = (0..1026).map(|i| i as f32).collect();
    let plan = DecodePlan::new(
        DecodeInput {
            prompt_ids: &prompt,
            audio_span: 3..516,
            encoder_vectors: &vectors,
            max_new_tokens: 10,
            forced_ids: None,
        },
        HIDDEN,
        100,
        AUDIO,
        65_536,
    )
    .unwrap();
    let mut rows = Vec::new();
    let mut audio_chunks = Vec::new();
    let mut end = 0;
    let mut final_chunks = 0;
    for (pos, chunk, last) in plan.chunks(HIDDEN, 0) {
        assert_eq!(pos, end);
        match chunk {
            Chunk::Tokens(ids) => {
                assert!(pos == 0 || pos == 516);
                assert_eq!(ids, &prompt[pos..pos + ids.len()]);
                end += ids.len();
            }
            Chunk::Audio(slice) => {
                assert!((3..516).contains(&pos));
                assert!(slice.len() <= 512 * HIDDEN);
                audio_chunks.push(slice.len() / HIDDEN);
                rows.extend_from_slice(slice);
                end += slice.len() / HIDDEN;
            }
        }
        assert_eq!(last, end == prompt.len());
        final_chunks += usize::from(last);
    }
    assert_eq!(final_chunks, 1);
    assert_eq!(audio_chunks, [512, 1]);
    assert_eq!(end, prompt.len());
    assert_eq!(rows, vectors);
}

#[test]
fn qwen3_asr_invalid_span_and_token_budget_are_rejected() {
    let check = |span, vectors, max_new_tokens, forced_ids| {
        DecodePlan::new(
            DecodeInput {
                prompt_ids: &[2, AUDIO, AUDIO, 3],
                audio_span: span,
                encoder_vectors: vectors,
                max_new_tokens,
                forced_ids,
            },
            HIDDEN,
            100,
            AUDIO,
            1024,
        )
    };
    assert!(check(1..4, &[0.0; 6], 1, None).is_err());
    assert!(check(2..3, &[0.0; 2], 1, None).is_err());
    assert!(check(1..3, &[0.0; 2], 1, None).is_err());
    assert!(check(1..3, &[0.0; 4], 0, None).is_err());
    assert!(check(1..3, &[0.0; 4], 1, Some(&[3])).is_err());
    assert!(check(1..3, &[0.0; 4], 2, Some(&[100])).is_err());
    assert!(check(1..3, &[0.0; 4], 1021, None).is_err());
    assert!(check(1..3, &[0.0; 4], 1020, None).is_ok());
}

fn prediction(top_id: u32) -> DecodePosition {
    DecodePosition {
        top_id,
        margin: top_id as f32 / 10.0,
    }
}

#[test]
fn qwen3_asr_greedy_keeps_both_stops_including_on_the_limit() {
    let stops = [4, 5];
    assert_eq!(
        continuation(
            prediction(4),
            None,
            1,
            &stops,
            |_, _| unreachable!(),
            &mut |_| Ok(())
        )
        .unwrap(),
        [prediction(4)]
    );
    let r = continuation(
        prediction(1),
        None,
        2,
        &stops,
        |i, id| {
            assert_eq!((i, id), (0, 1));
            Ok(prediction(5))
        },
        &mut |_| Ok(()),
    )
    .unwrap();
    assert_eq!(r, [prediction(1), prediction(5)]);
    let err = continuation(
        prediction(1),
        None,
        2,
        &stops,
        |_, _| Ok(prediction(1)),
        &mut |_| Ok(()),
    )
    .unwrap_err();
    assert!(err.is::<DecodeLimitReached>());
    assert_eq!(err.to_string(), "decode_limit_reached");
}

#[test]
fn qwen3_asr_forced_trace_reads_n_predictions_but_feeds_n_minus_one_teacher_ids() {
    let stops = [4, 5];
    for first in [prediction(3), prediction(4)] {
        let empty = continuation(
            first,
            Some(&[]),
            4,
            &stops,
            |_, _| unreachable!(),
            &mut |_| Ok(()),
        )
        .unwrap();
        assert_eq!(empty, [first]);
    }
    let mut steps = Vec::new();
    let mut events = Vec::new();
    let trace = continuation(
        prediction(4),
        Some(&[8, 9]),
        3,
        &stops,
        |i, id| {
            steps.push((i, id));
            Ok(prediction(20 + i as u32))
        },
        &mut |event| {
            events.push(event);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(steps, [(0, 8), (1, 9)]);
    assert_eq!(trace, [prediction(4), prediction(20), prediction(21)]);
    assert_eq!(
        events,
        [1, 2, 3].map(|positions| DecodeProgress::Decode { positions })
    );
}

#[test]
fn qwen3_asr_top_two_is_stable_on_ties_and_rejects_nonfinite_logits() {
    assert_eq!(
        top_two(&[99.0, 98.0, 1.0]).unwrap(),
        DecodePosition {
            top_id: 0,
            margin: 1.0
        }
    );
    assert_eq!(
        top_two(&[0.0, 2.0, 2.0]).unwrap(),
        DecodePosition {
            top_id: 1,
            margin: 0.0
        }
    );
    assert!(top_two(&[10.0, f32::NAN]).is_err());
}

#[test]
fn qwen3_asr_prepared_request_checks_valid_mel_and_forced_mode() {
    let mut mel = [0.0; 11 * ASR_MEL_BINS];
    mel[9 * ASR_MEL_BINS] = f32::NAN; // Engine padding is not part of the audio.
    let request = AsrTranscribeRequest {
        mel: &mel,
        mel_frames: 11,
        valid_mel_frames: 9,
        prompt_ids: &[2, AUDIO, AUDIO, 3],
        span: synapse_core::AsrAudioSpan { start: 1, len: 2 },
        max_new_tokens: 4,
        observe: true,
        forced_ids: Some(&[]),
    };
    assert_eq!(validate_mel(&request).unwrap(), 1..3);
    for bad in [
        AsrTranscribeRequest {
            observe: false,
            ..request
        },
        AsrTranscribeRequest {
            valid_mel_frames: 10,
            ..request
        },
        AsrTranscribeRequest {
            valid_mel_frames: 0,
            ..request
        },
        AsrTranscribeRequest {
            mel_frames: usize::MAX,
            ..request
        },
        AsrTranscribeRequest {
            span: synapse_core::AsrAudioSpan {
                start: usize::MAX,
                len: 2,
            },
            ..request
        },
    ] {
        assert!(matches!(
            validate_mel(&bad),
            Err(AsrEngineError::InvalidInput(_))
        ));
    }
}

#[test]
fn qwen3_asr_progress_reports_only_complete_groups_and_stops_on_callback_error() {
    assert_eq!(
        (1..=ENCODER_LAYERS)
            .filter(|&n| encoder_group_complete(n))
            .collect::<Vec<_>>(),
        [4, 8, 12, 16, 20, 24]
    );
    let mut events = Vec::new();
    let mut callback = |event| {
        events.push(event);
        if matches!(event, AsrProgress::Decode { positions: 32 }) {
            Err(AsrEngineError::Progress("closed stream".into()))
        } else {
            Ok(())
        }
    };
    report_decode_progress(DecodeProgress::Prefill { positions: 3 }, &mut callback).unwrap();
    let mut calls = 0;
    let error = continuation(
        prediction(1),
        Some(&[1; 40]),
        41,
        &[4, 5],
        |_, _| {
            calls += 1;
            Ok(prediction(1))
        },
        &mut |event| report_decode_progress(event, &mut callback),
    )
    .unwrap_err();
    assert_eq!(calls, 31);
    assert!(matches!(
        error.downcast_ref::<AsrEngineError>(),
        Some(AsrEngineError::Progress(_))
    ));
    assert_eq!(
        events,
        [
            AsrProgress::Prefill { positions: 3 },
            AsrProgress::Decode { positions: 16 },
            AsrProgress::Decode { positions: 32 }
        ]
    );
}

#[test]
fn qwen3_asr_forcing_recovers_the_later_high_margin_prediction_after_free_divergence() {
    let first = DecodePosition {
        top_id: 1,
        margin: 0.02,
    };
    let step = |i, id| {
        Ok(match (i, id) {
            (0, 2) => DecodePosition {
                top_id: 4,
                margin: 12.0,
            },
            (0, 1) => DecodePosition {
                top_id: 5,
                margin: 10.0,
            },
            _ => unreachable!(),
        })
    };
    let greedy = continuation(first, None, 2, &[4, 5], step, &mut |_| Ok(())).unwrap();
    let forced = continuation(first, Some(&[2]), 2, &[4, 5], step, &mut |_| Ok(())).unwrap();
    assert_eq!(
        greedy.iter().map(|pos| pos.top_id).collect::<Vec<_>>(),
        [1, 5]
    );
    assert_eq!(
        forced.iter().map(|pos| pos.top_id).collect::<Vec<_>>(),
        [1, 4]
    );
    assert!(forced[0].margin < 0.1 && forced[1].margin > 0.1);
}
