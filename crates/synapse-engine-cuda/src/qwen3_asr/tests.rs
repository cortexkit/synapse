use super::*;

fn request<'a>(mel: &'a [f32], ids: &'a [u32]) -> AsrRequest<'a> {
    AsrRequest {
        mel,
        mel_frames: 101,
        valid_mel_frames: 101,
        prompt_ids: ids,
        span: 1..15,
        max_new_tokens: 80,
        observe: true,
        forced_ids: None,
    }
}

#[test]
fn qwen3_asr_admits_a_100_frame_chunk_and_remainder() {
    let mel = vec![0.0; 128 * 101];
    let mut ids = [151_676; 16];
    ids[0] = 1;
    ids[15] = 2;
    let mut r = request(&mel, &ids);
    assert_eq!(r.validate().unwrap(), (14, 1024));
    r.span.end -= 1;
    assert!(r.validate().is_err());
    r.span.end += 1;
    r.forced_ids = Some(&[1]);
    r.observe = false;
    assert!(r.validate().is_err());
    r.valid_mel_frames = 60_001;
    assert!(matches!(
        r.validate().unwrap_err().downcast::<AsrError>().unwrap(),
        AsrError::AudioTooLong
    ));
}

#[test]
fn qwen3_asr_kv_capacity_crosses_legacy_text_buckets() {
    let mel = vec![0.0; 128 * 60_000];
    let mut ids = vec![1; 7900];
    ids[7..7807].fill(151_676);
    let r = AsrRequest {
        mel: &mel,
        mel_frames: 60_000,
        valid_mel_frames: 60_000,
        prompt_ids: &ids,
        span: 7..7807,
        max_new_tokens: 15_064,
        observe: false,
        forced_ids: None,
    };
    assert_eq!(r.validate().unwrap(), (7_800, 23_552));
}

#[test]
fn qwen3_asr_keeps_a_list_of_names_but_no_bare_prompt() {
    let mut r = request(&[], &[]);
    for (start, kept) in [(9, 0), (31, 0), (32, 32), (379, 379)] {
        r.span = start..start + 14;
        assert_eq!(names(&r), kept);
    }
}

#[test]
fn qwen3_asr_forced_trace_follows_teacher_after_a_predicted_stop() {
    let mut r = request(&[], &[]);
    r.forced_ids = Some(&[17, 18]);
    let mut fed = Vec::new();
    let mut obs = AsrObservation {
        encoder_output: vec![],
        top_two_margins: vec![],
    };
    let step = |id| {
        fed.push(id);
        Ok((100 + id, 1.0))
    };
    let ids = generate(&r, (STOP_IDS[0], 0.125), step, Some(&mut obs), &mut || {
        Ok(())
    })
    .unwrap();
    assert_eq!(fed, [17, 18]);
    assert_eq!(ids, [STOP_IDS[0], 117, 118]);
    assert_eq!(obs.top_two_margins, [0.125, 1.0, 1.0]);
    for forced in [None, Some(&[][..])] {
        r.forced_ids = forced;
        let ids = generate(
            &r,
            (STOP_IDS[1], 0.5),
            |_| panic!("one prediction needs no step"),
            None,
            &mut || Ok(()),
        )
        .unwrap();
        assert_eq!(ids, [STOP_IDS[1]]);
    }
}

#[test]
fn qwen3_asr_cap_does_not_return_a_partial_transcript_and_progress_can_cancel() {
    let mut r = request(&[], &[]);
    r.max_new_tokens = 20;
    let mut progresses = 0;
    let err = generate(&r, (1, 0.5), |_| Ok((1, 0.5)), None, &mut || {
        progresses += 1;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(progresses, 1);
    assert!(matches!(
        err.downcast::<AsrError>().unwrap(),
        AsrError::DecodeLimitReached
    ));

    let mut calls = 0;
    let err = generate(
        &r,
        (1, 0.5),
        |_| {
            calls += 1;
            Ok((1, 0.5))
        },
        None,
        &mut || anyhow::bail!("cancelled at progress callback"),
    )
    .unwrap_err();
    assert_eq!(calls, 15);
    assert_eq!(err.to_string(), "cancelled at progress callback");
}
