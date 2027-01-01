use std::{collections::BTreeMap, ops::Range};

use synapse_core::{AsrAudioSpan, WorkerRequest, ASR_ENCODER_WIDTH, ASR_MEL_BINS};
use synapse_speech::qwen::{audio_tokens, PromptBlocks};

pub(crate) const MAX_DURATION_MS: usize = 600_000;
pub(crate) const VOCAB: u32 = 151_936;
pub(crate) const AUDIO_ID: u32 = 151_676;
pub(crate) const STOP_IDS: [u32; 2] = [151_643, 151_645];
/// Weights are read again for every chunk, so larger chunks read them less often.
/// From this size on those reads no longer matter next to the arithmetic, while
/// a slow GPU still finishes a chunk, and reports progress, within seconds.
pub(crate) const PREFILL_CHUNK: usize = 256;
/// A single row takes asr_q8_vector instead of asr_q8_matrix.
pub(crate) const PROMPT_BLOCKS: PromptBlocks = PromptBlocks {
    rows: PREFILL_CHUNK,
    small: 1,
};
pub(crate) const MAX_NON_AUDIO_PROMPT: usize = synapse_speech::qwen::NAME_LIST_TOKENS + 64;
const KV_ALIGNMENT: usize = 1024;
const DECODE_PROGRESS_INTERVAL: usize = 16;

pub(crate) fn kv_capacity(prompt: usize, budget: usize) -> usize {
    (prompt + budget).next_multiple_of(KV_ALIGNMENT)
}

pub(crate) fn load_envelope(
    config: &BTreeMap<String, String>,
    revision: &str,
    max_frame: u32,
) -> Result<usize, &'static str> {
    if config.get("asr_revision").map(String::as_str) != Some(revision) {
        return Err("asr_revision_mismatch");
    }
    let ms = config
        .get("max_duration_ms")
        .and_then(|ms| ms.parse::<usize>().ok())
        .filter(|&ms| (10..=MAX_DURATION_MS).contains(&ms))
        .ok_or("invalid_runtime_config")?;
    let bytes = audio_tokens((ms / 10) as u64) as usize * ASR_ENCODER_WIDTH * 4;
    if bytes > max_frame as usize {
        return Err("frame_too_large");
    }
    Ok(ms)
}

pub(crate) struct Request<'a> {
    pub frames: usize,
    pub valid: usize,
    pub prompt: &'a [u32],
    pub audio: Range<usize>,
    pub observe: bool,
    pub forced: Option<&'a [u32]>,
    pub budget: usize,
    pub capacity: usize,
}

impl<'a> Request<'a> {
    pub(crate) fn parse(
        request: &'a WorkerRequest,
        max_duration_ms: usize,
    ) -> Result<Self, &'static str> {
        let WorkerRequest::AsrTranscribe {
            mel_frames,
            valid_mel_frames,
            span: AsrAudioSpan { start, len },
            prompt_ids,
            observe,
            forced_ids,
            max_new_tokens,
            ..
        } = request
        else {
            return Err("unsupported_request");
        };
        let valid = *valid_mel_frames;
        if valid > max_duration_ms / 10 {
            return Err("audio_too_long");
        }
        if valid == 0 || valid > *mel_frames || *mel_frames > max_duration_ms.div_ceil(10) {
            return Err("invalid_mel_frames");
        }
        let audio_len = audio_tokens(valid as u64) as usize;
        let end = start
            .checked_add(*len)
            .filter(|&end| end <= prompt_ids.len())
            .ok_or("invalid_tokens")?;
        let audio = *start..end;
        if *len != audio_len
            || prompt_ids.len() - *len > MAX_NON_AUDIO_PROMPT
            || !prompt_ids
                .iter()
                .enumerate()
                .all(|(i, &id)| id < VOCAB && (id == AUDIO_ID) == audio.contains(&i))
        {
            return Err("invalid_tokens");
        }
        // The cap allows 25 tokens/second. One partial mel hop may remain in
        // the original sample count.
        let max_budget = 64 + (valid + 1).div_ceil(4);
        if !(1..=max_budget).contains(max_new_tokens) {
            return Err("invalid_tokens");
        }
        if forced_ids.as_ref().is_some_and(|ids| {
            !*observe || ids.len() >= *max_new_tokens || ids.iter().any(|&id| id >= VOCAB)
        }) {
            return Err("invalid_tokens");
        }
        let capacity = kv_capacity(prompt_ids.len(), *max_new_tokens);
        Ok(Self {
            frames: *mel_frames,
            valid,
            prompt: prompt_ids,
            audio,
            observe: *observe,
            forced: forced_ids.as_deref(),
            budget: *max_new_tokens,
            capacity,
        })
    }

    pub(crate) fn validate_mel(&self, mel: &[f32]) -> Result<(), &'static str> {
        if mel.len() != self.frames * ASR_MEL_BINS || mel.iter().any(|x| !x.is_finite()) {
            return Err("invalid_mel_frames");
        }
        Ok(())
    }

    /// What is left to calculate once the first `ready` rows are there. They end at
    /// the audio at the latest.
    pub(crate) fn chunks(&self, ready: usize) -> impl Iterator<Item = (Range<usize>, bool)> + '_ {
        // Vector chunks are supplied by the encoder; text chunks gather from
        // the embedding table. A chunk never mixes the two sources.
        [
            (0..self.audio.start, false),
            (self.audio.clone(), true),
            (self.audio.end..self.prompt.len(), false),
        ]
        .into_iter()
        .flat_map(move |(range, audio)| {
            PROMPT_BLOCKS
                .after(range.len(), ready.saturating_sub(range.start))
                .map(move |block| (range.start + block.start..range.start + block.end, audio))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Position {
    pub id: u32,
    pub margin: f32,
}

pub(crate) fn continuation(
    first: Position,
    request: &Request<'_>,
    mut step: impl FnMut(usize, u32) -> anyhow::Result<Position>,
    mut progress: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<Vec<Position>> {
    let limit = request.forced.map_or(request.budget, |ids| ids.len() + 1);
    let mut trace = vec![first];
    loop {
        let done = trace.len();
        if done.is_multiple_of(DECODE_PROGRESS_INTERVAL) {
            progress()?;
        }
        let last = trace[done - 1].id;
        if request.forced.is_none() && STOP_IDS.contains(&last) {
            return Ok(trace);
        }
        if done == limit {
            if request.forced.is_some() {
                return Ok(trace);
            }
            anyhow::bail!("decode_limit_reached");
        }
        let next = request.forced.map_or(last, |ids| ids[done - 1]);
        trace.push(step(request.prompt.len() + done - 1, next)?);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(forced_ids: Option<Vec<u32>>, budget: usize) -> WorkerRequest {
        WorkerRequest::AsrTranscribe {
            req_id: "case".into(),
            model_ref: "fixture".into(),
            mel_frames: 10,
            valid_mel_frames: 10,
            observe: true,
            prompt_ids: vec![11, AUDIO_ID, AUDIO_ID, 12],
            span: AsrAudioSpan { start: 1, len: 2 },
            max_new_tokens: budget,
            forced_ids,
        }
    }

    #[test]
    fn asr_kv_capacity_rounds_prompt_and_budget_to_1024() {
        let mut input = example(None, 67);
        let WorkerRequest::AsrTranscribe { prompt_ids, .. } = &mut input else {
            unreachable!()
        };
        prompt_ids.resize(958, 12);
        let plan = Request::parse(&input, MAX_DURATION_MS).unwrap();
        assert_eq!(plan.capacity, 2048);
        assert_eq!(plan.chunks(0).next(), Some((0..1, false)));
        assert_eq!(plan.chunks(0).nth(1), Some((1..3, true)));
        assert_eq!(plan.chunks(0).nth(2), Some((3..259, false)));
        assert_eq!(plan.chunks(0).last().unwrap().0.end, 958);
        assert!(plan.validate_mel(&[f32::NAN; 1280]).is_err());
        assert_eq!((plan.valid, plan.observe), (10, true));
    }

    #[test]
    fn asr_forced_positions_and_no_stop_budget() {
        let stop = Position {
            id: STOP_IDS[0],
            margin: 0.1,
        };
        let first = Position { id: 8, margin: 0.3 };
        for (forced, initial) in [(None, stop), (Some(vec![]), first)] {
            let input = example(forced, 1);
            let plan = Request::parse(&input, MAX_DURATION_MS).unwrap();
            assert_eq!(
                continuation(initial, &plan, |_, _| unreachable!(), || unreachable!()).unwrap(),
                [initial]
            );
        }
        let input = example(Some(vec![33, 75]), 3);
        let plan = Request::parse(&input, MAX_DURATION_MS).unwrap();
        let mut fed = Vec::new();
        let output = continuation(
            stop,
            &plan,
            |position, id| {
                fed.push((position, id));
                Ok(first)
            },
            || unreachable!(),
        )
        .unwrap();
        assert_eq!(fed, [(4, 33), (5, 75)]);
        assert_eq!(output, [stop, first, first]);
        let input = example(None, 32);
        let plan = Request::parse(&input, MAX_DURATION_MS).unwrap();
        let mut completed = 0;
        assert_eq!(
            continuation(
                first,
                &plan,
                |_, _| Ok(first),
                || {
                    completed += 1;
                    Ok(())
                }
            )
            .unwrap_err()
            .to_string(),
            "decode_limit_reached"
        );
        assert_eq!(completed, 2);
    }

    #[test]
    fn asr_load_envelope_checks_observed_result_at_full_duration() {
        let config = BTreeMap::from([
            ("asr_revision".into(), "test-revision".into()),
            ("max_duration_ms".into(), "600000".into()),
        ]);
        assert_eq!(
            load_envelope(&config, "test-revision", 63_897_600),
            Ok(600_000)
        );
        assert_eq!(
            load_envelope(&config, "test-revision", 63_897_599),
            Err("frame_too_large")
        );
    }
}
