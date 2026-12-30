use super::*;
use std::ops::Range;
use synapse_engine_owned::transcribe::Progress;
use synapse_speech::{Transcript, Word, SAMPLE_RATE};
use transcribe_host::{TranscribeHost, TranscribeHostError, TranscribeResult};

const STEP: usize = SAMPLE_RATE as usize / 10;
const LOOKAHEAD: usize = 300;
const QUIET_WINDOW: usize = 4;

fn pieces(samples: &[f32], split: bool) -> Vec<Range<usize>> {
    let mut pieces = Vec::new();
    let mut start = 0;
    if split && samples.len() > LOOKAHEAD * STEP {
        let energy: Vec<f64> = samples
            .as_chunks::<STEP>()
            .0
            .iter()
            .map(|step| step.iter().map(|&sample| f64::from(sample).powi(2)).sum())
            .collect();
        while samples.len() - start * STEP > LOOKAHEAD * STEP {
            let search = &energy[start + LOOKAHEAD / 2..start + LOOKAHEAD];
            let quietest = search
                .windows(QUIET_WINDOW)
                .enumerate()
                .min_by(|(_, a), (_, b)| a.iter().sum::<f64>().total_cmp(&b.iter().sum()))
                .map(|(index, _)| index)
                .expect("the search interval fits the quiet window");
            let end = start + LOOKAHEAD / 2 + quietest + QUIET_WINDOW / 2;
            pieces.push(start * STEP..end * STEP);
            start = end;
        }
    }
    pieces.push(start * STEP..samples.len());
    pieces
}

/// One step of [`unwritten`], in milliseconds and in samples.
const FRAME_MS: f64 = 40.0;
const FRAME: usize = SAMPLE_RATE as usize / 25;
/// 1.4 seconds as loud as speech are more than a breath or a cough.
const MISSED_FRAMES: usize = 35;
/// Still speech: 20 dB quieter than the words that were written. A second voice
/// is often further from the microphone than the first.
const SPEECH_SHARE: f64 = 0.01;
/// Heard before and after a gap, so that its first and last word stay whole.
const MARGIN: usize = 2;

/// Where somebody speaks and Parakeet wrote nothing. When another voice begins,
/// it can skip whole sentences, but it writes them when it hears them alone.
/// Returns the word that follows each gap, and the gap's samples.
fn unwritten(samples: &[f32], words: &[Word]) -> Vec<(usize, Range<usize>)> {
    let energy: Vec<f64> = samples
        .as_chunks::<FRAME>()
        .0
        .iter()
        .map(|frame| frame.iter().map(|&s| f64::from(s).powi(2)).sum())
        .collect();
    let frame = |ms: f64| ((ms / FRAME_MS) as usize).min(energy.len());
    let mut written: Vec<f64> = words
        .iter()
        .filter_map(|word| energy.get(frame(word.start_ms)..frame(word.end_ms)))
        .flatten()
        .copied()
        .collect();
    if written.is_empty() {
        return Vec::new();
    }
    let middle = written.len() / 2;
    let speech = *written.select_nth_unstable_by(middle, f64::total_cmp).1 * SPEECH_SHARE;
    let mut gaps = Vec::new();
    let mut start = 0;
    for next in 0..=words.len() {
        let end = words
            .get(next)
            .map_or(energy.len(), |word| frame(word.start_ms));
        let loud = energy
            .get(start..end)
            .map_or(0, |gap| gap.iter().filter(|&&e| e > speech).count());
        if loud >= MISSED_FRAMES {
            gaps.push((
                next,
                start.saturating_sub(MARGIN) * FRAME..((end + MARGIN) * FRAME).min(samples.len()),
            ));
        }
        if let Some(word) = words.get(next) {
            start = start.max(frame(word.end_ms));
        }
    }
    gaps
}

fn shift(words: &mut [Word], samples: usize) {
    let ms = samples as f64 * 1000.0 / f64::from(SAMPLE_RATE);
    for word in words {
        word.start_ms += ms;
        word.end_ms += ms;
    }
}

pub(super) fn measure(host: &TranscribeHost) -> Option<Duration> {
    let samples = transcribe_self_check::measurement_pcm();
    transcribe_self_check::measure_second_run(|| {
        for range in pieces(&samples, true) {
            host.transcribe_piece(&samples[range], |_| {})?;
        }
        Ok::<(), TranscribeHostError>(())
    })
}

pub(super) struct Pass<'a> {
    pub state: &'a ModuleState,
    pub entry: &'a catalog::CatalogEntry,
    pub backend: &'a catalog::CatalogBackend,
    pub id: &'a str,
}

impl Pass<'_> {
    pub(super) fn serving(
        &self,
        audio: &Recording,
        cached: &mut Lane,
        job: &str,
        mut text: Option<(&mut Lane, &str)>,
    ) -> Answer<Transcript> {
        let lane = catalog_transcribe_lane(self.entry, self.backend).map_err(wire)?;
        let mut joined = Transcript {
            text: String::new(),
            words: Vec::new(),
            no_speech: true,
        };
        let samples = audio.samples_16khz();
        let serving = !self.state.runtime.certify_observation;
        let ranges = pieces(samples, serving);
        let whole = ranges.len() == 1;
        let enrich = text.is_some();
        let mut hear = |piece: Option<&[f32]>| -> Answer<Transcript> {
            if persistence::active_deadline(self.state, job, "running")?.is_none() {
                return Err(fault("cancelled", None));
            }
            pair::with_room(
                || {
                    self.infer(cached, &lane, audio, enrich, |host, progress| match piece {
                        Some(samples) => host.transcribe_piece(samples, progress),
                        None => host.transcribe_self_check(audio, progress),
                    })
                },
                || match &mut text {
                    Some((text, id)) => text.make_room(&self.state.runtime, id),
                    None => self.make_room(),
                },
            )
            .map(|result| result.transcript)
        };
        for range in ranges {
            let piece = &samples[range.clone()];
            let mut transcript = hear((!whole).then_some(piece))?;
            let gaps = if serving {
                unwritten(piece, &transcript.words)
            } else {
                Vec::new()
            };
            // From the last gap to the first, so that the earlier positions stay right.
            for (next, gap) in gaps.into_iter().rev() {
                let mut samples = piece[gap.clone()].to_vec();
                if self.backend.backend == "ane" {
                    // The Neural Engine has a program for the piece's length already.
                    // One for the gap's length could take minutes to compile.
                    samples.resize(piece.len(), 0.0);
                }
                let mut missed = hear(Some(&samples))?.words;
                if missed.is_empty() {
                    continue;
                }
                shift(&mut missed, gap.start);
                transcript.words.splice(next..next, missed);
                let words: Vec<&str> = transcript.words.iter().map(|w| w.word.as_str()).collect();
                transcript.text = words.join(" ");
            }
            joined.no_speech &= transcript.no_speech;
            if !transcript.text.is_empty() {
                if !joined.text.is_empty() {
                    joined.text.push(' ');
                }
                joined.text.push_str(&transcript.text);
            }
            shift(&mut transcript.words, range.start);
            joined.words.append(&mut transcript.words);
        }
        Ok(joined)
    }

    pub(super) fn single_pass(
        &self,
        audio: &Recording,
        cached: &mut Lane,
        observe: bool,
    ) -> Answer<TranscribeResult> {
        let lane = catalog_transcribe_lane(self.entry, self.backend).map_err(wire)?;
        pair::with_room(
            || {
                self.infer(cached, &lane, audio, false, |host, progress| {
                    if observe {
                        host.transcribe(audio, progress)
                    } else {
                        host.transcribe_self_check(audio, progress)
                    }
                })
            },
            || self.make_room(),
        )
    }

    fn make_room(&self) -> bool {
        residency::dependents(&self.state.runtime, self.id)
            .any(|resting| pair::unload_resting(self.state, &resting))
    }

    fn infer(
        &self,
        cached: &mut Lane,
        lane: &transcribe_self_check::Lane,
        audio: &Recording,
        enrich: bool,
        hear: impl FnOnce(
            &TranscribeHost,
            &mut dyn FnMut(Progress),
        ) -> Result<TranscribeResult, TranscribeHostError>,
    ) -> Answer<TranscribeResult> {
        let Self {
            state,
            entry,
            backend,
            id,
        } = *self;
        ensure_host(state, entry, backend, lane, cached, false)
            .map_err(|error| engine_fault(&state.runtime, id, error))?;
        let host = cached.host.as_ref().expect("loaded speech host");
        let result = hear(host, &mut |progress| {
            tracing::trace!(target: "media", lane_id = id, ?progress, "speech engine progress");
        })
        .map_err(|error| {
            if let Some(refusal) = worker_error::transcribe_worker_memory_error(&error) {
                return wire(refusal);
            }
            if let Some(retry) = state.runtime.lane_crashes(id).rest_ms() {
                return quarantined(&state.runtime, id, retry);
            }
            if let Some(refusal) = transcribe_host::in_process_memory_refusal(&error) {
                return wire(refusal);
            }
            match error {
                TranscribeHostError::Audio(_) | TranscribeHostError::DurationLimit(_) => invalid("audio"),
                error => {
                    if !enrich {
                        tracing::warn!(target: "media", lane_id = %id, audio_duration_ms = audio.duration_ms(), %error, "speech engine failed");
                    }
                    let fault = fault("engine_crashed", None);
                    if matches!(&error, TranscribeHostError::Worker(worker_host::WorkerHostError::EngineCrashed { stage, .. }) if matches!(stage.as_str(), "transcribe" | "inference")) {
                        fault.because(causes::work_crashed())
                    } else {
                        fault
                    }
                }
            }
        })?;
        tracing::trace!(target: "media", lane_id = id, longest_progress_interval_ms = result.timing.longest_ms(), "speech engine progress summary");
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parakeet_cuts_in_the_middle_of_the_quietest_window_in_the_second_half() {
        let mut samples = vec![1.0; 480 * STEP];
        // An earlier, quieter window is outside the search interval.
        samples[50 * STEP..54 * STEP].fill(0.0);
        samples[187 * STEP..191 * STEP].fill(0.1);
        // Even a silent tail is not cut if it fits in one pass.
        samples[400 * STEP..].fill(0.0);
        assert_eq!(
            pieces(&samples, true),
            [0..189 * STEP, 189 * STEP..480 * STEP]
        );
        let unsplit = pieces(&samples, false);
        assert_eq!(unsplit.len(), 1);
        assert_eq!(unsplit[0], 0..480 * STEP);
    }

    #[test]
    fn a_gap_needs_a_voice_as_loud_as_the_words_that_were_written() {
        let word = |start_ms: f64, end_ms: f64| Word {
            word: "word".into(),
            start_ms,
            end_ms,
        };
        // Words from 0 to 1 s and from 6 to 7 s, then 3 s without any.
        let words = [word(0.0, 480.0), word(480.0, 1000.0), word(6000.0, 7000.0)];
        let gaps = |between: f32, after: f32| {
            let mut samples = vec![0.5; 10 * SAMPLE_RATE as usize];
            samples[25 * FRAME..150 * FRAME].fill(between);
            samples[175 * FRAME..].fill(after);
            unwritten(&samples, &words)
        };
        // 22 dB quieter is a room, 18 dB quieter is a voice further away.
        assert_eq!(gaps(0.04, 0.0), []);
        assert_eq!(gaps(0.0625, 0.0), [(2, 23 * FRAME..152 * FRAME)]);
        assert_eq!(
            gaps(0.5, 0.5),
            [(2, 23 * FRAME..152 * FRAME), (3, 173 * FRAME..250 * FRAME)]
        );
        // Without a word there's nothing to compare the loudness with.
        assert_eq!(unwritten(&vec![0.5; 10 * SAMPLE_RATE as usize], &[]), []);
    }
}
