use super::*;
use std::ops::Range;
use synapse_engine_owned::transcribe::Progress;
use synapse_speech::{Transcript, SAMPLE_RATE};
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
        let ranges = pieces(samples, !self.state.runtime.certify_observation);
        let whole = ranges.len() == 1;
        let enrich = text.is_some();
        for range in ranges {
            if persistence::active_deadline(self.state, job, "running")?.is_none() {
                return Err(fault("cancelled", None));
            }
            let offset_ms = range.start as f64 * 1000.0 / f64::from(SAMPLE_RATE);
            let result = pair::with_room(
                || {
                    self.infer(cached, &lane, audio, enrich, |host, progress| {
                        if whole {
                            host.transcribe_self_check(audio, progress)
                        } else {
                            host.transcribe_piece(&samples[range.clone()], progress)
                        }
                    })
                },
                || match &mut text {
                    Some((text, id)) => text.make_room(&self.state.runtime, id),
                    None => self.make_room(),
                },
            )?;
            let transcript = result.transcript;
            joined.no_speech &= transcript.no_speech;
            if !transcript.text.is_empty() {
                if !joined.text.is_empty() {
                    joined.text.push(' ');
                }
                joined.text.push_str(&transcript.text);
            }
            joined
                .words
                .extend(transcript.words.into_iter().map(|mut word| {
                    word.start_ms += offset_ms;
                    word.end_ms += offset_ms;
                    word
                }));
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
}
