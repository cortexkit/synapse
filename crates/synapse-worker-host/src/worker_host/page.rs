use synapse_core::{
    LoadedModel, PageBlock, PageFinish, RuntimeConfig, ValidatedArtifact, WorkerRequest,
    WorkerResponse, ERR_DEADLINE_EXCEEDED, PAGE_MAX_IMAGE_PIXELS,
};
use tokio::time::Instant;

use super::{WorkerEngine, WorkerHost, WorkerHostError};

#[derive(Debug)]
pub struct PageOutput {
    pub text: String,
    pub finish: PageFinish,
    pub width: u32,
    pub height: u32,
    pub n_gen: u32,
}

#[derive(Debug)]
pub struct LayoutOutput {
    pub blocks: Vec<PageBlock>,
    pub width: u32,
    pub height: u32,
}

fn remaining_ms(deadline: Option<Instant>) -> Result<Option<u64>, WorkerHostError> {
    deadline
        .map(|deadline| {
            let ms = deadline
                .saturating_duration_since(Instant::now())
                .as_millis();
            if ms == 0 {
                return Err(WorkerHostError::WorkerErr {
                    code: ERR_DEADLINE_EXCEEDED.into(),
                    msg: "page reading deadline expired".into(),
                });
            }
            Ok(u64::try_from(ms).unwrap_or(u64::MAX))
        })
        .transpose()
}

impl WorkerHost {
    async fn layout_page(
        &mut self,
        model: &LoadedModel,
        raw: Vec<u8>,
        serving: bool,
        deadline: Option<Instant>,
    ) -> Result<LayoutOutput, WorkerHostError> {
        remaining_ms(deadline)?;
        // A replacement plan must pass the caller's fixture before it can
        // see user data. Do not silently reload a lost layout model here.
        self.close_unusable_connection().await;
        let loaded = self.loaded_models.get(&model.model_id).ok_or_else(|| {
            WorkerHostError::Protocol(format!("unknown loaded model {}", model.model_id))
        })?;
        let crash_key = loaded.crash_key.clone();
        let Some(model_ref) = loaded
            .worker_model_ref
            .clone()
            .filter(|_| self.connection.is_some())
        else {
            self.record_crash(crash_key);
            return Err(WorkerHostError::EngineCrashed {
                stage: "page_layout".into(),
                detail: "layout worker is disconnected".into(),
                stderr_tail: String::new(),
            });
        };
        let request = WorkerRequest::PageLayout {
            req_id: self.next_req_id("page-layout"),
            model_ref,
            stop_after_ms: remaining_ms(deadline)?,
        };
        match self.send_request(request, Some(raw), false).await {
            Ok((
                WorkerResponse::PageBlocks {
                    blocks,
                    width,
                    height,
                    ..
                },
                None,
            )) if width > 0
                && height > 0
                && u64::from(width) * u64::from(height) <= PAGE_MAX_IMAGE_PIXELS
                && blocks.len() <= 300
                && blocks.iter().all(|block| {
                    let [left, top, right, bottom] = block.bounds;
                    left < right
                        && top < bottom
                        && right <= width
                        && bottom <= height
                        && (0.5..=1.0).contains(&block.score)
                }) =>
            {
                if serving {
                    self.crashes().strikes.remove(&crash_key);
                }
                Ok(LayoutOutput {
                    blocks,
                    width,
                    height,
                })
            }
            Ok((WorkerResponse::Err { code, msg, .. }, _)) => {
                Err(WorkerHostError::WorkerErr { code, msg })
            }
            Ok(_) => Err(WorkerHostError::Protocol(
                "invalid PAGE_LAYOUT reply".into(),
            )),
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                self.record_crash(crash_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    async fn read_page(
        &mut self,
        model: &LoadedModel,
        prompt: String,
        max_tokens: u32,
        raw: Vec<u8>,
        serving: bool,
        deadline: Option<Instant>,
    ) -> Result<PageOutput, WorkerHostError> {
        remaining_ms(deadline)?;
        let (model_ref, crash_key) = self.ensure_worker_model(model).await?;
        let request = WorkerRequest::ReadPage {
            req_id: self.next_req_id("page"),
            model_ref,
            prompt,
            max_tokens,
            repeat_guard: true,
            stop_after_ms: remaining_ms(deadline)?,
        };
        match self.send_request(request, Some(raw), false).await {
            Ok((
                WorkerResponse::PageText {
                    text,
                    finish,
                    width,
                    height,
                    n_gen,
                    ..
                },
                None,
            )) if width > 0
                && height > 0
                && u64::from(width) * u64::from(height) <= PAGE_MAX_IMAGE_PIXELS
                && n_gen <= max_tokens
                && (finish != PageFinish::Limit || n_gen == max_tokens) =>
            {
                if serving {
                    self.crashes().strikes.remove(&crash_key);
                }
                Ok(PageOutput {
                    text,
                    finish,
                    width,
                    height,
                    n_gen,
                })
            }
            Ok((WorkerResponse::Err { code, msg, .. }, _)) => {
                Err(WorkerHostError::WorkerErr { code, msg })
            }
            Ok(_) => Err(WorkerHostError::Protocol("invalid READ_PAGE reply".into())),
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                // The next page host must load and pass the page self-check before
                // it serves again; starting a replacement here cannot help.
                self.record_crash(crash_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
}

impl WorkerEngine {
    pub fn load_page_model(
        &self,
        artifact: &ValidatedArtifact,
        config: &RuntimeConfig,
    ) -> Result<LoadedModel, WorkerHostError> {
        let mut host = self.lock_host()?;
        self.runtime().block_on(host.load_model(artifact, config))
    }

    pub fn read_page_with_job(
        &self,
        model: &LoadedModel,
        prompt: String,
        max_tokens: u32,
        raw: Vec<u8>,
        job_id: Option<&str>,
        deadline: Option<Instant>,
    ) -> Result<PageOutput, WorkerHostError> {
        let mut host = self.lock_host()?;
        host.set_log_job_id(job_id);
        let result = self.runtime().block_on(host.read_page(
            model,
            prompt,
            max_tokens,
            raw,
            job_id.is_some(),
            deadline,
        ));
        host.set_log_job_id(None);
        result
    }

    pub fn layout_page_with_job(
        &self,
        model: &LoadedModel,
        raw: Vec<u8>,
        job_id: Option<&str>,
        deadline: Option<Instant>,
    ) -> Result<LayoutOutput, WorkerHostError> {
        let mut host = self.lock_host()?;
        host.set_log_job_id(job_id);
        let result =
            self.runtime()
                .block_on(host.layout_page(model, raw, job_id.is_some(), deadline));
        host.set_log_job_id(None);
        result
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::worker_host::WorkerHostConfig;
    use synapse_core::WorkerProgressPhase;

    #[test]
    fn page_read_round_trip_preserves_picture_and_special_tokens() {
        let worker = WorkerEngine::new(WorkerHostConfig::new("unused", "unused")).unwrap();
        let model = worker.insert_loaded_model_for_test("page".into(), 1, 0, None);
        worker.attach_mock_worker_frames_for_test(|request, raw| {
            let WorkerRequest::ReadPage {
                req_id,
                model_ref,
                prompt,
                max_tokens,
                repeat_guard,
                stop_after_ms,
            } = request
            else {
                panic!("expected READ_PAGE");
            };
            assert_eq!(model_ref, "worker-ref-0");
            assert_eq!(prompt, "Table Recognition:");
            assert_eq!(*max_tokens, 12);
            assert!(*repeat_guard);
            assert_eq!(*stop_after_ms, None);
            assert_eq!(raw, Some(b"encoded image".as_slice()));
            vec![
                (
                    WorkerResponse::Progress {
                        req_id: req_id.clone(),
                        completed: 1,
                        phase: WorkerProgressPhase::Inference,
                    },
                    None,
                ),
                (
                    WorkerResponse::PageText {
                        req_id: req_id.clone(),
                        text: "<fcel>888,00 €<nl>".into(),
                        finish: PageFinish::Complete,
                        width: 23,
                        height: 45,
                        n_gen: 4,
                    },
                    None,
                ),
            ]
        });
        let page = worker
            .read_page_with_job(
                &model,
                "Table Recognition:".into(),
                12,
                b"encoded image".to_vec(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(page.text, "<fcel>888,00 €<nl>");
        assert_eq!((page.width, page.height, page.n_gen), (23, 45, 4));
        assert_eq!(page.finish, PageFinish::Complete);
    }
}
