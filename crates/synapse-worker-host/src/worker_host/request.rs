use super::*;

struct GenericExchangeGuard<'a> {
    unusable: &'a mut bool,
    completed: bool,
}

impl Drop for GenericExchangeGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // A dropped future may have written a request or read a partial
            // reply. Fence reuse now; the next call tears down only this owned
            // child as lifecycle, not a crash charged to the later caller.
            *self.unusable = true;
        }
    }
}

impl WorkerHost {
    pub(super) async fn send_request(
        &mut self,
        request: WorkerRequest,
        raw: Option<Vec<u8>>,
        _expect_raw_response: bool,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), WorkerHostError> {
        self.send_request_collect(request, raw, None).await
    }

    pub(super) async fn send_request_collect(
        &mut self,
        request: WorkerRequest,
        raw: Option<Vec<u8>>,
        collection: Option<&mut liveness::TranscribeFrames>,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), WorkerHostError> {
        let collecting_transcription = collection.is_some();
        self.ensure_worker().await?;
        let cuda = self
            .config
            .engine_identity
            .as_ref()
            .is_some_and(|identity| {
                identity.engine == synapse_core::worker_engine_names::CUDA_WORKER_ENGINE
            });
        let idle_override = {
            #[cfg(any(test, feature = "test-support"))]
            {
                self.test_idle_window
                    .map(|inference| (inference, self.test_setup_window.unwrap_or(inference)))
            }
            #[cfg(not(any(test, feature = "test-support")))]
            {
                None
            }
        };
        let expected_dims = match &request {
            WorkerRequest::EmbedBatch { model_ref, .. }
            | WorkerRequest::EmbedPacked { model_ref, .. } => self
                .loaded_models
                .values()
                .find(|model| model.worker_model_ref.as_ref() == Some(model_ref))
                .map(|model| model.dims),
            _ => None,
        };
        let connection = self.connection.as_mut().expect("connected worker");
        let generation = connection.worker_generation;
        let max_frame = connection.max_frame;
        liveness::preflight(&request, raw.as_deref(), max_frame)?;
        let mut exchange_guard = GenericExchangeGuard {
            unusable: &mut connection.unusable,
            completed: false,
        };
        let result = liveness::exchange_collect(
            &mut connection.stream,
            &request,
            raw.as_deref(),
            max_frame,
            cuda,
            idle_override,
            collection,
        )
        .await
        .and_then(|(response, raw)| {
            liveness::served_values(&response, raw.as_deref(), expected_dims)
                .map_err(WorkerHostError::Protocol)?;
            Ok((response, raw))
        });
        exchange_guard.completed = result.is_ok();
        drop(exchange_guard);
        match result {
            Ok(value) => {
                // Only drained serving success proves the compute path healthy.
                // Internal LOAD/reload, PING and shape setup must not hide a GPU
                // that crashes on every inference. Caller expiry does not reset
                // here; a detached owner's eventual serving success does.
                if matches!(
                    &value.0,
                    WorkerResponse::Vectors { .. }
                        | WorkerResponse::Scores { .. }
                        | WorkerResponse::Text { .. }
                        | WorkerResponse::Transcript { .. }
                ) && !collecting_transcription
                    && self
                        .connection
                        .as_ref()
                        .is_some_and(|c| c.worker_generation == generation)
                {
                    let model_ref = match &request {
                        WorkerRequest::EmbedBatch { model_ref, .. }
                        | WorkerRequest::EmbedPacked { model_ref, .. }
                        | WorkerRequest::Rerank { model_ref, .. }
                        | WorkerRequest::RerankSequences { model_ref, .. }
                        | WorkerRequest::Generate { model_ref, .. }
                        | WorkerRequest::Transcribe { model_ref, .. } => Some(model_ref),
                        _ => None,
                    };
                    if let Some(model_ref) = model_ref {
                        for model in self.loaded_models.values() {
                            if model.worker_model_ref.as_ref() == Some(model_ref) {
                                self.crashes().strikes.remove(&model.crash_key);
                            }
                        }
                    }
                }
                Ok(value)
            }
            Err(error) => {
                let stderr_tail = self.kill_current().await;
                Err(WorkerHostError::EngineCrashed {
                    stage: request_stage(&request).into(),
                    detail: format!("worker_generation={generation}: {error}"),
                    stderr_tail,
                })
            }
        }
    }
}

fn request_stage(request: &WorkerRequest) -> &'static str {
    match request {
        WorkerRequest::Load { .. } => "load",
        WorkerRequest::EmbedBatch { .. } => "embed_batch",
        WorkerRequest::EmbedPacked { .. } => "embed_packed",
        WorkerRequest::AneAdmitPacked { .. } => "ane_admit_packed",
        WorkerRequest::AneEvictPacked { .. } => "ane_evict_packed",
        WorkerRequest::Rerank { .. } => "rerank",
        WorkerRequest::RerankSequences { .. } => "rerank_sequences",
        WorkerRequest::AneAdmitShape { .. } => "ane_admit_shape",
        WorkerRequest::AneEvictShape { .. } => "ane_evict_shape",
        WorkerRequest::Generate { .. } => "generate",
        WorkerRequest::ReadPage { .. } => "read_page",
        WorkerRequest::PageLayout { .. } => "page_layout",
        WorkerRequest::Transcribe { .. } => "transcribe",
        WorkerRequest::AsrTranscribe { .. } => "asr_transcribe",
        WorkerRequest::Unload { .. } => "unload",
        WorkerRequest::Ping { .. } => "ping",
        WorkerRequest::Shutdown {} => "shutdown",
    }
}
