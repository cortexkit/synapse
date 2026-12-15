use super::*;
use synapse_core::prepare_listener;
use synapse_core::worker_transport::accept_worker_handshake_with_hello;

impl WorkerHost {
    pub(super) async fn ensure_worker(&mut self) -> Result<(), WorkerHostError> {
        self.close_unusable_connection().await;
        if self.connection.is_some() {
            return Ok(());
        }
        self.start_worker().await
    }

    pub(super) async fn start_worker(&mut self) -> Result<(), WorkerHostError> {
        self.exit_fence_check()?;
        let (endpoint, listener) =
            prepare_listener(&self.config.runtime_dir, &self.config.worker_id)?;
        // The worker connects through the socket file only during the
        // handshake. Remove it when this attempt ends, however it ends, so
        // engines that use a fresh worker id each time leave no files behind.
        #[cfg(unix)]
        let _socket_file = RemoveSocketOnDrop(endpoint.clone());
        let nonce = nonce_hex16();
        let mut command =
            synapse_core::without_launch_nonce_tokio(Command::new(&self.config.worker_bin));
        append_worker_spawn_args(&mut command, &endpoint, &nonce);
        command
            .env("SYNAPSE_WORKER_ID", &self.config.worker_id)
            .stderr(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true);
        for arg in &self.config.extra_args {
            command.arg(arg);
        }
        if let Some(lock) = &self.config.inherited_lane_lock {
            command.stdin(ane_residency::inheritable_lock_stdio(lock)?);
        }
        let expected_engine = self
            .config
            .engine_identity
            .as_ref()
            .map(|identity| identity.engine.as_str());
        if let Some(expected_engine) = expected_engine {
            // The timeout test worker exercises several catalog engines; pass
            // the expected identity without weakening the host-side handshake.
            command.env("SYNAPSE_WORKER_EXPECTED_ENGINE", expected_engine);
        }
        if let Some(binding) = &self.config.expected_hello_binding {
            // Like the expected engine, these exist for the timeout test
            // worker, which echoes them into its HELLO. Real owned workers
            // send the digest and revision they were built with.
            command
                .env(
                    "SYNAPSE_WORKER_EXPECTED_MANIFEST_DIGEST",
                    &binding.manifest_digest,
                )
                .env(
                    "SYNAPSE_WORKER_EXPECTED_KERNEL_REVISION",
                    &binding.kernel_revision,
                );
        }
        let mut child = command.spawn().map_err(|error| {
            WorkerHostError::Protocol(format!(
                "spawn worker {}: {error}",
                self.config.worker_bin.display()
            ))
        })?;
        let logs = LogRing::new();
        let model_id = self
            .config
            .model_id
            .clone()
            .unwrap_or_else(|| self.config.worker_id.clone());
        if let Some(stderr) = child.stderr.take() {
            spawn_pipe_reader(
                "stderr",
                stderr,
                logs.clone(),
                self.config.worker_id.clone(),
                model_id.clone(),
                Arc::clone(&self.log_context),
                Arc::clone(&self.forward_limiter),
            );
        }
        if let Some(stdout) = child.stdout.take() {
            spawn_pipe_reader(
                "stdout",
                stdout,
                logs.clone(),
                self.config.worker_id.clone(),
                model_id,
                Arc::clone(&self.log_context),
                Arc::clone(&self.forward_limiter),
            );
        }

        let (stream, hello) = match accept_worker_handshake_with_hello(
            listener,
            &nonce,
            self.config.max_frame,
            self.config.handshake_timeout,
            expected_engine,
            None,
            self.config.expected_hello_binding.as_ref(),
        )
        .await
        {
            Ok(stream) => stream,
            Err(error) => {
                self.reap_child(child, None).await;
                return Err(error.into());
            }
        };
        self.connection = Some(WorkerConnection {
            stream,
            child,
            logs,
            worker_generation: worker_generation_from_nonce(&nonce)?,
            packed: hello.packed,
            max_frame: self.config.max_frame.min(hello.max_frame),
            unusable: false,
        });
        Ok(())
    }
}

/// Removes a worker's Unix socket file when dropped.
#[cfg(unix)]
struct RemoveSocketOnDrop(PathBuf);

#[cfg(unix)]
impl Drop for RemoveSocketOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(unix)]
fn append_worker_spawn_args(command: &mut Command, endpoint: &Path, nonce: &str) {
    command
        .arg("--socket")
        .arg(endpoint)
        .arg("--nonce")
        .arg(nonce);
}

#[cfg(windows)]
fn append_worker_spawn_args(command: &mut Command, endpoint: &str, nonce: &str) {
    command
        .arg("--pipe")
        .arg(endpoint)
        .arg("--nonce")
        .arg(nonce);
}

fn worker_generation_from_nonce(nonce: &str) -> Result<u64, WorkerHostError> {
    if nonce.len() != 16 || !nonce.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(WorkerHostError::Protocol(
            "worker nonce must be 8-byte hex".to_string(),
        ));
    }
    u64::from_str_radix(nonce, 16)
        .map_err(|error| WorkerHostError::Protocol(format!("parse worker generation: {error}")))
}
