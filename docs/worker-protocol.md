# Worker protocol and supervision

This contract describes implemented local worker transport and host supervision.
Message types live in `crates/synapse-core/src/worker_protocol.rs`; the module host
lives in `crates/synapse-worker-host/src/worker_host/`.

## 1. Authenticate the spawned worker

The host creates a fresh worker nonce and verifies HELLO before accepting work.
The protocol version and expected engine identity must also agree. A worker for
an embedding or reranking profile must announce the model manifest and the kernel
revision that the lane's fingerprint was made from: other kernels give other
numbers, so such a worker is refused before LOAD. The daemon's
launch credentials are removed from child environments: authenticating a worker
must not delegate the module's launch authority.

Checks: `worker_host::tests::rejects_stale_worker_nonce` in `synapse-worker-host`;
`a_profile_lane_refuses_a_worker_with_other_kernels` in `synapse-module`;
`wrong_engine_identity_and_old_protocol_are_rejected` in core Unix transport tests;
`stripped_child_environment_contains_neither_launch_nonce_variable` and
`stripped_tokio_child_environment_contains_neither_launch_nonce_variable` in
`crates/synapse-core/tests/child_process.rs`.

## 2. Preserve frame and request boundaries

Messages are length-prefixed JSON. Operations carrying token IDs or vectors also
carry the declared raw frame, using little-endian i32 or f32 values. Request IDs
correlate replies. A short raw frame, excess payload, or progress inserted between
a terminal header and its raw payload is a protocol fault, not a partial result.

Checks: `raw_i32_frames_round_trip`, `raw_f32_frames_round_trip` in core protocol
tests; `terminal_short_raw_then_eof_faults_real_host`,
`raw_payload_longer_than_terminal_header_faults_real_host`, and
`progress_between_terminal_header_and_raw_faults_real_host` in module framing tests.

## 3. Progress must represent completed work

Only validated, monotonically advancing completed-work messages renew an idle
window. A heartbeat or repeated counter cannot keep stalled inference alive.
Setup and inference have different silence budgets; neither is the request's
absolute total deadline. Progress phases and IDs must belong to the active
exchange. A fragmented frame crossing its idle bound is still a fault.

Checks: `validated_progress_renews_silence_window_not_total_budget`,
`stale_duplicate_zero_or_invalid_phase_progress_is_a_protocol_fault`,
`real_transport_progress_renews_multiple_idle_windows`, and
`fragmented_progress_crossing_idle_deadline_faults_real_host` in module host tests.

## 4. Drain a timed-out or abandoned exchange

A caller deadline can return an error before a live worker finishes. The detached
exchange keeps reading its reply before the stream can serve another request.
Ownership of execution permits and hardware leases lasts through that drain.
A genuine transport fault instead uses bounded recovery with generation fencing;
a stale fault must not restart a replacement worker.

`READ_PAGE` can include `stop_after_ms`. The worker counts from receipt and
checks the limit before it evaluates the picture and after each generated piece.
Picture evaluation cannot be interrupted. On expiry the worker replies `ERR`
with code `deadline_exceeded` and keeps the model loaded. With no limit, the
worker reads the page as usual.

The host starts a separate `ck-synapse-worker-llama` process for page layout.
It sends `LOAD` with format `onnx`, the artifact path and its digest. This load
does not initialize llama.cpp or the graphics device. `PAGE_LAYOUT` carries
`req_id`, `model_ref` and optional `stop_after_ms`, then one raw frame containing
the encoded picture. `PAGE_BLOCKS` carries `req_id`, `blocks`, `width` and
`height`; there is no raw reply frame. Progress marks completed preparation
steps. The worker checks the time budget before inference. It cannot interrupt
an inference already in progress, so it checks the budget again after the run.

Checks: `live_worker_deadline_drains_before_next_correct_response`,
`serving_caller_cancellation_drains_reply_without_restart`, and
`stale_serving_fault_after_recovery_does_not_restart_restored_owner` in the module.
The direct-ANE lifecycle is specified separately in [ANE serving](ane-serving.md).

## 5. Use the platform transport, not an alternate wire contract

Unix hosts use local sockets; Windows hosts use named pipes called
`\\.\pipe\synapse-<digest>-<random>`. Pipe names count for the whole computer, so the
random part, new for every start, lets several users run the same model at once.
The same framing and handshake semantics apply.
The sockets lie in the worker runtime directory if one is set. Otherwise, on Linux,
they lie in `synapse-workers` in `$XDG_RUNTIME_DIR` if that folder belongs to the
current user and is short enough for a socket path, and in all other cases in
`synapse-workers-<user number>` in the temp folder. The directory must belong to the
current user and not be writable for others; the engine creates it with mode 0700.
`every_start_gets_its_own_pipe_name` proves naming; the Windows-only
`pipe_framing_round_trip` proves a named-pipe JSON/raw-frame exchange.

## 6. Check a model's files once

A worker makes sure of the SHA-256 of every model file before it loads it: the hash
that its own release pins. The module has mostly hashed the same files already, after
the download or after converting them, and it keeps each hash with the file's identity
at that moment: device, inode, size, and the times of the last write and change. The
`checked_files` setting of LOAD carries these records. If the open file still has the
recorded identity and hash, the worker takes the module's word; otherwise it hashes the
file. Any write changes the identity, also one that sets the write time back. After a
failed load, the module forgets its records of that model, so the next load reads every
byte again.

Checks: `a_known_file_is_not_hashed_until_it_changes` in `synapse-core`;
`catalog_verification_unchanged_cold_load_skips_hash_and_removal_clears_row` in
`synapse-module`.

## Verify a protocol change

Run from the repository root:

```sh
cargo test --locked -p synapse-core --lib --test child_process
cargo build --locked --no-default-features -p synapse-worker-cuda -p synapse-worker-vulkan
cargo test --locked -p synapse-module --features test-support,e2e --lib --test it --test skeleton_e2e
```

Run the Windows transport tests on Windows as well; a Linux pass cannot exercise
named pipes. To reverse a protocol change, restore both peers together and rerun
their transport tests. Do not mix message revisions while an exchange is in flight.
