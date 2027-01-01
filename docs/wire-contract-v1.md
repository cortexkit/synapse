# Synapse wire contract v1 (consumer snapshot)

Status: SNAPSHOT of v1.1 with explicit catalog installation and owned-only local embedding/reranking.
Authoritative examples: `crates/synapse-module/tests/skeleton_e2e.rs`. This document
restates the consumer contract;
on disagreement, fix the document against the executable API tests.

## 1. Envelope (inference payloads)

Checks: `embed_query_preloaded_minilm_returns_vectors_and_envelope` and
`embed_batch_preloaded_minilm_preserves_order_and_envelope` (skeleton e2e).

Management responses wrap operation payloads as `{"result": <payload>}`.
The fields below describe inference payloads, not every management result.
Download statuses are flat inside `result`.

```json
{
  "fingerprint": "…",            // strict identity string — persist VERBATIM, compare only, never parse
  "table_epoch": 2,               // frozen at the last published alias-table epoch
  "dims": 384,
  "provenance": { "engine": { "engine": "owned-metal", "version": "…", "build_flags": {} } },
  "module_generation": 3,         // bumps every module boot — cheap restart detection mid-conversation
  "equivalent_to": [],            // aliases removed; retained as an empty array
  …op payload flattened here…
}
```

- fingerprint = hash(model digest, quant, numeric_profile_id); the numeric
  profile folds engine identity, sanitized-tokenizer digest, pooling,
  normalization, dtype, shape envelope, thread class. Anything that moves
  vector space mints a new string. Alias flips do NOT change fingerprints.
- Per-item fields on embed responses: `real_token_counts`,
  `truncation_disclosures` (`submitted_tokens`, `effective_tokens`, `truncated`),
  and `vectors` with `id`, `vector`, `content_sha256`, and `submitted_sha256`
  (see Divergence detector below). A vector holds f32 numbers, each written with
  only the digits that tell it from every other f32; read them as f32.

## 2. Errors (stable codes, typed recovery)

Checks: `stable_errors_are_exhaustively_documented_and_keep_wire_names`
(`wire_contract` integration target),
`embed_query_deadline_one_returns_typed_rejection` (skeleton e2e) and
`refusals_follow_the_attempts_and_a_newer_store_is_never_retried` (module library).

Before the engine is ready, every route bind and every request is refused with
one of two channel errors, whose fields live in singular `detail`:

- `module_warming` — no `detail`. The module waits for its settings, a start
  attempt is running, or the next attempt is at most 3 seconds away. Ask again.
- `start_failed` — the last start attempt failed. The message is one plain
  sentence with the reason, the same one that health shows as `summary` with
  status `failing`. `detail` is `{class: "transient", retry_after_ms}`, where
  `retry_after_ms` is the time to the next attempt: the module repeats the whole
  start every 30 seconds until it works. If the store was written by a newer
  release, `detail` is `{class: "permanent"}` and nothing is retried; the
  module must be upgraded.
  The start refusal can also include the exact cause in `detail.causes`.

A failed start never refuses the settings. They are refused only if they are
wrong in themselves, whatever the machine's state. With a daemon that doesn't
manage settings, a failed first attempt ends the process instead.

Every error: {code, class: transient|permanent, retry_after_ms?,
safe_to_retry_same_request, message, details?}. `details` is an optional object.
Transient errors may carry retry_after_ms. Never poll-hammer
a permanent code.

Error-code vocabularies are surface-specific. Core `StableErrorCode` supplies
`queue_full`, `deadline_exceeded`, `model_loading`, `on_battery`,
`substitution_rejected`, `artifact_invalid`, `engine_crashed`,
`probe_required`, `migration_required`, and `module_restarted` here.
`not_certified` remains a reserved core error name; Synapse no longer emits it.
`grammar_disabled` is a channel error for `microllm.oneshot` requests that
supply nonempty grammar; llama.cpp generation accepts free text only.

The [local transcription surface](#local-batch-transcription-media-providerv1)
uses the `media-provider/v1` envelope and refusal vocabulary, not the catalog
result envelope below. In particular, undeclared engines use `unsupported`
(not `unknown_model` or `backend_unavailable`), changed replay bindings use
`client_job_id_reuse` (not `idempotency_conflict`), and audio limits use
`input_too_large`. Media error details live in singular `detail`.

- `sequence_too_long` — class `permanent`, no `retry_after_ms`, not safe to
  retry the same request. A catalog-installed lane refuses a composed input
  exceeding its 8192-token limit before job diversion or execution. `details`:
  `{tokens, max_tokens, item_id?}`; `item_id` identifies the submitted item when
  available. No truncation disclosure or job id is emitted. **Consumer
  disposition:** split or trim the input before resubmitting.
- `request_too_large` — class `permanent`, no `retry_after_ms`, not safe to
  retry the same request. The request exceeds a configured inline limit, not a
  temporary queue limit. `rerank.score` details: `{candidates, max_candidates,
  max_tokens, tokens?}`; `tokens` is omitted if the candidate limit is exceeded
  before tokenization. `microllm.oneshot` details: `{tokens, max_tokens}`.
  **Consumer disposition:** split or trim rerank inputs, or shorten the prompt
  or reduce the generation limit, before resubmitting.
- `owned_cuda_unsupported` — class `permanent`. Emitted before an owned-CUDA
  worker is created when capability gating finds no usable CUDA capability
  evidence, a driver API below 13000 (CUDA 13.0), or compute capability below 7.5.
  **Consumer disposition:** do not retry on the unchanged host; select a
  non-CUDA lane or provide a compatible driver and device before retrying.
- `model_not_installed` — class `permanent`, no `retry_after_ms`, not safe to
  retry the same request. Emitted when a catalog model is requested on a backend
  that has no install record for the entry's current manifest, or when an
  omitted, unpinned model has no installed, runnable lane for its task although
  this machine could run one after a download. `details`:
  `{catalog_id, lane_id | null, download_op: "models.download",
  download_job_id | null}`; `download_job_id` names the non-terminal download
  job for the entry's current manifest, if one is running. **Consumer
  disposition:** call `models.download` (or wait for the named job) before
  retrying.
- `unknown_model` — class `permanent`, no `retry_after_ms`, not safe to retry
  the same request. Emitted when the requested id is neither a catalog id, a
  declared catalog lane id, nor a registered model. `details`: `{model_id}`
  (the requested id). **Consumer disposition:** do not retry; correct the id.
- `self_check_failed` — class `permanent`, no `retry_after_ms`, not safe to
  retry the same request. Emitted when a catalog lane's persisted self-check
  has failed for the current self-check key. `details`: `{model_id, backend,
  check_id, reason}`; `check_id` is the lowercase hex sha256 of the JCS
  serialization of the self-check key. **Consumer disposition:** do not retry
  on the unchanged install; the check reruns only after the key changes or the
  model is removed and downloaded again.
- `backend_unavailable` — class `permanent`, no `retry_after_ms`, not safe to
  retry the same request. Emitted when a catalog entry has no backend runnable
  on this machine, the selected backend is not runnable here, or a request
  without a model finds nothing for its task that this machine can run. `details`:
  `{catalog_id, lane_id | null, backends[] {backend, reason, reason_details?}}`.
  **Consumer disposition:** do not retry the request; select another model or
  host. A CUDA or Vulkan backend can become runnable later, for example after a
  driver install: `models.list` and `models.catalog` then show it.
- `model_in_use` — class `permanent`, no `retry_after_ms`, not safe to retry
  the same request. Emitted when a removal or unload would disturb a model that
  is still held. `details`: `{catalog_id, holders[]}` (`catalog_id` is null for a
  model from the settings), each holder
  `{kind: "job", job_id}` | `{kind: "media_job", job_id}` |
  `{kind: "self_check", check_id}` | `{kind: "request", lease_id}`.
  **Consumer disposition:** release or wait out the named holders, then issue
  a new request.
- `download_failed` — class `transient`, `retry_after_ms: 1000`, safe to retry
  the same request. Emitted when a model download fails on the network, on an
  HTTP error status, or on full storage, and with reason `storage_full` also by
  a serving, load or `cache.pin` call when the disk is full while the engine
  writes a model file, for example when it converts a model at first use.
  `details`: `{file, reason: network | http_status | storage_full, http_status |
  null, needed_bytes?, free_bytes?}`; `file` is empty when the error is not about one
  file. A download refused before it began names what it still needs and what the
  drive with the models folder has free. **Consumer
  disposition:** retry the request after `retry_after_ms`; for `storage_full`,
  a person has to free disk space first.

### Catalog result-envelope rule and reused errors

Semantic refusals specified with details use
`{"result":{"module_generation": <u64>, "error": <wire error>}}`, including
semantic `invalid_request` from download, remove, unload and wrong-task serving.
Malformed or unknown-field params remain channel-level `invalid_request` with a
message. A failed download carries `error` beside `state` in its flat status.

- `artifact_invalid` — permanent, not safe to retry unchanged. Digest/size
  mismatch or missing/wrong-size cached blob: `{file, expected_sha256,
  actual_sha256, expected_size, actual_size, recovery_op: "models.download"}`.
  Loaded fingerprint mismatch: `{model_id, expected_fingerprint, actual_fingerprint}`.
  Corrupt blobs are quarantined and affected installs/pins invalidated; other
  blobs are untouched. A blob counts as corrupt only when it was hashed
  completely and did not change meanwhile; one that could not be read answers
  the transient `model_loading` and stays. Explicit download repairs the file; serving never fetches.
- `module_restarted` — transient, safe to retry the same request. The module
  restarted before this job or download finished, so that job id stays terminal;
  resubmitting the request starts a new attempt. Non-terminal downloads fail on
  restart, but keep the files and partial files they fetched for the next
  attempt; committed installs survive. No catalog-specific details
  object is added.
- `deadline_exceeded` — transient, not safe to retry the same request; request budget expired before
  readiness. The deadline is part of the request, and an inline batch records
  nothing under its `request_key`, so resending it unchanged recomputes from the
  start under the same budget. Resend it smaller, or with a fresh deadline and
  key. A same-key resend of a durable job returns that job while it is active.
  No catalog-specific details object is added.
- Wrong-task `invalid_request` — permanent, not safe to retry unchanged;
  `{catalog_id, requested_task, catalog_task}`, without load or network I/O.
- Derived-id management `invalid_request` — permanent, not safe to retry unchanged;
  download/remove carry `{model_id, catalog_id}`, including undeclared reserved
  backends. Unload with a catalog id carries `{catalog_id, lane_ids[]}`.
- `substitution_rejected` — permanent, not safe to retry unchanged. A lane id
  combined with another fingerprint carries `{lane_id, required_fingerprint}`.
  Unknown fingerprints also refuse without load. Aliases and `allow_equivalent`
  never substitute catalog fingerprints.
- `engine_crashed` — transient on catalog paths, `retry_after_ms: 250`, safe to
  retry; includes a failure in a load, at run time or in a self-check's run.
  A load whose worker crashes, stalls or can't use the GPU answers this code,
  never `artifact_invalid`, because it says nothing about the model's files.
  So does a converted package that has gone bad on the disk; the next load
  converts it again from the download. If a model that is loaded has to load
  again and finds its package bad, that takes a `model.unload` or a restart.
  A CUDA or Vulkan device-memory allocation refusal during load, and on CUDA also
  during a transcription, uses the same retry delay with
  `details.reason: "device_memory_exhausted"`; it does not add a crash strike.
  A quarantined worker also uses this code, never `probe_required`:
  `retry_after_ms` is the remaining time in its fixed ten-minute cool-down and
  `details` is `{lane_id, quarantined: true}` (`{quarantined: true}` for a
  preload lane, which has no catalog lane id). The next serving request after
  expiry starts a fresh worker with zero strikes. Unload/reload, removal of the
  model or a module restart clears quarantine immediately.
  Worker crash, protocol fault and no-progress hang each add one consecutive
  strike, in a load or self-check as well as in work; two strikes quarantine. A
  reply whose vectors have another length than the model's, or a value that isn't
  finite, is a protocol fault. A CUDA or Vulkan worker that can't use the GPU any more, for
  example after a driver reset, ends itself and counts as a crash. Only fully
  drained successful serving work
  (embed, rerank/score, generation or transcription) clears strikes. LOAD/reload,
  PING, admission/eviction and setup never clear them, and neither does the module
  when it unloads a speech model that is idle or whose memory is needed.
  Caller-deadline expiry on live work neither strikes nor clears; its eventual
  detached serving success does.
  Don't send the same request more than twice after this code, or after the
  connection to the module was lost while it ran: its own text may be the cause, and on Metal, which
  runs inside the module, each crash ends the whole engine. Send the texts in
  smaller groups to find the one, and leave that one out.
- `model_loading` — transient, `retry_after_ms: 250`, safe to retry. Inline
  serving waits up to `min(remaining deadline, 5000 ms)` for load/self-check;
  this code is used only when that cap expires with deadline remaining. A
  request that reaches a lane while its load-time numerical self-check runs
  waits for it until its own deadline and is then answered `model_loading`.
  Never returned because another request is executing or a Neural Engine
  shape is compiling.
  Admitted batch jobs wait within their execution budget and never fail with it.
- `on_battery` — transient, `retry_after_ms: 900000`, safe to retry the same
  request. An `embed.batch` with `can_wait: true` is refused this way, before
  anything is queued, while the computer runs on battery, its lane calculates on
  the processor and the person's setting `pause_on_battery` is on, as it is by
  default. Never on a graphics card, and never where the system doesn't tell
  whether it runs on battery. Accepted jobs go on.
  **Consumer disposition:** stop this round of background work and ask again after
  `retry_after_ms`. Nothing is broken, so nobody has to be told.
- `shape_compiling` — transient, `retry_after_ms` at least 1000, safe to retry
  the same request. Direct Neural Engine lanes only. The worker compiles each
  padded sequence shape the first time it is used (seconds to minutes) and
  cannot run any inference while it compiles. The module compiles one shape at
  a time across all direct-ANE lanes, cheapest first. A request waits through a
  compile as long as its own deadline allows.
  This code is returned when that deadline expires while the request is
  blocked on a compile: the shape it needs is being compiled (several requests
  share one compile) or is queued for its compile, or it was waiting for the
  lane's worker while another shape's compile occupied it at some point of
  that wait. It is also returned before the deadline, as soon as the module
  predicts the shape cannot be ready by then (or within its 600 s admission
  bound). `retry_after_ms` is the module's predicted time until the shape is
  ready, and never less than 1000. When the module can no longer tell (more
  than 16 compiles since the wait began), it answers `shape_compiling`.
  `details`: `{lane_id, shape}`,
  where `shape` is the shape being compiled. Waits that expire on anything else
  keep `deadline_exceeded`.
  **Consumer disposition:** the model is loaded; retry after `retry_after_ms`.
  The compile continues without the request, so a retry joins it or finds the
  shape ready. A queued compile that nobody retries is dropped after twice the
  promised delay. A deadline that covers a first-time compile (about 30 s for
  short inputs, minutes for 4096 tokens and more) avoids this code.
- `idempotency_conflict` — permanent, not safe to retry unchanged; replace a
  download key bound to a different digest. The `request_key` of an `embed.batch`
  job is refused the same way when the texts, the constraints or the fingerprint
  that the model now resolves to differ from those of the kept job. A new
  `request_key` starts a job with its own pages.
- `queue_full` for `embed.batch` — transient, `retry_after_ms: 5000`, safe to
  retry the same request. The texts of all queued and running embedding jobs
  together may take 256 MiB, and the new job doesn't fit yet. No job was stored.
  A request whose `request_key` already names a job with the same digest gets
  that job and is never refused for this reason.

### Causes for display

A cause tells a caller what went wrong so it can explain the failure in the
person's language. It contains a `code`, a `group` for readers that don't know
that code, and any `values` needed for the explanation. For example, a model
value contains its id and, when available, its display name. An entry can also
name its owner (`module`), or say whether work `started`.

When present, `causes` contains one to eight entries, most important first.
Result-envelope errors put it in `error.details.causes`. Channel errors and
media refusals put it in `detail.causes`; `media.status` puts it beside
`failure`, and `health.check` beside `summary`. A catalog or findings row puts
`causes` directly on the row. The same information is kept when a failed job or download is read
later. Some failures have no known cause to report and omit the list.

Callers may ignore causes and any codes or values they don't know. Keep using
the existing error code, class and retry fields for program decisions. The
English `message`, catalog `reason` and finding `summary` are unchanged.
`ck-synapse --causes` prints the list that defines Synapse's codes and values;
the release carries the same bytes as `causes-synapse.json`.

## 3. Common request fields (acceptance constraints)

Checks: `embed_query_deadline_one_returns_typed_rejection` (skeleton e2e) and
`catalog_multi_backend_resolver_refuses_substitution_before_load` (catalog e2e).

deadline_ms (absolute budget; the only bound on the real wait), max_queue_ms
(compared once, at admission, with a predicted start delay: 0 while an execution
permit is free, otherwise the configured `inline.estimated_execution_ms`,
default 25. A greater prediction is refused with `deadline_exceeded`. The
prediction ignores the queue of the lane, and an accepted request can wait
longer than `max_queue_ms`), required_fingerprint,
 allow_equivalent (accepted and ignored),
required_epoch, target_fingerprint (route only to an exact fingerprint match,
else `substitution_rejected`). If both fingerprint fields are sent, they must be
equal; two different ones are `substitution_rejected` for catalog lanes and
preloads alike.

## 4. Flow-scoped routes

Checks: `tests::flow_routes_serve_diagnostics_and_event_bodies_only` and
`tests::the_flow_refusal_names_the_method_and_the_flow` (module library).

Synapse declares `flow-scopes/v1` and lists `diagnostics.findings` and `events_get`
in `flow_operations`. Routes whose scope carries a `flow_id` serve only these
read-only queries. Every other method, including other queries, mutations and
undeclared names, gets the channel-level error `flow_scope_refused`, naming the
method and the flow. Query classification is not an unattended-access policy:
inference queries can load models and consume hardware. The other operations on
routes without a `flow_id` are unaffected.

Both queries accept head scopes and daemon-authorized flow scopes;
bare worker/ephemeral scopes and unauthorized flows receive `permission_refused`.
Unscoped management routes remain available to operator clients. Route scope,
not request params, establishes flow identity and authorization.

## 5. Operations

Checks: `wire_contract_documents_every_management_operation` (module library)
compares the registry with the inventory below, including on CRLF checkouts;
`stable_errors_are_exhaustively_documented_and_keep_wire_names` (`wire_contract`
integration target) checks the core error vocabulary. The operation-specific
skeleton and catalog e2e tests prove runtime behavior; inventory checks alone do
not prove numerical execution.

The management registry in this snapshot is `embed.query`, `embed.batch`,
`embed.result`, `rerank.score`, `microllm.oneshot`, `page.read`, `page.layout`,
`model.status`, `model.unload`, `models.list`, `models.catalog`,
`models.download`, `models.download.cancel`, `models.remove`,
`cache.gc`, `admission.status`, `certify.observations`, `lanes.pause`,
`lanes.resume`, `lanes.status`, `diagnostics.findings`, `events_get`, `role.describe`,
`media.submit`, `media.prepare`, `media.status`, `media.result`, `media.cancel`,
`media.upload_begin`, `media.upload_append`, `media.upload_status`,
`media.upload_commit`, `media.read`, `certify.transcribe_observation`,
`certify.transcribe_measurements`, and `certify.transcribe_observe_rerun`.

### Local batch transcription (`media-provider/v1`)

This surface follows `cortexkit-role-media` 0.3.13. Successful RESPONSE bodies
are exactly `{result: answer}`; ERROR bodies are `{code, message, detail}` with
`detail.class` (`permanent` or `transient`). Local transcription needs neither
a vault credential nor a host binding and writes no usage or price record.
Identity comes from the route principal (the caller identity supplied by the
daemon), never request params. Foreign job/object ids are indistinguishable from
unknown ids. Flow-scoped routes refuse
all of these operations with `flow_scope_refused`.

- **role.describe** {} — query; declares groups `jobs` and `word_times`,
  `jobs_survive_restart: false`, `preferred: []` and engines `{kind: "transcribe", provider:
  "local", model, local: true, formats: ["audio/wav"], latency_class: "batch",
  max_input_bytes: 268435456, max_duration_ms, languages, bias_limit?}`. The same
  engine facts appear in `role_declarations["media-provider/v1"]`.
  Every Parakeet engine declares the catalog's 25 languages: bg, cs, da, de, el,
  en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk.
  Only Qwen3-ASR declares `bias_limit`. `preferred` is always empty: which engine
  comes before an online one is a choice that Voice and Media keeps.
- **media.prepare** {kind, model?} — query; returns `{}` at once. A hint that a
  recording will probably come soon, for example because a person starts to
  speak: the engine loads the speech model meanwhile. On a Mac it also works
  through the last recording's `bias` terms, so that a recording with the same
  ones waits only for its own sound. It makes no job and never downloads. Without `model` it takes Qwen3-ASR if that is installed and runs
  here, otherwise Parakeet. The model stays loaded for at least 15 minutes from
  the last call, unless its memory is needed or somebody unloads or pauses it. A
  kind or model that isn't there, isn't installed or can't load also answers
  `{}`; the recording itself reports the reason. Only malformed parameters are
  refused, with `invalid_params`. With the setting `speech.keep_loaded` that same
  model is always loaded.
- **media.submit** {client_job_id, kind: "transcribe", model, input: {audio,
  language?, bias?, words?}, decision_id?, deadline_ms?, agent_id?} — mutate; returns `{job_id}`.
  `client_job_id` is 1–128 Unicode scalar values and is scoped to the principal.
  Replaying equal decoded JSON returns the original id, including after failure
  or restart, without new work. A changed `kind`, `input`, `model`,
  `decision_id`, `deadline_ms` or `agent_id` refuses with
  `client_job_id_reuse {field}`, in that order. `agent_id`, at most 256 scalar
  values, has no other effect: local jobs write no usage record that could name it.
  Refused submissions remember nothing. An undeclared audio MIME refuses permanent
  `unsupported {field: "input.audio.mime"}`. Language matching ignores case and
  accepts a hint extending a declared tag at a subtag boundary (`en-GB` matches
  `en`); other hints refuse permanent `unsupported {field: "input.language"}`.
  A matching hint steers Qwen3-ASR decoding. Parakeet accepts the hint but
  detects language itself and omits `language`. Parakeet can't use bias: it drops
  every term and the prompt and reports that in `bias_applied`. Invalid bias refuses
  permanent `invalid_params {field: "input.bias"}` for both models.
  A wrong JSON type for `bias` or `language` refuses permanent
  `invalid_params {field: "params"}`. Malformed audio (for example invalid
  base64 or undecodable WAV) also refuses `invalid_params`.
- **media.status** {job_id} — query; returns `{status, failure?, causes?}` where
  status is `queued`, `running`, `done`, `failed` or `cancelled`. Exactly failed jobs
  carry `{code, class, message, retry_after_ms?, detail?}`. All values in a failure's
  `detail` are strings, also numbers such as `duration_ms: "600048"` (up to
  0.1.0-alpha.4 they weren't). Deadlines include queue time.
- **media.result** {job_id} — query; done jobs return `{text, words: [{text,
  start_ms, end_ms}], no_speech, language?, bias_applied?}`. Parakeet omits
  `language`. Answers exceeding 3 MiB are stored as JSON and
  returned through `{output_object: {mime, bytes, sha256, object_id}}`, readable
  with `media.read`. For Parakeet, certification mode adds the observation
  descriptor below. Other statuses refuse with `job_not_done {status}`.
  Unknown/foreign jobs refuse with `unknown_job`. A stored result that is
  missing or damaged on disk refuses with permanent `store_failure`; only a new
  job for the same recording helps.
  Parakeet words begin with the first emitted token and at every tokenizer
  piece starting with `▁`; other pieces join the current word. Each word is the
  trimmed tokenizer decode of its token ids. Start is 80 ms times the first
  token's encoder-frame index; end is 80 ms times
  `(last token's frame index + max(duration, 1))`,
  including duration-zero emissions. Both times clamp to
  the original audio duration, then truncate to the contract's integer
  milliseconds. Text decodes all emitted tokens. `no_speech` is true exactly
  when no tokens were emitted, in which case text is empty and words is `[]`.
- **media.cancel** {job_id} — mutate; returns `{status}`. Cancellation is terminal
  immediately; the first terminal status wins. In-flight work drains on its lane
  owner and its output is discarded. Cancellation does not count as a worker
  crash or consume the crash budget that can quarantine a lane.
- **media.upload_begin** {mime, bytes, sha256} — mutate; returns `{upload_id}`.
- **media.upload_append** {upload_id, offset, data} — mutate; appends contiguous
  base64 data, at most 2 MiB decoded per request, and returns `{received}`.
  Refusals include `upload_chunk_too_large`, `upload_offset_mismatch {received}`,
  and `upload_size_mismatch`, without changing the committed offset.
- **media.upload_status** {upload_id} — query; returns `{state, received}`.
- **media.upload_commit** {upload_id} — mutate; refuses `upload_size_mismatch`
  while `received` is below the stated size, then verifies size and lowercase hex
  SHA-256, then returns `{state: "committed", sha256, mime, bytes}`. The upload id
  becomes the object id. States are `open`, `committed`, `gone`; an upload that a
  certification rerun uses counts as gone. Unknown/foreign
  uploads give `unknown_upload`; append or commit to an upload that expired, was
  lost on restart or was deleted to make room gives `upload_gone`.
- **media.read** {object_id, offset, length} — query; returns `{data}` base64,
  with length 1–2,097,152 bytes. Unknown/foreign/gone objects give `unknown_object`
  here and wherever a request names an object; uncommitted uploads give
  `upload_not_committed`. Object facts are authoritative;
  mismatches give `object_mismatch {field: "input.audio"}`. A stored recording
  whose file can't be read at the moment gives a transient `store_failure` with
  `retry_after_ms`; one that is shorter than its stated size gives a permanent
  `store_failure`, and only a new upload helps.
- **certify.transcribe_observation** {job_id, part, page} — query; available only
  in certification observation mode, otherwise `certify_observation_disabled`.
  Like the two certification operations below, it is principal-scoped and refused
  on [flow-scoped routes](#4-flow-scoped-routes), identified by the daemon-stamped
  flow scope; only `diagnostics.findings` and `events_get` are allowed there.
  Part is `encoder_output` or `decode_trace`. Each reply is `{data}` containing
  base64 of at most 512 KiB raw bytes. The result's `observation` contains
  `{lane_id, fingerprint, valid_encoder_frames, triples, encoder_output,
  decode_trace}`, where triples is base64 and each large part is
  `{bytes, sha256, pages}`. Descriptors count raw bytes, use their lowercase
  SHA-256, and count zero-based pages of at most 524,288 raw bytes (an empty
  part has zero pages). Pages are principal-scoped, reject an invalid part or
  page with `invalid_params {field}`, and expire with their job result.
- **certify.transcribe_measurements** {job_id} — query; certification observation
  mode only (`certify_observation_disabled` otherwise), principal-scoped to a
  completed, unexpired job. Returns exactly `{self_check_wall_ms,
  longest_progress_interval_ms, ane_shapes, peak_device_memory_bytes,
  peak_storage_buffer_bytes}`. These values are frozen atomically at the original
  job's completion; later inference and observe-off reruns cannot change them.
  `self_check_wall_ms` is unsigned integer milliseconds for the lane's first-load
  self-check: its three sealed short clips, timed from after model load and shape
  admission to the last clip's text compare, covering each clip's WAV decode,
  frontend, engine call and text check. It excludes model load and compile. `longest_progress_interval_ms` is unsigned
  integer milliseconds for the largest gap between consecutive completed-work
  progress or complete observation frames (an `ENCODER_OUTPUT` or `DECODE_TRACE`
  header and its entire validated raw payload, never a partial frame), including inference start and end as
  boundaries. Setup/load/compile and queue time are excluded; a no-progress
  request reports its whole inference interval, not zero. Timer heartbeats do not
  reduce the interval. `ane_shapes` is empty off ANE; on ANE it is the cumulative
  admitted encoder-rung inventory, including evicted shapes, through completion:
  `[{encoder_frames, executables: [{id, layers}], cpu_stages}]`. Encoder frames
  and layer indices are integers. Each rung has 24 uniquely named executables
  partitioning layers 0–23 exactly once; `cpu_stages` holds diagnostic stage names.
  `peak_device_memory_bytes` is unsigned integer bytes, positive on CUDA/Vulkan
  and null elsewhere: the request's engine-owned device-allocation high-water
  mark, including persistent model, input, rung and workspace allocations.
  CUDA counts explicit engine allocations, not other processes or opaque
  CUDA/cuBLAS internal allocations. `peak_storage_buffer_bytes` is unsigned
  integer bytes, positive on Vulkan and null elsewhere, for the largest allocated
  storage-buffer range used by the request. Both nullable fields are always
  present. Unmeasured required telemetry refuses with `measurement_unavailable`
  naming `certify.transcribe_measurements.<field>`, never a fabricated zero.
  `TRANSCRIPT` replies optionally carry
  `peak_device_memory_bytes` and `peak_storage_buffer_bytes`, omitted when not measured.
- **certify.transcribe_observe_rerun** {job_id, audio} — mutate; certification
  observation mode only (`certify_observation_disabled` otherwise), principal-scoped
  to the original completed, unexpired job. `audio` is a fresh committed upload
  `{object_id, mime: "audio/wav", bytes, sha256}` of the identical WAV. Ownership,
  all object facts, actual bytes and equality to the original audio SHA-256 are
  checked before work or writes. A SHA mismatch refuses with `object_mismatch
  {field: "audio.sha256"}`. The original pinned lane/fingerprint is required;
  normal lane locking, pause gates and residency budgets still apply. The rerun
  forces observe=false and returns exactly `{observe: false,
  valid_encoder_frames, triples}`, with triples as base64 little-endian i32
  `(token_id, frame_index, duration)` records. The fresh upload is deleted after
  use, including inference failure; original measurements and results are unchanged.
  Both operations return `unknown_job` for foreign/unknown jobs and `job_not_done`
  for non-completed jobs. Neither operation is allowed on a flow route.

#### Engine ids and declaration states

The request's `model` names one of these engines, as advertised by `role.describe`:

| Engine id | Backend selection | Platform |
| --- | --- | --- |
| `parakeet-tdt-0.6b-v3` | First runnable backend in catalog order: Metal, ANE, CUDA, Vulkan | macOS, Linux, Windows |
| `parakeet-tdt-0.6b-v3-metal` | In-process owned Metal | macOS |
| `parakeet-tdt-0.6b-v3-ane` | Direct Neural Engine worker | macOS on Apple silicon |
| `parakeet-tdt-0.6b-v3-cuda` | Owned CUDA worker | Linux, Windows |
| `parakeet-tdt-0.6b-v3-vulkan` | Owned Vulkan worker | Linux, Windows |
| `qwen3-asr-1.7b` | First runnable backend in catalog order: Metal, CUDA, Vulkan | macOS, Linux, Windows |
| `qwen3-asr-1.7b-metal` | In-process owned Metal | macOS |
| `qwen3-asr-1.7b-cuda` | Owned CUDA worker | Linux, Windows |
| `qwen3-asr-1.7b-vulkan` | Owned Vulkan worker | Linux, Windows |

Parakeet stays the catalog default for transcription. Select Qwen3-ASR
explicitly to transcribe with an optional list of names or terms. Qwen3-ASR
runs on the computer's GPU (Metal, CUDA or Vulkan), subject to backend
availability and device requirements. Selection happens before checking
install, self-check, pause or quarantine state. Neither a catalog id nor a
lane id falls back when its selected backend cannot serve; supplying bias
does not switch engines. There is no CPU lane, hosted fallback or live
streaming transcription.

| State of the selected backend | Engine declared? | Serving outcome |
| --- | --- | --- |
| Not runnable on this machine | No | Permanent `unsupported {field: "model"}`; no work or storage |
| Runnable, not installed | Yes | Permanent `model_not_installed {download_op: "models.download"}` |
| Installed, persisted self-check failure | Yes | Permanent `self_check_failed {model_id, backend, check_id, reason}`; no `retry_after_ms` |
| Installed, transient load/self-check fault or worker quarantine | Yes | `engine_crashed` with `retry_after_ms`; quarantine also names `lane_id` and `quarantined: true` |
| Installed, no serving refusal | Yes | Job accepted for execution |

An unknown model also refuses `unsupported {field: "model"}`. Permanent
self-check failures rerun only after a change to the self-check key (catalog id,
manifest digest, backend, fingerprint, engine identity, OS build, fixture
revision or, on CUDA and Vulkan, GPU driver), or after the model is removed and
downloaded again.
A failure in a load, at run time or in a self-check's run
is transient instead. Neural Engine pause (`lanes.pause` scope `neural_engine`)
keeps the engine declared but refuses `lane_paused`, without selecting another
backend. Installs use `models.download`; no probe or approval is required.

#### Qwen3-ASR bias, languages and word times

Qwen3-ASR declares `bias_limit: {unit: "phrase", max: 100}`. It validates the
entire `bias` object, then keeps the first terms in array order: at most 100, and
no more than fit into 2,048 of the model's tokens. `terms_used` says how many.
If the bias fails validation, submit refuses permanent
`invalid_params {field: "input.bias"}`. The caller's optional bias prompt is not
forwarded. A result for accepted bias includes
`bias_applied: {terms_used, terms_dropped, prompt_used: false}`, even on silence.
Without bias, `bias_applied` is omitted.

Qwen3-ASR uses its own catalog language list. A hint steers decoding and the
result reports the base language code (for example `en` for `en-GB`). Without
a hint, the result reports the recognized language or omits `language` if the
model did not recognize one.

Qwen3-ASR transcribes without Parakeet. If it reports neither a language nor
text, the result has `no_speech: true`, empty `text` and empty `words`. If it
reports a language outside its list, the job fails without serving text.
Parakeet jobs always return word times. Qwen3-ASR jobs return an empty `words`
array unless the request has `input.words: true`. Send that member only when
`role.describe` or the media declaration lists the group `word_times`, because
older versions refuse a job that carries it.

When word times are requested, Qwen3-ASR uses Parakeet after transcription. Its
words are aligned to Parakeet's times. Words without a match get times between
matching words or the recording boundaries. Qwen3-ASR returns its own text with
empty `words` if Parakeet is missing on that backend, does not support the
recognized language, cannot run or hears no speech.

These execution failures are reported in `media.status`:

| `failure.code` | Class | Meaning |
| --- | --- | --- |
| `model_not_installed` | `permanent` | The requested model is not installed on the selected backend. |
| `self_check_failed` | `permanent` | The selected lane failed its self-check. |
| `engine_crashed` | `transient` | The selected engine could not load or run. |
| `model_loading` | `transient` | Qwen3-ASR's files could not be read or written at the moment. A worker or engine that fails is `engine_crashed` instead. |
| `download_failed` | `transient` | `failure.detail.reason` is `storage_full`: the disk is full, so the model could not be prepared at its first use. A person has to free disk space. |
| `engine_empty_result` | `transient` | Qwen3-ASR reported a language but returned no text. |
| `language_not_supported` | `permanent` | Qwen3-ASR recognized a language that this model was not tested for. `failure.detail.language` gives the language code. |
| `decode_limit_reached` | `permanent` | Qwen3-ASR did not stop within its generation cap; no truncated result is returned. |
| `store_failure` | `transient` | The outcome could not be written, for example because the disk is full, or the recording's file could not be read for several seconds. Submit the recording again as a new job. |
| `store_failure`, `unknown_object` | `permanent` | The stored recording is damaged or missing. Upload it again. |
| `artifact_invalid` | `permanent` | `failure.detail.reason` is `artifact_poisoned` if derived Qwen3-ASR artifacts did not match their pinned digests. |

When the GPU has too little memory for both models, the engine can unload the
model that has no work and retry the refused step once. Running out of memory
during the optional Parakeet pass does not fail a Qwen3-ASR job.

#### Admission limits and retention

Each lane runs one transcription at a time and admits at most 16 non-terminal
jobs; catalog jobs count against their selected lane. Upload reservations,
stored audio and stored results total at most 1 GiB. When new audio doesn't fit,
recordings of finished jobs are deleted first, the longest unused first; their
results stay, and replays compare hashes. After those, open uploads without an
append for 10 minutes or longer are given up, the longest silent first. No more
is deleted than the new audio needs, and nothing if that would not make enough
room or if the new audio is refused. Refusals beyond either bound are
transient `queue_full` with `retry_after_ms`, before storing any job/audio. For
the storage bound `retry_after_ms` is the time until the next stored object
expires or the next open upload has been silent for 10 minutes. A finished job's result of up to 3 MiB is always kept, even if it
exceeds the bound. Accepted input is RIFF/WAVE PCM16 or float32 (including
extensible variants), 8–192 kHz and 1–8 channels, up to 256 MiB. Malformed, unsupported or non-finite WAV input
refuses `invalid_params {field: "audio"}` before engine work. A stated duration
over the limit refuses `input_too_large {field: "input.audio", limit:
"max_duration_ms"}` at submit. A decoded duration/frame overflow instead makes
the accepted job fail with the same permanent code and details before loading
a host, reserving compiled programs for the request's frame count, or running
inference. Duration failures also carry
`{duration_ms, max_duration_ms, valid_encoder_frames, max_encoder_frames}`.
The byte limit uses `input_too_large {field: "input.audio", limit:
"max_input_bytes"}`.

`max_duration_ms` is the longest recording the selected lane accepts. Input
duration is `ceil(sample_frames * 1000 / sample_rate)`
before resampling. The resampled 16 kHz sample count also determines
`valid_encoder_frames`. Both checks precede engine work. Zero-sample WAVs,
clips shorter than one 10 ms mel hop (fewer than
160 samples after resampling to 16 kHz, so no valid encoder frame), truncated
chunks, other codecs/bit depths and out-of-range channel counts or rates are
invalid audio, refused permanent `invalid_params {field: "audio"}` at submit.

For ordinary jobs, every speech lane accepts up to 600,000 ms (10 minutes).
Outside certification mode, Parakeet splits recordings longer than 30 seconds
at quiet points. It joins any text with spaces and reports word times relative
to the whole recording. `no_speech` is true only if every piece reports silence.
Where at least 1.4 seconds are as loud as speech and have no words, Parakeet
hears just that place once more and puts the words it finds in between.
Parakeet checks memory per piece and checks cancellation and deadlines before
starting another piece. Certification mode runs a single pass so the result
can be compared with the reference. Its Neural Engine limit stays 81,850 ms.

Audio and results of any size live only in owner-only `media-audio` beneath the
data folder (0700 directory and 0600 files on Unix; the user data ACL on
Windows), explicitly excluded from Engram backups. A result is a file named
`result-<id>.json`. The SQLite store holds states, times, sizes, hashes and
replay bindings, never recordings or transcripts; only certification observation
mode also stores its observation pages there. Backups leave out the folder and the store. Open uploads expire
after one hour without append, or from 10 minutes on if new audio needs the
space, and become gone on restart. Committed uploads
survive restart and remain at least one hour after commit, or the later of job
end and last result/read, unless their job has finished and new audio needs the
space. Terminal jobs/results/replays survive restart; queued/running jobs become
failed with transient `module_restarted`. An outcome that the store refuses, for
example on a full disk, is written again every 60 seconds; until then the job
still shows as queued or running. A call answers for a job or object whose time
is over as expired at once. Retention sweeps, once a minute and when new audio
finds no room, remove expired audio and
results; startup also removes orphaned files. An expired job keeps only a replay
tombstone (its replay binding and job id) for 24 hours after its result
expires: a replay inside that window returns the original id, while
`media.status`/`media.result` answer `unknown_job`. After the window the row is
deleted and the `client_job_id` is free, so a replay starts new work. A gone
object's row is kept for the same window, so a lost upload still answers
`upload_gone`, then deleted. An expired file that cannot be removed stays counted
against the 1 GiB bound, is retried by later sweeps, and fails neither other
calls nor the start. These retention, replay and word-shape
rules apply to this media surface.

#### Reading certification observation frames

Certification observations copy results without changing inference. Outside
`certify_observation` mode the result omits `observation`, and
`certify.transcribe_observation` refuses `certify_observation_disabled`.
The descriptor's `lane_id` and `fingerprint` identify the lane that actually ran,
including when the job was submitted under the catalog id. All raw values are
little-endian:

| Field or paged part | Raw encoding |
| --- | --- |
| `triples` (inline base64) | Consecutive i32 `(token_id, frame_index, duration)` triples, 12 bytes each |
| `encoder_output` (paged) | Row-major f32, `valid_encoder_frames * 1024` values |
| `decode_trace` (paged) | 40-byte records: i32 `frame_index`, `token_top1`, `token_top2`, `duration_top1`, `duration_top2`; f32 `token_logit1`, `token_logit2`, `duration_logit1`, `duration_logit2`; u32 `flags` |

Trace duration ids 0–4 select durations of 0, 1, 2, 3 or 4 encoder frames,
respectively (80 ms per frame). Flag bit 0 means emitted and bit 1 means cap hit,
with all other bits zero. `encoder_output` and `decode_trace`
are descriptors only, never inline raw arrays. For each part, read page indices
`0` through `pages - 1` with `{job_id, part, page}`, base64-decode each reply's
`data`, and concatenate in index order. Verify the concatenation against the
descriptor's `bytes` and SHA-256 before decoding records. Page boundaries are
byte offsets, not record boundaries; an empty part requires no reads. Pages are
deleted with the job and remain private to its route principal.

### Other management operations

- **diagnostics.findings** {window_ms?} — read-only query. Omitted/null params
  mean `{}`; `window_ms` omitted/null defaults to 21,600,000 ms (six hours).
  Otherwise it must be an integer in 1–604,800,000 inclusive (seven days).
  Non-object params, extra params and invalid windows receive `invalid_request`;
  an unreadable health store receives `store_failure`, not an empty diagnosis.
  Returns `{result: {generated_at_ms, window_ms, findings}}`, with an empty
  `findings: []` for healthy evidence. The module's Unix-epoch millisecond clock
  supplies `generated_at_ms`. Each finding contains `check`, `key`, `severity`,
  positive `count`, `first_seen_ms`, `last_seen_ms`, `summary`, `samples`, and
  `hint`. A finding with a known cause also carries `causes` beside `summary`.
  Clients must not execute guidance automatically.
  Findings are severity ordered (`error`, then `warn`); ties use the order below.
  Checks read existing runtime catalog, worker, self-check and store state: they never
  load a model, execute inference or repair state.
  All current checks describe standing conditions, even if they predate the
  requested window; there is no recent-history scan.
  - `catalog_self_check_failed` (`warn`): installed runtime catalog lanes with a
    failed current on-device self-check. Samples contain `lane_id` and
    `checked_at_ms`; the earliest check supplies `first_seen_ms` (report time if
    unknown). Raw failure reasons are not returned.
  - `worker_quarantined` (`warn`): runtime lanes, speech lanes included, with a
    current in-memory worker crash fence or a cached quarantine load refusal. The
    answer never waits for a running request. Samples contain `lane_id`
    and `cached`: true means the refusal has no recorded expiry and may outlive
    the fence. No quarantine start time is held, so both evidence timestamps use
    report time. Host-wide quarantine counts are not attributed to unrelated lanes.
  - `store_replaced` (`warn`): the engine replaced its damaged database. This
    finding stays while the damaged copy is kept, for seven days. The folder's
    time supplies `first_seen_ms`. The count is one and there are no samples.
  `last_seen_ms` is report time for these standing checks. Counts precede sample
  trimming; samples are sorted by lane id, capped at five per finding. The entire
  compact response body stays strictly below 65,536 bytes: samples are removed
  from the first finding with evidence until it fits, then tail findings if
  necessary, preserving retained counts. There is no pagination or truncation
  flag. Only lane identifiers, check times and bounded status evidence are
  returned—never prompts, inputs, embeddings, raw errors, artifact paths or
  machine-profile details.

- **lanes.pause** {scope: "neural_engine", duration_ms, reason} — mutate. Starts
  a volatile pause of every direct-ANE lane, including cold lanes.
  `duration_ms` must be positive and at most 7,200,000 (120 minutes); a blank
  reason, unknown scope, or a second active pause is `invalid_request`.
  Returns `{paused_until_ms, reason, lane_ids, phase, hardware_free}` immediately.
  `phase: "draining"` means admitted requests are finishing normally. The module
  then unloads affected workers and releases the global direct-ANE lock.
  The duration starts at acceptance and includes draining; it is never extended
  to compensate for a slow or failed drain. Expiry stops waiting for drain and
  immediately re-acquires the lock instead of starting another hardware-free window.
  Wait for `lanes.status` to report `phase: "paused", hardware_free: true` before
  starting a private measurement daemon. Metal, rerank on non-ANE engines, and
  other unaffected lanes continue serving.
- **lanes.resume** {} — mutate. Requests early expiry; idempotent when running.
  Returns the same status shape. It stops waiting for drain immediately, without
  cutting off admitted requests or abandoning an unload's lifecycle guards.
- **lanes.status** {} — query. Returns the pause status above, or
  `{phase: "running", hardware_free: false, lane_ids: []}` with the pause fields
  absent. Expiry is automatic, even without another call. The pause also ends
  once the wall clock has passed `paused_until_ms`, so time asleep counts; the
  module compares them at each refused request and every 30 seconds.
  After expiry or resume the module re-acquires the global lock **before** opening
  admission. If a private daemon still holds it, `phase: "waiting_for_lock"`
  remains paused and a warning is logged on each one-second retry. No worker is
  loaded without the lock. The pause is not persisted: a module restart ends it.
  `models.list` adds `paused_until_ms` and `pause_reason` on affected lane rows
  only while paused, including drain and lock-reacquisition time.
  `phase: "drain_failed"` reports an unsuccessful drain with
  `drain_error: {lane_id, stage, code, message}` (`lane_id: null` for the global
  lock). It always has `hardware_free: false`; measurement scripts must not start
  on this status. Retained lock descriptors are retried until expiry or resume.
  Unload failures cannot be treated as confirmed worker exit and do not release
  the global lock. The deadline/resume ends either failure state, logs the blocked
  lane or global stage and error, then proceeds through lock re-acquisition and
  clears the pause. An unload already running keeps its lane non-ready and its
  lifecycle/serving guards until it finishes. Resumed callers use ordinary model
  loading/deadline errors for that lane rather than an indefinitely extended
  `lane_paused`. `hardware_free` is never reported for an incomplete drain.

While a lane is paused, inference is refused before admission, loading, numerical
self-checks, or shape compilation with stable code `lane_paused`, class
`transient`, `safe_to_retry_same_request: true`. `retry_after_ms` is the remaining
pause duration, with a minimum of 1000 (also used while waiting for the global
lock after expiry). Details are `{lane_id, fingerprint, paused_until_ms, reason}`.
`lane_id` is the exact serving model/lane id, not a backend label or worker id.
For catalog lanes `fingerprint` is the pinned catalog fingerprint, the same value
as a successful reply, readable without loading. For other lanes it is omitted
if not known while paused; absence means **not known while paused**, not null or
a different identity. Callers may use `lane_id` plus `fingerprint` to confirm the
pause is for their lane. Semantic refusals use the normal result error envelope.
New durable `embed.batch` submissions are refused before job diversion. Already
queued jobs that encounter the fence fail transiently with the same `lane_paused`
error; admitted execution drains normally. Replay the identical `embed.batch`
request (same `request_key` and content) after the pause clears to start a fresh
attempt that skips the items whose result pages are already stored. Reuse is
bounded by job result retention.
Pause/resume are mutate operations and therefore refused on flow-scoped routes.

Operator examples: `ck synapse lanes pause --minutes 45 --reason measurement`,
`ck synapse lanes status --json`, `ck synapse lanes resume`.

- **certify.observations** {} — query, certification-only surface. Consumers
  must not use this operation or depend on its output. It refuses with the typed
  channel error `certify_observation_disabled` unless the generated certification
  config enables `certify_observation` (false by default). When enabled, it returns
  `inventories`, per-worker `worker_requests` counts, an independent supervisor
  `admitted_count`, and `available`. In-process Metal uses no worker IPC, so
  its complete snapshot has empty inventories and request counts and zero admissions.
  CUDA and Vulkan report request counts without ANE placement inventories.
  Direct ANE reports placement from its residency supervisor. Supervisor
  observation capture retains every successful
  ADMITTED inventory across eviction and confirmed-exit restart, separately from
  its cumulative admission count. Observation never changes computation.
- **Certification observation responses** — consumers must not use this surface.
  With `certify_observation` enabled, inline embed and rerank responses include a
  top-level `observation`: `input_ids` are the engine-bound token sequences;
  catalog Qwen rerank also includes `readout_ids: [yes, no]`. Legacy unframed
  worker rerank instead discloses `query_ids` and `candidate_ids` as sent. Disabled
  mode omits the block entirely and records nothing.
- **embed.query** {model, text, …constraints} — one text, always answered
  inline. Full envelope incl. fingerprint/equivalent_to.
  - `embed.query` and `embed.batch` take `model_id` as another name for `model`.
    If a request has both and they differ, it is channel-level `invalid_request`.
  - **Searches pass waiting batches.** A search is an `embed.query`, or a
    `rerank.score` with up to 20 candidates. Everything else is bulk work. When a
    search arrives, at most two bulk engine calls on its lane run before it: the
    one that runs now and the one that is next. Requests that wait behind those
    don't delay it. Searches run in arrival order among themselves, and bulk work
    still gets its turn between them.
  - One bulk engine call of `embed.batch` has at most 8 texts and 3,072 tokens
    (or one longer text), so a large batch doesn't hold up a search as a whole.
    A longer `rerank.score` and a `microllm.oneshot` are one engine call each.
  - This is an order, not a time limit. All lanes share
    `inline.max_concurrent_workers` execution permits. The same rule holds
    there, but a bulk call ahead of the search on its lane can itself wait for
    calls of other lanes, and a Qwen3-ASR recording keeps one permit until it is
    done. On the Neural Engine, a search can also wait for a shape to load. Only
    `deadline_ms` limits the whole wait.
- **embed.batch** {model, items[{id, text}], request_key?, can_wait?, …} — inline when
  within both `inline_budget` limits (`max_items` and total `max_tokens`, from
  `models.list`); over either limit → job: {job_id} back immediately. A batch
  over budget must carry a non-empty `request_key`; without one it is
  channel-level `invalid_request`. Item ids must be unique, counting the position
  ids given to bare-string items; a repeated id is channel-level
  `invalid_request` naming it, before any tokenization.
  `can_wait: true` marks work that nobody is waiting for, such as the first index of
  old texts: on battery it can be refused with `on_battery`. Never set it for a search
  text, or for a text that somebody has just written.
  - **embed.result** {job_id, page?, release?} — `page` is a page index from 0
    (default 0). There is no cursor, and every other request member is ignored.
    A caller that stores what it reads and won't come back sends `release: true`
    with its requests: once a done job has answered its last page, or the index
    after it, to such a request, its pages are kept only 10 minutes longer. Use
    it for large batches, whose vectors take much disk space. Every reply
    carries `state` (`queued`, `running`, `done`, `failed_transient` or
    `failed_permanent`) and `pages_available`, the number of pages committed so
    far, which only grows; `page_count` equals it on page replies, and its value
    is final once `state` is `done`. A committed page also returns its rows and
    `page`. A page not committed yet returns the job status with no rows (and,
    for a failed job, its `error`). To read a job, start at index 0: take each
    page's rows and move to the next index; on a status reply, stop with the
    error if the job failed, otherwise wait and ask again with the same index;
    stop when `state` is `done` and the next index equals `page_count`.
    Re-reading an index returns the same rows, and each row appears on exactly
    one page. The last page is committed together with the end of the job, so a
    reply with that page says `done`. Only a job that took over all pages of an
    earlier job can show them while it is still queued or running. A reader then
    asks for the next index: on a done job, the index that equals `page_count`
    answers the job status without rows. A higher index is
    channel-level `invalid_request`. A page is committed as soon as it is full,
    while the job goes on with the other items, and stays readable if the job
    fails later. A page takes rows until their JSON reaches about
    `jobs.result_page_bytes` (default 512 KiB), and always at least one row. Page
    order is job-internal (length-sorted execution) — items carry ids, KEY WRITES
    BY ID, never by position. A job that has not finished within
    `jobs.execution_ttl_ms` (default 24 h) ends `failed_transient` with `deadline_exceeded`. Pages
    survive restart until `jobs.result_retention_ttl_ms` (default 24 h) after
    the job ends, or until a released job's 10 minutes are over; then
    `embed.result` is channel-level `invalid_request` (unknown or expired job_id). `request_key` makes resubmission idempotent: the
    same key and digest attach to or resume the same work; a different digest is
    `idempotency_conflict`. After a terminal restart failure, a fresh attempt
    keeps prior committed pages readable and resumes by item id.
- **rerank.score** {model, query, candidates[], …} — RAW per-candidate
  scores (no server-side ordering opinions). Requests exceeding either
  `inline_budget` limit from `models.list`
  (defaults: 64 candidates, 8192 total tokens) are refused with `request_too_large`,
  for a catalog lane before its model is loaded.
  The total sums the token count of each composed (query, candidate) pair,
  including the template, on catalog lanes. On other lanes, the total sums
  query tokens + candidate tokens + 3 for each candidate.
  Up to 20 candidates count as a search and pass waiting batches, as described
  under `embed.query`; more candidates queue as bulk work.
  Catalog `qwen3-reranker-0.6b` declares ANE, CUDA and Vulkan lanes, but no Metal lane.
- **microllm.oneshot** {model, prompt, max_tokens, grammar?, …} — greedy llama.cpp generation.
  `max_tokens` is capped by module config `microllm_max_tokens` (default 512);
  requests above the ceiling are rejected with both numbers in the error.
  If the tokenized prompt plus the requested `max_tokens` exceeds the
  configured inline token budget (default 8192), the request is refused with
  `request_too_large`.
  Omit `grammar` or pass an empty string for free-text generation. Nonempty
  grammar is refused with `grammar_disabled` before worker dispatch.
  Generations on one model run one after the other. One that waits for its turn
  occupies no execution permit, so other models go on serving.
- **`page.read` (query)** `{image: {mime, data}, task?, model?, deadline_ms?, max_queue_ms?}` →
  `{text, finish, empty, image: {width, height}, n_gen}` in the usual envelope.
  Send one complete page or a cropped block, not a PDF. `mime` is `image/png`,
  `image/jpeg` or `image/webp`; `data` is standard base64 (2 MiB decoded maximum).
  The worker decodes and corrects EXIF orientation before reading; the reply
  dimensions are after rotation. `task` is `text` (default), `table` (HTML with
  cell spans) or `formula` (LaTeX without outer delimiters). `model` is a catalog
  or lane id; if omitted, it selects an installed `read_page` lane. This call
  never downloads a model and ignores unknown fields.
  Calls run at bulk priority, one page at a time, with `deadline_ms`
  (default 60,000) and `max_queue_ms` as for `rerank.score`. At the deadline the
  model stops generating. If it is evaluating the picture, that step must finish
  first. `finish` is `complete`
  at the end marker, `limit` at the output limit, or `repeated` when a repeated
  tail was stopped and reduced to one copy. `n_gen` counts all sampled output
  pieces, including those removed from a repeated tail. `empty:true` means that
  there is no text: the picture is only white or a shadow, which is found without
  the model (`n_gen` is then 0), or the model reported none. `text` is then empty. Treat HTML and extracted text
  as untrusted content, and do not assume `complete` guarantees accurate OCR.
  The same picture with the same `task` and `fingerprint` ends the same way, so an
  answer can be kept, one that ended with `limit` or `repeated` too. The
  `fingerprint` changes with the model, the output limit, the prompts, and whenever
  the engine reads or stops differently.
  Invalid images return `invalid_request` with `details.reason` `image_type` or
  `image_unreadable`. `request_too_large` reports `max_bytes` and `bytes` or
  `max_pixels` and `pixels` (50 million pixels maximum). Lane, admission and
  execution refusals use the usual `model_not_installed`, `model_loading`,
  `backend_unavailable`, `queue_full`, `deadline_exceeded` and `engine_crashed`
  codes. A first-load page self-check that does not match its expected text
  refuses with `self_check_failed`.
- **`page.layout` (query)** `{image: {mime, data}, model?, deadline_ms?, max_queue_ms?}` →
  `{blocks: [{kind, box: [left, top, right, bottom], score}], image: {width, height}}`
  in the usual envelope. Send a whole page. The image limits, EXIF correction,
  model selection, and errors match `page.read`. Unknown fields are ignored.
  Blocks are in reading order. Kinds are `text`, `title`, `table`, `formula`,
  `picture`, `header`, `footer`, and `footnote`. Boxes are whole pixels in the
  oriented picture. The right and bottom edges may equal the width and height.
  Scores are rounded to three decimal places. A blank page or a page with no
  blocks returns `blocks: []`.
  Layout runs on the CPU, one page at a time, without loading the reader.
  It uses a separate worker in the same Metal or Vulkan catalog lane as `page.read`.
  `deadline_ms` defaults to 30,000. If the deadline expires during inference,
  the call returns `deadline_exceeded` and the worker finishes that run before
  taking another request. A mismatch on the load check returns `self_check_failed`.
  The layout fingerprint hashes the canonical JSON array `["page-layout-v1", digest]`
  with SHA-256, using the layout file's lowercase hex digest.
- **`models.catalog`** (query) `{query?, task?, runnable_here?, installed?, include_preview?}` →
  `{catalog_revision, models[], free_bytes?}`. `free_bytes` is the free space of the
  drive with the models folder, absent if the drive doesn't tell it. Unknown params are rejected. Filters intersect;
  query is trimmed, case-insensitive substring search over id, name and description;
  task matches exactly. Rows are ordered by id. Each row carries `{id, task, name,
  description, publisher, default_for_task, upstream {hf_repo, revision}, manifest_digest,
  download_bytes, install_state, backends[]}`. Install state is `not_installed`,
  `installed` or `stale`; `installed: false` includes both not-installed and stale.
  Preview models are omitted unless `include_preview: true`; their rows carry `preview: true`.
  In both `models.catalog` and `models.list`, `suited_for` lists what the model is
  meant for (`text`, `code`, or both); if it is absent, the model is suited for both.
  `query_template` says how to write a search text for an embedding model that takes an
  instruction, for example `"Instruct: {task}\nQuery:{text}"`: put one sentence about
  the kind of search in place of `{task}` and the search text in place of `{text}`. The
  engine doesn't do this itself. If the member is absent, send the search text as it is.
  Texts to be found are always sent as they are.
  `languages` (language codes) lists the languages a model knows, in both replies; if it is
  absent, the model has no list, which doesn't mean that it knows all of them. A ranking
  model makes the order worse when the search text and the candidates are in different
  languages and it doesn't know both, so callers should keep their own order then.
  A backend row is `{backend, lane_id, fingerprint, runnable, reason, installed,
  self_check, variant?, experimental?}`; self-check is null without a current install.
  `experimental: true` marks a runnable lane whose engine has no entry in the
  [hardware test registry](../bench/parity/machines.json) for the module's OS
  and CPU architecture. The field is otherwise omitted.
  It does not change runnability, the fingerprint, or the on-device self-check.
  A variant has its own lane ID (`<catalog_id>-<backend>-<variant>`) and fingerprint, but
  shares the backend's install and files. Rows without a variant retain their
  `<catalog_id>-<backend>` IDs. Reason is null when
  runnable, otherwise `not_supported_on_platform`, `device_missing`,
  `device_below_floor`, `driver_missing` (for CUDA also when `ck setup` left its worker out,
  because the computer has no NVIDIA driver) or `worker_missing` (the program that runs the
  model isn't installed). `download_bytes` sums the sizes of
  distinct manifest files of the named model for runnable backends (zero with none).
  `download_job_id` is present only while a download of the entry runs; it is the
  id that `model.status` and `models.download.cancel` take.
  Catalog values and pinned upstream revisions come from the compiled document.
  Speech models can also carry a `note` for display. Each speech backend reports the longest recording it takes as `max_duration_ms`
  and its speed as `seconds_per_minute`.
  Page-reading backends report `seconds_per_table`, the time to read a sample
  table after warm-up. Both speeds are measured on this computer under the
  backend's current self-check key. They are rounded to one decimal place and
  omitted until measured. `seconds_per_table` is at least 0.1.
  The model row repeats the speed of the backend a job gets when it does not
  name one, if that backend has been measured. Token limits are not part
  of these rows. On Mac, less than 8 GB of physical memory for Parakeet or 16 GB
  for Qwen3-ASR is `device_below_floor`.
  A refused backend row can include `causes` beside `reason`. A model row can
  also include `causes` when none of its backends run here.
- **`models.download`** (mutate) `{catalog_id, backend?, request_key?}` → a flat download
  status, initially `queued` or `downloading`, before off-request-path fetching
  completes. No automatic downloads occur. Checks, in order: a derived lane id
  is `invalid_request {model_id, catalog_id}`; an absent catalog id is
  `unknown_model {model_id}`; no runnable backend is `backend_unavailable
  {catalog_id, lane_id | null, backends[] {backend, reason}}`. Blank request keys
  are omitted; default is `models.download:<catalog_id>:<manifest_digest>`.
  Keys bind to the JCS SHA-256 of `{catalog_id, manifest_digest}`: different
  content is `idempotency_conflict`; non-terminal requests share one job per
  entry manifest. While the entry is complete, a caller's own request key keeps
  returning its committed job. The default key does so only for 60000 ms after
  the commit; later requests get a new job that checks the installed files.
  Every job hashes the blobs it finds, reuses the intact ones without network,
  and fetches only missing or damaged ones. Every fetched file is size- and
  SHA-256-verified. A blob that can't be read, or that changes while it is
  hashed, fails the job with the transient `model_loading` and stays.
  `backend`, when supplied, names one of the model's backends; an undeclared name
  is `invalid_request`. A selected backend gets only its own files. Without a
  selector, Bekko uses a runnable graphics card backend first, then `cpu`. Other
  models still download for all their runnable backends. Bekko and explicit
  backend downloads bind the selected backend set into the job key and scope
  reuse to that selection. Files can name a different pinned upstream repository
  and revision from the entry; the override is part of the manifest digest.
  A file that arrived in part is continued with a range request, by the same job
  or a later one, and starts over if the server can't continue it; one with a
  wrong checksum is deleted. Network errors, idle timeouts and the HTTP
  statuses 408, 429 and 5xx are retried inside the job with growing pauses, or
  after `Retry-After` up to 300 s. The job fails after 10 tries in a row that
  brought no new byte. A download that needs more than the free disk space fails
  with `storage_full` before it fetches anything. Of two jobs that need the same
  file, one fetches it and the other waits for it.
  A body is refused as `artifact_invalid` at the first chunk that would take it
  past its pinned size, before that chunk is written; that refusal carries
  `actual_sha256: null` and the bytes received so far as `actual_size`.
  The shared flat status shapes are `{job_id, state: queued}`, `{job_id,
  state: downloading, bytes_done, bytes_total}`, `{job_id, state: verifying}`,
  `{job_id, state: committed}`, `{job_id, state: failed, error}` and `{job_id,
  state: cancelled}`. Progress counts (`bytes_done`, `bytes_total`) appear only
  while downloading, include what an earlier job had fetched of an unfinished
  file, and `error` only on failure. Qwen3-ASR job statuses also
  include `download_bytes`, the total size of Qwen3-ASR's distinct manifest
  files for runnable backends when admitted. This is not a remaining network-byte
  count. A zero-network-byte job moves directly from queued to committed.
  A speech download installs only the named model. After commit, the module
  prepares its default runnable backend, self-checks it and measures its speed
  in the background. The measurement is not part of download success or required
  before a recording can run.
  `model.status {job_id}` accepts these jobs and adds `kind: "models.download"`.
  Its failed `error` keeps any `details.causes` recorded by the download job.
  Failure codes include `download_failed {file, reason: network | http_status |
  storage_full, http_status | null}`, `artifact_invalid {file, expected_sha256,
  actual_sha256, expected_size, actual_size, recovery_op: "models.download"}`
  and `module_restarted`. A failure that can't be stored, for example on a full
  disk, is stored within a minute after that is possible again; until then the
  job shows its last state and requests for the model attach to it.
  Each connection has a 60000 ms no-body-byte timeout;
  a job has no absolute execution TTL. A failed job's published blobs and
  partial files are deleted after 7 days unless another request, install, pin or
  registration uses them. Terminal jobs and key bindings expire together after
  the configured result-retention TTL, a failed job with such blobs only after
  they are taken over or deleted; non-terminal jobs are not purged.
- **`models.download.cancel`** (mutate) `{job_id}` → the same flat download
  status. Cancellation is idempotent and affects every caller attached to the
  shared job. Terminal jobs remain unchanged. An unknown or expired job id is
  `invalid_request`. Publication, commit, cancel and failure share a publish
  fence: exactly one terminal transition wins, and a committed job is never
  cleaned up by cancellation. Cancel deletes the job's partial files, except
  those another running job needs, and the blobs that this download published
  and that no install, pin, registration or other job uses.
- **`models.remove`** (mutate) `{catalog_id}` → `{catalog_id, removed_manifests[],
  freed_bytes}`. Takes every lane of the model out of use, waits up to 10000 ms
  for running work to end, unloads loaded lanes, and removes every current and
  stale install with its self-check rows. No request can load the model again in
  between. Then it unlinks everything made from the model that nothing else
  references: downloaded blobs, converted packages, owned compiled packages and
  the converted Qwen3-ASR weights. Freed bytes are the on-disk bytes actually
  freed; a file with several hard links counts once. The row removal commits
  before any unlink; a file whose unlink then fails stays on disk unreferenced,
  and the removal still succeeds. Repeating the removal unlinks converted files
  again; `cache.gc` reclaims blobs. Checks, in order: a derived lane id is
  `invalid_request {model_id, catalog_id}`; an absent catalog id is
  `unknown_model {model_id}`; an active holder is `model_in_use {catalog_id,
  holders[]}`. A download of the model (`{kind: job, job_id}`) refuses at once.
  An installed Qwen3-ASR does not prevent removing Parakeet. Work that is still
  running after the wait refuses as
  `{kind: job, job_id}`, `{kind: media_job, job_id}`, `{kind: self_check,
  check_id}` or `{kind: request, lease_id}`, and leaves the model loaded. An idle
  loaded lane is not a holder. An active first download is a holder even before
  any install commits. Only after the in-use check may an uninstalled entry
  return empty manifests. Malformed or unknown-field params remain channel
  errors; the listed semantic refusals are result-envelope wire errors with
  details.
- **models.list** `{include_preview?}` — catalog and per-model state and fingerprints. It never waits
  for a running request. The top-level
  compatibility fields are `table_epoch: 2` and `alias_rows: []`; per-model
  `table_epoch` remains null where exposed.
  The top-level `on_battery` says whether the computer runs on battery at this
  moment, so that a caller can let long work wait, such as indexing old texts. It is
  false on a computer without a battery and absent where the system doesn't tell. The
  engine itself refuses only embedding work marked `can_wait` (see `on_battery` under
  section 2).
  `inline_budget`, `recommended_batch`, per-row token ceiling (`max_tokens`), ceiling source
  (`max_tokens_source`), bucket/shape ladder (`bucket_ladder`), output dimensions
  (`dims`), dtype/precision (`dtype`), device class (`device_class`), serving
  certification flag (`certified`), and warm-load cost hint (`warm_load_cost_hint_ms`).
  - `task` says what each model serves: `embed`, `rerank`, `transcribe`, `read_page` or `generate`.
  - `default_for_task` (`"embed"` | `"rerank"` | `"read_page"`) — present only on the lane selected
    for that task when the request omits both the model and fingerprint constraints.
    At most one row per task carries the field; none does for a task with no
    currently installed, runnable lane. Preview rows and their defaults require
    `include_preview: true` (`ck synapse models list --preview`).
  - `variant` (string) — present only on a catalog lane variant. On Apple GPUs,
    the GTE ModernBERT rerank default is `gte-reranker-modernbert-base-metal-f16v2`
    when installed. Request `gte-reranker-modernbert-base-metal-f16` to keep
    32-bit attention, or `gte-reranker-modernbert-base-metal` for the original
    32-bit lane. CUDA and Vulkan use
    `gte-reranker-modernbert-base-cuda` and `gte-reranker-modernbert-base-vulkan`.
  - `experimental` — `true` when the [hardware test registry](../bench/parity/machines.json)
    has no entry for the lane's engine on the module's OS and CPU architecture;
    omitted otherwise. This label is independent of `certified`, which reflects
    the on-device self-check.
  - `inline_budget` (`{max_items, max_tokens}`) — the runtime's configured
    item and aggregate token limits, present on embed and rerank rows.
    `max_items` is never above 256, the most a worker takes in one call. An
    `embed.batch` over either limit becomes a job; `rerank.score` is refused.
    `inline_budget.max_tokens` applies to the whole request, not to an individual input.
  - `recommended_batch` (ADVISORY batch sizing per model; admission remains the
    enforcement — consumers should not carry their own batch knobs). When present,
    `recommended_batch` is `{ "rows": positive_integer, "token_budget": positive_integer }`;
    `rows` is the advised request-row cap and `token_budget` is the corresponding
    aggregate token cap across an entire batch. Neither is above `inline_budget`, so a
    batch within both is answered directly and never becomes a job, unless a limit is
    set to 0. The field is omitted for engines without a recommended batch size.
  - `max_tokens` (positive integer) — the per-row token ceiling the lane will accept.
    Sourced from what the module actually enforces at request time (the largest loaded
    bucket on bucketed lanes such as ANE and Metal, or catalog config when unloaded).
    Consumers must use this row limit rather than inferring a per-row cap from
    `recommended_batch.token_budget`.
  - `max_tokens_source` (`"worker_bucket"` | `"runtime_bucket"` | `"catalog_unloaded"` | `"catalog"` | `"manifest"`) —
    discloses the origin of `max_tokens`. Distinguishes live enforced bucket limits from
    unloaded catalog values so consumers know whether live worker state was consulted.
    It is information only: accept a row whose source you don't know.
  - `bucket_ladder` (array of positive integers, e.g. `[128, 256, 512]`) — the ladder
    of sequence lengths the lane accepts. Present when the lane is loaded and enforces
    discrete bucket envelopes; omitted when unloaded or when the lane accepts continuous
    lengths up to `max_tokens`.
  - `dims` (positive integer) — output embedding vector dimensions. Present when
    reported by the loaded model; omitted when unknown.
  - `dtype` (string, e.g. `"f16"`, `"f32"`, `"bf16"`) — numeric precision of the lane.
  - `device_class` (`"metal"` | `"ane"` | `"cpu"` | `"cuda"`) — execution device class.
  - Llama generation omits `certified`, `serving_admission` and
    `serving_admission_reason`. Embed/rerank preloads use their profile self-check:
    these fields and `self_check` show its stored result, also while the model
    isn't loaded.
  - `warm_load_cost_hint_ms` (float) — observed load duration hint in milliseconds,
     sourced from observed load duration. This is an advisory hint, not a
     performance guarantee or upper bound; actual
    load latency depends on residency (whether the model is already loaded in memory) and
    system load. Omitted if no measurement has been recorded for the model.

  The Bekko processor lane reports `device_class: "cpu"`. It is the only
  catalog model that can serve embedding or ranking on the processor.
  Catalog rows add `self_check` (`state: pending | passed | failed`, with
  identity and evidence when available). For compatibility, `certified` mirrors
  `self_check.state == passed` and `serving_admission` is enabled unless the
  self-check failed, then disabled with `serving_admission_reason: self_check_failed`.
  Prefer `self_check` over these compatibility fields.
  Catalog rows exist for runnable, current-manifest installed backends only,
  have one fingerprint and initial state `unloaded`. The token limit source is
  `manifest` for profile-backed rows and `catalog_unloaded` for legacy rows.
  Unload keeps the lane row; removing the catalog install deletes its lanes.
  If the installs can't be read, the reply is `store_failure`; a row is never
  left out for that.
  Transcribe rows, for Parakeet and Qwen3-ASR alike, instead carry `max_duration_ms` and omit `max_tokens`,
  `max_tokens_source`, `recommended_batch`, `bucket_ladder`, `dims`, `pooling`,
  `normalize` and `attention_units`; their envelope counts audio duration and
  encoder frames, not text tokens.
- **model.status** — query by exactly one of `job_id` (a `models.download` job)
  or `model_id` (a preload or an installed lane that can run here, speech lanes
  included). Job status reports download progress and its terminal outcome; lane
  status reports its runtime load state, with the last `error` if it is `failed`.
  A speech lane's state is that of its engine, and neither this nor
  `models.list` waits for a recording.

### Catalog serving and migration

The compiled catalog (`catalog_revision: 2`) has eight frozen ids:
`gte-modernbert-base` (embed,
`Alibaba-NLP/gte-modernbert-base`, revision `e7f32e3c00f91d699e8c43b53106206bcc72bb22`),
`gte-reranker-modernbert-base` (rerank, `Alibaba-NLP/gte-reranker-modernbert-base`,
revision `f7481e6055501a30fb19d090657df9ec1f79ab2c`), `qwen3-embedding-0.6b`
(embed, `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`),
`qwen3-reranker-0.6b` (rerank, `Qwen/Qwen3-Reranker-0.6B`, revision
`e61197ed45024b0ed8a2d74b80b4d909f1255473`), `parakeet-tdt-0.6b-v3`
(transcribe, `nvidia/parakeet-tdt-0.6b-v3`, revision
`541d1f99c6b0c3cd0b11a95167540bb8edefd82b`), `qwen3-asr-1.7b` (transcribe,
`Qwen/Qwen3-ASR-1.7B`, revision `7278e1e70fe206f11671096ffdd38061171dd6e5`),
`bekko-embedding-a25m` (embed, `hotchpotch/bekko-embedding-v1-a25m`, revision
`44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c`), and `mmbert-reranker-base` (rerank,
`ibrahima2222/mmbert-reranker-base`, revision `c7c5a363bb227f9bd999260f9a26d7638c1096d1`).

`bekko-embedding-a25m` turns text in 50 languages into vectors for search.
`bekko-embedding-a25m-cpu` runs inside the module with no probe or worker program.
It is the last choice for an unnamed embedding request: it must be installed, and
no other eligible installed embedding model can run. When no other eligible model
can run, `models.catalog` marks Bekko as the runnable default even before install.
Its graphics card lanes are never chosen without being named, and neither is
`mmbert-reranker-base`, which scores how well a text answers a question in 20
languages, also when the two are in different languages. In `models.catalog`,
Bekko counts as installed when one of its lanes that run here is.

The frozen `default_for_task` entries are `qwen3-embedding-0.6b` for embed,
`gte-reranker-modernbert-base` for rerank, and `parakeet-tdt-0.6b-v3` for
transcribe. Transcribe backend platforms
are listed in the engine table above. `models.catalog` retains non-runnable
backend rows with a reason such as `not_supported_on_platform`;
`runnable_here: true` filters to entries with a backend runnable on the current
machine.
CUDA and Vulkan are probed at startup, with the worker programs that catalog
lanes start. A preload's `worker_bin` serves that preload only and has no say in
which backends are runnable. A backend that passed stays runnable until
the module restarts. A refused one is probed again in the background when a
`models.*`, `embed.*`, `rerank.*` or `microllm.*` request, `media.submit` or
`role.describe` arrives: 60 seconds after a `probe_failed`, 10 minutes after any
other reason. The request that starts a probe is answered from the last result.
A backend's probe accepts a GPU that can serve its smallest search model; a lane
that needs more is refused by itself as `device_below_floor`. A Vulkan lane is
judged by the GPU that it would load on: the first one, discrete GPUs before
integrated ones, that has what this model needs. `qwen3-asr-1.7b-vulkan` needs
room for the longest recording it accepts, whether or not Parakeet can run.
Only Bekko has a processor lane. It uses separate threads for questions and for
bulk work, so a long text does not block a question. Expired or abandoned work
stops after the current model layer. The first-load self-check requires a cosine similarity of
0.99999 or better with vectors calculated with the same 8-bit weights.

A catalog id selects the first runnable backend in catalog order that is installed,
or the first runnable one if none is, and prefers its
designated variant if it has several lanes. A declared lane id or fingerprint
pins one lane. The selected lane never falls back to
another backend when loading or failed, nor a pinned one when uninstalled. Serving uses cached local
files only, lazily loads and runs self-check, never network I/O. The self-check key is
catalog id, manifest digest, backend, fingerprint, engine identity, OS build and
fixture revision, and for CUDA and Vulkan lanes also `gpu_driver
{device_name, driver_version}` of the GPU that the lane loads on, if the
backend's probe named both. Key changes reset it to pending; persisted numerical failure
refuses without rerunning. Remove and redownload also permits a new check. When
the module finds itself on another chip, for example after a Mac was copied to a
new one, no earlier result counts, and the lanes that had passed are checked again
at the start.

Worker quarantine is a catalog serving error:
it returns transient `engine_crashed` with `{lane_id, quarantined: true}` and a
positive `retry_after_ms` equal to the remaining fixed ten-minute cool-down.
The lane stays selected; no other backend is substituted. On expiry the next
serving request starts a fresh worker with zero strikes. Explicit unload/reload,
removal of the model or module restart clears the cool-down immediately.

The same consecutive-fault/cool-down rule applies to direct ANE channels.
Quarantine closes and confirms the old worker's exit before refunding resident
shapes, and does not spawn/recompile replacements until recovery is allowed.
Live work has no worker total-time cap: only lack of completed-work progress
for 120 seconds during inference (600 during load/compile/setup) is a hang.
Caller deadlines return `deadline_exceeded` without a strike and submitted work
drains on its owner so the next request cannot receive a stale reply. Existing
direct-ANE compile-blocked deadline waits retain `shape_compiling`.

#### Removed or rejected paths and their replacements

- ORT and MiniLM product/catalog lanes are removed: use a catalog id and explicitly
  download it. ORT remains only as a bench reference, not a portable CPU floor.
- An omitted embed or rerank model selects among the task's catalog entries
  with a current install on a runnable backend. It prefers the `default_for_task`
  entry if eligible, otherwise the first eligible entry in catalog order, and
  uses that entry's preferred lane on its first runnable backend with a current install.
  The lane is chosen once per request: a download that finishes while the request
  runs changes only later requests. With no
  eligible lane, `model_not_installed` names a model this machine can run (the
  task's catalog default if possible) and points to `models.download`; if the
  machine can run none of them, the answer is `backend_unavailable`. If the request supplies a fingerprint constraint
  instead, it selects only an exact match among the task's installed, runnable
  lanes or returns `substitution_rejected`.
- Unregistered embed/rerank ids no longer return `model_loading`: use the
  `unknown_model` correction flow. Uninstalled catalog ids/lanes return
  `model_not_installed`; call `models.download` rather than polling a load.
- Catalog `certified`/`serving_admission` are one-release compatibility projections:
  consumers must move to `self_check` before those fields are removed next release.
- Unpinned `source=hf`, revision `main`, URLs containing `resolve/main`, and
  resolved HTTP(S) assets without SHA-256 are rejected before network I/O:
  supply a pinned 40-hex revision and a digest for each resolved network asset,
  regardless of `source` (including `source=file`).
 - Preloads using a catalog id or `<catalog_id>-<backend>` fail startup naming
   the entry. Use `models.download` for those ids. Undeclared derived ids are
   `unknown_model` for serving/status/unload, but `invalid_request` for
   download/remove; use a declared lane or catalog id.
- `model.unload` with a catalog id is rejected: unload a declared lane id from
   `details.lane_ids`. `models.remove` needs no unload first.

Schema 19 deletes retired Core ML, free-form embed/rerank, and owned-decode
registrations, and drops the tables that held their aliases, manual probe
certifications, generation approvals and serving sessions. Schema 20 drops the
obsolete `knob_assignments` table. Schema 22 releases the `request_key` of every
embedding job that an earlier version has kept, and gives the job the key
`before-22:<job_id>`: its results stay readable by `job_id`, and a request that
repeats the old key starts a new job. Back up the SQLite store before upgrading.
Older binaries refuse newer schemas; to roll back, stop Synapse and
restore the pre-upgrade store backup before restarting the older binary. Jobs
from the time between are lost with the newer store, and at its start the older
binary deletes their recordings and transcripts, so collect open results first.

- **admission.status** — advisory snapshot: queue depths, registered lane
   counts, and job outcome counters.
  Job counters are per-process since start:
  - `jobs_minted`: jobs admitted in this process;
  - `jobs_completed`: minted jobs that reached a successful terminal state;
  - `jobs_failed`: minted jobs that reached a failed terminal state;
  - `jobs_inherited`: jobs reaching a terminal state in this process that were
    admitted by a previous process (startup reconciliation of orphaned jobs or
    resumed jobs);
  - `jobs_open`: derived in-flight count satisfying the identity
    `jobs_open = jobs_minted + jobs_inherited - jobs_completed - jobs_failed`
    (saturating to zero, never underflowing).
  Download jobs count as minted; `committed` counts completed, and `failed`
  or `cancelled` counts failed, preserving the identity above.
   `catalog_lanes` counts registered lanes, including unloaded ones.
    `certified_lanes` is retained for compatibility and is always zero; it does
    not count self-check passes. Catalog lanes report `certification_required: false`,
    `certification_status: not_required`, and their `self_check`.
  The `lanes` array remains resident-only because its
  `meeting_deadlines`, rolling start-delay, waiter, and in-flight values describe
  live execution state. All lanes share the execution permits, so start delay,
  waiters and in-flight are the engine's totals, repeated in each row. The
  contract lives in per-request budgets, not this snapshot.
- **cache.gc** — model cache management (content-addressed, shared-lease
  readers, two-phase GC; GC never deletes under a live reader or a pin, nor the
  downloaded files and converted packages of an installed or loading model).

### Model unload

#### `model.unload`

- Params: `{model_id}`. `model_id` is required; this handler does not reject
  additional fields.
- Result payload: `{module_generation, model_id, fingerprint, state:
  "unloaded", engine, task}`.
- Errors: `invalid_request`, `unknown_model`, `model_in_use`, `model_loading`,
  and `engine_crashed`. A catalog id carries `{catalog_id, lane_ids[]}`; use a
  declared lane id. An undeclared derived lane is `unknown_model`.
- Semantics: unloading a ready model releases its loaded engine, but keeps the
  model registered and its cached artifact available for lazy reload. While a
  request has the model, from its choice to the end of its work, the unload is
  refused with `model_in_use`. An unload that has begun also finishes without its
  caller. It clears a failed load too, so the next request tries again.

## 6. Divergence detector (content_sha256 and submitted_sha256)

Check: `embed_query_row_over_ceiling_reports_submitted_and_content_hashes`
(skeleton e2e) proves submitted versus effective content disclosure.

Each embed item response echoes both `content_sha256` and `submitted_sha256`.
`submitted_sha256` is the SHA-256 hex digest of the exact received text bytes
before tokenization and before any truncation. `content_sha256` is the SHA-256
hex digest of the text that was ACTUALLY EMBEDDED (the decoded kept tokens when
the input was truncated).

A difference between `content_sha256` and `submitted_sha256` means the item was
truncated and is not a transport error; `truncation_disclosures` details the
submitted versus effective token counts. Consumers using hashes as transport-
divergence detectors should verify against `submitted_sha256`. Equal hashes
mean nothing was dropped; different hashes mean the row was truncated.
This field is additive and backwards-compatible; existing consumers reading only
`content_sha256` are unaffected.

## 7. Consumer integration

Checks: `embed_query_row_over_ceiling_reports_submitted_and_content_hashes`
(skeleton e2e).

- Persist the envelope fingerprint verbatim. Treat a different fingerprint
  as a different vector space; Synapse does not substitute another fingerprint.
- Resume durable work with the same request key and bound digest, and collect
  every committed page by item ID rather than assuming page order.
- Verify transport input against `submitted_sha256`; use `content_sha256` and
  truncation disclosures to identify the text actually represented by a vector.

## 8. Operational notes

Checks: `serving_admission_channel_fault_restarts_exactly_once` (worker host).

- Crash domain: llama.cpp runs in supervised single-lane workers; engine
  crashes return typed errors and the supervisor enforces a crash budget.
  Every request ends in result, typed error,
  or transport closure.
- Health and diagnostics read existing state. Failed catalog self-checks and
  worker quarantine are visible through the catalog and diagnostics surfaces.
- module_generation on every envelope: if it changes mid-conversation,
  re-poll jobs (prior-generation jobs are terminal module_restarted).


## 9. Durable pages

Every embed job status carries `pages_available` (download jobs do not).
`embed.result` serves committed pages while the job is queued, running, done, or
failed. A page commit atomically publishes item results, page metadata and the
incremented visible count. Previously committed pages remain readable after a
later failure.

The request digest binds the operation, the model's lane id and resolved
fingerprint, the constraints, ordered item IDs and per-item content hashes, but
not the request key. It is the same whether a batch became a job for its number
of items or for its number of tokens. Reusing a request key with a different
digest returns permanent `idempotency_conflict`. Same-key/same-digest
resubmission resumes from committed item IDs. Pages belong to the digest: jobs for the same content under
different request keys run one at a time, and a later one starts from every
page an earlier one committed. Another resolved fingerprint is another digest, so
its jobs have pages of their own.

A job's execution TTL bounds its whole attempt, including lane waits and every
engine call. Once it passes, the job fails with `deadline_exceeded`, no further
page commits, and a late finish or failure from the attempt never replaces
that outcome.

`embed.query`, `embed.batch` and `rerank.score` ignore retired request fields
`accept_declared` and `allow_equivalent`. `microllm.oneshot` remains strict:
it accepts but ignores `allow_equivalent`, and does not accept `accept_declared`.

## 10. Compatibility and load-time verification

Checks: `tests::wire_contract_documents_every_management_operation` (module
library), `all_sixteen_profiles_have_sealed_model_specific_subsets` and
`tampered_subset_digest_refuses_and_names_profile` (certification self-checks).

### Requests to a preload

A preload answers only its configured `task`. A request of another task is refused
as `artifact_invalid` before the model is loaded; so `embed.query`, `embed.batch`
and `rerank.score` never reach a generation model. A preload whose load failed for a
transient reason answers with that failure until its `retry_after_ms` is over; the
next request after that starts one new load. A permanent failure stays until
`model.unload` or a restart.

### Profile preload load-time checks

A preload with a manifest `profile` (`<slug>.<lane>`) uses catalog-style numeric
admission, independently of `certify_observation`. Before serving it, the module
runs a quiet, persisted self-check using a compact sealed subset derived from
`bench/parity/fixtures`. All sixteen profiles use this single reference source;
the existing catalog-install references are unchanged. An absent reference,
invalid seal, or numerical mismatch refuses with `self_check_failed`, naming
the profile. Failed checks stay failed for the same model fingerprint, engine,
OS build, manifest and reference subset digest. Free-form embed and rerank
preloads are refused with the settings; llama generation preloads are unaffected.
`owned-metal-decode` preloads and any entry that is wrong in itself (an unknown
profile, engine, task or pooling, a catalog-reserved id, the id of another entry,
or a value the profile contradicts) are refused with the settings too, naming the
`model_id`.

A preload whose files are missing or can't be read doesn't stop the start. The
module logs the reason and starts without that model, so `models.list` doesn't
show it. Only the entries in the current settings are registered: at each start,
the module removes the others, with their `worker_bin`.

The fixed subset is `short-0`, `boundary-127`, `boundary-128`, `boundary-129`,
plus `pool10-000`, `pool10-001`, `pool10-002` for rerankers. It covers short input,
both sides of the 128-token shape boundary, and a small ranking pool without
running the costly 8192-token case at every load. The original fixture seals are
verified during deterministic subset generation; at load the subset digest is
checked against its committed subset index, the source seal is matched to the
original committed fixture index, and fixture/model/revision identity is checked
by the parity evaluator. Numerical and semantic gates and manifest tolerances
are unchanged. Full-corpus and 8192-token coverage remain certification gates,
not claims made by the small load-time check.

The `ckdev-synapse-certify run --row <row> --model <catalog_id> --assets
<aggregate-dir> --checkout <root> --mirror <dir>` producer certifies each catalog
backend on its declared hardware rows: `metal-m5`, `ane-m5`, `cuda-*`, and
`vulkan-*`. The mirror serves pinned files from
`<hf_repo>/resolve/<revision>/<file>`. The runner checks `models.catalog`, downloads
through `models.download` and polls `model.status` to `committed`. Its first
fixture request loads and checks `<catalog_id>-<backend>`; `model_loading` replies
are retried within a bounded deadline and never count as completed fixtures.
`models.list` must then report a passed self-check and exactly the catalog pin,
and every successful fixture response must carry that same fingerprint.
Direct ANE records include every successful `ADMITTED` inventory and the
independent admission count. An unavailable observation stream is never
interpreted as an empty, complete inventory. Current schema-3 records never hold
a hardware UUID, only its salted SHA-256 digest
(`machine.platform_uuid_sha256` on Apple rows, `machine.gpu.uuid_sha256` on
CUDA and Vulkan rows); `crates/synapse-certify/README.md` gives the exact
construction.

## 11. Fleet bus event hints

Synapse publishes the following versioned subjects. `{acct}` is the bus account
resolved by `cortexkit-bus-client`; the `event.synapse.*` suffixes are logical
subject names, not unqualified NATS subjects.

| Subject | JSON body (inline or fetched) |
| --- | --- |
| `ck.{acct}.event.synapse.job_page.v1` | `{event_id, job_id, page_seq, job_state}` |
| `ck.{acct}.event.synapse.findings_changed.v1` | `{event_id, generation, worst_severity}` |
| `ck.{acct}.event.synapse.models_changed.v1` | `{event_id, generation}` |
| `ck.{acct}.event.synapse.download_state.v1` | `{event_id, download_id, state}` |

`event_id` is a fresh UUID v4 and is also sent as `Nats-Msg-Id = event_id`, so
retries use the same message id. Identifiers are opaque strings; `page_seq` and
`generation` are integers. Job-page events follow committed embed pages (zero-based
`page_seq`) or media terminal states (`page_seq: 0`). Download events follow each
actual `models.download` state change, including initial `queued`. Findings events
carry only the generation and worst severity (`ok`, `warn`, or `error`), not finding
bodies; readers re-read `diagnostics.findings`.
Model events follow an install, removal, self-check pass or failure, or completed
speed measurement. Readers re-read `models.catalog` rather than inferring the
changed model from the event.

Events are hints to **look now**, not replacements for polling. Existing replies
and polling remain unchanged and authoritative. Fact and outbox writes
commit together; publication is asynchronous, may be delayed during bus outages,
and can be retried. Published outbox rows are retained for seven days. An event
that could not be published within seven days of its commit is dropped. Synapse
declares no durable consumer. Flow-scoped routes allow only `diagnostics.findings`
and `events_get`.

### Catalog and findings event retrieval with `events_get`

`job_page` and `download_state` carry their bodies inline. `findings_changed` and
`models_changed` are declared in the HELLO manifest's `events`, at version 1
with `headers: ["event_key"]`. Their notices have an **empty payload**,
`Nats-Msg-Id` and `event_key` equal to the
event's UUID, and `Ck-Content-Digest` equal to the bare lowercase SHA-256 hex of
the exact stored body bytes. The shared bus stream codec writes the digest and
message-id headers; no findings text or job content is published.

The read-only query `events_get` accepts
`{event_key, event_name: "findings_changed" | "models_changed", version: 1}` and replies with
`{body, digest, event_key, event_name, published_at}`. `body` is a JSON **string**
containing the original serialized event, not a new snapshot. `digest` is the same bare lowercase SHA-256 hex as
the notice. An unknown key, another event name, or another version is refused
`event_not_visible`. `published_at` is RFC 3339 UTC and always denotes the event's
store commit time, not the outbox publisher's internal sent marker. Fetches work
before the publish acknowledgment, so a fast notice reader never races that marker.

The exact stored bytes remain fetchable even after newer findings generations
exist, for at least seven days after publication. Samples pinned by a stale-file
test live in `crates/synapse-module/tests/samples/findings-changed-v1/`.
