# Local AI Engine

The Local AI Engine (module id `synapse`) runs AI models on your own computer. Other CortexKit modules send it text to embed or rerank, or audio to transcribe, and get results back without the data leaving the computer. It downloads a model only when it is asked to, checks every downloaded file against a pinned checksum, and tests each model on your hardware before it serves results. The program is called `ck-synapse`. To manage the engine, use `ck synapse`.

## What it does

The Local AI Engine does four jobs:

- **Embedding.** It turns text into vectors, so other modules can search by meaning rather than by exact words.
- **Reranking.** It scores how well each passage in a list answers a query, so search results can be put in a better order.
- **Speech-to-text.** It transcribes recorded audio into text with word timestamps. With the larger speech model, you can also list names and terms that it should spell correctly.
- **Reading pages.** It finds the tables, texts and pictures on a scanned or photographed page, and reads them. A table comes out with its rows and columns.

Which modules use it:

- **Magic Context** (the Context and Memory Manager) uses embedding and reranking for search.
- **AFT** (the Agent Foundational Toolkit) uses embedding and reranking for search, and page reading for tables in scanned documents.
- Speech-to-text serves the **media role**: modules that need a recording transcribed ask for it through that role, and the Local AI Engine answers.

You don't need a graphics card for search by meaning. On a computer without a usable card, Bekko uses the processor. A separate thread answers questions while longer texts are indexed in the background. Most of its memory is free again after ten minutes without work. Better ordering of results, speech, page reading and local text generation still need supported graphics hardware.

### Models

The engine serves these models:

| Catalog id | Job | Notes | Download size |
| --- | --- | --- | --- |
| `qwen3-embedding-0.6b` | Embedding | Multilingual, 1024-dimension vectors. Default for embedding. | about 1.2 GB |
| `bekko-embedding-a25m` | Embedding | For ordinary text in 50 languages, 384-dimension vectors. Small and fast, but not meant for code. Uses the processor if no usable graphics card is available. | about 530 MB, or 170 MB for the processor |
| `gte-modernbert-base` | Embedding | English, 768-dimension vectors. Small and fast. | about 300 MB |
| `gte-reranker-modernbert-base` | Reranking | English and code. Built on ModernBERT. Default for reranking. | about 600 MB |
| `mmbert-reranker-base` | Reranking | For ordinary text in 20 languages, also when the question is in another language than the text. | about 650 MB |
| `qwen3-reranker-0.6b` | Reranking | Multilingual. | about 1.2 GB |
| `parakeet-tdt-0.6b-v3` | Speech-to-text | 25 European languages, word timestamps. Default for speech. | about 2.5 GB |
| `qwen3-asr-1.7b` | Speech-to-text | 22 languages, recognizes which one it hears. Spells names and terms the way you list them, up to 100 per recording. | about 4.7 GB |
| `paddleocr-vl-1.8` | Reading pages | Text, tables and formulas from pictures of pages. Tested with German, English, Greek, Spanish and Turkish. Needs a graphics card. | about 1.3 GB |

The download sizes are the sums of the file sizes the catalog pins for each model. The exact number depends on which backends your computer can run.

The engine prepares most models for your hardware when they are first used, and keeps the prepared copy next to the download. After that, a model takes about this much disk space in total:

| Catalog id | macOS, on the graphics card | macOS, on the Neural Engine | Linux and Windows |
| --- | --- | --- | --- |
| `qwen3-embedding-0.6b` | 2.4 GB | 2.7 GB | 2.4 GB |
| `bekko-embedding-a25m` | 0.6 GB | not available | 0.8 GB |
| `gte-modernbert-base` | 0.6 GB | 0.7 GB | 0.6 GB |
| `gte-reranker-modernbert-base` | 0.6 GB | not available | 0.9 GB |
| `mmbert-reranker-base` | 0.7 GB | not available | 1.3 GB |
| `qwen3-reranker-0.6b` | not available | 2.7 GB | 2.4 GB |
| `parakeet-tdt-0.6b-v3` | 2.5 GB | 3.8 GB | 5.0 GB |
| `qwen3-asr-1.7b` | 7.8 GB | not available | 7.8 GB |
| `paddleocr-vl-1.8` | 1.3 GB | not available | 1.3 GB |

Bekko on the processor uses about 170 MB of disk space and needs no prepared copy. Other models can use the same download on more than one backend, with a prepared copy for each. While a model is being prepared, it can need that space once more. On a Mac, compiled programs for the graphics card and the Neural Engine come on top.

Parakeet TDT 0.6B v3 understands Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian.

Qwen3-ASR 1.7B transcribes on its own and recognizes the language. Install Parakeet separately if you want word timestamps: Qwen3-ASR can add them when Parakeet is available on the same backend and knows the language. Qwen3-ASR supports Arabic, Cantonese, Chinese, Czech, Dutch, English, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Malay, Polish, Portuguese, Romanian, Russian, Spanish, Thai, Turkish and Vietnamese. On a Mac, Parakeet requires at least 8 GB of physical memory and Qwen3-ASR requires at least 16 GB. For a 10-minute recording Qwen3-ASR needs about 7 GB of free graphics memory.

**Which one to choose.** Qwen3-ASR recognizes the language itself, tells you when it isn't one of its 22, and gets names right more often. Parakeet is smaller and faster, and it makes fewer mistakes in Czech, Danish, Finnish, Hungarian, Romanian and Swedish. It doesn't notice a language that it doesn't know, and writes wrong text then.

After a speech model is downloaded, the engine prepares it, tests it and measures its speed in the background. `models.catalog` then says how many seconds of work one minute of sound takes on this computer.

When a caller asks for embedding or reranking without naming a model, the engine uses the default model for that job if it's installed. Otherwise it uses the other GTE or Qwen3 model for that job, if you installed that one. It never chooses `mmbert-reranker-base` by itself, and `bekko-embedding-a25m` only on the processor, when no other embedding model can run. For speech, the engine uses Parakeet unless the caller names Qwen3-ASR.

## How to use it

### Check that your computer is supported

Run the support check from the folder that holds `ck-synapse` and its worker programs:

- Linux and macOS: `./ck-synapse --check-backend`
- Windows (PowerShell): `.\ck-synapse.exe --check-backend`

It prints one usable backend per line (`metal`, `ane`, `cuda`, `vulkan` or `cpu`). `cpu` means the processor can run Bekko, not that every model can run without a graphics card. The check starts nothing, downloads nothing and writes no data. See [Commands](#commands) for its exit codes.

### Install a model

The engine never starts a download by itself. `ck setup` offers the search models that your computer can run, with their sizes. To install a model later, or a speech model, run the download yourself:

```sh
ck synapse models download <catalog-id>
```

For search without a usable graphics card, run `ck synapse models download bekko-embedding-a25m`. To choose its processor download even on a computer with a usable card, add `--backend cpu`. With a usable card, the usual search model is `qwen3-embedding-0.6b`. If you install it later, it becomes the default in place of Bekko.

The download command shows progress and finishes with a line such as `gte-modernbert-base is installed; lanes: gte-modernbert-base-metal`. Every file is checked against the size and SHA-256 checksum pinned in the catalog. A file that does not match is refused and is not used. If the connection drops or the computer sleeps, the download continues by itself where it stopped. If you press Ctrl-C, the command stops watching, but the download carries on in the background. To stop the download itself, run `ck synapse models cancel <catalog-id>`.

Model downloads automatically use a manually configured proxy from the Windows or macOS network settings. To override it for HTTPS downloads, set `HTTPS_PROXY`, for example to `http://proxy.example.com:8080`. Automatic proxy configuration scripts and proxy auto-discovery aren't used. On Linux, set the environment variable; Linux desktop proxy settings aren't read.

Some company networks and antivirus programs inspect encrypted connections with a certificate of their own. Downloads work there too: a certificate on the computer's own list of trusted certificates is accepted as well as the well-known ones.

Set `HTTPS_PROXY` for your session so the CortexKit service can see it: use `~/.config/environment.d/` on Linux, `launchctl setenv` on macOS, or your user environment variables on Windows, then restart the service with the new environment. An `export` in `.bashrc` doesn't reach the service.

A model loads the first time it is used and tests itself on your hardware before it serves its first result.

### See what is installed

Run `ck synapse models list`. It prints one row per catalog model with its id, task, download size, install state and the lanes that can run here, marking the default lane with `(default)`.

### Remove a model

Run `ck synapse models remove <catalog-id>`. This deletes the download and everything the engine made from it, and frees the model's memory. If the model is working at that moment, the command waits up to 10 seconds. If the work takes longer, or the model is still being downloaded, nothing is removed and the reply names what holds it; try again when that has finished.

### Pause the Neural Engine

On a Mac with Apple silicon, some models run on the Neural Engine. If you need the Neural Engine free for other heavy local work, pause it:

```sh
ck synapse lanes pause --minutes 45 --reason "local measurement"
```

- The pause lasts 1 to 120 minutes and ends by itself. `ck synapse lanes resume` ends it early.
- Work already running finishes first. Then the engine unloads its Neural Engine models and lets go of the Neural Engine.
- Run `ck synapse lanes status` and wait for `"phase": "paused"` with `"hardware_free": true` before you start your own work.
- While paused, Neural Engine requests are refused with `lane_paused`. Models on the graphics card keep serving.
- The pause is not saved. Restarting the engine ends it.

### Choose a backend and keep it

Each model can run on more than one backend, and each backend gives slightly different numbers. Every backend of a model has its own fingerprint, and vectors from two different fingerprints must not be mixed. A caller picks one backend (one "lane", named `<catalog-id>-<backend>`, such as `qwen3-embedding-0.6b-cuda`) and keeps using it. Switching to another backend means embedding the stored text again.

A request that names only the catalog id uses the first backend in catalog order that can run on the computer: Metal, then Neural Engine, then CUDA, then Vulkan. The engine never switches a request to another backend on its own, even when the chosen one is loading, failed or not installed.

On macOS, `gte-reranker-modernbert-base-metal-f16v2` is the default Metal lane for `gte-reranker-modernbert-base`. On macOS 15 and later it also uses 16-bit attention for faster scoring. To keep 32-bit attention, request `gte-reranker-modernbert-base-metal-f16`. The original 32-bit lane, `gte-reranker-modernbert-base-metal`, also stays available. All three use the same download.

## Features

### Backends per platform

| Platform | Backends |
| --- | --- |
| macOS on Apple silicon | Processor, Metal (graphics card) and the Apple Neural Engine |
| macOS on Intel | Not supported |
| Linux (x64) | Processor, NVIDIA CUDA and Vulkan |
| Linux (Arm64) | Processor; experimental NVIDIA CUDA and Vulkan |
| Windows (x64) | Processor, NVIDIA CUDA and Vulkan |
| Windows (Arm64) | Processor; experimental Vulkan |

On a Mac, the engine needs Apple silicon and macOS 15 or newer. Macs with an Intel processor are not supported. The other CortexKit modules work without the engine: search then finds words rather than meaning, and speech-to-text goes to a provider.

Arm64 graphics card backends on Linux and Windows ship as experimental: we haven't tested them on reference hardware yet. Each model still compares its results with known ones on your computer before it serves (see [Self-checks](#self-checks)).

CUDA needs an NVIDIA graphics card with compute capability 7.5 or newer and a driver that supports CUDA 13.0 or newer, which means driver 580 or newer. Vulkan needs a hardware graphics card from a supported vendor; software renderers are refused. Each model's Vulkan backend needs its own amount of graphics memory, so a card with less memory can run `gte-modernbert-base` and still be refused for a larger model. If a computer has more than one graphics card, each model runs through Vulkan on the first one that has enough memory for it, and a separate graphics card comes before one that is part of the processor. The speech models' CUDA and Vulkan lanes have their own, separate minimum device requirements. Through Vulkan, `qwen3-asr-1.7b` is offered only if the graphics card has room for a 10-minute recording, which takes more than 6 GB.

CUDA also needs NVIDIA's CUDA 13 math libraries (cuBLAS). The download for NVIDIA
graphics cards includes them, about 400 MB (510 MB for Arm64). The driver is the only thing you
install yourself. Computers without NVIDIA's driver don't download this part.

The CUDA programs contain parts of NVIDIA's CUDA Toolkit. These parts are under
NVIDIA's license, not the MIT license of the rest of the engine. You may use them
only with NVIDIA graphics cards, and you may not take them apart or pass them on separately.
NVIDIA's license text is in `THIRD-PARTY-NOTICES.md` in the CUDA download.

### Models per backend

| Model | Metal | Neural Engine | CUDA | Vulkan | Processor |
| --- | --- | --- | --- | --- | --- |
| `gte-modernbert-base` | yes | yes | yes | yes | no |
| `gte-reranker-modernbert-base` | yes | no | yes | yes | no |
| `qwen3-embedding-0.6b` | yes | yes | yes | yes | no |
| `qwen3-reranker-0.6b` | no | yes | yes | yes | no |
| `bekko-embedding-a25m` | yes | no | yes | yes | yes |
| `mmbert-reranker-base` | yes | no | yes | yes | no |
| `parakeet-tdt-0.6b-v3` | yes | yes | yes | yes | no |
| `qwen3-asr-1.7b` | yes | no | yes | yes | no |
| `paddleocr-vl-1.8` | yes | no | through Vulkan | yes | no |

### Text limits

Embedding and reranking accept up to 8,192 tokens per text. Longer text is refused with `sequence_too_long`. It is never cut short silently. Split long text before sending it.

### Speech limits

Speech-to-text takes WAV files (16-bit PCM or 32-bit float) at 8 to 192 kHz with 1 to 8 channels, up to 256 MiB per file. The longest recording each backend accepts:

| Backend | Longest recording |
| --- | --- |
| Metal | 10 minutes (600,000 ms) |
| Neural Engine | 10 minutes (600,000 ms) |
| CUDA | 10 minutes (600,000 ms) |
| Vulkan | 10 minutes (600,000 ms) |

Parakeet splits recordings longer than 30 seconds at quiet points. It joins the text and keeps word times relative to the original recording. Where somebody speaks and no words were written, it listens to that place again. The engine refuses recordings over 10 minutes before transcribing them. Each speech lane runs one recording at a time and queues at most 16 jobs. Stored recordings are limited to 1 GiB in total. If a new one doesn't fit, the engine first deletes recordings it has already transcribed, then uploads that stopped at least 10 minutes ago; if that isn't enough, it refuses the new one and says when to try again. A recording that it refuses deletes nothing. There is no live (streaming) transcription.

**Word times.** Parakeet includes word times. Qwen3-ASR returns text without word times by default. When the media declaration advertises `word_times`, callers can ask for `input.words: true`. Qwen3-ASR can then use Parakeet on the same backend to add those times. It still returns its own text if Parakeet cannot provide them.

**Lists of names.** `qwen3-asr-1.7b` takes up to 100 names or terms with a recording. If the list is longer, it uses the first 100, or fewer if they are very long, and the answer says how many it left out. Put the names that are most likely to be said first: a name near the end of a long list helps only about half as much. `parakeet-tdt-0.6b-v3` refuses a recording that comes with a list.

**Graphics memory.** The engine checks that the graphics card has enough free memory to transcribe. Parakeet checks each piece rather than the whole recording. If the two models don't fit on the graphics card at the same time, they can take turns: the one without work is unloaded first. A speech model that nobody used for 10 minutes is unloaded, and the next recording loads it again. An app can have the model loaded while a person still speaks (`media.prepare`), and with [Keep the speech model loaded](#speechkeep_loaded) it never leaves memory.

### Page reading limits

A page is a PNG, JPEG or WebP picture of up to 2 MiB. Reading a table takes about a second on a current Mac or a mid-range NVIDIA card, and a few seconds on a small computer. `models.catalog` says how long a sample table took on this computer.

The model can make mistakes that look right, so check important numbers against the page. What we have seen: it writes `₺` as `₹`, a vertical line as the letter `I`, and a line break inside a table cell as a space. A table with thousands of characters in one piece can be cut short; the answer says so.

### Self-checks

Before a model serves its first result on a computer, it runs a numerical self-check against reference results that ship with the catalog. A model that fails is not used and leaves memory again. After an operating-system update, each installed model checks itself again: models that had passed before re-check when the engine starts, and the others on their next load. A speech model that needs a new check, for example after an update of the engine, always gets it when the engine starts. If a check can't run at that moment, for example because a game holds the graphics memory, the engine tries again after 10 minutes, and then less and less often. On Linux and Windows, a new graphics driver or another graphics card does the same for the models that run on CUDA and Vulkan, also for a model that failed under the old driver.

### Neural Engine compiling

On the Neural Engine, each new input size is compiled the first time it is used. This can take from seconds to minutes, and the engine compiles one size at a time. Requests wait for it as long as their own deadline allows.

## Security

### What it can reach

- **Your processor, graphics card and, on Apple silicon, the Neural Engine.** Models run on your own computer.
- **The network, only for model downloads.** The engine fetches files from the model download address (`https://huggingface.co` unless you change the `/hf_endpoint` setting) when someone asks it to download a model. After replacing a damaged database, it can also fetch a damaged file again for a model you previously downloaded. Serving a request never uses the network: a model that is not installed is refused, not fetched.
- **Other CortexKit modules, through the local CortexKit service.** It accepts requests only through the service on the same computer.

### What it stores, and where

| What | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Store (job records, embedding results, install records, self-check results) | `~/.local/share/cortexkit/synapse/store.db` | `~/.local/share/cortexkit/synapse/store.db` | `%LOCALAPPDATA%\cortexkit\synapse\store.db` |
| Downloaded models | `~/.local/share/cortexkit/models` | `~/.local/share/cortexkit/models` | `%LOCALAPPDATA%\cortexkit\models` |
| Logs | `~/.local/share/cortexkit/synapse/logs` | `~/.local/share/cortexkit/synapse/logs` | `%LOCALAPPDATA%\cortexkit\synapse\logs` |
| Recordings and transcripts | `~/.local/share/cortexkit/synapse/media-audio` | `~/.local/share/cortexkit/synapse/media-audio` | `%LOCALAPPDATA%\cortexkit\synapse\media-audio` |

If `XDG_DATA_HOME` is set, it replaces `~/.local/share` on Linux, and on macOS for everything except downloaded models.

- **The store** is left out of CortexKit backups, because it describes only this computer. After a move to a new computer, download the models there again. The store holds job records and the results of embedding jobs, including the ids that the caller gave its texts. It never holds the texts themselves, recordings or transcripts.
- **A damaged store** is set aside when the engine starts. The engine starts with a fresh database and checks the downloaded models it finds on disk. Unfinished jobs are gone. It keeps only the last damaged copy, for seven days, in the private `damaged-store` folder next to `store.db`. That folder is not backed up. You don't need to do anything. If this happens again, check your disk.
- **Logs** are left out of backups.
- **Recordings and transcripts** are the audio you send for transcription and the text that comes out. The folder is owner-only: mode 0700 with 0600 files on Linux and macOS, and your user's private application-data permissions on Windows. Both are kept only briefly. An unfinished upload is deleted an hour after its last data arrives, or from 10 minutes on if a new recording needs the space. A recording and its transcript are deleted about an hour after the recording was sent, or after its job ends or its transcript is last read, whichever is later. A recording can go sooner once it is transcribed, if a new one needs the space. Recordings and transcripts are never included in backups.

### What it asks approval for

Nothing. The engine asks for no approvals and needs no operating-system permissions. Downloading a model needs no approval either: it starts when you run the download, or when another program that runs as you asks for it (see [Known limits](#known-limits)). Changes to its [settings](#settings) go through CortexKit's normal settings review.

### Protections

- **Automated flows can only read its health.** An automated flow may call only the engine's diagnostics and events, and only when the flow is authorized by its owner. Every other operation, including all model work, is refused for flows.
- **Child processes never inherit the launch secret.** The engine starts worker processes for some backends. It removes the secret the CortexKit service gave it at launch from each worker's environment before starting it.
- **Threads are protected on Windows.** Each thread the engine starts denies other programs running as the same user the right to suspend it, read or change its state, or change its permissions. If that protection cannot be applied, the engine stops rather than run unprotected.
- **Only one copy runs per user account.** The engine holds a lock while it runs, and a second copy exits at startup. Several people can each run their own engine on one computer. Its worker programs talk to it through a private folder that no other user can write to.
- **Downloads are checked.** Every model file must match the size and SHA-256 checksum pinned in the catalog.

### Known limits

- Any program that runs as you, and any local CortexKit module, may use the engine. There are no separate permissions for embedding, reranking or speech-to-text.
- The same programs can also download, remove and unload models, cancel a download, and pause the Neural Engine, without asking you. Automated flows can't.

## Settings

Settings are per-user. They take effect after the Local AI Engine restarts, except for the two that say that they count at once. There are no project settings. You can change them on the module's settings page in the CortexKit app, or in the user settings file: `~/.config/cortexkit/synapse.jsonc` on Linux and macOS, `%APPDATA%\cortexkit\synapse.jsonc` on Windows. An absolute `XDG_CONFIG_HOME` replaces `~/.config` (or `%APPDATA%`) on all three platforms. A change made in the file goes through CortexKit's settings review before it applies; editing the file alone does not change a running engine.

The defaults suit most computers. Most people never need to change a setting here.

### `/hf_endpoint`

Model download address. The base address the engine downloads model files from.

- Type: text (an `http://` or `https://` address with no path, query or user name)
- Default: `https://huggingface.co`

Change it only to use a Hugging Face mirror. Downloaded files are still checked against the pinned checksums, so a mirror must serve exactly the same files.

### `/cache_max_bytes`

Space for downloaded models (bytes). A size budget, in bytes, for the downloaded-model cache. A cache clean-up removes files that no installed model needs until the cache fits under it.

- Type: whole number, 0 or more
- Default: `34359738368` (32 GiB)

Lower it if disk space is tight.

### `/microllm_max_tokens`

Longest generated text (tokens). The most tokens a text-generation request may ask for. Requests asking for more are refused, not shortened. This applies only to text-generation models set up under the `/preload_models` setting; the catalog has none.

- Type: whole number, 0 to 4,294,967,295
- Default: `512`

### `/inline`

Direct requests. Limits for requests that are answered straight away, rather than as a background job. The fields are below.

### `/inline/max_items`

Texts per request. The most texts in one direct request. A larger embedding request becomes a background job instead. A rerank request with more candidates is refused. The highest value is 256, because an engine takes no more texts at once; a higher one is refused.

- Type: whole number, 0 to 256
- Default: `64`

### `/inline/max_tokens`

Tokens per request. The most input tokens, summed over all texts, in one direct request. A larger embedding request becomes a background job. A larger rerank request is refused with `request_too_large`. This is not the per-text limit of 8,192 tokens, which comes from the model.

- Type: whole number, 0 or more
- Default: `8192`

### `/inline/byte_budget`

RAM for requests in progress (bytes). The most bytes of direct requests the engine holds in progress at once. A new direct request is admitted only while it fits within this budget.

- Type: whole number (bytes), 0 or more
- Default: `67108864` (64 MiB)

### `/inline/max_queue_ms`

Longest expected wait (milliseconds). When a direct request arrives, the engine estimates how long it will wait, and refuses it at once if the estimate is above this limit. The estimate is `0` while another model run may start, and otherwise the value of `/inline/estimated_execution_ms`. It applies when the caller does not set its own limit.

This does not limit how long an accepted request really waits. The time limit for a request, below, does that.

A search (one query, or a rerank request with up to 20 candidates) doesn't wait for a whole batch. Batches run in small steps, and when a search arrives, at most two steps of other work for the same model run before it. If more models are busy than `/inline/max_concurrent_workers` allows at once, those steps can take longer to start.

- Type: whole number (milliseconds), 0 or more
- Default: `5000`

### `/inline/deadline_ms`

Time limit for a request (milliseconds). The deadline for a direct request, when the caller does not set its own.

- Type: whole number (milliseconds), 0 or more
- Default: `30000`

### `/inline/estimated_execution_ms`

Expected run time (milliseconds). How long the engine assumes a direct request takes to run, when it decides whether a new request can still finish in time. It is also the estimated wait that the engine compares with the longest expected wait.

- Type: whole number (milliseconds), 0 or more
- Default: `25`

### `/inline/max_concurrent_workers`

Models running at the same time. How many model runs may go on at the same time. A value of `0` counts as `1`.

- Type: whole number, 0 or more
- Default: `2`

Lower it to `1` to reduce graphics memory use.

### `/jobs`

Background jobs. Limits and retention for work that runs as a background job, such as large embedding batches. The fields are below.

A large embedding batch stores its results page by page while it runs. If it fails or the engine restarts, the finished pages stay. Sending the same batch again continues after them.

The texts of all waiting and running embedding jobs, with their ids and tokens, may together take about 256 MiB of memory. Until there is room again, a new job is refused with `queue_full`. `ck synapse embed batch` tries again by itself for up to ten minutes. This limit has no setting.

### `/jobs/execution_ttl_ms`

Time limit for a job (milliseconds). How long a background job may run.

- Type: whole number (milliseconds), 0 or more
- Default: `86400000` (24 hours)

### `/jobs/result_retention_ttl_ms`

Keep results for (milliseconds). How long the results of a finished job are kept for the caller to read. A program that needs its results only once can release them; they are then deleted 10 minutes after it has read them. Finished model-download records are kept for this time.

- Type: whole number (milliseconds), 0 or more
- Default: `86400000` (24 hours)

### `/jobs/result_page_bytes`

Size of a page of results (bytes). About how many bytes of results one page of a job holds. A single result that is larger gets a page of its own.

- Type: whole number (bytes), 0 or more
- Default: `524288` (512 KiB)

### `/jobs/bulk_quantum_tokens`

Tokens per step of a job. How many tokens of a background embedding job the engine schedules in one step. A value of `0` counts as `1`.

- Type: whole number, 0 or more
- Default: `3072`

### `/log`

Logging. What the engine writes into its log. The fields are below.

### `/log/perf_interval_secs`

Time between performance summaries (seconds). How often, in seconds, the engine writes a performance summary to its log.

- Type: whole number (seconds), 0 or more
- Default: `0` (off)

Turn it on while investigating slow requests.

### `/log/worker_forward_lines_per_sec`

Log lines per second from a process. The most log lines per second the engine copies from one of its own processes into its log.

- Type: whole number, 0 to 4,294,967,295
- Default: `50`

### `/ane_direct`

Apple Neural Engine. Settings for serving on the Apple Neural Engine. The field is below.

### `/ane_direct/tight_packing`

Several short texts at once. Calculates several short texts in one go on the Neural Engine, which is faster on some Macs for large requests. It affects only `qwen3-embedding-0.6b` on the Neural Engine, and does not change its fingerprint.

- Type: true or false
- Default: `false`

It has no effect on computers without a Neural Engine. The CortexKit apps show this group on macOS only.

### `/speech`

Speech to text. How speech is turned into text. The field is below.

### `/speech/keep_loaded`

Keep the speech model loaded. Voice messages never wait for the speech model to load, and it takes 3 to 4 GB of memory all the time: the graphics card's own memory, or the memory that the whole computer shares, as on a Mac. When this is off, the model loads when it is needed and leaves memory after 10 quiet minutes.

- Type: true or false
- Default: `false`

It counts at once, without a restart. It keeps one model: `qwen3-asr-1.7b` if it is installed and runs on this computer, otherwise `parakeet-tdt-0.6b-v3`. If the model can't be loaded, for example because a game holds the memory, the engine tries again every 10 minutes.

### `/pause_on_battery`

Pause background work on battery. On a laptop without a usable graphics card, work that nobody is waiting for rests until the laptop is plugged in, such as preparing old chats for search. Searches and new texts always work at once.

- Type: true or false
- Default: `true`

It counts at once, without a restart. Preparing a large history of 40,000 passages takes about 3.4 hours on one processor core, and would empty the battery faster during that time. On a graphics card the same work takes minutes, so it isn't paused there. The CortexKit apps show this setting on Linux and Windows only, because a Mac always uses its graphics card.

### `/certify_observation`

Certification observations. Makes the engine report extra details about each model run, for the release certification tools only.

- Type: true or false
- Default: `false`

Leave it off. Callers must not rely on the extra details. The CortexKit apps don't show this setting.

### `/preload_models`

Startup models. A list of models to register when the engine starts. Each entry is one model, loaded from files on disk rather than from the catalog. Catalog models do not need an entry here.

- Type: list of entries
- Default: empty

This is an advanced setting. An embedding or reranking entry must name a `profile`. The list is replaced as a whole when it changes. When the engine starts, it forgets every model that is no longer on the list and never runs that entry's program again.

If an entry itself is wrong, for example because it names an unknown profile, the settings are refused with the reason. If only its files are missing or can't be read, for example because a drive isn't connected, the engine starts without that model, writes the reason to its log, and serves the others. Make the files readable and restart the engine to get the model back.

If a model on this list fails to load for a temporary reason, for example because the graphics memory is full, the next request after a short wait tries again. A request that doesn't fit the model's `task` is refused.

Each entry's fields follow.

### `/preload_models/engine`

Engine. The engine that serves the model, such as `owned-metal`, `owned-cuda`, `owned-vulkan`, `ane-direct-worker` or `llama`.

- Type: text, required

### `/preload_models/model_path`

Model path. The path to the model file.

- Type: text, required

### `/preload_models/tokenizer_path`

Tokenizer path. The path to the model's tokenizer file.

- Type: text, required

### `/preload_models/model_id`

Model ID. The name callers use for this model. If left out, it is made from the engine name and the entry's position in the list. Two entries can't have the same name.

- Type: text, optional

### `/preload_models/profile`

Profile. The model profile to use. Required for embedding and reranking entries.

- Type: text, optional

### `/preload_models/prompt_template`

This setting has no effect and is kept so that existing settings files stay valid.

- Type: text, optional

### `/preload_models/task`

Task. The model's job: `embed`, `rerank` or `generate`. If left out, it is worked out from the engine.

- Type: text, optional

### `/preload_models/artifact_digest`

Artifact digest. The expected checksum of the model file.

- Type: text, optional

### `/preload_models/format`

Format. The model file's format.

- Type: text, optional

### `/preload_models/pooling`

Pooling. How an embedding model turns its output into one vector, such as `cls` or `last`.

- Type: text, optional

### `/preload_models/normalize`

Normalize vectors. Whether embedding vectors are scaled to unit length.

- Type: true or false, optional

### `/preload_models/max_tokens`

Longest text (tokens). The most tokens the model takes in one text.

- Type: whole number, 0 or more, optional

### `/preload_models/quant`

Quantization. A label for the model's quantization.

- Type: text, optional

### `/preload_models/backend`

Backend. The backend name for the model.

- Type: text, optional

### `/preload_models/family`

Architecture family. The model's architecture family.

- Type: text, optional

### `/preload_models/dtype`

Data type. The numerical data type, such as `f16` or `f32`.

- Type: text, optional

### `/preload_models/kernel_revision`

Kernel revision. The kernel revision for the model.

- Type: text, optional

### `/preload_models/ptx_virtual_arch`

CUDA PTX architecture. The CUDA PTX virtual architecture.

- Type: text, optional

### `/preload_models/minimum_device_cc`

Minimum CUDA compute capability. The lowest CUDA compute capability the model needs.

- Type: number, optional

### `/preload_models/minimum_cuda_driver_api`

Minimum CUDA driver. The lowest CUDA driver API version the model needs.

- Type: whole number, 0 to 4,294,967,295, optional

### `/preload_models/execution`

Execution mode. The execution mode for the model.

- Type: text, optional

### `/preload_models/attention_units`

Attention units. The attention unit count for the model.

- Type: whole number, 0 or more, optional

### `/preload_models/worker_bin`

Program that runs the model. The path to the program that runs this startup model. It is used for this model only. The catalog's models never use it, so this setting neither adds nor hides a graphics card for them.

- Type: text, optional

### `/preload_models/worker_runtime_dir`

Folder for the program's temporary files. The path to the folder in which that program keeps its temporary files.

- Type: text, optional

## Commands

Run `ck synapse --help` to see the available commands.

### `ck synapse --check-backend`

Checks whether this computer can run any backend, without starting the engine. It does not contact the CortexKit service, read settings, write data, or download or load a model. It looks for the worker programs in the same folder as `ck-synapse`.

- With a usable backend, it prints one backend name per line: `metal`, `ane`, `cuda` or `vulkan`. If every usable backend is experimental, it adds `experimental: not tested on this hardware` and still exits successfully.
- With none, it prints one `backend_unavailable: <backend>: <reason>` line per backend.
- Add `--json` for a machine-readable answer: a `usable` true/false value and a `backends` list with `backend`, `runnable` and `reason` for every backend. Runnable experimental backends also include `experimental: true`, and a backend whose driver reported an error can include `reason_details`, a sentence that says what helps; other rows omit these fields.
- `ck synapse --check-backend --help` shows the command's help.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | At least one backend can run. |
| `1` | No backend can run, and at least one check could not finish (`probe_failed`). Support is uncertain. |
| `2` | No backend can run, and every reason is definite. |
| `3` | The check could not run at all. The error is printed on standard error. |

The reasons it can give:

| Reason | Meaning |
| --- | --- |
| `not_supported_on_platform` | This backend does not exist on this operating system (CUDA and Vulkan on macOS; Metal and the Neural Engine elsewhere). |
| `device_missing` | No Metal graphics card was found. |
| `worker_missing` | The backend's worker program is not next to `ck-synapse`. Run `ck setup synapse`. |
| `backend_not_built` | The worker program was built without this backend. |
| `driver_missing` | No NVIDIA driver, or no Vulkan device, was found. |
| `runtime_missing` | NVIDIA's cuBLAS 13 libraries next to the worker program are missing. |
| `software_device` | The only Vulkan device is a software renderer. |
| `device_unsupported` | The Vulkan device is from an unsupported vendor. |
| `device_below_floor` | The graphics card or its driver is older than the backend needs, or the graphics card has too little memory. |
| `probe_failed` | The check could not get a clear answer: it took too long, or the graphics driver reported an error. After a driver update, restart the computer. |

### `ck synapse --version`

Prints the program name and its version. It takes no other arguments.

### `ck synapse`

The management commands talk to the running engine through the CortexKit service. Two options work with every command:

- `--json` prints compact JSON instead of the readable view. For example, run `ck synapse models list --json`.
- `--connection <path>` uses a specific connection file for the service instead of using `SUBC_CONNECTION_FILE` or finding it automatically.

On failure it prints `error:` and the reason on standard error, and exits with a non-zero code.

#### `ck synapse models list`

Prints one row per catalog model with columns `id`, `task`, `size` (for example `1.2 GB`), `state` (`installed`, `not installed` or `stale`) and `lanes` (the lanes that can run here, with the lane `models.list` marks with `default_for_task` shown as `<lane> (default)`). With `--json` it prints the raw `models.list` reply instead.

#### `ck synapse models download <catalog-id> [--backend <backend>]`

Downloads a catalog model and waits until it is installed. It prints its progress and, when it finishes, the model's lanes that can run on this computer. With `--json`, it prints no progress, only the final result. Ctrl-C stops watching; the download keeps going in the background, and running the command again picks it up. If the engine restarts meanwhile, the command waits for it and continues the download.

For a model that is already installed, the command checks its files and downloads again only what is damaged or missing. This check can take a while for a large model.
Use `--backend` to install only the files for that backend. For Bekko, the processor and graphics card use different weight files.

#### `ck synapse models cancel <catalog-id>`

Stops the running download of a model, also one that another program started. If no download of that model is running, or it finished in the meantime, the command says so and changes nothing. With `--json` it prints the final state of the download, or `not_running`.

#### `ck synapse models remove <catalog-id>`

Removes an installed model and prints one line such as `gte-modernbert-base removed; freed 301.6 MB`. With `--json` it prints the raw `models.remove` reply instead. The freed size includes the files converted from the download. If the model is working, the command waits up to 10 seconds; a model that is still in use after that is not removed, and the reply lists what holds it.

#### `ck synapse lanes pause --minutes <1-120> --reason <text>`

Pauses every Neural Engine lane for the given number of minutes. Both options are required. See [Pause the Neural Engine](#pause-the-neural-engine).

#### `ck synapse lanes resume`

Ends a Neural Engine pause early. It does nothing if no pause is active.

#### `ck synapse lanes status`

Shows whether the Neural Engine is paused. `"phase": "paused"` with `"hardware_free": true` means the Neural Engine is free for other work. `"phase": "running"` means no pause is active.

#### `ck synapse admission status`

Shows typical wait times and how many requests are running or waiting for the engine's shared execution capacity. The processor's question and background threads have their own capacity. It also counts refused requests and background jobs since the engine started. The figures are advisory.

## Troubleshooting

### What `ck health` and `ck doctor` show

`ck health synapse` shows the engine's status. `ck doctor` checks that its program is installed and that it runs healthy. It also makes checks of its own for this module, which change nothing:

- **Programs.** Every worker program that belongs to this kind of computer is there. If one is missing, run `ck setup synapse`. The program for NVIDIA graphics cards is needed only if NVIDIA's driver is installed.
- **Graphics card.** A supported graphics card is there and its driver and libraries are found. A computer without a supported graphics card gets a note, not an error.
- **Store.** The store isn't newer than the installed program. If the store is or may be in use, `ck doctor` shows the note `store.in_use`. If it can't read the store safely for another reason, it shows the note `store.not_checked`. Those notes mean the store and model files were not checked. If the store is damaged, it shows the note `store.damaged`: the engine will replace the database the next time it starts. You don't need to do anything. If this happens again, check your disk.
- **Models.** The files of every installed model are there and have the right size. The complete check, `ck doctor --full`, also compares their checksums. If a file is missing or damaged, run `ck synapse models download <catalog-id>` again. A file that can't be read is reported separately: check that your user account may read it and that the disk works.

The engine also reports the problems below as findings.

**Health.** While the engine is running, it reports itself as healthy, with these details:

- how many models are loaded, and each loaded lane with its fingerprint and worker state;
- a fingerprint of the computer's hardware and operating system, and when and why it last changed. For example, `os_build` means the operating system was updated, and the models will re-run their self-checks.

While the engine is still starting, or waiting for its settings, it reports healthy without details, and requests to it are refused with `module_warming`. Wait a moment and try again.

If the engine can't start, it reports itself as failing and says why in one sentence, for example "The Local AI Engine can't start because the disk is full. It tries again by itself." See [`start_failed`](#start_failed).

**Findings.** The engine reports these problems. Checking them never loads a model or changes anything.

- `catalog_self_check_failed` (warning). One or more installed models failed their self-check on this computer, so they will not serve. The finding names the affected lanes. A failed check does not run again by itself until something it depends on changes, such as an operating-system update or a new graphics driver. To retry it, remove the model and download it again: `ck synapse models remove <catalog-id>`, then `ck synapse models download <catalog-id>`. If it fails again, use another backend of the same model.
- `worker_quarantined` (warning). A lane's worker process, for text or for speech, crashed or stopped responding twice in a row, so the lane is resting for a 10-minute cool-down. The finding names the affected lanes. The cool-down lifts by itself; restarting the engine also clears it. If it keeps coming back, check the graphics card driver and the engine's logs.
- `store_replaced` (warning). The engine's database was damaged and has been replaced. Downloaded models were found again; unfinished jobs are gone. The warning goes away when the damaged copy is deleted after seven days. You don't need to do anything. If this happens again, check your disk.

### Common problems

#### `start_failed`

The engine can't start, and the message says why. `ck health synapse` shows the same sentence. Remove the cause, for example by freeing disk space. You don't need to restart anything: the engine tries again every 30 seconds until it works, and your settings stay as they are.

If the message says that a newer version has already changed the engine's data, trying again doesn't help. Run `ck upgrade`.

#### `model_not_installed`

The model is not downloaded for the backend that was asked for. Download it with `ck synapse models download <catalog-id>`. Asking to use a model never starts a download.

#### `backend_unavailable`

This computer has no supported graphics card for the model, or the backend that was asked for cannot run here. Run `ck-synapse --check-backend` to see the reason for each backend (see [Commands](#commands)). For search by meaning without a usable card, install Bekko and use its processor lane. A request pinned to another backend does not switch. On Linux and Windows, installing or updating the NVIDIA or Vulkan driver may help. You don't have to restart the engine for that: while a backend can't be used, the engine checks it again when something asks for a model, at most once a minute after a check that failed and every 10 minutes after a clear refusal. Some models do not exist on every backend; see [Features](#features).

#### `model_loading` or `shape_compiling`

The model is still loading and running its self-check (`model_loading`), or the Neural Engine is compiling a new input size (`shape_compiling`). Both are temporary. Wait for the time the reply suggests and try again. A first compile on the Neural Engine can take from seconds to minutes; it carries on even after the request gives up.

#### `on_battery`

The laptop runs on battery, and the work can wait, for example the first index of old texts. It goes on by itself after the laptop is plugged in. To have it done on battery, too, turn off [Pause background work on battery](#pause_on_battery).

#### `lane_paused`

Someone paused the Neural Engine with `ck synapse lanes pause`. The reply says when the pause ends. Wait for it, or end it early with `ck synapse lanes resume`. Models on the graphics card are not affected.

#### `engine_crashed`

A model failed while loading or running, or the graphics card had too little free memory to load it. Retry after a short wait; closing other programs that use the graphics card can help. If its worker fails twice in a row, the lane goes into a 10-minute cool-down: requests are refused with `engine_crashed` and the time left, and the cool-down lifts by itself. Restarting the engine clears it at once. The engine never switches the request to another backend.

#### `sequence_too_long`

A text is longer than the model's 8,192-token limit. The engine refuses it rather than cutting it short. Split or shorten the text and send it again.

#### `input_too_large` (speech)

The recording is longer than 10 minutes or the file is larger than 256 MiB. Split the recording and send the pieces separately.

#### `language_not_supported` (speech)

Qwen3-ASR recognized a language that this model was not tested for. The failure gives the language code in `detail.language`. Choose a model that lists that language.

#### `queue_full` (speech)

Too many recordings are waiting, or the storage for recordings is full. Wait for the time the reply suggests and try again.

#### `upload_gone` or `unknown_object` (speech)

The recording is no longer stored. Its upload stopped for an hour, the engine restarted during the upload, its time was over, or a newer recording needed the space. Send the recording again.

#### `store_failure` (speech)

The transcript could not be saved, most likely because the disk is full, or its file is missing or damaged. Free some disk space if needed, and send the recording again.

#### Download failures

- `download_failed`: the network failed, the server returned an error, or the disk is full. The message names the file and the cause. The engine has already tried again several times by then. Fix the cause and run the download again; it continues where it stopped, and everything that already arrived is reused. What nobody asks for again is deleted after seven days. If the message says that this computer doesn't trust the certificate, ask whoever runs the network, or the maker of the antivirus program, to put their certificate on this computer's list. If a browser on the same computer reaches the internet through a proxy, see [Install a model](#install-a-model).
- `artifact_invalid`: a file did not match its pinned checksum. The bad file is deleted. Run the download again to replace it.

`download_failed` with "the disk is full" can also appear when you use a model for the first time, because the engine then prepares a converted copy of it. Free some disk space and try again.

#### After an operating-system or driver update

Each installed model re-runs its self-check after an operating-system update. On Linux and Windows, the models that run on CUDA and Vulkan also do so after a graphics driver update. Models that passed before are checked again when the engine starts; the others are checked on their next load. Requests may take longer, or answer `model_loading`, until that check finishes. Nothing needs to be downloaded again.
