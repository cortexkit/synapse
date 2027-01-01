use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use llama_cpp_2::{
    llama_batch::LlamaBatch,
    model::LlamaModel,
    mtmd::{mtmd_default_marker, MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText},
    sampling::LlamaSampler,
};
use minijinja::{context, Environment};
use synapse_core::{
    checked_files::CheckedFiles,
    worker_framing_sync::{write_json_frame, ProgressWriter},
    PageFinish, WorkerProgressPhase, WorkerRequest, WorkerResponse, ERR_DEADLINE_EXCEEDED,
    ERR_PAGE_IMAGE_PIXELS, ERR_PAGE_IMAGE_UNREADABLE, LOAD_PROJECTOR_DIGEST, LOAD_PROJECTOR_PATH,
};

use super::{
    decode_token_piece_bytes, new_context, page_image, page_repeat, verify_digest, LoadedRuntime,
    WorkerRuntimeConfig, WorkerState,
};

pub(super) fn verify_projector<'a>(
    values: &'a BTreeMap<String, String>,
    checked: &CheckedFiles,
) -> Result<Option<&'a str>> {
    match (
        values.get(LOAD_PROJECTOR_PATH),
        values.get(LOAD_PROJECTOR_DIGEST),
    ) {
        (None, None) => Ok(None),
        (Some(path), Some(digest)) => {
            ensure!(
                !digest.trim().is_empty(),
                "projector digest must be nonempty"
            );
            verify_digest(Path::new(path), digest, checked).context("verify projector digest")?;
            Ok(Some(path))
        }
        _ => bail!("projector path and digest must be supplied together"),
    }
}

pub(super) fn load_projector(
    path: &str,
    model: &LlamaModel,
    config: &WorkerRuntimeConfig,
) -> Result<MtmdContext> {
    let params = MtmdContextParams {
        use_gpu: config.gpu_layers > 0,
        print_timings: false,
        n_threads: i32::try_from(config.threads).context("threads do not fit in i32")?,
        ..Default::default()
    };
    let projector =
        MtmdContext::init_from_file(path, model, &params).context("initialize vision projector")?;
    ensure!(
        projector.support_vision(),
        "projector does not support vision"
    );
    Ok(projector)
}

pub(super) fn respond(
    stream: &mut impl Write,
    max_frame: u32,
    state: &WorkerState,
    request: WorkerRequest,
    raw: &[u8],
) -> Result<()> {
    let started = Instant::now();
    let WorkerRequest::ReadPage {
        req_id,
        model_ref,
        prompt,
        max_tokens,
        repeat_guard,
        stop_after_ms,
    } = request
    else {
        unreachable!("page reader only handles READ_PAGE");
    };
    let rgb = match page_image::decode(raw) {
        Ok(image) => image,
        Err(error) => {
            let (code, msg) = match error {
                page_image::DecodeError::Unreadable => {
                    (ERR_PAGE_IMAGE_UNREADABLE, "unreadable image".into())
                }
                page_image::DecodeError::TooManyPixels(pixels) => {
                    (ERR_PAGE_IMAGE_PIXELS, pixels.to_string())
                }
            };
            return Ok(write_json_frame(
                stream,
                &WorkerResponse::error(Some(req_id), code, msg),
                max_frame,
            )?);
        }
    };
    let mut writer = ProgressWriter::new(stream, &req_id, max_frame);
    let page = state
        .models
        .get(&model_ref)
        .context("unknown model_ref")
        .and_then(|runtime| {
            read(
                runtime,
                &prompt,
                max_tokens,
                repeat_guard,
                rgb,
                || check_deadline(started.elapsed(), stop_after_ms),
                || {
                    writer.completed(WorkerProgressPhase::Inference)?;
                    Ok(())
                },
            )
        });
    ensure!(!writer.failed(), "progress stream write failed");
    let response = match page {
        Ok(Page {
            text,
            finish,
            width,
            height,
            n_gen,
        }) => WorkerResponse::PageText {
            req_id,
            text,
            finish,
            width,
            height,
            n_gen,
        },
        Err(error) if error.is::<PageDeadlineExceeded>() => {
            WorkerResponse::error(Some(req_id), ERR_DEADLINE_EXCEEDED, error.to_string())
        }
        Err(error) => WorkerResponse::error(Some(req_id), "inference_failed", error.to_string()),
    };
    Ok(write_json_frame(stream, &response, max_frame)?)
}

#[derive(Debug)]
struct PageDeadlineExceeded;

impl std::fmt::Display for PageDeadlineExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("page reading deadline expired")
    }
}

impl std::error::Error for PageDeadlineExceeded {}

fn check_deadline(elapsed: Duration, stop_after_ms: Option<u64>) -> Result<()> {
    if stop_after_ms.is_some_and(|ms| elapsed >= Duration::from_millis(ms)) {
        return Err(PageDeadlineExceeded.into());
    }
    Ok(())
}

struct Page {
    text: String,
    finish: PageFinish,
    width: u32,
    height: u32,
    n_gen: u32,
}

fn chat_prompt(model: &LlamaModel, instruction: &str) -> Result<String> {
    let template = model.meta_val_str("tokenizer.chat_template")?;
    let marker = mtmd_default_marker();
    // The projector expands the marker into embeddings and adds its own image
    // delimiters. Pass the marker as text so the template doesn't duplicate them.
    let content = context! { type => "text", text => format!("{marker}{instruction}") };
    let message = context! { role => "user", content => [content] };
    let env = Environment::new();
    let rendered = env.render_str(&template, context! {
        messages => [message], add_generation_prompt => true,
        bos_token => String::from_utf8_lossy(&decode_token_piece_bytes(model, model.token_bos(), true)?),
        eos_token => String::from_utf8_lossy(&decode_token_piece_bytes(model, model.token_eos(), true)?),
    })?;
    ensure!(
        rendered.matches(marker).count() == 1,
        "chat template must render a single media marker"
    );
    Ok(rendered)
}

fn read(
    runtime: &LoadedRuntime,
    instruction: &str,
    max_tokens: u32,
    repeat_guard: bool,
    rgb: image::RgbImage,
    check_deadline: impl Fn() -> Result<()>,
    mut progress: impl FnMut() -> Result<()>,
) -> Result<Page> {
    check_deadline()?;
    ensure!(
        max_tokens > 0 && max_tokens <= runtime.config.max_generate_tokens,
        "invalid page output limit"
    );
    let projector = runtime
        .projector
        .as_ref()
        .context("page model has no projector")?;
    let (width, height) = rgb.dimensions();
    if page_image::is_blank(&rgb) {
        return Ok(Page {
            text: String::new(),
            finish: PageFinish::Complete,
            width,
            height,
            n_gen: 0,
        });
    }
    let bitmap = MtmdBitmap::from_image_data(width, height, rgb.as_raw())?;
    drop(rgb);
    // The picture tokens and their positions exist only in the worker. Use
    // the model's GGUF tokenizer for the templated text in the same pass.
    let chunks = projector.tokenize(
        MtmdInputText {
            text: chat_prompt(&runtime.model, instruction)?,
            add_special: true,
            parse_special: true,
        },
        &[&bitmap],
    )?;
    drop(bitmap);
    let capacity = chunks
        .total_tokens()
        .checked_add(max_tokens as usize)
        .context("page context overflow")?;
    ensure!(
        capacity <= runtime.model.n_ctx_train() as usize,
        "page exceeds model context"
    );
    let mut context = new_context(runtime, capacity)?;
    let batch_size =
        i32::try_from(runtime.config.batch_size).context("page batch size overflow")?;
    check_deadline()?;
    let mut position = chunks.eval_chunks(projector, &context, 0, 0, batch_size, true)?;
    drop(chunks);
    progress()?;

    let mut sampler = LlamaSampler::greedy();
    let mut page = Page {
        text: String::new(),
        finish: PageFinish::Limit,
        width,
        height,
        n_gen: 0,
    };
    let mut pending = Vec::new();
    let mut batch = LlamaBatch::new(1, 1);
    for i in 0..max_tokens {
        check_deadline()?;
        let token = sampler.sample(&context, -1);
        if runtime.model.is_eog_token(token) {
            page.finish = PageFinish::Complete;
            break;
        }
        sampler.accept(token);
        // The table dialect uses special tokens for structural markers.
        pending.extend(decode_token_piece_bytes(&runtime.model, token, true)?);
        append_text(&mut page.text, &mut pending)?;
        page.n_gen += 1;
        check_deadline()?;
        progress()?;
        if let Some(cut) = (repeat_guard && pending.is_empty())
            .then(|| page_repeat::repeated_tail(&page.text))
            .flatten()
        {
            page.text.truncate(cut);
            page.finish = PageFinish::Repeated;
            break;
        }
        if i + 1 < max_tokens {
            batch.clear();
            batch.add(token, position, &[0], true)?;
            position += 1;
            context.decode(&mut batch)?;
        }
    }
    page.text.push_str(&String::from_utf8_lossy(&pending));
    Ok(page)
}

fn append_text(text: &mut String, pending: &mut Vec<u8>) -> Result<()> {
    let mut consumed = 0;
    loop {
        let remaining = &pending[consumed..];
        match std::str::from_utf8(remaining) {
            Ok(piece) => {
                text.push_str(piece);
                pending.clear();
                return Ok(());
            }
            Err(error) => {
                let valid = error.valid_up_to();
                text.push_str(std::str::from_utf8(&remaining[..valid])?);
                consumed += valid;
                // A word piece may end mid-character. Keep just those bytes
                // for the next piece rather than replacing them.
                let Some(invalid) = error.error_len() else {
                    pending.drain(..consumed);
                    return Ok(());
                };
                text.push('\u{fffd}');
                consumed += invalid;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_deadline_stops_at_the_budget() {
        assert!(check_deadline(Duration::MAX, None).is_ok());
        assert!(check_deadline(Duration::from_micros(4_999), Some(5)).is_ok());
        for (elapsed, limit) in [(0, 0), (5, 5), (6, 5)] {
            assert!(check_deadline(Duration::from_millis(elapsed), Some(limit))
                .unwrap_err()
                .is::<PageDeadlineExceeded>());
        }
    }
}
