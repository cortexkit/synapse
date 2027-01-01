use std::{io::Write, path::Path, sync::Arc, time::Instant};

use anyhow::{ensure, Context, Result};
use image::{imageops::FilterType, RgbImage};
use synapse_core::{
    worker_framing_sync::{write_json_frame, ProgressWriter},
    PageBlock, WorkerProgressPhase, WorkerRequest, WorkerResponse, ERR_DEADLINE_EXCEEDED,
};
use tract_linalg::multithread::Executor;
use tract_onnx::{
    prelude::*,
    tract_core::{plan::SimplePlan, runtime::RunOptions},
};

use super::page_image::{self, check_deadline, PageDeadlineExceeded};

mod blocks;
mod order;
mod sample;
#[cfg(test)]
mod tests;

const SIDE: usize = 800;

pub(super) struct Model {
    plan: Arc<SimplePlan<TypedFact, Box<dyn TypedOp>>>,
}

impl Model {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let mut model = tract_onnx::onnx()
            .model_for_path(path)
            .context("read layout ONNX")?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 2)))?
            .with_input_fact(
                1,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, SIDE, SIDE)),
            )?
            .with_input_fact(2, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 2)))?
            .into_optimized()
            .context("optimize layout ONNX")?;
        sample::replace(&mut model)?;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // A pool of tract's own would start threads that skip `thread_guard`.
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads((cores / 2).clamp(1, 4))
            .thread_name(|n| format!("page-layout-{n}"))
            .start_handler(|_| synapse_core::thread_guard::protect_current_thread_or_abort())
            .build()
            .context("start the layout threads")?;
        let options = RunOptions {
            executor: Some(Executor::MultiThread(Arc::new(threads))),
            ..RunOptions::default()
        };
        Ok(Self {
            plan: SimplePlan::new_with_options(model, &options)?,
        })
    }

    fn infer(
        &self,
        rgb: &RgbImage,
        before_run: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<PageBlock>> {
        let (width, height) = rgb.dimensions();
        let scaled = image::imageops::resize(rgb, SIDE as u32, SIDE as u32, FilterType::CatmullRom);
        let mut bgr = vec![0.0f32; SIDE * SIDE * 3];
        for (i, pixel) in scaled.pixels().enumerate() {
            for channel in 0..3 {
                bgr[channel * SIDE * SIDE + i] = f32::from(pixel[2 - channel]) / 255.0;
            }
        }
        let inputs = tvec!(
            Tensor::from_shape(&[1, 2], &[SIDE as f32, SIDE as f32])?.into_tvalue(),
            Tensor::from_shape(&[1, 3, SIDE, SIDE], &bgr)?.into_tvalue(),
            Tensor::from_shape(
                &[1, 2],
                &[SIDE as f32 / height as f32, SIDE as f32 / width as f32]
            )?
            .into_tvalue(),
        );
        before_run()?;
        let output = self.plan.run(inputs).context("run page layout")?;
        ensure!(output.len() == 6, "layout model must return six outputs");
        let detection_data = output[0].try_as_plain_ram()?;
        let (rows, extra) = detection_data
            .as_slice::<f32>()?
            .as_chunks::<{ blocks::ROW_WIDTH }>();
        ensure!(
            rows.len() == blocks::ROWS && extra.is_empty(),
            "layout detection shape"
        );
        let count = output[1].cast_to::<i64>()?;
        let count = count.try_as_plain_ram()?;
        let &[count] = count.as_slice::<i64>()? else {
            anyhow::bail!("layout detection count shape");
        };
        let count = usize::try_from(count).context("negative layout detection count")?;
        let rows = rows
            .get(..count)
            .context("layout detection count out of bounds")?;
        let queries = output[2].cast_to::<i64>()?;
        let queries = queries.try_as_plain_ram()?;
        let relative = output[3].try_as_plain_ram()?;
        let successor = output[4].try_as_plain_ram()?;
        blocks::project(
            rows,
            queries.as_slice::<i64>()?,
            relative.as_slice::<f32>()?,
            successor.as_slice::<f32>()?,
            width,
            height,
        )
    }
}

pub(super) fn respond(
    stream: &mut impl Write,
    max_frame: u32,
    loaded: Option<&(String, Model)>,
    request: WorkerRequest,
    raw: &[u8],
) -> Result<()> {
    let started = Instant::now();
    let WorkerRequest::PageLayout {
        req_id,
        model_ref,
        stop_after_ms,
    } = request
    else {
        unreachable!("page layout only handles PAGE_LAYOUT");
    };
    let rgb = match page_image::decode(raw) {
        Ok(rgb) => rgb,
        Err(error) => {
            return Ok(write_json_frame(
                stream,
                &error.response(req_id),
                max_frame,
            )?)
        }
    };
    let (width, height) = rgb.dimensions();
    let mut writer = ProgressWriter::new(stream, &req_id, max_frame);
    let result = (|| -> Result<Vec<PageBlock>> {
        check_deadline(started.elapsed(), stop_after_ms)?;
        let (_, model) = loaded
            .filter(|(reference, _)| *reference == model_ref)
            .context("unknown model_ref")?;
        if page_image::is_blank(&rgb) {
            return Ok(Vec::new());
        }
        writer.completed(WorkerProgressPhase::Inference)?;
        let blocks = model.infer(&rgb, || {
            check_deadline(started.elapsed(), stop_after_ms)?;
            writer.completed(WorkerProgressPhase::Inference)?;
            Ok(())
        })?;
        check_deadline(started.elapsed(), stop_after_ms)?;
        Ok(blocks)
    })();
    ensure!(!writer.failed(), "progress stream write failed");
    let response = match result {
        Ok(blocks) => WorkerResponse::PageBlocks {
            req_id,
            blocks,
            width,
            height,
        },
        Err(error) if error.is::<PageDeadlineExceeded>() => {
            WorkerResponse::error(Some(req_id), ERR_DEADLINE_EXCEEDED, error.to_string())
        }
        Err(error) => WorkerResponse::error(Some(req_id), "inference_failed", error.to_string()),
    };
    Ok(write_json_frame(stream, &response, max_frame)?)
}
