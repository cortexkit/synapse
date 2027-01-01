use tract_onnx::tract_core::ops::nn::grid_sample::{GridSample, InterpolationMode, PaddingMode};
use tract_onnx::tract_hir::internal::*;

/// Sample a feature map with bilinear interpolation and zero padding.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sample2d;

impl Op for Sample2d {
    fn name(&self) -> StaticName {
        "Sample2d".into()
    }
    op_as_typed_op!();
}

impl EvalOp for Sample2d {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (map, grid) = args_2!(inputs);
        let &[n, channels, height, width] = map.shape() else {
            bail!("layout feature map rank")
        };
        let &[batches, rows, columns, 2] = grid.shape() else {
            bail!("layout sampling grid shape")
        };
        ensure!(
            batches == n && height > 0 && width > 0,
            "layout sampling dimensions"
        );
        let mut output = Tensor::zero::<f32>(&[n, channels, rows, columns])?;
        {
            let m = map.try_as_plain_ram()?;
            let m = m.as_slice::<f32>()?;
            let g = grid.try_as_plain_ram()?;
            let g = g.as_slice::<f32>()?;
            let mut o = output.try_as_plain_ram_mut()?;
            let o = o.as_slice_mut::<f32>()?;
            let points = rows * columns;
            for batch in 0..n {
                let g = &g[batch * points * 2..][..points * 2];
                // Every channel samples the same grid. Find the neighbors and
                // weights once per point, not once per channel.
                let corners: Vec<[(usize, f32); 4]> = g
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| {
                        let x = ((p[0] + 1.0) * width as f32 - 1.0) / 2.0;
                        let y = ((p[1] + 1.0) * height as f32 - 1.0) / 2.0;
                        let (x0, y0) = (x.floor(), y.floor());
                        let (dx, dy) = (x - x0, y - y0);
                        let at = |x: f32, y: f32, weight: f32| {
                            if x >= 0.0 && y >= 0.0 && x < width as f32 && y < height as f32 {
                                (y as usize * width + x as usize, weight)
                            } else {
                                (0, 0.0)
                            }
                        };
                        [
                            at(x0, y0, (1.0 - dx) * (1.0 - dy)),
                            at(x0 + 1.0, y0, dx * (1.0 - dy)),
                            at(x0, y0 + 1.0, (1.0 - dx) * dy),
                            at(x0 + 1.0, y0 + 1.0, dx * dy),
                        ]
                    })
                    .collect();
                for channel in 0..channels {
                    let plane =
                        &m[(batch * channels + channel) * height * width..][..height * width];
                    let out = &mut o[(batch * channels + channel) * points..][..points];
                    for (out, corners) in out.iter_mut().zip(&corners) {
                        *out = corners.iter().map(|&(at, weight)| plane[at] * weight).sum();
                    }
                }
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for Sample2d {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let (m, g) = (&inputs[0].shape, &inputs[1].shape);
        Ok(tvec!(f32::fact([
            m[0].clone(),
            m[1].clone(),
            g[1].clone(),
            g[2].clone()
        ])))
    }
}

pub(super) fn replace(model: &mut TypedModel) -> TractResult<()> {
    let mut replaced = 0;
    for node in &mut model.nodes {
        if let Some(op) = node.op_as::<GridSample>() {
            ensure!(
                matches!(op.mode, InterpolationMode::Bilinear)
                    && matches!(op.padding_mode, PaddingMode::Zeros)
                    && !op.align_corners,
                "layout GridSample must use bilinear and zero padding without align_corners"
            );
            node.op = Box::new(Sample2d);
            replaced += 1;
        }
    }
    ensure!(
        replaced == 18,
        "expected 18 layout GridSample nodes, found {replaced}"
    );
    Ok(())
}
