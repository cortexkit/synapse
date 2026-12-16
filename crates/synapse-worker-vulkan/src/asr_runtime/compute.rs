use std::sync::Arc;

use anyhow::{ensure, Result};

use super::super::{compute_pipeline, vk, Device};
use super::memory::Memory;

const MAX_DISPATCHES: usize = 96;
const BINDINGS: usize = 7;
const NAMES: [&str; 5] = ["asr_linear", "asr_ops", "asr_norm", "asr_scores", "asr_mix"];

#[repr(usize)]
#[derive(Clone, Copy)]
enum Shader {
    Linear,
    Ops,
    Norm,
    Scores,
    Mix,
}

type Buffer<'a> = (&'a Memory, &'a str);

#[derive(Default, Clone, Copy)]
pub(super) struct Params {
    pub op: u32,
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub src: u32,
    pub dst: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

impl Params {
    pub fn encoder_f32(mut self) -> Self {
        // Keep this bit in sync with ENCODER_F32 in asr_common.glsl.
        self.op |= 1 << 8;
        self
    }

    pub fn f32_input(mut self) -> Self {
        self.op |= 16;
        self
    }

    fn bytes(self) -> [u8; 64] {
        let Self {
            op,
            rows,
            cols,
            inner,
            src,
            dst,
            a,
            b,
            c,
        } = self;
        let mut bytes = [0; 64];
        for (i, word) in [op, rows, cols, inner, src, dst, a, b, c]
            .into_iter()
            .enumerate()
        {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
        }
        bytes
    }
}

struct Dispatch {
    shader: Shader,
    buffers: [vk::DescriptorBufferInfo; BINDINGS],
    params: Params,
    groups: [u32; 3],
}

pub(super) struct Compute {
    device: Arc<Device>,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    pipelines: [vk::Pipeline; NAMES.len()],
    pending: Vec<Dispatch>,
}

impl Compute {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        let mut this = Self {
            device,
            layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pool: vk::DescriptorPool::null(),
            pipelines: [vk::Pipeline::null(); NAMES.len()],
            pending: Vec::with_capacity(MAX_DISPATCHES),
        };
        let raw = &this.device.raw;
        let bindings: [_; BINDINGS] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        this.layout = unsafe {
            raw.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;
        this.pipeline_layout = unsafe {
            raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[this.layout])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .size(64)]),
                None,
            )
        }?;
        this.pool = unsafe {
            raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_DISPATCHES as u32)
                    .pool_sizes(&[vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count((MAX_DISPATCHES * BINDINGS) as u32)]),
                None,
            )
        }?;
        for (name, pipeline) in NAMES.into_iter().zip(&mut this.pipelines) {
            *pipeline = compute_pipeline(raw, this.pipeline_layout, name)?;
        }
        Ok(this)
    }

    fn push(
        &mut self,
        shader: Shader,
        params: Params,
        groups: [u32; 3],
        buffers: &[Buffer<'_>],
    ) -> Result<()> {
        ensure!(
            groups.into_iter().all(|n| (1..=65535).contains(&n)),
            "invalid ASR dispatch size"
        );
        let mut views = [buffers[0].0.descriptor(buffers[0].1)?; BINDINGS];
        for (slot, (mem, name)) in views.iter_mut().zip(buffers) {
            *slot = mem.descriptor(name)?;
        }
        self.pending.push(Dispatch {
            shader,
            params,
            groups,
            buffers: views,
        });
        if self.pending.len() == MAX_DISPATCHES {
            self.flush()?;
        }
        Ok(())
    }

    pub fn half_linear(
        &mut self,
        mut p: Params,
        input: Buffer<'_>,
        weight: Buffer<'_>,
        output: Buffer<'_>,
        bias: Option<Buffer<'_>>,
        gelu: bool,
    ) -> Result<()> {
        p.op |= u32::from(bias.is_some()) * 2 + u32::from(gelu) * 4;
        self.push(
            Shader::Linear,
            p,
            [p.cols.div_ceil(16), p.rows.div_ceil(16), 1],
            &[
                input,
                weight,
                output,
                input,
                bias.unwrap_or(input),
                output,
                input,
            ],
        )
    }

    pub fn q8_linear(
        &mut self,
        mut p: Params,
        input: Buffer<'_>,
        weight: Buffer<'_>,
        output: Buffer<'_>,
        logits: bool,
    ) -> Result<()> {
        p.op |= 1 + u32::from(logits) * 8;
        let groups = if p.rows == 1 {
            [p.cols.div_ceil(4), 1, 1]
        } else {
            [p.cols.div_ceil(16), p.rows.div_ceil(16), 1]
        };
        self.push(
            Shader::Linear,
            p,
            groups,
            &[input, input, output, weight, input, output, input],
        )
    }

    pub fn ops(
        &mut self,
        p: Params,
        input: Buffer<'_>,
        other: Buffer<'_>,
        output: Buffer<'_>,
        ids: Buffer<'_>,
    ) -> Result<()> {
        let groups = (p.rows * p.cols).div_ceil(128);
        self.push(
            Shader::Ops,
            p,
            [groups.min(32768), groups.div_ceil(32768), 1],
            &[input, other, output, ids, output, input, other],
        )
    }

    pub fn insert_encoder_span(
        &mut self,
        mut p: Params,
        input: Buffer<'_>,
        output: Buffer<'_>,
    ) -> Result<()> {
        p.op = 8;
        self.ops(p, input, output, output, output)
    }

    pub fn norm(
        &mut self,
        p: Params,
        input: Buffer<'_>,
        weight: Buffer<'_>,
        output: Buffer<'_>,
        bias: Buffer<'_>,
    ) -> Result<()> {
        self.push(
            Shader::Norm,
            p,
            [p.rows, 1, 1],
            &[input, weight, output, bias, output, input],
        )
    }

    pub fn attention(
        &mut self,
        p: Params,
        q: Buffer<'_>,
        k: Buffer<'_>,
        v: Buffer<'_>,
        score: Buffer<'_>,
        out: Buffer<'_>,
    ) -> Result<()> {
        self.push(
            Shader::Scores,
            p,
            [p.cols.div_ceil(8), p.rows.div_ceil(8), p.a],
            &[q, k, score, q, k],
        )?;
        self.push(Shader::Mix, p, [p.rows, p.a, 1], &[score, v, out, out, v])
    }

    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let device = &self.device;
        let raw = &device.raw;
        unsafe { raw.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty()) }?;
        let layouts = vec![self.layout; self.pending.len()];
        let sets = unsafe {
            raw.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
        }?;
        for (dispatch, &set) in self.pending.iter().zip(&sets) {
            let writes: [_; BINDINGS] = std::array::from_fn(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&dispatch.buffers[i]))
            });
            unsafe { raw.update_descriptor_sets(&writes, &[]) };
        }
        let result = device.submit(|command| unsafe {
            for (index, (dispatch, &set)) in self.pending.iter().zip(&sets).enumerate() {
                let (stage, access) = if index == 0 {
                    (
                        vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE,
                    )
                } else {
                    (
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                    )
                };
                raw.cmd_pipeline_barrier(
                    command,
                    stage,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(access)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )],
                    &[],
                    &[],
                );
                raw.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines[dispatch.shader as usize],
                );
                raw.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                raw.cmd_push_constants(
                    command,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &dispatch.params.bytes(),
                );
                let [x, y, z] = dispatch.groups;
                raw.cmd_dispatch(command, x, y, z);
            }
            raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        });
        self.pending.clear();
        result
    }
}

impl Drop for Compute {
    fn drop(&mut self) {
        if self.device.retirement_unknown() {
            return;
        }
        unsafe {
            for &pipeline in &self.pipelines {
                self.device.raw.destroy_pipeline(pipeline, None);
            }
            self.device
                .raw
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.raw.destroy_descriptor_pool(self.pool, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.layout, None);
        }
    }
}
