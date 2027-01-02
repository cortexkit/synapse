use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{ensure, Result};

use super::super::{compute_pipeline, specialized_pipeline, upload::HostBuffer, vk, Device};
use super::{
    decoder::{HEAD, HEADS, KV_HEADS, SPLIT_KEYS},
    memory::Memory,
    pace::Pace,
};

/// Enough for all layers and the vocabulary projection of one decoded token.
const MAX_DISPATCHES: usize = 512;
const BINDINGS: usize = 7;
const LANES: [u32; 8] = [8, 16, 32, 32, 16, 64, 8, 64];
fn knob(name: &str) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}
const NAMES: [&str; 12] = [
    "asr_linear",
    "asr_linear_cooperative",
    "asr_ops",
    "asr_norm",
    "asr_scores",
    "asr_mix",
    "asr_q8_vector",
    "asr_q8_matrix",
    "asr_q8_cooperative",
    "asr_attention_split",
    "asr_attention_combine",
    "asr_top_two",
];
/// Logits that one workgroup of asr_top_two.comp reduces.
pub(super) const TOP_TWO_GROUP: u32 = 1024;

#[repr(usize)]
#[derive(Clone, Copy)]
enum Shader {
    Linear,
    /// This and `Q8Cooperative` only if the device has matrix units; otherwise
    /// their pipelines are null.
    LinearCooperative,
    Ops,
    Norm,
    Scores,
    Mix,
    Q8Vector,
    Q8Matrix,
    Q8Cooperative,
    AttentionSplit,
    AttentionCombine,
    TopTwo,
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
    pub alongside: bool,
}

impl Params {
    /// Lets the GPU run this dispatch at the same time as the previous one. The
    /// two must not touch each other's outputs. In a series, that holds for each
    /// marked dispatch and all others back to the last unmarked one, inclusive.
    pub fn alongside(mut self) -> Self {
        self.alongside = true;
        self
    }

    pub fn encoder_f32(mut self) -> Self {
        // Keep this bit in sync with ENCODER_F32 in asr_common.glsl.
        self.op |= 1 << 8;
        self
    }

    pub fn f32_input(mut self) -> Self {
        // Keep this bit in sync with F32_INPUT in asr_q8.glsl.
        self.op |= 1;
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
            alongside: _,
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

/// One subgroup of the cooperative kernels calculates 32 rows and 64 columns.
fn cooperative_groups(p: Params) -> [u32; 3] {
    [p.rows.div_ceil(32) * p.cols.div_ceil(64), 1, 1]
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
    pending_work: u64,
    /// Where `flush_and_read` copies to if the host can't map the source.
    readback: Option<HostBuffer>,
    pace: Pace,
    phase: Phase,
}

/// What the GPU was asked to do since the phase started, for the worker's log.
struct Phase {
    started: Instant,
    submissions: usize,
    dispatches: usize,
    waited: Duration,
    longest: Duration,
}

impl Phase {
    fn start() -> Self {
        Self {
            started: Instant::now(),
            submissions: 0,
            dispatches: 0,
            waited: Duration::ZERO,
            longest: Duration::ZERO,
        }
    }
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
            pending_work: 0,
            readback: None,
            pace: Pace::default(),
            phase: Phase::start(),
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
            let name = match name {
                "asr_q8_vector" => format!("asr_v{}", knob("SYNAPSE_X_V")),
                "asr_q8_cooperative" => format!("asr_c{}", knob("SYNAPSE_X_C").min(3)),
                "asr_linear_cooperative" => format!("asr_e{}", knob("SYNAPSE_X_E").min(1)),
                name => name.to_owned(),
            };
            *pipeline = if !name.starts_with("asr_c") && !name.starts_with("asr_e") {
                compute_pipeline(raw, this.pipeline_layout, &name)?
            } else if let Some(subgroups) = this.device.cooperative_subgroups() {
                specialized_pipeline(raw, this.pipeline_layout, &name, &[subgroups])?
            } else {
                eprintln!("qwen3-asr-vulkan trial: no matrix units");
                continue;
            };
        }
        Ok(this)
    }

    pub fn start_phase(&mut self) {
        self.phase = Phase::start();
    }

    /// Logs a finished phase and starts the next one. The gap between `wall_ms`
    /// and `gpu_wait_ms` is time in which the GPU had none of our dispatches.
    pub fn finish_phase(&mut self, name: &str, positions: usize) {
        let ms = |time: Duration| time.as_secs_f64() * 1000.0;
        let done = std::mem::replace(&mut self.phase, Phase::start());
        eprintln!(
            "qwen3-asr-vulkan timing phase={name} positions={positions} wall_ms={:.1} \
             gpu_wait_ms={:.1} submissions={} dispatches={} longest_submission_ms={:.1}",
            ms(done.started.elapsed()),
            ms(done.waited),
            done.submissions,
            done.dispatches,
            ms(done.longest),
        );
    }

    /// `work` is the approximate number of multiply-adds.
    fn push(
        &mut self,
        shader: Shader,
        work: u64,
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
        if self.pending.len() == MAX_DISPATCHES || !self.pace.fits(self.pending_work, work) {
            self.flush()?;
        }
        self.pending.push(Dispatch {
            shader,
            params,
            groups,
            buffers: views,
        });
        self.pending_work += work;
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
        let cooperative = self.device.cooperative.is_some()
            && knob("SYNAPSE_X_E") < 9
            && p.inner.is_multiple_of(32)
            && p.cols.is_multiple_of(16);
        let (shader, groups) = if cooperative {
            (Shader::LinearCooperative, {
                let (r, c) = [(32, 64), (64, 64)][knob("SYNAPSE_X_E")];
                [p.rows.div_ceil(r) * p.cols.div_ceil(c), 1, 1]
            })
        } else {
            let groups = [p.cols.div_ceil(16), p.rows.div_ceil(16), 1];
            (Shader::Linear, groups)
        };
        self.push(
            shader,
            product(p.rows * p.cols, p.inner),
            p,
            groups,
            &[input, weight, output, bias.unwrap_or(input)],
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
        let (shader, groups) = if p.rows == 1 {
            // Keep this bit in sync with LOGITS in asr_q8.glsl.
            p.op |= u32::from(logits) * 2;
            (
                Shader::Q8Vector,
                [p.cols.div_ceil(128 / LANES[knob("SYNAPSE_X_V")]), 1, 1],
            )
        } else if self.device.cooperative.is_some() && !logits && knob("SYNAPSE_X_C") < 9 {
            (Shader::Q8Cooperative, {
                let (r, c) = [(32, 64), (64, 64), (32, 64), (64, 32)][knob("SYNAPSE_X_C")];
                [p.rows.div_ceil(r) * p.cols.div_ceil(c), 1, 1]
            })
        } else {
            ensure!(!logits, "ASR logits are computed for one row");
            // Workgroups next to each other in x share their weights, the
            // larger operand, through the GPU's cache.
            let groups = [p.rows.div_ceil(32), p.cols.div_ceil(32), 1];
            (Shader::Q8Matrix, groups)
        };
        self.push(
            shader,
            product(p.rows * p.cols, p.inner),
            p,
            groups,
            &[input, input, weight, output, output],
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
            product(p.rows * p.cols, 8),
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
            product(p.rows * p.cols, 8),
            p,
            [p.rows, 1, 1],
            &[input, weight, output, bias, output, input],
        )
    }

    pub fn encoder_attention(
        &mut self,
        p: Params,
        q: Buffer<'_>,
        k: Buffer<'_>,
        v: Buffer<'_>,
        score: Buffer<'_>,
        out: Buffer<'_>,
    ) -> Result<()> {
        let work = product(p.rows * p.a * p.inner, p.cols);
        self.push(
            Shader::Scores,
            work,
            p,
            [p.cols.div_ceil(8), p.rows.div_ceil(8), p.a],
            &[q, k, score],
        )?;
        self.push(Shader::Mix, work, p, [p.rows, p.a, 1], &[score, v, out])
    }

    /// Attention of `rows` queries, whose first position is `position`, to all
    /// cached positions up to and including their own. `first_row` is the first
    /// query's row in `q` and `out`.
    pub fn decoder_attention(
        &mut self,
        [first_row, rows, position]: [u32; 3],
        q: Buffer<'_>,
        [k, v]: [Buffer<'_>; 2],
        partials: Buffer<'_>,
        out: Buffer<'_>,
    ) -> Result<()> {
        let keys = position + rows;
        let splits = keys.div_ceil(SPLIT_KEYS);
        let p = Params {
            rows,
            cols: keys,
            src: first_row,
            c: position,
            ..Params::default()
        };
        self.push(
            Shader::AttentionSplit,
            // Every key is multiplied by the query and every value by its weight.
            product(rows * HEADS * HEAD * 2, keys),
            p,
            // One workgroup takes two rows.
            [rows.div_ceil(2), splits, KV_HEADS],
            &[q, k, v, partials],
        )?;
        self.push(
            Shader::AttentionCombine,
            product(rows * HEADS * HEAD, splits),
            p,
            [rows, HEADS, 1],
            &[partials, out],
        )
    }

    /// Writes the best token id, its logit, the second logit and a non-finite
    /// flag to `top`.
    pub fn top_two(
        &mut self,
        vocab: u32,
        logits: Buffer<'_>,
        candidates: Buffer<'_>,
        top: Buffer<'_>,
    ) -> Result<()> {
        let groups = vocab.div_ceil(TOP_TWO_GROUP);
        for (op, cols, groups, output) in [(0, vocab, groups, candidates), (1, groups, 1, top)] {
            let p = Params {
                op,
                cols,
                ..Params::default()
            };
            self.push(
                Shader::TopTwo,
                product(cols, 8),
                p,
                [groups, 1, 1],
                &[logits, candidates, output],
            )?;
        }
        Ok(())
    }

    pub fn clear_pending(&mut self) {
        self.pending.clear();
        self.pending_work = 0;
    }

    pub fn flush(&mut self) -> Result<()> {
        self.submit(|_, _| {})
    }

    /// Runs what is pending and reads the start of a buffer that the last dispatch
    /// wrote. If the host can't map that memory, the same submission also copies
    /// the bytes to host memory: with a second one, the host would wait twice for
    /// every decoded token.
    pub fn flush_and_read(&mut self, (memory, name): Buffer<'_>) -> Result<[u8; 16]> {
        let mut bytes = [0; 16];
        let arena = memory.arena(name)?;
        if arena.mapped || self.pending.is_empty() {
            self.flush()?;
            memory.read(name, &mut bytes)?;
            return Ok(bytes);
        }
        let mut host = match self.readback.take() {
            Some(host) => host,
            None => HostBuffer::new(&self.device, bytes.len())?,
        };
        let (source, target) = (arena.buffer, host.buffer);
        let region = vk::BufferCopy::default()
            .src_offset(arena.place(name, 0, bytes.len())?)
            .size(bytes.len() as u64);
        self.submit(|raw, command| unsafe {
            raw.cmd_copy_buffer(command, source, target, &[region]);
            raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        })?;
        bytes.copy_from_slice(host.as_mut());
        self.readback = Some(host);
        Ok(bytes)
    }

    /// Submits what is pending, if anything, and waits for it. `after` records
    /// commands that see the results of all dispatches.
    fn submit(&mut self, after: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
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
        let record = |command| unsafe {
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
                if index == 0 || !dispatch.params.alongside {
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
                }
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
            after(raw, command);
        };
        let result = device.submit_timed(record, true);
        if let Ok(elapsed) = result {
            self.pace.completed(self.pending_work, elapsed);
            self.phase.submissions += 1;
            self.phase.dispatches += self.pending.len();
            self.phase.waited += elapsed;
            self.phase.longest = self.phase.longest.max(elapsed);
        }
        self.clear_pending();
        result.map(drop)
    }
}

fn product(a: u32, b: u32) -> u64 {
    u64::from(a) * u64::from(b)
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
