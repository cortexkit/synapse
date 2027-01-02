use std::{
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
use synapse_parity::vulkan::aligned_bytes;

use super::super::{upload::Uploads, vk, Arena, Device, PlannedBuffer};
use crate::asr::artifacts::Package;

const ARENA_LIMIT: u64 = 96 * 1024 * 1024;
const UPLOAD_WINDOW: usize = 4 * 1024 * 1024;
const Q8_BLOCK: usize = 34;
pub(super) const TABLE_ROWS: u32 = 8192;

pub(super) struct Memory {
    arenas: Vec<Arena>,
    names: std::collections::BTreeMap<String, usize>,
}

pub(super) struct PendingMemory {
    arenas: Vec<(Arena, u32)>,
    names: std::collections::BTreeMap<String, usize>,
}

impl PendingMemory {
    pub fn prepare(device: &Arc<Device>, plan: Vec<PlannedBuffer>) -> Result<Self> {
        let total: u64 = plan.iter().map(|b| aligned_bytes(b.bytes)).sum();
        ensure!(total <= heap_size(device), "vulkan_insufficient_memory");
        let mut arenas = Vec::new();
        let mut names = std::collections::BTreeMap::new();
        let mut group = Vec::new();
        let mut used = 0;
        for item in plan {
            ensure!(
                item.bytes <= device.adapter.max_storage_buffer_range,
                "vulkan_insufficient_memory"
            );
            let size = aligned_bytes(item.bytes);
            // A single tensor can fill an arena, but never aggregate many
            // tensors into one multi-gigabyte VkBuffer.
            if used > 0 && used + size > ARENA_LIMIT {
                arenas.push(Arena::prepare(device.clone(), &group, used)?);
                group.clear();
                used = 0;
            }
            ensure!(
                names.insert(item.name.clone(), arenas.len()).is_none(),
                "duplicate ASR buffer"
            );
            group.push(item);
            used += size;
        }
        if used > 0 {
            arenas.push(Arena::prepare(device.clone(), &group, used)?);
        }
        Ok(Self { arenas, names })
    }

    pub fn device_bytes(&self) -> u64 {
        self.arenas
            .iter()
            .map(|(arena, _)| arena.driver_bytes)
            .sum()
    }

    pub fn allocate(self) -> Result<Memory> {
        Ok(Memory {
            arenas: self
                .arenas
                .into_iter()
                .map(|(arena, bits)| arena.allocate(bits))
                .collect::<Result<_>>()?,
            names: self.names,
        })
    }
}

impl Memory {
    #[cfg(test)]
    pub fn new(device: &Arc<Device>, plan: Vec<PlannedBuffer>) -> Result<Self> {
        PendingMemory::prepare(device, plan)?.allocate()
    }

    pub fn descriptor(&self, name: &str) -> Result<vk::DescriptorBufferInfo> {
        self.arena(name)?.descriptor(name)
    }

    pub(super) fn arena(&self, name: &str) -> Result<&Arena> {
        Ok(&self.arenas[*self
            .names
            .get(name)
            .with_context(|| format!("unknown ASR buffer {name}"))?])
    }

    pub fn write(&self, name: &str, offset: u64, bytes: &mut [u8]) -> Result<()> {
        self.arena(name)?.write_at(name, offset, bytes)
    }

    pub fn read(&self, name: &str, bytes: &mut [u8]) -> Result<()> {
        self.arena(name)?.read(name, bytes)
    }

    pub fn device_bytes(&self) -> u64 {
        self.arenas.iter().map(|arena| arena.driver_bytes).sum()
    }
}

pub(super) fn heap_size(device: &Device) -> u64 {
    unsafe {
        device
            .instance
            .raw
            .get_physical_device_memory_properties(device.physical)
    }
    .memory_heaps[device.heap_index as usize]
        .size
}

pub(super) fn buffer(name: impl Into<String>, bytes: u64) -> PlannedBuffer {
    PlannedBuffer {
        name: name.into(),
        bytes: bytes.next_multiple_of(4),
        per_sub_batch: false,
    }
}

pub(super) fn half_buffer(name: impl Into<String>, count: u32) -> PlannedBuffer {
    buffer(name, u64::from(count) * 2)
}

pub(super) fn f32_buffer(name: impl Into<String>, count: u32) -> PlannedBuffer {
    buffer(name, u64::from(count) * 4)
}

pub(super) fn part(name: &str, index: u32) -> String {
    format!("{name}#{index}")
}

struct Upload {
    name: String,
    offset: u64,
    bytes: u64,
}

fn uploads(package: &Package, large_table: &str) -> Result<Vec<Upload>> {
    let mut uploads = Vec::new();
    for (name, tensor) in &package.tensors {
        if name == large_table {
            let rows = tensor.shape[0];
            ensure!(
                rows == crate::asr::request::VOCAB,
                "wrong ASR table row count"
            );
            let row_bytes = tensor.bytes / u64::from(rows);
            for start in (0..rows).step_by(TABLE_ROWS as usize) {
                uploads.push(Upload {
                    name: part(name, start / TABLE_ROWS),
                    offset: tensor.offset + u64::from(start) * row_bytes,
                    bytes: u64::from(TABLE_ROWS.min(rows - start)) * row_bytes,
                });
            }
        } else {
            uploads.push(Upload {
                name: name.clone(),
                offset: tensor.offset,
                bytes: tensor.bytes,
            });
        }
    }
    Ok(uploads)
}

/// The file has blocks of an f16 scale and 32 values. Apart, the kernels can load
/// many values at once, which a card's memory delivers twice as fast.
pub(super) fn split_blocks(blocks: &[u8], values: &mut [u8], scales: &mut [u8]) {
    for ((block, values), scale) in blocks
        .chunks_exact(Q8_BLOCK)
        .zip(values.chunks_exact_mut(Q8_BLOCK - 2))
        .zip(scales.chunks_exact_mut(2))
    {
        scale.copy_from_slice(&block[..2]);
        values.copy_from_slice(&block[2..]);
    }
}

/// Uploads all tensors. With `q8` they consist of blocks with 8-bit weights, and
/// each buffer gets all of its values and then all of its scales.
pub(super) fn upload(
    device: &Arc<Device>,
    mut package: Package,
    large_table: &str,
    q8: bool,
) -> Result<Memory> {
    let uploads = uploads(&package, large_table)?;
    let memory = PendingMemory::prepare(
        device,
        uploads.iter().map(|u| buffer(&u.name, u.bytes)).collect(),
    )?
    .allocate()?;
    let mut window = vec![0; UPLOAD_WINDOW];
    let (mut values, mut scales) = (Vec::new(), Vec::new());
    if q8 {
        // An even number of blocks, because writes begin at multiples of four bytes.
        window.truncate(UPLOAD_WINDOW / (2 * Q8_BLOCK) * 2 * Q8_BLOCK);
        let blocks = window.len() / Q8_BLOCK;
        values.resize(blocks * (Q8_BLOCK - 2), 0);
        scales.resize(blocks * 2, 0);
    }
    let mut card = Uploads::default();
    for upload in uploads {
        let arena = memory.arena(&upload.name)?;
        package.file.seek(SeekFrom::Start(upload.offset))?;
        let mut offset = 0;
        while offset < upload.bytes {
            let size = (upload.bytes - offset).min(window.len() as u64) as usize;
            let bytes = &mut window[..size];
            package.file.read_exact(bytes)?;
            if q8 {
                let blocks = size / Q8_BLOCK;
                let (values, scales) = (
                    &mut values[..blocks * (Q8_BLOCK - 2)],
                    &mut scales[..blocks * 2],
                );
                split_blocks(bytes, values, scales);
                let first = offset / Q8_BLOCK as u64;
                let behind_values = upload.bytes / Q8_BLOCK as u64 * (Q8_BLOCK as u64 - 2);
                card.write(arena, &upload.name, first * (Q8_BLOCK as u64 - 2), values)?;
                card.write(arena, &upload.name, behind_values + first * 2, scales)?;
            } else {
                card.write(arena, &upload.name, offset, bytes)?;
            }
            offset += size as u64;
        }
    }
    card.finish()?;
    Ok(memory)
}
