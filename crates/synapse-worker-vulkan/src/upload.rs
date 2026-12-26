//! Host memory through which data reaches card memory that the host can't map.
use std::sync::Arc;

use anyhow::{Context, Result};

use super::{vk, Arena, Device};
use crate::staging::{Region, Staging};

/// Enough that waiting for a submission costs little next to its copies.
const STAGING_BYTES: usize = 32 * 1024 * 1024;

/// Uploads many buffers. Memory that the host can map gets the bytes directly,
/// other memory through one staging buffer, whatever the size of the model.
#[derive(Default)]
pub(super) struct Uploads<'a> {
    staging: Option<Staging<HostBuffer, &'a Arena>>,
}

impl<'a> Uploads<'a> {
    pub(super) fn write(
        &mut self,
        arena: &'a Arena,
        name: &str,
        byte_offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if arena.mapped {
            return arena.write_at(name, byte_offset, bytes);
        }
        let offset = arena.place(name, byte_offset, bytes.len())?;
        if self.staging.is_none() {
            let host = HostBuffer::new(&arena.device, STAGING_BYTES)?;
            self.staging = Some(Staging::new(host));
        }
        let staging = self.staging.as_mut().expect("made above");
        staging.write(arena, offset, bytes, copy_to_card)
    }

    /// Uploads what is still in the staging buffer.
    pub(super) fn finish(self) -> Result<()> {
        match self.staging {
            Some(mut staging) => staging.flush(copy_to_card),
            None => Ok(()),
        }
    }
}

fn copy_to_card(host: &HostBuffer, regions: &[Region<&Arena>]) -> Result<()> {
    let raw = &host.device.raw;
    host.device.submit(|command| {
        for region in regions {
            let copy = vk::BufferCopy::default()
                .src_offset(region.source as u64)
                .dst_offset(region.offset)
                .size(region.size as u64);
            unsafe { raw.cmd_copy_buffer(command, host.buffer, region.target.buffer, &[copy]) };
        }
    })
}

/// A buffer in host memory that stays mapped and that the GPU can copy from and to.
pub(super) struct HostBuffer {
    device: Arc<Device>,
    pub(super) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    bytes: usize,
}

impl HostBuffer {
    pub(super) fn new(device: &Arc<Device>, bytes: usize) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        let buffer = unsafe { device.raw.create_buffer(&info, None) }?;
        let mut host = Self {
            device: Arc::clone(device),
            buffer,
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            bytes,
        };
        let req = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
        let props = unsafe {
            device
                .instance
                .raw
                .get_physical_device_memory_properties(device.physical)
        };
        let index = props.memory_types[..props.memory_type_count as usize]
            .iter()
            .enumerate()
            .find(|(i, m)| {
                req.memory_type_bits & (1 << i) != 0
                    && !m
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && m.property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .context("no host transfer memory")?
            .0 as u32;
        host.memory = unsafe {
            device.raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )
        }?;
        #[cfg(test)]
        if req.size >= super::speech_timing::LARGE_BUFFER {
            super::speech_timing::report_allocation(&props, "host", "staging", req.size, index);
        }
        unsafe {
            device.raw.bind_buffer_memory(buffer, host.memory, 0)?;
            host.mapped = device
                .raw
                .map_memory(host.memory, 0, req.size, vk::MemoryMapFlags::empty())?
                .cast();
        }
        Ok(host)
    }
}

// SAFETY: `mapped` points into memory that this value owns and frees, and it is
// only used through `&mut self`, so it can move to another thread with the value.
unsafe impl Send for HostBuffer {}

impl AsMut<[u8]> for HostBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        // SAFETY: `new` returns only buffers whose memory is mapped, and that
        // memory has at least `bytes` bytes. It's coherent, and each submission
        // is waited for, so the GPU doesn't use it at the same time.
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.bytes) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if self.device.retirement_unknown() {
            return;
        }
        unsafe {
            self.device.raw.destroy_buffer(self.buffer, None);
            self.device.raw.free_memory(self.memory, None);
        }
    }
}
