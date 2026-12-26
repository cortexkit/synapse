//! How uploads to the GPU are divided into copies of whole 32-bit words. Nothing
//! here calls Vulkan, so the tests need no GPU.
use anyhow::Result;

/// The bytes of the words that hold `bytes` bytes.
pub(crate) fn padded(bytes: usize) -> usize {
    bytes.next_multiple_of(4)
}

/// Copies `bytes` into the words that hold them. Only the unused end of the last
/// word is filled up, with zeros.
pub(crate) fn fill_words(words: &mut [u8], bytes: &[u8]) {
    let (used, unused) = words.split_at_mut(bytes.len());
    used.copy_from_slice(bytes);
    unused.fill(0);
}

/// Bytes that the GPU copies from the staging buffer to `offset` in `target`.
pub(crate) struct Region<T> {
    pub target: T,
    pub offset: u64,
    pub source: usize,
    pub size: usize,
}

/// A staging buffer of fixed size for any amount of data: small pieces share a
/// submission, and data that is larger than the buffer goes in several.
///
/// `submit` has the GPU copy the regions out of the memory, and waits for that.
pub(crate) struct Staging<M, T> {
    memory: M,
    used: usize,
    regions: Vec<Region<T>>,
}

impl<M: AsMut<[u8]>, T: Copy> Staging<M, T> {
    /// The size of `memory` is a multiple of four bytes.
    pub fn new(memory: M) -> Self {
        Self {
            memory,
            used: 0,
            regions: Vec::new(),
        }
    }

    pub fn write(
        &mut self,
        target: T,
        mut offset: u64,
        mut bytes: &[u8],
        mut submit: impl FnMut(&M, &[Region<T>]) -> Result<()>,
    ) -> Result<()> {
        while !bytes.is_empty() {
            if self.used == self.memory.as_mut().len() {
                self.flush(&mut submit)?;
            }
            let free = &mut self.memory.as_mut()[self.used..];
            let (piece, rest) = bytes.split_at(bytes.len().min(free.len()));
            let size = padded(piece.len());
            fill_words(&mut free[..size], piece);
            self.regions.push(Region {
                target,
                offset,
                source: self.used,
                size,
            });
            self.used += size;
            offset += size as u64;
            bytes = rest;
        }
        Ok(())
    }

    /// The memory is free again only after a submission that succeeded: the GPU
    /// may still read it after one that failed.
    pub fn flush(&mut self, mut submit: impl FnMut(&M, &[Region<T>]) -> Result<()>) -> Result<()> {
        if !self.regions.is_empty() {
            submit(&self.memory, &self.regions)?;
            self.regions.clear();
            self.used = 0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_buffers_share_a_submission_and_large_ones_go_in_pieces() {
        let mut card = [[0xff_u8; 32]; 2];
        let mut submissions = Vec::new();
        let mut submit = |memory: &[u8; 16], regions: &[Region<usize>]| {
            submissions.push(regions.len());
            for region in regions {
                let source = &memory[region.source..][..region.size];
                card[region.target][region.offset as usize..][..region.size]
                    .copy_from_slice(source);
            }
            Ok(())
        };
        let large: Vec<u8> = (10..31).collect();
        let mut staging = Staging::new([0xee_u8; 16]);
        staging.write(0, 0, &[1; 4], &mut submit).unwrap();
        staging.write(1, 4, &[2; 6], &mut submit).unwrap();
        staging.write(0, 4, &large, &mut submit).unwrap();
        staging.flush(&mut submit).unwrap();

        assert_eq!(submissions, [3, 1, 1]);
        let expected: Vec<u8> = [&[1; 4][..], &large, &[0; 3], &[0xff; 4]].concat();
        assert_eq!(card[0].to_vec(), expected);
        let expected: Vec<u8> = [&[0xff; 4][..], &[2; 6], &[0; 2], &[0xff; 20]].concat();
        assert_eq!(card[1].to_vec(), expected);
    }
}
