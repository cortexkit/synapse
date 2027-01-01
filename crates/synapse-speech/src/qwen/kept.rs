//! What a prompt can take over from the last one. Its list of names stands before
//! the sound, and callers mostly send the same list with the next recording.

use std::ops::Range;

/// Fewer rows than this aren't worth a copy. A prompt without names has 9 before the
/// sound, and it must not take the place of a kept list.
const WORTH_KEEPING: usize = 32;

/// How an engine divides a prompt: into blocks of at most `rows` rows. A block of
/// at most `small` rows runs on other kernels, whose results differ in the last
/// digits, and kept rows must never change a result.
#[derive(Clone, Copy, Debug)]
pub struct PromptBlocks {
    pub rows: usize,
    pub small: usize,
}

impl PromptBlocks {
    /// The blocks of a prompt's first `length` rows without the first `ready` ones.
    pub fn after(self, length: usize, ready: usize) -> impl Iterator<Item = Range<usize>> {
        (0..length)
            .step_by(self.rows)
            .map(move |start| start.max(ready)..length.min(start + self.rows))
            .filter(|block| !block.is_empty())
    }

    /// How many of the `start` rows before the sound are worth keeping. A small last
    /// block stays out, because in a longer prompt the same rows would belong to a
    /// larger one.
    pub fn to_keep(self, start: usize) -> usize {
        let last = start % self.rows;
        let rows = if last <= self.small {
            start - last
        } else {
            start
        };
        if rows < WORTH_KEEPING {
            0
        } else {
            rows
        }
    }

    /// How many kept rows a prompt with `ids` before its sound takes over. What is
    /// left of a block stays large enough for the kernels of the whole block.
    pub fn reusable(self, kept: &[u32], ids: &[u32]) -> usize {
        let same = kept.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let rows = if same == ids.len() {
            same
        } else {
            let block = same - same % self.rows;
            let end = ids.len().min(block + self.rows);
            block.max(same.min(end.saturating_sub(self.small + 1)))
        };
        if rows < WORTH_KEEPING {
            0
        } else {
            rows
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_left_of_a_block_keeps_its_kernels() {
        let metal = PromptBlocks {
            rows: 512,
            small: 16,
        };
        let vulkan = PromptBlocks {
            rows: 256,
            small: 1,
        };
        let ids: Vec<u32> = (100..1_300).collect();
        for (blocks, start, kept, same, reused) in [
            (metal, 379, 379, 379, 379),
            (metal, 379, 379, 370, 362),
            (metal, 379, 379, 200, 200),
            (metal, 379, 200, 200, 200),
            (metal, 600, 600, 580, 580),
            (metal, 600, 600, 512, 512),
            (metal, 600, 600, 510, 495),
            (metal, 528, 512, 512, 512),
            (metal, 528, 512, 511, 495),
            (metal, 9, 379, 3, 0),
            (vulkan, 379, 379, 379, 379),
            (vulkan, 379, 379, 378, 377),
            (vulkan, 379, 379, 256, 256),
            (vulkan, 379, 379, 255, 254),
            (vulkan, 257, 256, 256, 256),
            (vulkan, 9, 379, 3, 0),
        ] {
            let mut last = ids[..kept].to_vec();
            last[same..].fill(1);
            assert_eq!(
                blocks.reusable(&last, &ids[..start]),
                reused,
                "{same} of {start}"
            );
            let mut position = reused;
            for block in blocks.after(start, reused) {
                assert_eq!(block.start, position);
                let first = block.start - block.start % blocks.rows;
                let whole = start.min(first + blocks.rows) - first;
                assert_eq!(block.len() > blocks.small, whole > blocks.small);
                position = block.end;
            }
            assert_eq!(position, start);
        }
        for (start, rows) in [
            (9, 0),
            (31, 0),
            (32, 32),
            (512, 512),
            (528, 512),
            (529, 529),
        ] {
            assert_eq!(metal.to_keep(start), rows);
        }
        assert_eq!(
            [9, 257, 258].map(|start| vulkan.to_keep(start)),
            [0, 256, 258]
        );
    }
}
