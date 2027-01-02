//! Where the tokens of a batch stand in the GPU's buffers.
//!
//! Matrix products and norms run over rows that hold real tokens only. Attention
//! needs all sequences at one length. So its inputs are copied from the rows to
//! padded places, and its results back to the rows.

/// Batches with more than one sequence are filled up to multiples of this. cuBLAS
/// multiplies such shapes faster, and more batches find a plan that fits.
const STEP: usize = 32;

/// Which rows of a sequence make up its result. Several are averaged.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pooling {
    First,
    Last,
    Mean,
}

impl Pooling {
    pub(crate) fn named(name: &str) -> anyhow::Result<Self> {
        match name {
            "cls" => Ok(Self::First),
            "last_non_pad" => Ok(Self::Last),
            "masked_mean" => Ok(Self::Mean),
            _ => anyhow::bail!("unsupported manifest pooling {name}"),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) batch: usize,
    /// The length that attention pads every sequence to.
    #[cfg_attr(not(all(feature = "cuda", not(target_os = "macos"))), allow(dead_code))]
    pub(crate) seq: usize,
    /// The token of each row, and `None` in the rows that only fill up.
    pub(crate) tokens: Vec<Option<u32>>,
    /// The row at each of the `batch * seq` padded places, -1 if there is none.
    pub(crate) row_of: Vec<i32>,
    /// The padded place that each row gets its attention result from, or -1.
    pub(crate) place_of: Vec<i32>,
    /// The first and the last row (exclusive) of each sequence's result.
    pub(crate) spans: Vec<[u32; 2]>,
}

impl Layout {
    /// The sequences may not be empty. All begin with the same `shared` tokens,
    /// which get rows only once, and each has at least one token after them.
    pub(crate) fn new(sequences: &[Vec<u32>], shared: usize, pooling: Pooling) -> Self {
        let batch = sequences.len();
        let fill = |count: usize| {
            if batch == 1 {
                count
            } else {
                count.next_multiple_of(STEP)
            }
        };
        let seq = fill(sequences.iter().map(Vec::len).max().unwrap_or(0));
        let mut layout = Self {
            batch,
            seq,
            tokens: Vec::new(),
            row_of: vec![-1; batch * seq],
            place_of: Vec::new(),
            spans: Vec::with_capacity(batch),
        };
        for (index, sequence) in sequences.iter().enumerate() {
            let places = index * seq;
            let from = if index == 0 { 0 } else { shared };
            for (position, row) in (0..from).zip(0..) {
                layout.row_of[places + position] = row;
            }
            let first = layout.tokens.len();
            for (position, &token) in sequence.iter().enumerate().skip(from) {
                layout.row_of[places + position] = layout.tokens.len() as i32;
                layout.place_of.push((places + position) as i32);
                layout.tokens.push(Some(token));
            }
            let end = layout.tokens.len() as u32;
            layout.spans.push(match pooling {
                Pooling::First => [first as u32, first as u32 + 1],
                Pooling::Last => [end - 1, end],
                Pooling::Mean => [first as u32, end],
            });
        }
        let rows = fill(layout.tokens.len());
        layout.tokens.resize(rows, None);
        layout.place_of.resize(rows, -1);
        layout
    }

    pub(crate) fn rows(&self) -> usize {
        self.tokens.len()
    }
}

/// How many tokens all sequences begin with, leaving each at least one of its own.
pub(crate) fn shared_beginning(sequences: &[Vec<u32>]) -> usize {
    let [first, others @ ..] = sequences else {
        return 0;
    };
    if others.is_empty() {
        return 0;
    }
    others
        .iter()
        .fold(first.len().saturating_sub(1), |shared, other| {
            let equal = first.iter().zip(other).take_while(|(a, b)| a == b).count();
            shared.min(equal).min(other.len().saturating_sub(1))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_hold_each_token_once_and_places_are_padded() {
        let layout = Layout::new(&[vec![5, 6, 1, 2], vec![5, 6, 3]], 2, Pooling::Last);
        assert_eq!((layout.batch, layout.seq, layout.rows()), (2, 32, 32));
        assert_eq!(layout.tokens[..5], [5, 6, 1, 2, 3].map(Some));
        assert_eq!(layout.tokens[5..], [None; 27]);
        assert_eq!(layout.row_of[..5], [0, 1, 2, 3, -1]);
        assert_eq!(layout.row_of[32..36], [0, 1, 4, -1]);
        assert_eq!(layout.place_of[..6], [0, 1, 2, 3, 34, -1]);
        assert_eq!(layout.spans, [[3, 4], [4, 5]]);
    }

    #[test]
    fn a_single_sequence_keeps_its_length() {
        let layout = Layout::new(&[vec![7; 5]], 0, Pooling::Mean);
        assert_eq!((layout.seq, layout.rows()), (5, 5));
        assert_eq!(layout.row_of, layout.place_of);
        assert_eq!(layout.spans, [[0, 5]]);
    }

    #[test]
    fn a_shared_beginning_leaves_each_sequence_a_token() {
        assert_eq!(shared_beginning(&[vec![1, 2, 3, 4], vec![1, 2, 5]]), 2);
        assert_eq!(shared_beginning(&[vec![1, 2, 3], vec![1, 2, 3]]), 2);
        assert_eq!(shared_beginning(&[vec![1, 2, 3], vec![1]]), 0);
        assert_eq!(shared_beginning(&[vec![1, 2, 3]]), 0);
    }
}
