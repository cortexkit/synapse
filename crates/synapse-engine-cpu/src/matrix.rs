//! The arithmetic: matrix products and the functions that are applied to every number.
//!
//! All of it is ordinary Rust with loops of a fixed length, which the compiler turns
//! into the processor's vector instructions. Each function is inlined into its
//! caller, so it is compiled once for every processor level that the caller
//! exists for. `FMA` says whether that level can multiply and add in one
//! instruction; without it, `mul_add` would call a slow library function.

/// Results are calculated this many columns at a time.
pub(crate) const COLUMNS: usize = 16;

#[inline(always)]
fn multiply_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// A matrix in the order in which [`multiply`] reads it: bundles of `COLUMNS`
/// outputs, and in each bundle one input after the other. The last bundle is
/// filled up with zeros.
#[derive(Debug, Default)]
pub(crate) struct Packed {
    data: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

impl Packed {
    /// `weights` has one row of `inputs` numbers for each output, as model files do.
    pub(crate) fn new(weights: &[f32], outputs: usize, inputs: usize) -> Self {
        let mut packed = Self::default();
        packed.fill(outputs, inputs, |output, input| {
            weights[output * inputs + input]
        });
        packed
    }

    #[inline(always)]
    pub(crate) fn fill(&mut self, outputs: usize, inputs: usize, at: impl Fn(usize, usize) -> f32) {
        (self.outputs, self.inputs) = (outputs, inputs);
        self.data
            .resize(outputs.next_multiple_of(COLUMNS) * inputs, 0.0);
        for (bundle, data) in self.data.chunks_exact_mut(COLUMNS * inputs).enumerate() {
            let first = bundle * COLUMNS;
            for (input, values) in data.as_chunks_mut::<COLUMNS>().0.iter_mut().enumerate() {
                for (column, value) in values.iter_mut().enumerate() {
                    let output = first + column;
                    *value = if output < outputs {
                        at(output, input)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// `ROWS` rows of `x` times one bundle. The sums stay in registers for the whole
/// loop, so `ROWS` depends on how many the processor has.
#[inline(always)]
fn multiply_bundle<const ROWS: usize, const FMA: bool>(
    x: &[f32],
    x_stride: usize,
    bundle: &[f32],
) -> [[f32; COLUMNS]; ROWS] {
    let inputs = bundle.len() / COLUMNS;
    let rows: [&[f32]; ROWS] =
        std::array::from_fn(|row| &x[row * x_stride..row * x_stride + inputs]);
    let mut sums = [[0.0; COLUMNS]; ROWS];
    for (input, weights) in bundle.as_chunks::<COLUMNS>().0.iter().enumerate() {
        for row in 0..ROWS {
            let value = rows[row][input];
            for column in 0..COLUMNS {
                sums[row][column] = multiply_add::<FMA>(value, weights[column], sums[row][column]);
            }
        }
    }
    sums
}

/// Writes `x` times `weights` into `out`. Rows of `x` and `out` begin `x_stride`
/// and `out_stride` numbers apart.
#[inline(always)]
pub(crate) fn multiply<const ROWS: usize, const FMA: bool>(
    x: &[f32],
    x_stride: usize,
    rows: usize,
    weights: &Packed,
    out: &mut [f32],
    out_stride: usize,
) {
    for (index, bundle) in weights
        .data
        .chunks_exact(COLUMNS * weights.inputs)
        .enumerate()
    {
        let first = index * COLUMNS;
        let columns = COLUMNS.min(weights.outputs - first);
        let mut store = |row: usize, sums: &[f32; COLUMNS]| {
            let at = row * out_stride + first;
            out[at..at + columns].copy_from_slice(&sums[..columns]);
        };
        let mut row = 0;
        while row + ROWS <= rows {
            let sums = multiply_bundle::<ROWS, FMA>(&x[row * x_stride..], x_stride, bundle);
            for (offset, sums) in sums.iter().enumerate() {
                store(row + offset, sums);
            }
            row += ROWS;
        }
        while row < rows {
            let sums = multiply_bundle::<1, FMA>(&x[row * x_stride..], x_stride, bundle);
            store(row, &sums[0]);
            row += 1;
        }
    }
}

/// e to the power of `x`, right to about seven digits.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    // Adding 1.5 * 2^23 rounds to a whole number and leaves it in the lowest bits.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let rounded = x * std::f32::consts::LOG2_E + ROUND;
    let power = rounded - ROUND;
    // ln 2 in two parts, so that the rest keeps its last digits.
    let rest = multiply_add::<FMA>(power, -0.693_359_4, x);
    let rest = multiply_add::<FMA>(power, 2.121_944_4e-4, rest);
    let mut sum = 1.987_569_1e-4;
    for coefficient in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_6e-1,
        0.5,
    ] {
        sum = multiply_add::<FMA>(sum, rest, coefficient);
    }
    let fraction = multiply_add::<FMA>(sum * rest, rest, rest) + 1.0;
    let two_to_the_power = f32::from_bits((rounded.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    fraction * two_to_the_power
}

/// The exact GELU, `x` times the normal distribution's share below `x`. The error
/// function is formula 7.1.26 of Abramowitz and Stegun (error below 1.5e-7).
#[inline(always)]
pub(crate) fn gelu<const FMA: bool>(x: f32) -> f32 {
    let distance = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / multiply_add::<FMA>(0.327_591_1, distance, 1.0);
    let mut sum = 1.061_405_4;
    for coefficient in [-1.453_152_1, 1.421_413_8, -0.284_496_74, 0.254_829_6] {
        sum = multiply_add::<FMA>(sum, t, coefficient);
    }
    let tail = 0.5 * sum * t * exp::<FMA>(-distance * distance);
    x * if x >= 0.0 { 1.0 - tail } else { tail }
}

/// Turns the numbers into shares of 1, each in proportion to e to its power.
#[inline(always)]
pub(crate) fn softmax<const FMA: bool>(values: &mut [f32]) {
    let largest = values
        .iter()
        .fold(f32::NEG_INFINITY, |a, &b| if a > b { a } else { b });
    let mut sums = [0.0; COLUMNS];
    let (groups, rest) = values.as_chunks_mut::<COLUMNS>();
    for group in groups {
        for (value, sum) in group.iter_mut().zip(&mut sums) {
            *value = exp::<FMA>(*value - largest);
            *sum += *value;
        }
    }
    let mut total: f32 = sums.iter().sum();
    for value in rest {
        *value = exp::<FMA>(*value - largest);
        total += *value;
    }
    let factor = 1.0 / total;
    for value in values {
        *value *= factor;
    }
}

/// Layer normalization of each row: mean 0, variance 1, then times `weights`.
#[inline(always)]
pub(crate) fn normalize<const FMA: bool>(
    x: &[f32],
    weights: &[f32],
    epsilon: f32,
    out: &mut [f32],
) {
    let width = weights.len();
    for (row, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let mean = sum_of::<FMA>(row, |value, sum| value + sum) / width as f32;
        let variance = sum_of::<FMA>(row, |value, sum| {
            multiply_add::<FMA>(value - mean, value - mean, sum)
        }) / width as f32;
        let factor = 1.0 / (variance + epsilon).sqrt();
        for ((out, value), weight) in out.iter_mut().zip(row).zip(weights) {
            *out = (value - mean) * factor * weight;
        }
    }
}

/// Adds up a row in `COLUMNS` separate sums, which vector instructions can do at once.
/// The row's length must be a multiple of `COLUMNS`.
#[inline(always)]
fn sum_of<const FMA: bool>(row: &[f32], add: impl Fn(f32, f32) -> f32) -> f32 {
    let (groups, rest) = row.as_chunks::<COLUMNS>();
    debug_assert!(rest.is_empty());
    let mut sums = [0.0; COLUMNS];
    for group in groups {
        for (sum, &value) in sums.iter_mut().zip(group) {
            *sum = add(value, *sum);
        }
    }
    sums.iter().sum()
}
