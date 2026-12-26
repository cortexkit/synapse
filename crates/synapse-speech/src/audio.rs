use crate::{Error, Result};

pub const SAMPLE_RATE: u32 = 16_000;
pub const MAX_AUDIO_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Audio {
    /// Mono samples at the input sample rate, before resampling.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl Audio {
    pub fn duration_ms(&self) -> u64 {
        (self.samples.len() as u64 * 1000).div_ceil(u64::from(self.sample_rate))
    }

    pub fn samples_16khz(&self) -> Result<Vec<f32>> {
        resample(&self.samples, self.sample_rate)
    }

    /// The same samples without a copy of a recording that is at 16 kHz already.
    pub fn into_samples_16khz(self) -> Result<Vec<f32>> {
        if self.sample_rate == SAMPLE_RATE {
            Ok(self.samples)
        } else {
            self.samples_16khz()
        }
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidAudio(reason)
}

fn u16le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn u32le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// Facts a valid WAV states in its format and data chunks, known without
/// decoding or allocating any sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavInfo {
    /// Mono sample count at the input rate, before resampling.
    pub sample_frames: u64,
    pub sample_rate: u32,
    pub channels: u16,
}

impl WavInfo {
    /// Same ceiling duration as [`Audio::duration_ms`].
    pub fn duration_ms(&self) -> u64 {
        (self.sample_frames * 1000).div_ceil(u64::from(self.sample_rate))
    }

    /// Length [`resample`] produces for this input: the ceiling 16-kHz count.
    pub fn samples_16khz(&self) -> u64 {
        (self.sample_frames * u64::from(SAMPLE_RATE)).div_ceil(u64::from(self.sample_rate))
    }
}

/// A container that passed validation, with its sample bytes still encoded.
struct Container<'a> {
    codec: u16,
    channels: u16,
    rate: u32,
    width: usize,
    block: usize,
    data: &'a [u8],
}

impl Container<'_> {
    fn info(&self) -> WavInfo {
        WavInfo {
            sample_frames: (self.data.len() / self.block) as u64,
            sample_rate: self.rate,
            channels: self.channels,
        }
    }

    fn sample(&self, sample: &[u8]) -> Result<f32> {
        let x = if self.codec == 1 {
            f32::from(i16::from_le_bytes(sample.try_into().unwrap())) / 32768.0
        } else {
            f32::from_le_bytes(sample.try_into().unwrap())
        };
        if x.is_finite() {
            Ok(x)
        } else {
            Err(invalid("non-finite sample"))
        }
    }
}

/// Accepts exactly the input [`decode_wav`] accepts and reports its sample
/// count, rate and channels. Samples are only checked in place, so admission
/// can refuse bad audio without materializing a decoded copy.
pub fn inspect_wav(bytes: &[u8]) -> Result<WavInfo> {
    let container = container(bytes)?;
    // PCM16 samples are always finite; only float data needs a scan.
    if container.codec != 1 {
        for sample in container.data.chunks_exact(container.width) {
            container.sample(sample)?;
        }
    }
    Ok(container.info())
}

/// Validate the entire RIFF before decoding any samples. Unknown chunks are
/// allowed, but their lengths and word padding must still fit the container.
pub fn decode_wav(bytes: &[u8]) -> Result<Audio> {
    let container = container(bytes)?;
    let mut samples = Vec::with_capacity(container.data.len() / container.block);
    for frame in container.data.chunks_exact(container.block) {
        let mut sum = 0.0f64;
        for sample in frame.chunks_exact(container.width) {
            sum += f64::from(container.sample(sample)?);
        }
        samples.push((sum / f64::from(container.channels)) as f32);
    }
    Ok(Audio {
        samples,
        sample_rate: container.rate,
        channels: container.channels,
    })
}

fn container(bytes: &[u8]) -> Result<Container<'_>> {
    if bytes.len() > MAX_AUDIO_BYTES || bytes.len() < 12 {
        return Err(invalid("WAV size"));
    }
    if &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid("expected RIFF/WAVE"));
    }
    if u32le(bytes, 4) as usize != bytes.len() - 8 {
        return Err(invalid("RIFF length mismatch"));
    }
    let (mut format, mut data) = (None, None);
    let mut offset = 12usize;
    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            return Err(invalid("truncated chunk header"));
        }
        let length = u32le(bytes, offset + 4) as usize;
        let start = offset + 8;
        let end = start.checked_add(length).ok_or(invalid("chunk overflow"))?;
        let next = end
            .checked_add(length % 2)
            .ok_or(invalid("chunk overflow"))?;
        if next > bytes.len() {
            return Err(invalid("truncated chunk or padding"));
        }
        match &bytes[offset..offset + 4] {
            b"fmt " if format.replace(&bytes[start..end]).is_some() => {
                return Err(invalid("duplicate format chunk"));
            }
            b"data" if data.replace(&bytes[start..end]).is_some() => {
                return Err(invalid("duplicate data chunk"));
            }
            _ => {}
        }
        offset = next;
    }
    let fmt = format.ok_or(invalid("missing format chunk"))?;
    let data = data.ok_or(invalid("missing data chunk"))?;
    if fmt.len() < 16 || fmt.len() == 17 {
        return Err(invalid("short format chunk"));
    }
    if fmt.len() >= 18 && usize::from(u16le(fmt, 16)) != fmt.len() - 18 {
        return Err(invalid("format extension length mismatch"));
    }
    let mut codec = u16le(fmt, 0);
    let channels = u16le(fmt, 2);
    let rate = u32le(fmt, 4);
    let bits = u16le(fmt, 14);
    if !(1..=8).contains(&channels) || !(8_000..=192_000).contains(&rate) {
        return Err(invalid("sample rate or channels out of range"));
    }
    if codec == 0xfffe {
        if fmt.len() < 40 || u16le(fmt, 16) < 22 || u16le(fmt, 18) != bits {
            return Err(invalid("invalid extensible format"));
        }
        // KSDATAFORMAT_SUBTYPE_PCM / IEEE_FLOAT share the GUID suffix.
        if fmt[26..40] != [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71] {
            return Err(invalid("unsupported extensible subformat"));
        }
        codec = u16le(fmt, 24);
    }
    if !matches!((codec, bits), (1, 16) | (3, 32)) {
        return Err(invalid("only PCM16 or float32 supported"));
    }
    let width = usize::from(bits / 8);
    let block = usize::from(channels) * width;
    if usize::from(u16le(fmt, 12)) != block || u32le(fmt, 8) != rate * block as u32 {
        return Err(invalid("inconsistent block alignment or byte rate"));
    }
    if data.is_empty() || data.len() % block != 0 {
        return Err(invalid("empty or partial sample frame"));
    }
    Ok(Container {
        codec,
        channels,
        rate,
        width,
        block,
        data,
    })
}

/// How far the filter reaches to each side, in zero crossings of its sinc.
const CROSSINGS: f64 = 6.0;

/// The sinc and the Hann window of the filter at `distance`, counted in zero
/// crossings from its middle.
fn tap(distance: f64) -> (f64, f64) {
    let phase = std::f64::consts::PI * distance;
    let sinc = if distance == 0.0 {
        1.0
    } else {
        phase.sin() / phase
    };
    let window = (distance * (std::f64::consts::PI / 12.0)).cos().powi(2);
    (sinc, window)
}

fn greatest_common_divisor(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        greatest_common_divisor(b, a % b)
    }
}

/// The reference's fp64 Hann-windowed sinc: six zero crossings, 0.99 of
/// the lower Nyquist, zero outside the signal, and a ceiling output length.
pub fn resample(input: &[f32], source_rate: u32) -> Result<Vec<f32>> {
    if input.is_empty() || input.iter().any(|x| !x.is_finite()) {
        return Err(invalid("empty or non-finite samples"));
    }
    if !(8_000..=192_000).contains(&source_rate) {
        return Err(invalid("sample rate out of range"));
    }
    if source_rate == SAMPLE_RATE {
        return Ok(input.to_vec());
    }
    let count = (input.len() as u64 * u64::from(SAMPLE_RATE)).div_ceil(u64::from(source_rate));
    let count = usize::try_from(count).map_err(|_| invalid("resampled length overflow"))?;
    let cutoff = 0.99 * f64::from(source_rate.min(SAMPLE_RATE)) / f64::from(source_rate);
    let radius = (CROSSINGS / cutoff) as i64 + 1;
    let position = |i: usize| i as f64 * f64::from(source_rate) / f64::from(SAMPLE_RATE);
    let mut output = Vec::with_capacity(count);

    // Output samples lie between the input samples at `phases` different places,
    // in turn; at 48 kHz always exactly on one. If that is a power of two, f64
    // holds every position exactly, so the filter of a place is the same to the
    // last bit wherever it is applied, and one computation of it is enough.
    let phases = SAMPLE_RATE / greatest_common_divisor(source_rate, SAMPLE_RATE);
    if phases.is_power_of_two() {
        // The offset of each filter's first tap from the input sample at or
        // before the output position, and its taps.
        let filters: Vec<(i64, Vec<(f64, f64)>)> = (0..phases as usize)
            .map(|i| {
                let fraction = position(i).fract();
                let distance = |offset: i64| (offset as f64 - fraction) * cutoff;
                let reached = |offset: &i64| distance(*offset).abs() < CROSSINGS;
                let first = (-radius..=radius).find(reached).unwrap_or(0);
                let taps = (first..=radius)
                    .take_while(reached)
                    .map(|offset| tap(distance(offset)))
                    .collect();
                (first, taps)
            })
            .collect();
        for i in 0..count {
            let (first, taps) = &filters[i % filters.len()];
            let start = position(i) as i64 + first;
            // Taps before the signal are left out, and the zip ends with it.
            let outside = (-start).max(0);
            let signal = &input[(start + outside) as usize..];
            let mut sum = 0.0;
            for (&sample, &(sinc, window)) in signal.iter().zip(&taps[outside as usize..]) {
                // The factors stay apart: another order would round differently.
                sum += f64::from(sample) * cutoff * sinc * window;
            }
            output.push(sum as f32);
        }
        return Ok(output);
    }

    for i in 0..count {
        let position = position(i);
        let center = position.floor() as i64;
        let mut sum = 0.0;
        for index in (center - radius).max(0)..=(center + radius).min(input.len() as i64 - 1) {
            let distance = (index as f64 - position) * cutoff;
            if distance.abs() < CROSSINGS {
                let (sinc, window) = tap(distance);
                sum += f64::from(input[index as usize]) * cutoff * sinc * window;
            }
        }
        output.push(sum as f32);
    }
    Ok(output)
}
