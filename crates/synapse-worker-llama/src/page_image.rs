use std::{io::Cursor, time::Duration};

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage};
use synapse_core::{
    WorkerResponse, ERR_PAGE_IMAGE_PIXELS, ERR_PAGE_IMAGE_UNREADABLE, PAGE_MAX_IMAGE_BYTES,
    PAGE_MAX_IMAGE_PIXELS,
};

#[derive(Debug)]
pub(super) enum DecodeError {
    Unreadable,
    TooManyPixels(u64),
}

impl DecodeError {
    pub(super) fn response(self, req_id: String) -> WorkerResponse {
        let (code, msg) = match self {
            Self::Unreadable => (ERR_PAGE_IMAGE_UNREADABLE, "unreadable image".into()),
            Self::TooManyPixels(pixels) => (ERR_PAGE_IMAGE_PIXELS, pixels.to_string()),
        };
        WorkerResponse::error(Some(req_id), code, msg)
    }
}

#[derive(Debug)]
pub(super) struct PageDeadlineExceeded;

impl std::fmt::Display for PageDeadlineExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("page reading deadline expired")
    }
}

impl std::error::Error for PageDeadlineExceeded {}

pub(super) fn check_deadline(elapsed: Duration, stop_after_ms: Option<u64>) -> anyhow::Result<()> {
    if stop_after_ms.is_some_and(|ms| elapsed >= Duration::from_millis(ms)) {
        return Err(PageDeadlineExceeded.into());
    }
    Ok(())
}

pub(super) fn decode(raw: &[u8]) -> Result<RgbImage, DecodeError> {
    if raw.len() > PAGE_MAX_IMAGE_BYTES {
        return Err(DecodeError::Unreadable);
    }
    let format = image::guess_format(raw).map_err(|_| DecodeError::Unreadable)?;
    if !matches!(
        format,
        ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::WebP
    ) {
        return Err(DecodeError::Unreadable);
    }
    if format == ImageFormat::WebP && !webp_chunks_fit(raw) {
        return Err(DecodeError::Unreadable);
    }
    let mut reader = ImageReader::with_format(Cursor::new(raw), format);
    let mut limits = Limits::default();
    // At most eight bytes per pixel even for a 16-bit RGBA PNG. The
    // independent pixel check runs before allocating the decoded bitmap.
    limits.max_alloc = Some(8 * PAGE_MAX_IMAGE_PIXELS);
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|_| DecodeError::Unreadable)?;
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    if pixels > PAGE_MAX_IMAGE_PIXELS {
        return Err(DecodeError::TooManyPixels(pixels));
    }
    if pixels == 0 {
        return Err(DecodeError::Unreadable);
    }
    limits
        .reserve(decoder.total_bytes())
        .map_err(|_| DecodeError::Unreadable)?;
    decoder
        .set_limits(limits)
        .map_err(|_| DecodeError::Unreadable)?;
    let orientation = decoder.orientation().map_err(|_| DecodeError::Unreadable)?;
    let mut decoded = DynamicImage::from_decoder(decoder).map_err(|_| DecodeError::Unreadable)?;
    decoded.apply_orientation(orientation);
    Ok(decoded.into_rgb8())
}

/// Whether the picture shows only white, one shade or a soft shadow. The models
/// need a second for such a picture, and some make up text for it. Stains and
/// print that shines through are left to the model: print that this calls
/// blank would be lost without a word.
pub(super) fn is_blank(rgb: &RgbImage) -> bool {
    // A shadow hardly changes within a tile. The faintest legible print
    // changes several times as much as this.
    const TILE: usize = 32;
    const FAINTEST: u16 = 24;
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let light = rgb
        .pixels()
        .map(|p| ((u32::from(p[0]) * 77 + u32::from(p[1]) * 150 + u32::from(p[2]) * 29) >> 8) as u8)
        .collect::<Vec<_>>();
    // Two pixels in each direction are averaged, against the grain of a photo.
    let smooth = |x: usize, y: usize| {
        let (right, below) = ((x + 1).min(width - 1), (y + 1).min(height - 1) * width);
        let sum = [y * width + x, y * width + right, below + x, below + right]
            .iter()
            .map(|&at| u16::from(light[at]))
            .sum::<u16>();
        sum / 4
    };
    (0..height).step_by(TILE).all(|top| {
        (0..width).step_by(TILE).all(|left| {
            let (mut darkest, mut lightest) = (u16::MAX, 0);
            // One pixel more than the tile: an edge between two counts, too.
            for y in top..(top + TILE + 1).min(height) {
                for x in left..(left + TILE + 1).min(width) {
                    let value = smooth(x, y);
                    darkest = darkest.min(value);
                    lightest = lightest.max(value);
                }
            }
            lightest - darkest < FAINTEST
        })
    })
}

fn webp_chunks_fit(raw: &[u8]) -> bool {
    // The WebP decoder allocates EXIF metadata from its declared RIFF chunk
    // length, independently of the image pixel budget. Require these lengths
    // to fit in the already bounded raw frame before opening the decoder.
    let riff_size = raw
        .get(4..8)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u32::from_le_bytes);
    let Some(end) = riff_size.and_then(|size| (size as usize).checked_add(8)) else {
        return false;
    };
    if end != raw.len() {
        return false;
    }
    let Some(mut chunks) = raw.get(12..end) else {
        return false;
    };
    while !chunks.is_empty() {
        let Some(size) = chunks
            .get(4..8)
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_le_bytes)
        else {
            return false;
        };
        let size = size as usize;
        let Some(rest) = size
            .checked_add(size % 2)
            .and_then(|padded| padded.checked_add(8))
            .and_then(|next| chunks.get(next..))
        else {
            return false;
        };
        chunks = rest;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_image_rust_decoders_and_orientation() {
        let rgb = RgbImage::from_pixel(32, 16, image::Rgb([50, 80, 120]));
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let mut raw = Cursor::new(Vec::new());
            DynamicImage::ImageRgb8(rgb.clone())
                .write_to(&mut raw, format)
                .unwrap();
            assert_eq!(
                decode(raw.get_ref()).unwrap().dimensions(),
                (32, 16),
                "{format:?}"
            );
        }
        let rotated = decode(include_bytes!("../test-data/page-rotated.jpg")).unwrap();
        assert_eq!(rotated.dimensions(), (32, 16));
        assert!(rotated.get_pixel(10, 4)[0] < 16);
        assert!(rotated.get_pixel(10, 12)[0] > 240);
    }

    #[test]
    fn page_image_blank_is_white_or_shadow_but_never_faint_print() {
        let white = RgbImage::from_pixel(100, 70, image::Rgb([255; 3]));
        assert!(is_blank(&white));
        let shadow = RgbImage::from_fn(400, 300, |x, y| {
            image::Rgb([(240 - (x + y) / 5 - (x ^ y) % 4) as u8; 3])
        });
        assert!(is_blank(&shadow));
        // A thin pale stroke in a corner, on the edge of a tile.
        let mut faint = white;
        for y in 40..52 {
            for x in 95..97 {
                faint.put_pixel(x, y, image::Rgb([205; 3]));
            }
        }
        assert!(!is_blank(&faint));
        assert!(is_blank(&RgbImage::from_pixel(1, 1, image::Rgb([9; 3]))));
    }

    #[test]
    fn page_image_refuses_lying_size_and_garbage() {
        assert!(matches!(
            decode(include_bytes!("../test-data/page-oversize.png")),
            Err(DecodeError::TooManyPixels(50_005_000))
        ));
        assert!(matches!(
            decode(b"not a picture"),
            Err(DecodeError::Unreadable)
        ));
    }
}
