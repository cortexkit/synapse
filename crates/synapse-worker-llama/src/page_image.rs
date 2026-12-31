use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage};
use synapse_core::{PAGE_MAX_IMAGE_BYTES, PAGE_MAX_IMAGE_PIXELS};

#[derive(Debug)]
pub(super) enum DecodeError {
    Unreadable,
    TooManyPixels(u64),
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
