const MIN_CHARS: usize = 160;
const MAX_PERIOD: usize = 120;
const MIN_COPIES: usize = 8;

/// Byte offset at which to cut the output, keeping the first copy of the loop.
pub(super) fn repeated_tail(text: &str) -> Option<usize> {
    if text.len() < MIN_CHARS {
        return None;
    }
    for (i, (start, _)) in text.char_indices().rev().take(MAX_PERIOD).enumerate() {
        let piece = &text[start..];
        let min_copies = MIN_COPIES.max(MIN_CHARS.div_ceil(i + 1));
        if text.len() / piece.len() < min_copies {
            continue;
        }
        let mut copies = 1;
        let mut preceding = &text[..start];
        while let Some(rest) = preceding.strip_suffix(piece) {
            preceding = rest;
            copies += 1;
        }
        if copies >= min_copies {
            return Some(preceding.len() + piece.len());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_repeat_recorded_ocr_loops() {
        // Distinct loop excerpts from the recordings of two page-reading models.
        let pieces = [
            r" \text{_____} \\",
            r" \text{草} \\",
            ". I'm going to do it",
            " I have been to the clock, and I have not done anything.",
            " I have been to the first day of the week.",
            " ",
            "х",
            "| ",
            "絶縁は",
            " to a station where the ship is going",
            " is made of a metal rod that rotates around a base. The base",
            " blood pressure. It is not recommended for people with high",
            " την αμοβολία συνδρομή και τις τριτη χώρα, ή ένας διευνής οργανυμος και",
            "\\хз\\хз о\\хз\\хз о\\хз\\хз о\\хз\\хз о\\хз\\хз о\\хз\\хз о\\хз\\хз о\\хз\\хз\\хз\nка",
        ];
        for piece in pieces {
            let copies = 8.max(160_usize.div_ceil(piece.chars().count()));
            let prefix = "Document heading:";
            assert_eq!(
                repeated_tail(&format!("{prefix}{}", piece.repeat(copies))),
                Some(prefix.len() + piece.len()),
                "{piece:?}"
            );
            assert_eq!(
                repeated_tail(&format!("{prefix}{}", piece.repeat(copies - 1))),
                None,
                "{piece:?}"
            );
        }
        let recorded_table = "<fcel>Test<fcel>Result<fcel>Unit<fcel>Reference range<fcel>Flag<nl><fcel>Haemoglobin<fcel>13.7<fcel>g/dL<fcel>12.0 - 15.6<ecel><nl><fcel>Haematocrit<fcel>41.2<fcel>%<fcel>36.0 - 46.0<ecel><nl><fcel>Leukocytes<fcel>11.86<fcel> $10^{9}/L$<fcel>4.00 - 10.50<fcel>High<nl>";
        assert_eq!(repeated_tail(recorded_table), None);
    }
}
