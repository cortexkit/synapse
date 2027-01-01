use anyhow::{ensure, Context, Result};
use synapse_core::{PageBlock, PageBlockKind};

use super::order;

pub(super) const ROWS: usize = 300;
pub(super) const ROW_WIDTH: usize = 10;

// PP-DocLayoutV4 label indices in the order declared in inference.yml.
const KINDS: [Option<PageBlockKind>; 25] = {
    use PageBlockKind::*;
    [
        Some(Text),     // abstract
        Some(Text),     // algorithm
        Some(Text),     // aside_text
        Some(Picture),  // chart
        Some(Text),     // content
        Some(Formula),  // display_formula
        Some(Title),    // doc_title
        Some(Title),    // figure_title
        Some(Footer),   // footer
        Some(Picture),  // footer_image
        Some(Footnote), // footnote
        Some(Text),     // formula_number
        Some(Header),   // header
        Some(Picture),  // header_image
        Some(Picture),  // image
        None,           // inline_formula
        Some(Footer),   // number
        Some(Title),    // paragraph_title
        Some(Text),     // reference
        Some(Text),     // reference_content
        Some(Picture),  // seal
        Some(Table),    // table
        Some(Text),     // text
        Some(Text),     // vertical_text
        Some(Footnote), // vision_footnote
    ]
};

struct Candidate {
    rank: usize,
    row: usize,
    kind: PageBlockKind,
    score: f32,
    bounds: [f32; 4],
}

pub(super) fn project(
    rows: &[[f32; ROW_WIDTH]],
    query_ids: &[i64],
    relative: &[f32],
    successor: &[f32],
    width: u32,
    height: u32,
) -> Result<Vec<PageBlock>> {
    ensure!(
        rows.len() <= ROWS && rows.len() <= query_ids.len(),
        "layout row count"
    );
    ensure!(
        relative.len() == ROWS * ROWS && successor.len() == ROWS * ROWS,
        "layout order shape"
    );
    let mut ranked_rows = Vec::new();
    let mut queries = [false; ROWS];
    for (index, row) in rows.iter().enumerate() {
        ensure!(row[1].is_finite(), "non-finite layout score");
        if row[1] >= 0.5 {
            let query = usize::try_from(query_ids[index]).context("negative layout query index")?;
            *queries
                .get_mut(query)
                .context("layout query index out of bounds")? = true;
            ranked_rows.push((index, query));
        }
    }
    let queries: Vec<_> = (0..ROWS).filter(|&i| queries[i]).collect();
    for &source in &queries {
        for &target in &queries {
            let i = source * ROWS + target;
            ensure!(
                relative[i].is_finite() && successor[i].is_finite(),
                "non-finite layout order logit"
            );
        }
    }
    let ranks = order::ranks(&queries, relative, successor, ROWS);
    let mut candidates = Vec::new();
    for (index, query) in ranked_rows {
        let row = &rows[index];
        let label = row[0];
        ensure!(
            label >= 0.0 && label.fract() == 0.0,
            "invalid layout label index"
        );
        let Some(kind) = *KINDS
            .get(label as usize)
            .context("layout label index out of bounds")?
        else {
            continue;
        };
        ensure!(
            row[2..].iter().all(|x| x.is_finite()),
            "non-finite layout corner"
        );
        let bounds = rectangle(&row[2..], width as f32, height as f32);
        if bounds[2] - bounds[0] >= 8.0 && bounds[3] - bounds[1] >= 8.0 {
            candidates.push(Candidate {
                rank: ranks[queries.binary_search(&query).unwrap()],
                row: index,
                kind,
                score: row[1],
                bounds,
            });
        }
    }
    // Visit stronger blocks first. Equal scores keep the earlier detection row.
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if !keep
            .iter()
            .any(|other| overlaps(candidate.bounds, other.bounds))
        {
            keep.push(candidate);
        }
    }
    keep.sort_by_key(|candidate| (candidate.rank, candidate.row));
    Ok(keep
        .into_iter()
        .map(|candidate| {
            let [left, top, right, bottom] = candidate.bounds;
            PageBlock {
                kind: candidate.kind,
                bounds: [
                    left.floor() as u32,
                    top.floor() as u32,
                    right.ceil() as u32,
                    bottom.ceil() as u32,
                ],
                score: (f64::from(candidate.score) * 1000.0).round() / 1000.0,
            }
        })
        .collect())
}

fn rectangle(corners: &[f32], width: f32, height: f32) -> [f32; 4] {
    let mut left = f32::INFINITY;
    let mut top = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for xy in corners.as_chunks::<2>().0 {
        left = left.min(xy[0]);
        top = top.min(xy[1]);
        right = right.max(xy[0]);
        bottom = bottom.max(xy[1]);
    }
    [
        (left - 4.0).clamp(0.0, width),
        (top - 4.0).clamp(0.0, height),
        (right + 4.0).clamp(0.0, width),
        (bottom + 4.0).clamp(0.0, height),
    ]
}

fn overlaps(a: [f32; 4], b: [f32; 4]) -> bool {
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    let area = |r: [f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    // Compare against 3/5 without rounding the threshold up at equality.
    width * height * 5.0 >= area(a).min(area(b)) * 3.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_expands_clips_rounds_and_suppresses_overlap_before_rounding() {
        let rows = [
            [6., 0.8437, 1.2, 8.3, 25.2, 12.1, 21.3, 33.6, 2.7, 30.1],
            [22., 0.83, 2., 11., 15., 11., 15., 31., 2., 31.],
            [15., 0.99, 1., 9., 25., 9., 25., 33., 1., 33.],
            [3., 0.9, 60., 9., 61., 9., 61., 33., 60., 33.],
            [21., 0.53, 35., 7., 49., 7., 49., 58., 35., 58.],
            [16., 0.499, 36., 7., 49., 7., 49., 58., 36., 58.],
        ];
        let logits = vec![0.0; ROWS * ROWS];
        let blocks = project(&rows, &[1, 2, 3, 4, 1, 0], &logits, &logits, 50, 50).unwrap();
        assert_eq!(
            blocks,
            [
                PageBlock {
                    kind: PageBlockKind::Title,
                    bounds: [0, 4, 30, 38],
                    score: 0.844
                },
                PageBlock {
                    kind: PageBlockKind::Table,
                    bounds: [31, 3, 50, 50],
                    score: 0.53
                },
            ]
        );
        assert!(overlaps([0., 0., 10., 10.], [4., 0., 14., 10.]));
        assert!(!overlaps([0., 0., 10., 10.], [4.1, 0., 14.1, 10.]));
    }
}
