use std::{collections::BTreeMap, fs, path::PathBuf};

use serde::Deserialize;

use super::*;

#[derive(Deserialize)]
struct Expected {
    image: Dimensions,
    blocks: Vec<PageBlock>,
}

#[derive(Deserialize)]
struct Dimensions {
    width: u32,
    height: u32,
}

#[test]
#[ignore = "requires SYNAPSE_PAGE_LAYOUT_MODEL and SYNAPSE_PAGE_LAYOUT_FIXTURES"]
fn real_model_matches_layout_fixtures() -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("SYNAPSE_PAGE_LAYOUT_MODEL")
            .context("set SYNAPSE_PAGE_LAYOUT_MODEL to inference.onnx")?,
    );
    let fixtures =
        PathBuf::from(std::env::var_os("SYNAPSE_PAGE_LAYOUT_FIXTURES").context(
            "set SYNAPSE_PAGE_LAYOUT_FIXTURES to the directory containing expected.json",
        )?);
    let expected: BTreeMap<String, Expected> =
        serde_json::from_slice(&fs::read(fixtures.join("expected.json"))?)?;
    ensure!(
        !expected.is_empty(),
        "expected at least one layout test page"
    );
    let started = Instant::now();
    let model = Model::load(&path)?;
    println!("model loaded in {:.3}s", started.elapsed().as_secs_f64());
    let mut failures = Vec::new();
    let mut largest_edge = (0, String::new());
    let mut largest_fraction = (0.0f64, String::new());
    for (name, expected) in expected {
        let parent = if name == "layout-check.png" {
            fixtures.clone()
        } else {
            fixtures.join("pages")
        };
        let bytes = fs::read(parent.join(&name)).with_context(|| name.clone())?;
        let rgb =
            page_image::decode(&bytes).map_err(|error| anyhow::anyhow!("{name}: {error:?}"))?;
        let (width, height) = rgb.dimensions();
        assert_eq!(
            (width, height),
            (expected.image.width, expected.image.height),
            "{name}"
        );
        let started = Instant::now();
        // Compare the model on the blank fixtures too. The request handler
        // skips inference on blank input, but the golden records a model run.
        let blocks = model.infer(&rgb, || Ok(()))?;
        println!(
            "{name}: {:.3}s, {} blocks",
            started.elapsed().as_secs_f64(),
            blocks.len()
        );
        let kinds =
            |blocks: &[PageBlock]| blocks.iter().map(|block| block.kind).collect::<Vec<_>>();
        if kinds(&blocks) != kinds(&expected.blocks) {
            failures.push(format!(
                "{name}: kinds or order differ: actual {:?}, expected {:?}",
                kinds(&blocks),
                kinds(&expected.blocks)
            ));
        }
        for (index, (got, want)) in blocks.iter().zip(&expected.blocks).enumerate() {
            if got.kind != want.kind {
                continue;
            }
            for (edge, dimension) in [width, height, width, height].into_iter().enumerate() {
                let delta = got.bounds[edge].abs_diff(want.bounds[edge]);
                let ratio = f64::from(delta) / f64::from(dimension);
                if delta > largest_edge.0 {
                    largest_edge = (delta, name.clone());
                }
                if ratio > largest_fraction.0 {
                    largest_fraction = (ratio, name.clone());
                }
                if ratio > 0.01 {
                    failures.push(format!(
                        "{name}: block {index} edge {edge} differed by {delta}px ({:.2}%)",
                        ratio * 100.0
                    ));
                }
            }
        }
    }
    println!(
        "largest edge difference: {}px ({}); largest relative difference: {:.2}% ({})",
        largest_edge.0,
        largest_edge.1,
        largest_fraction.0 * 100.0,
        largest_fraction.1
    );
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
