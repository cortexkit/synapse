use anyhow::{ensure, Context, Result};

use super::{decoder as d, encoder as e};
use crate::asr::{
    artifacts::{Artifacts, Package},
    request::VOCAB,
};

fn tensor(package: &Package, name: &str, shape: &[u32]) -> Result<()> {
    let found = package
        .tensors
        .get(name)
        .with_context(|| format!("missing ASR tensor {name}"))?;
    ensure!(found.shape == shape, "wrong ASR shape for {name}");
    Ok(())
}

fn affine(package: &Package, name: &str, shape: &[u32], bias: bool) -> Result<()> {
    tensor(package, &format!("{name}.weight"), shape)?;
    if bias {
        tensor(package, &format!("{name}.bias"), &[shape[0]])?;
    }
    Ok(())
}

pub(crate) fn validate(a: &Artifacts) -> Result<()> {
    tensor(&a.half, d::EMBED, &[VOCAB, d::WIDTH])?;
    tensor(&a.q8, d::LM_HEAD, &[VOCAB, d::WIDTH])?;
    affine(&a.half, &format!("{}.norm", d::PREFIX), &[d::WIDTH], false)?;
    for layer in 0..d::LAYERS {
        let root = format!("{}.layers.{layer}", d::PREFIX);
        for (suffix, shape) in [
            ("self_attn.q_proj", [d::WIDTH, d::WIDTH]),
            ("self_attn.k_proj", [d::KV_WIDTH, d::WIDTH]),
            ("self_attn.v_proj", [d::KV_WIDTH, d::WIDTH]),
            ("self_attn.o_proj", [d::WIDTH, d::WIDTH]),
            ("mlp.gate_proj", [d::FF, d::WIDTH]),
            ("mlp.up_proj", [d::FF, d::WIDTH]),
            ("mlp.down_proj", [d::WIDTH, d::FF]),
        ] {
            affine(&a.q8, &format!("{root}.{suffix}"), &shape, false)?;
        }
        for (suffix, width) in [
            ("input_layernorm", d::WIDTH),
            ("post_attention_layernorm", d::WIDTH),
            ("self_attn.q_norm", d::HEAD),
            ("self_attn.k_norm", d::HEAD),
        ] {
            affine(&a.half, &format!("{root}.{suffix}"), &[width], false)?;
        }
    }
    for conv in 1..=3 {
        affine(
            &a.half,
            &format!("{}.conv2d{conv}", e::TOWER),
            &[e::CHANNELS, if conv == 1 { 1 } else { e::CHANNELS }, 3, 3],
            true,
        )?;
    }
    for (name, shape, bias) in [
        ("conv_out", [e::WIDTH, e::CHANNELS * (e::BINS / 8)], false),
        ("proj1", [e::WIDTH, e::WIDTH], true),
        ("proj2", [d::WIDTH, e::WIDTH], true),
    ] {
        affine(&a.half, &format!("{}.{name}", e::TOWER), &shape, bias)?;
    }
    affine(&a.half, &format!("{}.ln_post", e::TOWER), &[e::WIDTH], true)?;
    for layer in 0..e::LAYERS {
        let root = format!("{}.layers.{layer}", e::TOWER);
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
        ] {
            affine(
                &a.half,
                &format!("{root}.{name}"),
                &[e::WIDTH, e::WIDTH],
                true,
            )?;
        }
        affine(&a.half, &format!("{root}.fc1"), &[e::FF, e::WIDTH], true)?;
        affine(&a.half, &format!("{root}.fc2"), &[e::WIDTH, e::FF], true)?;
        for name in ["self_attn_layer_norm", "final_layer_norm"] {
            affine(&a.half, &format!("{root}.{name}"), &[e::WIDTH], true)?;
        }
    }
    Ok(())
}
