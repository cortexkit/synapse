//! Runs packaged programs the way a customer has them, beside the installed ones.
//!
//! A certification run compares numbers in one pass per recording. This command
//! instead leaves ordinary serving on, so downloads, background checks, long
//! recordings and refusals can be tried on real hardware before a release. The
//! programs talk to a private service, and everything they keep is in `--scratch`.
//! A second start on the same folder is a restart with the models still there.
use crate::{assets::Layout, live, refuse, Error};
use serde_json::{json, Value};
use std::{ffi::OsString, path::PathBuf};
use synapse_certify::Result;
use tokio::io::{AsyncBufReadExt, BufReader};

pub const USAGE: &str =
    "usage: ckdev-synapse-certify serve --row <row-id> --assets <aggregate-dir> --scratch <dir>
Prints one JSON line with the connection file for `subc_call --subc`. Then it answers
each line {\"method\", \"params\"} on its standard input with one line, and stops when
that input is closed.";

#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    row: String,
    assets: PathBuf,
    scratch: PathBuf,
}

pub fn parse(arguments: &[OsString]) -> Result<Options> {
    let bad = || refuse(USAGE);
    let (mut row, mut assets, mut scratch) = (None, None, None);
    let (pairs, rest) = arguments.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(bad());
    }
    for [name, value] in pairs {
        let slot = match name.to_str() {
            Some("--row") => &mut row,
            Some("--assets") => &mut assets,
            Some("--scratch") => &mut scratch,
            _ => return Err(bad()),
        };
        if slot.replace(value).is_some() {
            return Err(bad());
        }
    }
    Ok(Options {
        row: row.and_then(|row| row.to_str()).ok_or_else(bad)?.to_owned(),
        assets: assets.ok_or_else(bad)?.into(),
        scratch: scratch.ok_or_else(bad)?.into(),
    })
}

pub fn run(options: &Options) -> Result<()> {
    let err = |error: std::io::Error| -> Error { refuse(error.to_string()) };
    std::fs::create_dir_all(&options.scratch).map_err(err)?;
    let scratch = dunce::canonicalize(&options.scratch).map_err(err)?;
    let assets = dunce::canonicalize(&options.assets).map_err(err)?;
    // Only links to the packaged programs, left over from an earlier start.
    let programs = scratch.join("programs");
    if programs.exists() {
        std::fs::remove_dir_all(&programs).map_err(err)?;
    }
    let mut layout = Layout::new(&assets, &programs, &options.row)?;
    layout.add_page_reader(&assets, &options.row)?;
    let runtime = tokio::runtime::Runtime::new().map_err(err)?;
    let served = runtime.block_on(async {
        let mut session =
            live::start_with(&layout, &scratch, &scratch.join("model-cache"), &json!({})).await?;
        println!(
            "{}",
            json!({"connection": scratch.join(live::CONNECTION_FILE)})
        );
        let mut calls = BufReader::new(tokio::io::stdin()).lines();
        loop {
            let call = tokio::select! {
                ended = session.ended() => {
                    ended?;
                    return Err(refuse("the engine stopped by itself; its log says why"));
                }
                line = calls.next_line() => line.map_err(err)?,
            };
            let Some(call) = call else {
                return session.shutdown().await;
            };
            let mut call: Value = serde_json::from_str(&call).map_err(|_| refuse(USAGE))?;
            let method = call["method"]
                .as_str()
                .ok_or_else(|| refuse(USAGE))?
                .to_owned();
            println!("{}", session.request(&method, call["params"].take()).await?);
        }
    });
    // Dropping it would wait for the thread that still reads standard input.
    runtime.shutdown_background();
    served
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_needs_each_of_its_three_options_once() {
        let parsed = |line: &str| parse(&line.split(' ').map(OsString::from).collect::<Vec<_>>());
        assert_eq!(
            parsed("--scratch s --row metal-m5 --assets a").unwrap(),
            Options {
                row: "metal-m5".into(),
                assets: "a".into(),
                scratch: "s".into(),
            }
        );
        for wrong in [
            "--row metal-m5 --assets a",
            "--row metal-m5 --assets a --scratch",
            "--row metal-m5 --assets a --scratch s --row metal-m5",
            "--row metal-m5 --assets a --mirror s",
        ] {
            assert!(parsed(wrong).is_err(), "{wrong}");
        }
    }
}
