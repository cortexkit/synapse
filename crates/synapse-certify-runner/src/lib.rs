//! Live certification tooling; synapse-module must not depend on this daemon-backed crate.
#![forbid(unsafe_code)]

mod assets;
mod catalog;
pub mod command;
pub mod live;
mod mirror;
mod qwen_asr;
pub mod serve;
mod transcribe;

use synapse_certify::Error;

fn refuse(message: impl Into<String>) -> Error {
    Error(message.into())
}
