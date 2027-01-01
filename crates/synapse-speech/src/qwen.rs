//! Qwen3-ASR's pinned Whisper-style frontend. Prompt encoding and media bias
//! trimming are opt-in so Parakeet-only users do not acquire their dependencies.

#[cfg(feature = "qwen")]
mod bias;
mod frontend;
mod kept;
mod language;
#[cfg(feature = "qwen")]
mod parse;
#[cfg(feature = "qwen")]
mod prompt;

pub use crate::timing::align_words;
#[cfg(feature = "qwen")]
pub use bias::{trim_name_list, TrimmedNameList};
pub use frontend::{audio_tokens, mel_frames, Features, Frontend};
pub use kept::PromptBlocks;
pub use language::{language_code, language_name, LANGUAGES};
#[cfg(feature = "qwen")]
pub use parse::ParsedTranscript;
#[cfg(feature = "qwen")]
pub use prompt::*;

pub const FRONTEND_REVISION: &str = "synapse-qwen3-asr-whisper-frontend-v1";
pub const FFT_LENGTH: usize = 400;
pub const MEL_BINS: usize = 128;
pub const HOP_LENGTH: usize = 160;

/// Maximum Qwen3-ASR bias terms. The quantization profile calls the unit `names`;
/// the media contract calls it `phrase` (one phrase per term).
pub const NAME_LIST_LIMIT: usize = 100;
/// The most prompt tokens that the names may take, separators included. The CUDA
/// and Vulkan engines refuse a longer prompt, and the memory they ask for covers
/// this much, so [`trim_name_list`] keeps fewer names when they are long.
pub const NAME_LIST_TOKENS: usize = 2_048;
