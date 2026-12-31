//! Text embedding on the processor, for computers without a usable graphics card.
//!
//! It calculates one kind of model, a small ModernBERT, one text at a time on the
//! calling thread. There is no batching, because a processor gains nothing from it,
//! and no thread pool, because work in the background should leave the rest of
//! the processor to the person at the computer. A loaded [`Encoder`] can be used by
//! several threads at once.

mod gguf;
mod matrix;
mod modernbert;
#[cfg(test)]
mod tests;

pub use modernbert::Encoder;

/// Changes whenever the same text could get other numbers.
pub const ENGINE_VERSION: &str = "1";
