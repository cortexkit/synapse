//! Brings the GPU up to speed before a ranking.
//!
//! A GPU that has rested for a second calculates at about half its speed until it
//! has worked for some 50 ms, and a ranking hardly takes longer. In a search the
//! ranking follows its search text by 50 to 200 ms, so the search text is the
//! moment to wake the GPU: one group of its threads counts, which costs almost no
//! power, and the effect lasts for about 200 ms.

use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

#[cfg(target_os = "macos")]
const BURST: Duration = Duration::from_millis(60);
/// Whoever searches without ranking the hits has no use for a woken GPU.
const RANKING_EXPECTED: Duration = Duration::from_secs(10 * 60);

static LAST_RANKING: Mutex<Option<Instant>> = Mutex::new(None);

/// A search text has been answered, and the ranking of its hits may follow.
pub fn search_text_answered() {
    let last = *LAST_RANKING.lock().expect("last ranking");
    if ranking_expected(last, Instant::now()) {
        #[cfg(target_os = "macos")]
        unsafe {
            synapse_gpu_wake(BURST.as_nanos() as u64)
        };
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn ranking_begins() {
    *LAST_RANKING.lock().expect("last ranking") = Some(Instant::now());
}

/// Other work of the engine begins on the GPU. The graphs of the MPSGraph engines
/// end the counting themselves.
#[cfg(target_os = "macos")]
pub(crate) fn end() {
    unsafe { synapse_gpu_wake_end() };
}

fn ranking_expected(last: Option<Instant>, now: Instant) -> bool {
    last.is_some_and(|last| now.duration_since(last) < RANKING_EXPECTED)
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn synapse_gpu_wake(nanoseconds: u64);
    fn synapse_gpu_wake_end();
    #[cfg(test)]
    fn synapse_gpu_wake_can_count() -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn the_counting_kernel_compiles() {
        assert!(unsafe { synapse_gpu_wake_can_count() });
    }

    #[test]
    fn only_searches_that_rank_their_hits_wake_the_gpu() {
        let ranking = Instant::now();
        assert!(!ranking_expected(None, ranking));
        assert!(ranking_expected(
            Some(ranking),
            ranking + Duration::from_secs(599)
        ));
        assert!(!ranking_expected(
            Some(ranking),
            ranking + Duration::from_secs(600)
        ));
    }
}
