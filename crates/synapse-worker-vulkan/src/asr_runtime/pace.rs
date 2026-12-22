use std::time::Duration;

/// Windows resets a GPU after about two seconds in one submission. This leaves
/// room for other programs that suddenly slow the GPU down.
const BUDGET: Duration = Duration::from_millis(250);
/// Multiply-adds that even an integrated GPU finishes within the budget. Every
/// dispatch of the largest prefill chunk is below this.
const FIRST_LIMIT: u64 = 4_000_000_000;

/// Decides how much work goes into one submission from the time that earlier
/// ones took. It counts multiply-adds because the dispatches of a prefill chunk
/// and of a single token differ by a factor of hundreds. Only the grouping
/// changes: dispatch order and arithmetic stay the same.
pub(super) struct Pace {
    limit: u64,
}

impl Default for Pace {
    fn default() -> Self {
        Self { limit: FIRST_LIMIT }
    }
}

impl Pace {
    pub fn fits(&self, pending: u64, next: u64) -> bool {
        pending + next <= self.limit
    }

    pub fn completed(&mut self, work: u64, elapsed: Duration) {
        if elapsed > BUDGET {
            self.limit = (self.limit / 2).max(1);
        } else if elapsed < BUDGET / 2 && work > self.limit / 2 {
            // A small submission does not show that a full one has headroom.
            self.limit *= 2;
        }
    }
}

#[test]
fn asr_submissions_grow_only_when_full_and_shrink_when_slow() {
    let mut pace = Pace::default();
    let (fast, slow) = (Duration::from_millis(20), Duration::from_millis(300));
    assert!(pace.fits(0, FIRST_LIMIT));
    assert!(!pace.fits(1, FIRST_LIMIT));
    pace.completed(FIRST_LIMIT / 4, fast);
    assert!(!pace.fits(1, FIRST_LIMIT));
    pace.completed(FIRST_LIMIT, fast);
    assert!(pace.fits(FIRST_LIMIT, FIRST_LIMIT));
    pace.completed(2 * FIRST_LIMIT, BUDGET * 3 / 4);
    assert!(!pace.fits(2 * FIRST_LIMIT, 1));
    pace.completed(2 * FIRST_LIMIT, slow);
    assert!(!pace.fits(1, FIRST_LIMIT));
    assert!(pace.fits(0, FIRST_LIMIT));
}
