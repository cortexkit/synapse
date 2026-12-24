//! The longest silence allowed from a worker, without time the computer slept.

use std::{future::Future, time::Duration};

use tokio::time::{timeout_at, Instant};

/// The two clocks behind `time_asleep` differ by their resolution, so a smaller
/// change than this isn't sleep.
const CLOCK_TOLERANCE: Duration = Duration::from_secs(1);

pub(super) struct Silence {
    window: Duration,
    since: Instant,
    asleep_before: Duration,
    asleep: fn() -> Duration,
}

impl Silence {
    /// Starts to count now.
    pub(super) fn new(window: Duration) -> Self {
        Self::with_clock(window, time_asleep)
    }

    fn with_clock(window: Duration, asleep: fn() -> Duration) -> Self {
        Self {
            window,
            since: Instant::now(),
            asleep_before: asleep(),
            asleep,
        }
    }

    /// Waits for `work` until the silence has lasted too long, then `None`.
    /// If the computer slept meanwhile, neither side could make progress, so
    /// the silence starts again.
    pub(super) async fn bound<T>(&mut self, work: impl Future<Output = T>) -> Option<T> {
        tokio::pin!(work);
        loop {
            if let Ok(done) = timeout_at(self.since + self.window, &mut work).await {
                return Some(done);
            }
            if (self.asleep)() <= self.asleep_before + CLOCK_TOLERANCE {
                return None;
            }
            *self = Self::with_clock(self.window, self.asleep);
        }
    }
}

/// How long the computer has slept since it started. Always zero on macOS and
/// Linux, where the tokio clock stands still during sleep anyway.
fn time_asleep() -> Duration {
    #[cfg(target_os = "windows")]
    {
        synapse_native_probe::windows::time_asleep()
    }
    #[cfg(not(target_os = "windows"))]
    {
        Duration::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static SLEPT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    }

    #[tokio::test(start_paused = true)]
    async fn time_asleep_does_not_count_as_silence() {
        const WINDOW: Duration = Duration::from_secs(120);
        let asleep = || SLEPT.get();
        // Awake the whole time: the worker is stuck.
        let mut silence = Silence::with_clock(WINDOW, asleep);
        let stuck = silence.bound(std::future::pending::<()>()).await;
        assert_eq!(stuck, None);

        // The computer slept for eight hours. The worker goes on afterwards and
        // answers within a new window.
        let mut silence = Silence::with_clock(WINDOW, asleep);
        let answer = silence
            .bound(async {
                let night = Duration::from_secs(8 * 3600);
                SLEPT.set(night);
                tokio::time::advance(night).await;
                tokio::time::sleep(Duration::from_secs(100)).await;
                "answer"
            })
            .await;
        assert_eq!(answer, Some("answer"));

        // A worker that stays silent after waking is still stopped.
        let mut silence = Silence::with_clock(WINDOW, asleep);
        let nap = Duration::from_secs(3600);
        let woke = Instant::now() + nap;
        SLEPT.set(SLEPT.get() + nap);
        tokio::time::advance(nap).await;
        assert_eq!(silence.bound(std::future::pending::<()>()).await, None);
        assert!(woke.elapsed() >= WINDOW);
    }
}
