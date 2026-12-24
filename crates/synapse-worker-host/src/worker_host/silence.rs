//! The longest silence allowed from a worker, without time the computer slept.

use std::{future::Future, time::Duration};

use tokio::time::{timeout_at, Instant};

/// Two clocks that agree while the computer is awake can still differ by their
/// resolution and drift. A larger difference means that it slept.
const CLOCK_TOLERANCE: Duration = Duration::from_secs(1);

pub(super) struct Silence {
    window: Duration,
    since: Instant,
    awake_since: Option<Duration>,
    awake: fn() -> Option<Duration>,
}

impl Silence {
    /// Starts to count now.
    pub(super) fn new(window: Duration) -> Self {
        Self::with_clock(window, awake_time)
    }

    fn with_clock(window: Duration, awake: fn() -> Option<Duration>) -> Self {
        Self {
            window,
            since: Instant::now(),
            awake_since: awake(),
            awake,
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
            if !self.slept() {
                return None;
            }
            *self = Self::with_clock(self.window, self.awake);
        }
    }

    fn slept(&self) -> bool {
        match (self.awake_since, (self.awake)()) {
            (Some(start), Some(now)) => {
                self.since.elapsed() > now.saturating_sub(start) + CLOCK_TOLERANCE
            }
            _ => false,
        }
    }
}

/// How long the computer has been awake, or `None` where the tokio clock
/// already stands still during sleep, as on macOS and Linux.
fn awake_time() -> Option<Duration> {
    #[cfg(target_os = "windows")]
    {
        synapse_native_probe::windows::awake_time()
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static SLEPT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
        static BOOT: Instant = Instant::now();
    }

    /// Like the tokio clock, minus the time that a test says was slept.
    fn awake() -> Option<Duration> {
        Some(BOOT.with(Instant::elapsed) - SLEPT.get())
    }

    #[tokio::test(start_paused = true)]
    async fn time_asleep_does_not_count_as_silence() {
        const WINDOW: Duration = Duration::from_secs(120);
        BOOT.with(|_| ());
        // Awake the whole time: the worker is stuck.
        let mut silence = Silence::with_clock(WINDOW, awake);
        let stuck = silence.bound(std::future::pending::<()>()).await;
        assert_eq!(stuck, None);

        // The computer slept for eight hours. The worker goes on afterwards and
        // answers within a new window.
        let mut silence = Silence::with_clock(WINDOW, awake);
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
        let mut silence = Silence::with_clock(WINDOW, awake);
        let woke = Instant::now() + Duration::from_secs(3600);
        SLEPT.set(SLEPT.get() + Duration::from_secs(3600));
        tokio::time::advance(Duration::from_secs(3600)).await;
        assert_eq!(silence.bound(std::future::pending::<()>()).await, None);
        assert!(woke.elapsed() >= WINDOW);
    }
}
