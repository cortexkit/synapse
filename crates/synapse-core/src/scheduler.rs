use std::future::Future;

use serde::{Deserialize, Serialize};

use crate::StableError;

/// Whether a request is a search or bulk work. It decides who queues at a
/// [`Turnstile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueClass {
    /// A search: one query, or a short list of candidates to rerank.
    Interactive,
    /// Everything else: indexing, jobs, recordings, self-checks.
    Bulk,
}

/// Lets searches overtake bulk work at one fair lock or semaphore.
///
/// Bulk work queues here first and joins the real lock's queue one at a time,
/// so at most one bulk waiter is ever ahead of a search that arrives. The real
/// lock stays first come, first served, so a stream of searches can't starve
/// the bulk waiter that has joined its queue. A waiter that is cancelled leaves
/// whichever queue it is in, because dropping a Tokio lock future or guard does
/// that.
#[derive(Debug, Default)]
pub struct Turnstile(tokio::sync::Mutex<()>);

impl Turnstile {
    /// Waits for `lock`, the future that acquires this turnstile's real lock,
    /// and returns what it gives. The turnstile is free again as soon as `lock`
    /// finishes. `lock` must wait for nothing else: all bulk work queued here
    /// would wait for that, too.
    pub async fn wait<F: Future>(&self, class: QueueClass, lock: F) -> F::Output {
        let _turn = match class {
            QueueClass::Interactive => None,
            QueueClass::Bulk => Some(self.0.lock().await),
        };
        lock.await
    }
}

pub trait Clock {
    fn now_ms(&self) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionRequest {
    pub queue_class: QueueClass,
    /// Absolute deadline in the same millisecond epoch as the injected clock.
    pub deadline_ms: Option<u64>,
    pub max_queue_ms: u64,
    pub request_bytes: u64,
    #[serde(default)]
    pub estimated_execution_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneBudgetSnapshot {
    pub queued_bytes: u64,
    pub in_flight_bytes: u64,
    pub byte_budget: u64,
    pub predicted_start_delay_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "decision")]
pub enum AdmissionDecision {
    Accept(AcceptedAdmission),
    Reject(RejectedAdmission),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedAdmission {
    pub queue_class: QueueClass,
    pub admitted_at_ms: u64,
    pub predicted_start_ms: u64,
    pub predicted_finish_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedAdmission {
    pub error: StableError,
    pub reason: String,
}

pub fn decide_admission<C: Clock>(
    clock: &C,
    request: &AdmissionRequest,
    lane: &LaneBudgetSnapshot,
) -> AdmissionDecision {
    let admitted_at_ms = clock.now_ms();
    let predicted_start_ms = admitted_at_ms.saturating_add(lane.predicted_start_delay_ms);
    let predicted_finish_ms = predicted_start_ms.saturating_add(request.estimated_execution_ms);
    let total_bytes = lane
        .queued_bytes
        .saturating_add(lane.in_flight_bytes)
        .saturating_add(request.request_bytes);

    if total_bytes > lane.byte_budget {
        return AdmissionDecision::Reject(RejectedAdmission {
            error: StableError::queue_full(None),
            reason: format!(
                "request would use {total_bytes} bytes against lane budget {}",
                lane.byte_budget
            ),
        });
    }

    if lane.predicted_start_delay_ms > request.max_queue_ms {
        return AdmissionDecision::Reject(RejectedAdmission {
            error: StableError::deadline_exceeded(),
            reason: format!(
                "predicted start delay {}ms exceeds max_queue_ms {}ms",
                lane.predicted_start_delay_ms, request.max_queue_ms
            ),
        });
    }

    if let Some(deadline_ms) = request.deadline_ms {
        if predicted_finish_ms > deadline_ms {
            return AdmissionDecision::Reject(RejectedAdmission {
                error: StableError::deadline_exceeded(),
                reason: format!(
                    "predicted finish {}ms exceeds deadline {}ms",
                    predicted_finish_ms, deadline_ms
                ),
            });
        }
    }

    AdmissionDecision::Accept(AcceptedAdmission {
        queue_class: request.queue_class,
        admitted_at_ms,
        predicted_start_ms,
        predicted_finish_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeClock {
        now_ms: u64,
    }

    impl Clock for FakeClock {
        fn now_ms(&self) -> u64 {
            self.now_ms
        }
    }

    #[test]
    fn admission_accepts_when_budget_and_deadline_are_meetable() {
        let clock = FakeClock { now_ms: 1_000 };
        let request = AdmissionRequest {
            queue_class: QueueClass::Interactive,
            deadline_ms: Some(1_250),
            max_queue_ms: 300,
            request_bytes: 128,
            estimated_execution_ms: 25,
        };
        let lane = LaneBudgetSnapshot {
            queued_bytes: 256,
            in_flight_bytes: 256,
            byte_budget: 1_024,
            predicted_start_delay_ms: 200,
        };

        assert_eq!(
            decide_admission(&clock, &request, &lane),
            AdmissionDecision::Accept(AcceptedAdmission {
                queue_class: QueueClass::Interactive,
                admitted_at_ms: 1_000,
                predicted_start_ms: 1_200,
                predicted_finish_ms: 1_225,
            })
        );
    }

    #[test]
    fn admission_rejects_when_byte_budget_is_exhausted() {
        let clock = FakeClock { now_ms: 10 };
        let request = AdmissionRequest {
            queue_class: QueueClass::Bulk,
            deadline_ms: None,
            max_queue_ms: 500,
            request_bytes: 300,
            estimated_execution_ms: 25,
        };
        let lane = LaneBudgetSnapshot {
            queued_bytes: 500,
            in_flight_bytes: 300,
            byte_budget: 1_000,
            predicted_start_delay_ms: 50,
        };

        let AdmissionDecision::Reject(rejection) = decide_admission(&clock, &request, &lane) else {
            panic!("expected queue_full rejection");
        };
        assert_eq!(rejection.error.code, crate::StableErrorCode::QueueFull);
        assert!(rejection.reason.contains("bytes"));
    }

    #[test]
    fn admission_rejects_when_predicted_wait_exceeds_max_queue() {
        let clock = FakeClock { now_ms: 10 };
        let request = AdmissionRequest {
            queue_class: QueueClass::Bulk,
            deadline_ms: Some(500),
            max_queue_ms: 100,
            request_bytes: 1,
            estimated_execution_ms: 1,
        };
        let lane = LaneBudgetSnapshot {
            queued_bytes: 0,
            in_flight_bytes: 0,
            byte_budget: 10,
            predicted_start_delay_ms: 101,
        };

        let AdmissionDecision::Reject(rejection) = decide_admission(&clock, &request, &lane) else {
            panic!("expected deadline rejection");
        };
        assert_eq!(
            rejection.error.code,
            crate::StableErrorCode::DeadlineExceeded
        );
        assert!(rejection.reason.contains("max_queue_ms"));
    }

    #[test]
    fn admission_rejects_when_deadline_arrives_before_predicted_finish() {
        let clock = FakeClock { now_ms: 1_000 };
        let request = AdmissionRequest {
            queue_class: QueueClass::Interactive,
            deadline_ms: Some(1_050),
            max_queue_ms: 500,
            request_bytes: 1,
            estimated_execution_ms: 10,
        };
        let lane = LaneBudgetSnapshot {
            queued_bytes: 0,
            in_flight_bytes: 0,
            byte_budget: 10,
            predicted_start_delay_ms: 45,
        };

        let AdmissionDecision::Reject(rejection) = decide_admission(&clock, &request, &lane) else {
            panic!("expected deadline rejection");
        };
        assert_eq!(
            rejection.error.code,
            crate::StableErrorCode::DeadlineExceeded
        );
        assert!(rejection.reason.contains("finish"));
    }
}
