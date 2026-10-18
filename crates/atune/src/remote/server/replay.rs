//! The lifecycle replay ledger: completed V1 mutations, in-flight owners, and
//! the bounded waiters that share their outcome.

#[cfg(test)]
use super::{
    DEFAULT_LIFECYCLE_WAIT_TIMEOUT, DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_LIFECYCLE_OWNERS,
    DEFAULT_MAX_LIFECYCLE_WAITERS,
};
use crate::remote::wire::{
    LifecycleAttempt, LifecycleOperationId, WireError, WireResult, encoded_len,
};
use atune_core::telemetry::{Metric, Outcome, record};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Completed V1 lifecycle mutations, shared by every connection a server
/// accepts: a client that lost a response reconnects and replays the exact
/// request, and gets the recorded answer instead of a second reservation.
///
/// # Invariants
///
/// The ledger holds at most `capacity` entries and accounts for at most
/// `byte_capacity` encoded request/response bytes; recording the next one
/// evicts oldest entries until both policy bounds hold. Map, allocator, and
/// response-container overhead is separate. An evicted operation is not a
/// cache miss: a replay is refused with a typed unavailable result rather than
/// re-executing a mutation. Durable receipts are intentionally deferred, so
/// restart-safe replay is not promised.
#[derive(Debug, Clone)]
pub(super) struct ReplayEntry {
    request: Vec<u8>,
    response: WireResult,
    /// Encoded request/response bytes counted against the replay policy;
    /// container and allocator overhead is not represented here.
    bytes: usize,
}

impl ReplayEntry {
    /// Builds one ledger entry and measures it before the coordinator lock is
    /// acquired. Response serialization can be large, so keeping it outside
    /// metadata coordination preserves progress for unrelated operations.
    pub(super) fn new(request: Vec<u8>, response: WireResult) -> Self {
        let bytes = request
            .len()
            .saturating_add(encoded_len(&response).unwrap_or(usize::MAX));
        Self {
            request,
            response,
            bytes,
        }
    }
}

#[derive(Debug)]
pub(super) struct ReplayCache {
    entries: HashMap<LifecycleOperationId, ReplayEntry>,
    /// Record order, oldest first — the eviction order above.
    order: VecDeque<LifecycleOperationId>,
    capacity: usize,
    byte_capacity: usize,
    bytes: usize,
}

impl ReplayCache {
    /// An empty ledger holding at most `capacity` completed mutations and
    /// accounting for `byte_capacity` encoded request/response bytes.
    pub(super) fn with_limits(capacity: usize, byte_capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
            byte_capacity: byte_capacity.max(1),
            bytes: 0,
        }
    }

    /// The recorded outcome of `operation`, if it is still remembered.
    pub(super) fn lookup(&self, operation: &LifecycleOperationId) -> Option<&ReplayEntry> {
        self.entries.get(operation)
    }

    /// Records a completed mutation, evicting oldest entries until both caps
    /// hold. An entry larger than the byte cap is deliberately not retained;
    /// a later replay is safely unavailable rather than silently re-executed.
    pub(super) fn record(&mut self, operation: LifecycleOperationId, entry: ReplayEntry) {
        if entry.bytes > self.byte_capacity {
            return;
        }
        if let Some(previous) = self.entries.remove(&operation) {
            self.bytes = self.bytes.saturating_sub(previous.bytes);
            self.order.retain(|key| key != &operation);
        }
        self.bytes = self.bytes.saturating_add(entry.bytes);
        self.entries.insert(operation, entry);
        self.order.push_back(operation);
        while self.order.len() > self.capacity || self.bytes > self.byte_capacity {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&evicted) {
                self.bytes = self.bytes.saturating_sub(entry.bytes);
                record(
                    Metric::RemoteReplayEviction,
                    Outcome::Ok,
                    1,
                    evicted.telemetry_operation(),
                );
                tracing::debug!(
                    target: "atune::remote",
                    event = "replay_eviction",
                    reason = "completed_ledger_bound",
                    operation = evicted.telemetry_operation().get(),
                    entries = self.entries.len() as u64,
                    bytes = self.bytes as u64,
                    "remote lifecycle replay entry evicted"
                );
            }
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

#[derive(Debug)]
pub(super) struct InFlight {
    request: Vec<u8>,
    result: Mutex<Option<WireResult>>,
    ready: Condvar,
}

impl InFlight {
    fn new(request: Vec<u8>) -> Self {
        Self {
            request,
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    /// Waits for the owner's result until `deadline`; `None` (a wait timeout
    /// too large for an `Instant`) waits without one.
    pub(super) fn wait_until(&self, deadline: Option<Instant>) -> WireResult {
        let mut result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        while result.is_none() {
            let Some(deadline) = deadline else {
                result = self
                    .ready
                    .wait(result)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return WireResult::Err(WireError::ReplayUnavailable(
                    "lifecycle owner is still in flight; outcome is unknown after the waiter deadline"
                        .to_owned(),
                ));
            }
            let (next, timeout) = self
                .ready
                .wait_timeout(result, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            result = next;
            if timeout.timed_out() && result.is_none() {
                return WireResult::Err(WireError::ReplayUnavailable(
                    "lifecycle owner is still in flight; outcome is unknown after the waiter deadline"
                        .to_owned(),
                ));
            }
        }
        result.as_ref().cloned().unwrap_or_else(|| {
            WireResult::Err(WireError::Storage(
                "remote lifecycle waiter was notified without a result".to_owned(),
            ))
        })
    }

    fn finish(&self, response: WireResult) {
        let mut result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        if result.is_none() {
            *result = Some(response);
        }
        self.ready.notify_all();
    }
}

#[derive(Debug)]
pub(super) struct ReplayCoordinator {
    pub(super) state: Arc<Mutex<ReplayState>>,
}

#[derive(Debug)]
pub(super) struct ReplayState {
    completed: ReplayCache,
    inflight: HashMap<LifecycleOperationId, Arc<InFlight>>,
    shutting_down: bool,
    pub(super) owners: usize,
    pub(super) waiters: usize,
    max_owners: usize,
    max_waiters: usize,
    max_activity: usize,
    waiter_timeout: Duration,
}

#[derive(Debug)]
pub(super) enum ReplayDecision {
    Return(Box<WireResult>),
    Wait {
        inflight: Arc<InFlight>,
        permit: WaiterPermit,
    },
    Execute(OwnerPermit),
}

/// A duplicate lifecycle request's bounded right to wait for its owner.
///
/// The permit is deliberately independent of the `InFlight` reference: a
/// disconnected or timed-out waiter releases its slot while the owner remains
/// in the ledger and can still publish its result.
#[derive(Debug)]
pub(super) struct WaiterPermit {
    state: Arc<Mutex<ReplayState>>,
    /// `None` when the configured wait timeout overflows an `Instant`.
    pub(super) deadline: Option<Instant>,
    active: bool,
}

impl Drop for WaiterPermit {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.waiters = state.waiters.saturating_sub(1);
    }
}

/// The right to execute one lifecycle owner operation.
///
/// Dropping an armed permit is an owner failure, not a cancellation proof. It
/// records an explicit unknown outcome and wakes waiters, retaining the
/// operation identity so a later replay cannot execute it a second time.
#[derive(Debug)]
pub(super) struct OwnerPermit {
    state: Arc<Mutex<ReplayState>>,
    operation: LifecycleOperationId,
    request: Vec<u8>,
    inflight: Arc<InFlight>,
    active: bool,
}

impl OwnerPermit {
    fn finish(mut self, response: WireResult) {
        self.active = false;
        complete_owner(
            &self.state,
            self.operation,
            &self.inflight,
            self.request.clone(),
            response,
            true,
        );
    }
}

impl Drop for OwnerPermit {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let response = WireResult::Err(WireError::ReplayUnavailable(
            "lifecycle owner dropped before completion; outcome is unknown and was not retried"
                .to_owned(),
        ));
        // A destructor must not turn cleanup into a second panic. The result
        // and waiter wake-up still happen even if a tracing callback panics.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            complete_owner(
                &self.state,
                self.operation,
                &self.inflight,
                self.request.clone(),
                response,
                true,
            );
        }));
    }
}

/// Completes an owner only while its `Arc<InFlight>` is still the identity in
/// the map. A stale owner can wake its own waiters, but cannot remove or
/// overwrite a newer ledger entry.
fn complete_owner(
    state_ref: &Arc<Mutex<ReplayState>>,
    operation: LifecycleOperationId,
    inflight: &Arc<InFlight>,
    request: Vec<u8>,
    response: WireResult,
    resume_panic: bool,
) {
    let entry = ReplayEntry::new(request, response.clone());
    let recording = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut state = state_ref.lock().unwrap_or_else(PoisonError::into_inner);
        let is_current = state
            .inflight
            .get(&operation)
            .is_some_and(|current| Arc::ptr_eq(current, inflight));
        if !is_current {
            return;
        }
        state.inflight.remove(&operation);
        state.owners = state.owners.saturating_sub(1);
        state.completed.record(operation, entry);
    }));
    // Always publish the result after the identity check. This wakes waiters
    // even when cache diagnostics or accounting panicked.
    inflight.finish(response);
    if resume_panic && let Err(payload) = recording {
        std::panic::resume_unwind(payload);
    }
}

impl ReplayCoordinator {
    #[cfg(test)]
    pub(super) fn with_limits(entries: usize, bytes: usize) -> Self {
        Self::with_all_limits(
            entries,
            bytes,
            DEFAULT_MAX_LIFECYCLE_OWNERS,
            DEFAULT_MAX_LIFECYCLE_WAITERS,
            DEFAULT_MAX_CONNECTIONS,
            DEFAULT_LIFECYCLE_WAIT_TIMEOUT,
        )
    }

    pub(super) fn with_all_limits(
        entries: usize,
        bytes: usize,
        owners: usize,
        waiters: usize,
        max_connections: usize,
        waiter_timeout: Duration,
    ) -> Self {
        let max_activity = max_connections.saturating_sub(2).max(1);
        Self {
            state: Arc::new(Mutex::new(ReplayState {
                completed: ReplayCache::with_limits(entries, bytes),
                inflight: HashMap::new(),
                shutting_down: false,
                owners: 0,
                waiters: 0,
                max_owners: owners.max(1).min(max_activity),
                max_waiters: waiters.max(1).min(max_activity),
                max_activity,
                waiter_timeout,
            })),
        }
    }

    pub(super) fn decide(
        &self,
        operation: LifecycleOperationId,
        request: Vec<u8>,
        attempt: LifecycleAttempt,
    ) -> ReplayDecision {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.shutting_down {
            return ReplayDecision::Return(Box::new(WireResult::Err(
                WireError::ReplayUnavailable(
                    "remote server is shutting down; lifecycle request did not execute".to_owned(),
                ),
            )));
        }
        if let Some(entry) = state.completed.lookup(&operation) {
            if entry.request == request {
                return ReplayDecision::Return(Box::new(entry.response.clone()));
            }
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::Conflict(
                "lifecycle operation id was reused with a different request".to_owned(),
            ))));
        }
        if let Some(inflight) = state.inflight.get(&operation).cloned() {
            if inflight.request == request {
                if state.waiters >= state.max_waiters
                    || state.owners.saturating_add(state.waiters) >= state.max_activity
                {
                    return ReplayDecision::Return(Box::new(WireResult::Err(
                        WireError::Storage(
                            "remote backpressure: lifecycle duplicate waiter capacity is full; request did not execute"
                                .to_owned(),
                        ),
                    )));
                }
                state.waiters = state.waiters.saturating_add(1);
                return ReplayDecision::Wait {
                    inflight,
                    permit: WaiterPermit {
                        state: Arc::clone(&self.state),
                        deadline: Instant::now().checked_add(state.waiter_timeout),
                        active: true,
                    },
                };
            }
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::Conflict(
                "lifecycle operation id was reused with a different request".to_owned(),
            ))));
        }
        if matches!(attempt, LifecycleAttempt::Replay) {
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::ReplayUnavailable(
                "operation result was evicted, expired, or belongs to another server incarnation"
                    .to_owned(),
            ))));
        }
        if state.owners >= state.max_owners
            || state.owners.saturating_add(state.waiters) >= state.max_activity
        {
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::Storage(
                "remote backpressure: lifecycle owner capacity is full; request did not execute"
                    .to_owned(),
            ))));
        }
        let inflight = Arc::new(InFlight::new(request));
        state.owners = state.owners.saturating_add(1);
        state.inflight.insert(operation, Arc::clone(&inflight));
        ReplayDecision::Execute(OwnerPermit {
            state: Arc::clone(&self.state),
            operation,
            request: inflight.request.clone(),
            inflight,
            active: true,
        })
    }

    pub(super) fn finish(owner: OwnerPermit, response: WireResult) {
        owner.finish(response);
    }

    /// Stops new lifecycle admission and wakes every duplicate waiter before
    /// handler joins begin. Owners already inside backend work remain tracked;
    /// their completion cannot overwrite the explicit shutdown result.
    pub(super) fn shutdown(&self) {
        let inflight = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.shutting_down = true;
            state.inflight.values().cloned().collect::<Vec<_>>()
        };
        let response = WireResult::Err(WireError::ReplayUnavailable(
            "remote server is shutting down; lifecycle outcome is unavailable".to_owned(),
        ));
        for operation in inflight {
            operation.finish(response.clone());
        }
    }

    #[cfg(test)]
    pub(super) fn cache_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .completed
            .len()
    }
}
