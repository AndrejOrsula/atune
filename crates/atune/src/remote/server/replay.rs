//! The lifecycle replay ledger: completed V1 mutations, in-flight owners, and
//! the bounded waiters that share their outcome.

#[cfg(test)]
use super::{
    DEFAULT_LIFECYCLE_WAIT_TIMEOUT, DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_LIFECYCLE_OWNERS,
    DEFAULT_MAX_LIFECYCLE_WAITERS,
};
use crate::remote::wire::{self, LifecycleAttempt, LifecycleOperationId, WireError, WireResult};
use atune_core::telemetry;
use atune_core::telemetry::{Metric, Outcome};
use std::collections::{HashMap, VecDeque};
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex, WaitTimeoutResult};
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
            .saturating_add(wire::encoded_len(&response).unwrap_or(usize::MAX));
        Self {
            request,
            response,
            bytes,
        }
    }

    #[cfg(test)]
    pub(super) fn response(&self) -> WireResult {
        self.response.clone()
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
    pub(super) fn new_with_limits(capacity: usize, byte_capacity: usize) -> Self {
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
    pub(super) fn record(
        &mut self,
        operation: LifecycleOperationId,
        entry: ReplayEntry,
    ) -> Vec<(LifecycleOperationId, usize, usize)> {
        let mut evictions = Vec::new();
        if entry.bytes > self.byte_capacity {
            return evictions;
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
                evictions.push((evicted, self.entries.len(), self.bytes));
            }
        }
        evictions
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
    pub(super) result: Mutex<Option<WireResult>>,
    pub(super) ready: Condvar,
}

impl InFlight {
    pub(super) fn new(request: Vec<u8>) -> Self {
        Self {
            request,
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    /// Waits for the owner's result until `deadline`; `None` (a wait timeout
    /// too large for an `Instant`) waits without one.
    pub(super) fn wait_until(
        &self,
        deadline: Option<Instant>,
        shutdown: &AtomicBool,
    ) -> Result<WireResult, WireError> {
        #[cfg(test)]
        {
            self.wait_until_inner(deadline, shutdown, None)
        }
        #[cfg(not(test))]
        {
            self.wait_until_inner(deadline, shutdown)
        }
    }

    #[cfg(test)]
    pub(super) fn wait_until_with_signal(
        &self,
        deadline: Option<Instant>,
        shutdown: &AtomicBool,
        wait_started: &SyncSender<()>,
    ) -> Result<WireResult, WireError> {
        self.wait_until_inner(deadline, shutdown, Some(wait_started))
    }

    fn wait_until_inner(
        &self,
        deadline: Option<Instant>,
        shutdown: &AtomicBool,
        #[cfg(test)] wait_started: Option<&SyncSender<()>>,
    ) -> Result<WireResult, WireError> {
        let mut result = self
            .result
            .lock()
            .map_err(|_| uncertain_error("remote lifecycle in-flight result lock is poisoned"))?;
        while result.is_none() {
            if shutdown.load(Ordering::Acquire) {
                return Ok(outcome_uncertain(
                    "remote server shutdown interrupted an in-flight lifecycle operation",
                ));
            }
            let Some(wait_for) = waiter_interval(deadline) else {
                return Ok(waiter_deadline_response());
            };
            #[cfg(test)]
            if let Some(wait_started) = wait_started {
                let _ = wait_started.send(());
            }
            let Ok((next, timeout)) = self.ready.wait_timeout(result, wait_for) else {
                return Err(uncertain_error(
                    "remote lifecycle in-flight condition variable is poisoned",
                ));
            };
            result = next;
            if waiter_deadline_expired(timeout, result.is_some(), deadline) {
                return Ok(waiter_deadline_response());
            }
        }
        Ok(result.as_ref().cloned().unwrap_or_else(|| {
            outcome_uncertain("remote lifecycle waiter was notified without a result")
        }))
    }

    pub(super) fn finish(&self, response: WireResult) {
        if let Ok(mut result) = self.result.lock()
            && result.is_none()
        {
            *result = Some(response);
        }
        self.ready.notify_all();
    }
}

fn waiter_interval(deadline: Option<Instant>) -> Option<Duration> {
    let interval = Duration::from_millis(100);
    match deadline {
        Some(deadline) => {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                None
            } else {
                Some(remaining.min(interval))
            }
        }
        None => Some(interval),
    }
}

fn waiter_deadline_expired(
    timeout: WaitTimeoutResult,
    has_result: bool,
    deadline: Option<Instant>,
) -> bool {
    timeout.timed_out() && !has_result && deadline.is_some_and(|end| Instant::now() >= end)
}

fn waiter_deadline_response() -> WireResult {
    WireResult::Err(WireError::ReplayUnavailable(
        "lifecycle owner is still in flight; outcome is unknown after the waiter deadline"
            .to_owned(),
    ))
}

#[derive(Debug)]
pub(super) struct ReplayCoordinator {
    pub(super) state: Arc<Mutex<ReplayState>>,
    shutdown: Arc<AtomicBool>,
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
        shutdown: Arc<AtomicBool>,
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
        if let Ok(mut state) = self.state.lock() {
            state.waiters = state.waiters.saturating_sub(1);
        }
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
            mem::take(&mut self.request),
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
        let response = outcome_uncertain(
            "lifecycle owner dropped before completion; outcome is unknown and was not retried",
        );
        self.active = false;
        complete_owner(
            &self.state,
            self.operation,
            &self.inflight,
            mem::take(&mut self.request),
            response,
            false,
        );
    }
}

/// Completes an owner only while its `Arc<InFlight>` is still the identity in
/// the map. A stale owner can wake its own waiters, but cannot remove or
/// overwrite a newer ledger entry.
fn complete_owner(
    state_ref: &Mutex<ReplayState>,
    operation: LifecycleOperationId,
    inflight: &Arc<InFlight>,
    request: Vec<u8>,
    response: WireResult,
    emit_diagnostics: bool,
) {
    // Publish before cache bookkeeping and diagnostics. Once published, a
    // later panic cannot replace the known outcome with an unknown one.
    inflight.finish(response.clone());
    let entry = ReplayEntry::new(request, response);
    let evictions = {
        let Ok(mut state) = state_ref.lock() else {
            return;
        };
        let is_current = state
            .inflight
            .get(&operation)
            .is_some_and(|current| Arc::ptr_eq(current, inflight));
        if !is_current {
            return;
        }
        state.inflight.remove(&operation);
        state.owners = state.owners.saturating_sub(1);
        state.completed.record(operation, entry)
    };
    if emit_diagnostics {
        emit_evictions(evictions);
    }
}

fn emit_evictions(evictions: Vec<(LifecycleOperationId, usize, usize)>) {
    for (evicted, entries, bytes) in evictions {
        telemetry::record(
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
            entries = entries as u64,
            bytes = bytes as u64,
            "remote lifecycle replay entry evicted"
        );
    }
}

impl ReplayCoordinator {
    #[cfg(test)]
    pub(super) fn new_with_limits(entries: usize, bytes: usize) -> Self {
        Self::new_with_all_limits(
            entries,
            bytes,
            DEFAULT_MAX_LIFECYCLE_OWNERS,
            DEFAULT_MAX_LIFECYCLE_WAITERS,
            DEFAULT_MAX_CONNECTIONS,
            DEFAULT_LIFECYCLE_WAIT_TIMEOUT,
        )
    }

    pub(super) fn new_with_all_limits(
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
                completed: ReplayCache::new_with_limits(entries, bytes),
                inflight: HashMap::new(),
                shutting_down: false,
                owners: 0,
                waiters: 0,
                max_owners: owners.max(1).min(max_activity),
                max_waiters: waiters.max(1).min(max_activity),
                max_activity,
                waiter_timeout,
            })),
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn decide(
        &self,
        operation: LifecycleOperationId,
        request: Vec<u8>,
        attempt: LifecycleAttempt,
    ) -> Result<ReplayDecision, WireError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| uncertain_error("remote lifecycle replay coordinator lock is poisoned"))?;
        if state.shutting_down || self.shutdown.load(Ordering::Acquire) {
            return Ok(ReplayDecision::Return(Box::new(outcome_uncertain(
                "remote server is shutting down; lifecycle outcome is unknown",
            ))));
        }
        if let Some(decision) = completed_decision(&state, operation, &request) {
            return Ok(decision);
        }
        if let Some(decision) =
            inflight_decision(&mut state, operation, &request, &self.state, &self.shutdown)
        {
            return Ok(decision);
        }
        if matches!(attempt, LifecycleAttempt::Replay) {
            return Ok(ReplayDecision::Return(Box::new(WireResult::Err(WireError::ReplayUnavailable(
                "operation result was evicted, expired, or belongs to another server incarnation"
                    .to_owned(),
            )))));
        }
        if state.owners >= state.max_owners
            || state.owners.saturating_add(state.waiters) >= state.max_activity
        {
            return Ok(ReplayDecision::Return(Box::new(WireResult::Err(
                WireError::Storage(
                    "remote backpressure: lifecycle owner capacity is full; request did not execute"
                        .to_owned(),
                ),
            ))));
        }
        let inflight = Arc::new(InFlight::new(request));
        state.owners = state.owners.saturating_add(1);
        state.inflight.insert(operation, Arc::clone(&inflight));
        Ok(ReplayDecision::Execute(OwnerPermit {
            state: Arc::clone(&self.state),
            operation,
            request: inflight.request.clone(),
            inflight,
            active: true,
        }))
    }

    pub(super) fn finish(owner: OwnerPermit, response: WireResult) {
        owner.finish(response);
    }

    /// Stops new lifecycle admission and wakes every duplicate waiter before
    /// handler joins begin. Owners already inside backend work remain tracked;
    /// their completion cannot overwrite the explicit shutdown result.
    pub(super) fn shutdown(&self) -> Result<(), WireError> {
        self.shutdown.store(true, Ordering::Release);
        let inflight = {
            let mut state = self.state.lock().map_err(|_| {
                uncertain_error(
                    "remote lifecycle replay coordinator lock is poisoned during shutdown",
                )
            })?;
            state.shutting_down = true;
            state.inflight.values().cloned().collect::<Vec<_>>()
        };
        let response =
            outcome_uncertain("remote server is shutting down; lifecycle outcome is unknown");
        for operation in inflight {
            operation.finish(response.clone());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn cache_len(&self) -> Result<usize, WireError> {
        self.state
            .lock()
            .map(|state| state.completed.len())
            .map_err(|_| uncertain_error("remote lifecycle replay coordinator lock is poisoned"))
    }
}

fn completed_decision(
    state: &ReplayState,
    operation: LifecycleOperationId,
    request: &[u8],
) -> Option<ReplayDecision> {
    state.completed.lookup(&operation).map(|entry| {
        if entry.request == request {
            ReplayDecision::Return(Box::new(entry.response.clone()))
        } else {
            operation_conflict()
        }
    })
}

fn inflight_decision(
    state: &mut ReplayState,
    operation: LifecycleOperationId,
    request: &[u8],
    shared_state: &Arc<Mutex<ReplayState>>,
    shutdown: &Arc<AtomicBool>,
) -> Option<ReplayDecision> {
    let inflight = state.inflight.get(&operation).cloned()?;
    if inflight.request != request {
        return Some(operation_conflict());
    }
    if state.waiters >= state.max_waiters
        || state.owners.saturating_add(state.waiters) >= state.max_activity
    {
        return Some(ReplayDecision::Return(Box::new(WireResult::Err(
            WireError::Storage(
                "remote backpressure: lifecycle duplicate waiter capacity is full; request did not execute"
                    .to_owned(),
            ),
        ))));
    }
    state.waiters = state.waiters.saturating_add(1);
    Some(ReplayDecision::Wait {
        inflight,
        shutdown: Arc::clone(shutdown),
        permit: WaiterPermit {
            state: Arc::clone(shared_state),
            deadline: Instant::now().checked_add(state.waiter_timeout),
            active: true,
        },
    })
}

fn operation_conflict() -> ReplayDecision {
    ReplayDecision::Return(Box::new(WireResult::Err(WireError::Conflict(
        "lifecycle operation id was reused with a different request".to_owned(),
    ))))
}

fn uncertain_error(message: &str) -> WireError {
    WireError::from_error(&atune_core::Error::OutcomeUncertain(message.to_owned()))
}

fn outcome_uncertain(message: &str) -> WireResult {
    WireResult::Err(uncertain_error(message))
}

#[cfg(test)]
mod tests {
    use super::{InFlight, ReplayCoordinator, ReplayDecision};
    use crate::remote::wire::{
        LifecycleAttempt, LifecycleOperationId, Payload, WireError, WireResult,
    };
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn waiter_returns_published_result_after_deadline_when_reacquiring_lock() {
        let inflight = Arc::new(InFlight::new(b"request".to_vec()));
        let shutdown = AtomicBool::new(false);
        let deadline = Instant::now() + Duration::from_millis(40);
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let waiter_inflight = Arc::clone(&inflight);
        let waiter = thread::spawn(move || {
            waiter_inflight.wait_until_with_signal(Some(deadline), &shutdown, &started_tx)
        });
        started_rx.recv().expect("waiter entered its wait loop");
        thread::sleep(Duration::from_millis(10));
        let mut result = inflight.result.lock().expect("result mutex is healthy");
        thread::sleep(Duration::from_millis(50));
        *result = Some(WireResult::Ok(Payload::Unit));
        inflight.ready.notify_all();
        drop(result);
        assert!(matches!(
            waiter.join().expect("waiter joins"),
            Ok(WireResult::Ok(Payload::Unit))
        ));
    }

    #[test]
    fn activity_limit_rejects_a_duplicate_waiter_at_capacity() {
        let coordinator =
            ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 3, Duration::from_secs(1));
        let operation = LifecycleOperationId::new(1, 1);
        let owner = match coordinator
            .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
            .expect("healthy coordinator")
        {
            ReplayDecision::Execute(owner) => owner,
            other => panic!("owner admission failed: {other:?}"),
        };

        let duplicate = coordinator
            .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
            .expect("healthy coordinator");
        assert!(matches!(
            duplicate,
            ReplayDecision::Return(response)
                if matches!(response.as_ref(),
                    WireResult::Err(WireError::Storage(message))
                        if message.starts_with("remote backpressure:"))
        ));
        let state = coordinator.state.lock().expect("healthy coordinator state");
        assert_eq!(state.owners, 1);
        assert_eq!(state.waiters, 0);
        drop(state);
        ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));
    }
}
