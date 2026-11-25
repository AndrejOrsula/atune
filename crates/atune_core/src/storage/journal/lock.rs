//! The renewable journal lease — the only thing that serialises writers.
//!
//! # Why not `flock`/`fcntl`
//!
//! The journal's headline use is a SLURM array of workers against one file on
//! a shared filesystem. POSIX record locks are exactly what one should not
//! rely on there: `fcntl` locks over NFS need a working `rpc.lockd`/NLM (or
//! `NFSv4` state) on both ends, silently degrade to no-ops on some exports, are
//! lost across a server reboot, and `flock` is emulated locally — that is, not
//! shared — on several implementations. Depending on them would make
//! correctness a property of the site's mount options.
//!
//! # What is used instead
//!
//! A lease is a **non-empty directory** published by an atomic `rename`.
//! Before publication a worker creates a private candidate directory and its
//! nonce-specific claim inside it. That ordering matters: a stale or delayed
//! predecessor can remove only its own claim, and the final non-recursive
//! `remove_dir` succeeds only for an empty predecessor directory. A successor
//! is published with its claim already present, so an old `Drop` or stale
//! breaker cannot remove the successor even if it observed the old generation
//! just before the hand-off.
//!
//! The claim carries the worker, nonce and acquisition epoch. Its renewable
//! heartbeat is an owner-specific sidecar, replaced atomically by `rename`,
//! and carries the current epoch and shared-clock timestamp. A stale breaker
//! first fences the observed `(nonce, epoch)` with an owner-specific revoke
//! marker, rechecks the lease, then removes only the old claim and directory.
//! Renewal refuses a revoked epoch. The epoch and identity are checked again
//! before a lease is released or a journal mutation is appended.
//!
//! A marker that exists but is not a complete marker for the observed owner,
//! such as the empty file a breaker killed between creating and writing it
//! leaves behind, is neither a fence nor absence. The breaker stops there,
//! and the waiter keeps its ordinary backoff and reports its timeout with the
//! marker path. While the observed generation's append ticket exists, it is
//! never removed automatically: nothing in it proves whose it is or that its
//! writer is gone. Once that generation has no ticket and no candidate, the
//! sweep at the next open removes it with the generation's other sidecars.
//!
//! A pre-lease symlink/file is still readable for diagnostics and mixed-version
//! timeout messages, but it is never automatically reclaimed: without a
//! renewable epoch there is no proof that a wall-clock age means abandonment.
//! Such a lock requires coordinated manual cleanup or a version-consistent
//! migration.
//!
//! # Fencing boundary
//!
//! A lease creates one nonce-specific append ticket before it is published.
//! The journal stages a bounded v6 head in that ticket and commits
//! it with one `rename`. Breaking a stale lease unlinks the ticket before
//! removing the old claim. A writer paused after its last identity/epoch check
//! therefore has no pathname it can create or rename after takeover; its final
//! `rename` fails, rather than appending through an old file descriptor.
//!
//! The ticket is deliberately a sibling of the lock and journal, so staging
//! and publication use the same-directory atomic-rename primitive as the lease
//! and snapshot protocols. Readers see the old or new complete head; only
//! extents reachable from that head are replayed.
//!
//! This protocol assumes the same filesystem guarantees as the journal's
//! snapshot path: exclusive creation of private files/directories and atomic
//! rename within one directory. It does not claim that an arbitrary NFS
//! mount provides those guarantees; the ignored real-filesystem test is the
//! evidence boundary for a particular mount.
//!
//! Either way the lock is advisory: it only excludes other `atune` writers.
//! Nothing stops `echo >> study.jsonl`, and nothing is meant to.
// Design provenance:
// the storage seam — `docs/concepts/storage.md`.

use super::durable_dir;
use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use crate::telemetry;
use crate::telemetry::{Metric, OperationId, Outcome};
use std::collections::hash_map::RandomState;
use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};
use std::{fs, io, process, thread, time};

/// How long to sleep between attempts, at most.
const MAX_BACKOFF: Duration = Duration::from_millis(25);

/// The first sleep between attempts.
const MIN_BACKOFF: Duration = Duration::from_micros(200);

/// Wraps an I/O failure acquiring the append lock at `path`.
fn lock_io_error(path: &Path, err: &io::Error) -> Error {
    Error::Storage(format!("journal lock {}: {err}", path.display()))
}

/// Records one terminal append-lock acquisition result.
fn record_lock_acquisition(started: Instant, outcome: Outcome) {
    telemetry::record(
        Metric::JournalLockWait,
        outcome,
        telemetry::duration_micros(started.elapsed()),
        OperationId::NONE,
    );
}

/// Marks only an acquisition that eventually succeeded after contention.
/// Terminal timeout and setup failures remain `Failed`, even when the call
/// spent time waiting for a holder; the terminal outcome and wait duration are
/// then both truthful.
fn acquisition_outcome(contended: bool, terminal: Outcome) -> Outcome {
    if contended && terminal == Outcome::Ok {
        Outcome::Contended
    } else {
        terminal
    }
}

/// The per-process counter part of a lease nonce; [`next_nonce`] mixes it
/// with a per-process random seed.
static NEXT_NONCE: AtomicU64 = AtomicU64::new(1);

/// This process's random nonce seed, drawn once (see [`next_nonce`]).
static NONCE_SEED: OnceLock<u64> = OnceLock::new();

/// An acquired lease. Dropping it releases the lease if this generation still
/// owns the published directory.
///
/// Drop is best effort: if the filesystem went away, a stale breaker already
/// reclaimed the lease, or a successor is published, there is nothing useful
/// left to do and panicking in a destructor is not an option.
#[derive(Debug)]
pub(super) struct FileLock {
    /// Shared lease state used by the renewal thread and mutation fences.
    lease: Arc<LeaseState>,
    /// Sending wakes the renewal thread during `Drop`, so a long renewal
    /// interval never makes releasing a short mutation slow.
    stop: Option<mpsc::SyncSender<()>>,
    /// The renewal thread, if it was started successfully.
    renewer: Option<JoinHandle<()>>,
}

enum CandidateAttempt {
    RetryNonce,
    Contended,
    Acquired(FileLock),
}

struct WaitState {
    started: Instant,
    timeout: Duration,
    timeout_millis: u64,
    grace: Duration,
    backoff: Duration,
    observation: Option<LeaseObservation>,
    contended: bool,
}

enum ReclaimResult {
    Broken,
    Kept,
    Blocked(PathBuf),
}

fn try_acquire_candidate(
    path: &Path,
    worker: WorkerId,
    clock: &Arc<dyn Clock>,
    grace_millis: u64,
    started: Instant,
    contended: bool,
) -> Result<CandidateAttempt> {
    let now_millis = clock.now_millis();
    let owner = Owner {
        worker,
        nonce: next_nonce(),
        epoch: 1,
        at_millis: now_millis,
    };
    let candidate = candidate_path(path, owner.nonce);
    let heartbeat = heartbeat_path(path, owner.nonce);
    let ticket = append_ticket_path(path, owner.nonce);
    if !prepare_lock_candidate(path, &candidate, &heartbeat, &ticket, &owner, started)? {
        return Ok(CandidateAttempt::RetryNonce);
    }
    match publish_candidate(&candidate, path) {
        Ok(false) => {
            discard_candidate(&candidate, &heartbeat);
            let _ = fs::remove_file(&ticket);
            Ok(CandidateAttempt::Contended)
        }
        Err(error) => {
            discard_candidate(&candidate, &heartbeat);
            let _ = fs::remove_file(&ticket);
            record_lock_acquisition(started, acquisition_outcome(contended, Outcome::Failed));
            Err(lock_io_error(path, &error))
        }
        Ok(true) => {
            let lease = Arc::new(LeaseState::new(
                path.to_path_buf(),
                claim_path(path, owner.nonce),
                heartbeat,
                ticket,
                owner,
                Arc::clone(clock),
            ));
            start_candidate_renewer(lease, grace_millis, started, contended)
        }
    }
}

fn prepare_lock_candidate(
    path: &Path,
    candidate: &Path,
    heartbeat: &Path,
    ticket: &Path,
    owner: &Owner,
    started: Instant,
) -> Result<bool> {
    match create_append_ticket(ticket) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            // A stale ticket with the same process/generation nonce is
            // a local collision. Generate another nonce rather than
            // ever reusing a source path.
            return Ok(false);
        }
        Err(error) => {
            record_lock_acquisition(started, Outcome::Failed);
            return Err(lock_io_error(path, &error));
        }
    }
    match prepare_candidate(candidate, heartbeat, owner) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            // A stale sidecar/candidate with the same nonce is a
            // local collision. Generate another nonce rather than
            // treating it as a held published lease.
            let _ = fs::remove_file(ticket);
            return Ok(false);
        }
        Err(error) => {
            let _ = fs::remove_file(ticket);
            record_lock_acquisition(started, Outcome::Failed);
            return Err(lock_io_error(path, &error));
        }
    }
    Ok(true)
}

fn start_candidate_renewer(
    lease: Arc<LeaseState>,
    grace_millis: u64,
    started: Instant,
    contended: bool,
) -> Result<CandidateAttempt> {
    let (stop, renewer) = match start_renewer(Arc::clone(&lease), grace_millis) {
        Ok(parts) => parts,
        Err(error) => {
            lease.release();
            record_lock_acquisition(started, acquisition_outcome(contended, Outcome::Failed));
            return Err(Error::Storage(format!(
                "journal lock {}: cannot start renewal: {error}",
                lease.path.display()
            )));
        }
    };
    let acquired = FileLock {
        lease,
        stop: Some(stop),
        renewer: Some(renewer),
    };
    record_lock_acquisition(started, acquisition_outcome(contended, Outcome::Ok));
    Ok(CandidateAttempt::Acquired(acquired))
}

fn wait_for_owner(path: &Path, state: &mut WaitState) -> Result<()> {
    let Some(held) = read_owner(path) else {
        state.contended = true;
        state.observation = None;
        if remove_empty_lease_directory(path) {
            state.backoff = MIN_BACKOFF;
            return Ok(());
        }
        if state.started.elapsed() >= state.timeout {
            record_lock_acquisition(
                state.started,
                acquisition_outcome(state.contended, Outcome::Failed),
            );
            return Err(Error::Storage(format!(
                "journal lock {} is unreadable: timed out after {timeout_millis} ms",
                path.display(),
                timeout_millis = state.timeout_millis,
            )));
        }
        sleep_with_backoff(&mut state.backoff);
        return Ok(());
    };
    // Somebody holds it. New leases are reclaimed only after the same
    // identity and epoch have been observed for a local monotonic
    // grace period. Their wall-clock timestamp is diagnostic only: it
    // cannot be used to steal a healthy owner whose clock is skewed.
    // Legacy locks have no renewable epoch. They are intentionally
    // never auto-broken: their wall-clock timestamp cannot prove that
    // the old writer is abandoned under clock skew or long work.
    state.contended = true;
    let blocked_by = match reclaim_unchanged_owner(path, held, state.grace, &mut state.observation)
    {
        ReclaimResult::Broken => return Ok(()),
        ReclaimResult::Kept => None,
        ReclaimResult::Blocked(marker) => Some(marker),
    };
    if state.started.elapsed() >= state.timeout {
        return Err(lock_timeout(
            path,
            state.timeout_millis,
            blocked_by,
            state.started,
            state.contended,
        ));
    }
    sleep_with_backoff(&mut state.backoff);
    Ok(())
}

fn reclaim_unchanged_owner(
    path: &Path,
    held: Owner,
    grace: Duration,
    observation: &mut Option<LeaseObservation>,
) -> ReclaimResult {
    if !is_lease_directory(path) {
        *observation = None;
        return ReclaimResult::Kept;
    }
    if !unchanged_for_grace(observation, held, grace) {
        return ReclaimResult::Kept;
    }
    match break_stale(path, &held) {
        StaleBreak::Broken => ReclaimResult::Broken,
        StaleBreak::Kept => ReclaimResult::Kept,
        StaleBreak::Blocked(marker) => ReclaimResult::Blocked(marker),
    }
}

fn lock_timeout(
    path: &Path,
    timeout_millis: u64,
    blocked_by: Option<PathBuf>,
    started: Instant,
    contended: bool,
) -> Error {
    let held = read_owner(path).map_or_else(|| "an unreadable owner".to_owned(), Owner::describe);
    let blocked = blocked_by.map_or_else(String::new, |marker| {
        format!(
            "; reclaim is blocked by revoke marker {}, which is not a complete \
             marker for that owner: remove it once no worker is still breaking this lock",
            marker.display()
        )
    });
    record_lock_acquisition(started, acquisition_outcome(contended, Outcome::Failed));
    Error::Storage(format!(
        "journal lock {} is held by {held}: timed out after {timeout_millis} ms{blocked}",
        path.display()
    ))
}

fn sleep_with_backoff(backoff: &mut Duration) {
    thread::sleep(*backoff);
    *backoff = (*backoff * 2).min(MAX_BACKOFF);
}

impl Drop for FileLock {
    fn drop(&mut self) {
        self.stop_renewal();
        self.lease.release();
    }
}

impl FileLock {
    fn stop_renewal(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(renewer) = self.renewer.take() {
            let _ = renewer.join();
        }
    }

    /// Stops renewal for a deterministic in-crate hand-off test. Production
    /// callers only stop renewal by dropping the lease.
    #[cfg(test)]
    pub(super) fn stop_renewer_for_test(&mut self) {
        self.stop_renewal();
    }

    /// Acquires the lease, waiting for at most `timeout_millis`.
    ///
    /// `clock` is read on every attempt and by the renewal thread. The
    /// timestamp in the lease is therefore the shared-clock moment of its
    /// latest successful acquisition/renewal, not the moment the wait began;
    /// it is not used to reclaim a new lease. `grace_millis` is the local
    /// monotonic observation window for an unchanged owner epoch.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the lease cannot be created for any reason other
    /// than contention, or if the timeout expires. A timeout whose last stale
    /// break stopped at an incomplete revoke marker names that marker. A lost
    /// lease is reported as [`Error::LeaseLost`] by
    /// [`assert_current`](Self::assert_current).
    pub(super) fn acquire(
        path: &Path,
        worker: WorkerId,
        clock: &Arc<dyn Clock>,
        grace_millis: u64,
        timeout_millis: u64,
    ) -> Result<Self> {
        let mut wait = WaitState {
            started: Instant::now(),
            timeout: Duration::from_millis(timeout_millis),
            timeout_millis,
            grace: Duration::from_millis(grace_millis),
            backoff: MIN_BACKOFF,
            observation: None,
            contended: false,
        };

        loop {
            match try_acquire_candidate(
                path,
                worker,
                clock,
                grace_millis,
                wait.started,
                wait.contended,
            )? {
                CandidateAttempt::Acquired(lock) => return Ok(lock),
                CandidateAttempt::RetryNonce => continue,
                CandidateAttempt::Contended => {}
            }
            // Only a completed break retries publication at once. Every other
            // attempt waits out the ordinary backoff and timeout, so a break
            // that cannot progress never turns the wait into a busy loop.
            wait_for_owner(path, &mut wait)?;
        }
    }

    /// Removes sidecars left by generations that no longer hold or contend
    /// for the lease. Call it while holding the lease, once per open:
    /// it scans the lock's directory.
    pub(super) fn sweep_orphan_sidecars(&self) {
        sweep_orphan_sidecars(&self.lease.path, self.lease.identity.nonce);
    }

    /// Verifies this lease's identity, epoch and freshness before mutation.
    pub(super) fn assert_current(&self) -> Result<()> {
        self.lease.assert_current()
    }

    /// The source path reserved for this lease's atomic journal publication.
    pub(super) fn append_ticket_path(&self) -> &Path {
        &self.lease.append_ticket_path
    }
}

/// The immutable identity and mutable renewal epoch for one lease generation.
#[derive(Debug)]
struct LeaseState {
    path: PathBuf,
    claim_path: PathBuf,
    heartbeat_path: PathBuf,
    append_ticket_path: PathBuf,
    identity: LeaseIdentity,
    clock: Arc<dyn Clock>,
    status: Mutex<LeaseStatus>,
}

/// The fields that must match before an owner may release or mutate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LeaseIdentity {
    worker: WorkerId,
    nonce: u64,
}

#[derive(Debug)]
struct LeaseStatus {
    epoch: u64,
    lost: bool,
}

/// One waiter's proof that a published owner has not advanced.
#[derive(Debug)]
struct LeaseObservation {
    identity: LeaseIdentity,
    epoch: u64,
    first_seen: Instant,
}

/// Returns true only after one identity/epoch has remained visible locally for
/// the full grace period. A zero grace explicitly means one complete
/// observation is enough, which gives deterministic hand-off tests and an
/// operator-controlled immediate-reclaim policy. The observation intentionally
/// ignores `at_millis`; that value comes from another process's potentially
/// skewed wall clock.
fn unchanged_for_grace(
    observation: &mut Option<LeaseObservation>,
    owner: Owner,
    grace: Duration,
) -> bool {
    if grace.is_zero() {
        *observation = Some(LeaseObservation {
            identity: LeaseIdentity {
                worker: owner.worker,
                nonce: owner.nonce,
            },
            epoch: owner.epoch,
            first_seen: Instant::now(),
        });
        return true;
    }
    let now = Instant::now();
    let same = observation.as_ref().is_some_and(|previous| {
        previous.identity
            == (LeaseIdentity {
                worker: owner.worker,
                nonce: owner.nonce,
            })
            && previous.epoch == owner.epoch
    });
    if same {
        observation
            .as_ref()
            .is_some_and(|previous| now.duration_since(previous.first_seen) > grace)
    } else {
        *observation = Some(LeaseObservation {
            identity: LeaseIdentity {
                worker: owner.worker,
                nonce: owner.nonce,
            },
            epoch: owner.epoch,
            first_seen: now,
        });
        false
    }
}

impl LeaseState {
    fn new(
        path: PathBuf,
        claim_path: PathBuf,
        heartbeat_path: PathBuf,
        append_ticket_path: PathBuf,
        owner: Owner,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            path,
            claim_path,
            heartbeat_path,
            append_ticket_path,
            identity: LeaseIdentity {
                worker: owner.worker,
                nonce: owner.nonce,
            },
            clock,
            status: Mutex::new(LeaseStatus {
                epoch: owner.epoch,
                lost: false,
            }),
        }
    }

    /// Renews the sidecar with a new epoch, fencing any breaker that observed
    /// the preceding epoch. The sidecar is outside the published directory,
    /// so a delayed old renewal can never write into a successor directory.
    ///
    /// Only an [`Error::LeaseLost`] latches the lease as lost. An I/O failure
    /// is an [`Error::Storage`] that leaves it held, so the next renewal or
    /// mutation checks afresh.
    fn renew(&self) -> Result<()> {
        let mut status = self
            .status
            .lock()
            .map_err(|_| Error::Storage("journal lock lease state poisoned".to_owned()))?;
        if status.lost {
            return Err(Error::LeaseLost);
        }
        let checked = self
            .check_unrevoked(status.epoch)
            .and_then(|()| self.check_owner(status.epoch));
        if matches!(checked, Err(Error::LeaseLost)) {
            status.lost = true;
        }
        checked?;
        let previous_epoch = status.epoch;
        let next = status.epoch.checked_add(1).ok_or_else(|| {
            status.lost = true;
            Error::Storage("journal lock lease epoch overflowed".to_owned())
        })?;
        let renewed = Owner {
            worker: self.identity.worker,
            nonce: self.identity.nonce,
            epoch: next,
            at_millis: self.clock.now_millis(),
        };
        // A failed replacement leaves the sidecar at the current epoch, so
        // the lease is exactly as held as before, not lost.
        replace_owner_file(&self.heartbeat_path, &renewed)
            .map_err(|err| Error::Storage(format!("journal lock renewal: {err}")))?;
        status.epoch = next;
        let checked = self
            .check_unrevoked(previous_epoch)
            .and_then(|()| self.check_unrevoked(next));
        if matches!(checked, Err(Error::LeaseLost)) {
            status.lost = true;
        }
        checked
    }

    /// Checks the published claim and sidecar immediately before a journal
    /// mutation. The current epoch is read under the same mutex that renewal
    /// updates, so a renewal cannot produce an in-process false mismatch.
    ///
    /// [`Error::LeaseLost`] only on proof: the lease is absent, names another
    /// owner or epoch, or this epoch's revoke marker is present. A file that
    /// cannot be read proves nothing, and is an [`Error::Storage`].
    fn assert_current(&self) -> Result<()> {
        let status = self
            .status
            .lock()
            .map_err(|_| Error::Storage("journal lock lease state poisoned".to_owned()))?;
        if status.lost {
            return Err(Error::LeaseLost);
        }
        self.check_unrevoked(status.epoch)?;
        self.check_owner(status.epoch)?;
        self.check_unrevoked(status.epoch)
    }

    /// Checks that no revoke marker fences `epoch` of this generation. Any
    /// present marker, complete or not, fails closed as lost; one whose
    /// presence cannot be determined is a storage error.
    fn check_unrevoked(&self, epoch: u64) -> Result<()> {
        let marker = revoke_path(&self.path, self.identity.nonce, epoch);
        match revoke_marker_state(&marker, self.identity, epoch) {
            Ok(RevokeMarkerState::Missing) => Ok(()),
            Ok(RevokeMarkerState::Matching | RevokeMarkerState::Ambiguous) => Err(Error::LeaseLost),
            Err(err) => Err(lock_io_error(&marker, &err)),
        }
    }

    /// Checks that the published lease is this generation at `epoch`. An
    /// absent lease or another owner or epoch is lost; a lease that cannot be
    /// read is a storage error.
    fn check_owner(&self, epoch: u64) -> Result<()> {
        match read_owner_checked(&self.path) {
            Ok(Some(current)) if current.matches(self.identity) && current.epoch == epoch => Ok(()),
            Ok(_) => Err(Error::LeaseLost),
            Err(err) => Err(lock_io_error(&self.path, &err)),
        }
    }

    /// Releases only this generation. The claim name is nonce-specific and
    /// `remove_dir` is deliberately non-recursive: if a successor has already
    /// replaced the directory, its own claim keeps that directory non-empty.
    fn release(&self) {
        let can_release = self
            .status
            .lock()
            .ok()
            .and_then(|status| {
                let current = read_owner(&self.path)?;
                (current.matches(self.identity) && current.epoch == status.epoch).then_some(())
            })
            .is_some();

        if can_release {
            let _ = fs::remove_file(&self.claim_path);
            let _ = fs::remove_dir(&self.path);
        }
        let _ = fs::remove_file(&self.heartbeat_path);
        let _ = fs::remove_file(&self.append_ticket_path);
        // O(1): only the current epoch's marker. Markers a breaker left for
        // older epochs belong to a generation with no ticket once this
        // returns, so the next open's `sweep_orphan_sidecars` collects them.
        if let Ok(status) = self.status.lock() {
            let _ = fs::remove_file(revoke_path(&self.path, self.identity.nonce, status.epoch));
        }
    }
}

/// Starts the lease renewer. The channel makes shutdown prompt even when the
/// ordinary renewal interval is long.
fn start_renewer(
    lease: Arc<LeaseState>,
    grace_millis: u64,
) -> io::Result<(mpsc::SyncSender<()>, JoinHandle<()>)> {
    let interval_millis = grace_millis.saturating_div(3).max(1);
    let interval = Duration::from_millis(interval_millis);
    let (stop, wake) = mpsc::sync_channel(0);
    let handle = thread::Builder::new()
        .name("atune-journal-lease".to_owned())
        .spawn(move || {
            loop {
                match wake.recv_timeout(interval) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                    Err(RecvTimeoutError::Timeout) => {
                        // Only proof ends renewal. A transient storage fault is
                        // retried next interval, so it cannot leave a healthy
                        // holder to be broken as stale.
                        if matches!(lease.renew(), Err(Error::LeaseLost)) {
                            break;
                        }
                    }
                }
            }
        })?;
    Ok((stop, handle))
}

/// Who holds a lease, and since when its heartbeat was recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Owner {
    /// The holding worker.
    worker: WorkerId,
    /// A process/generation-unique token; worker ids alone are not identity.
    nonce: u64,
    /// The renewal epoch within this nonce.
    epoch: u64,
    /// The latest successful acquisition or renewal on the shared clock.
    at_millis: u64,
}

impl Owner {
    /// The owner string stored in the claim and heartbeat sidecar.
    fn encode(self) -> String {
        format!(
            "atune-journal-lock worker={} nonce={} epoch={} at={}",
            self.worker.get(),
            self.nonce,
            self.epoch,
            self.at_millis
        )
    }

    /// Parses an owner string. The old worker/at-only spelling is accepted so
    /// an already-planted legacy lock can still be diagnosed and timed out;
    /// all new leases include nonce and epoch.
    fn decode(text: &str) -> Option<Self> {
        OwnerFields::parse(text).owner()
    }

    /// Whether the identity portion matches another lease identity.
    fn matches(self, identity: LeaseIdentity) -> bool {
        self.worker == identity.worker && self.nonce == identity.nonce
    }

    /// A human-readable form for error messages.
    fn describe(self) -> String {
        format!(
            "{} nonce={} epoch={} since {} ms",
            self.worker, self.nonce, self.epoch, self.at_millis
        )
    }
}

struct OwnerFields {
    worker: Option<u64>,
    nonce: Option<u64>,
    epoch: Option<u64>,
    at_millis: Option<u64>,
}

impl OwnerFields {
    fn parse(text: &str) -> Self {
        let mut fields = Self {
            worker: None,
            nonce: None,
            epoch: None,
            at_millis: None,
        };
        for field in text.split_whitespace() {
            if let Some(value) = field.strip_prefix("worker=") {
                fields.worker = value.parse().ok();
            } else if let Some(value) = field.strip_prefix("nonce=") {
                fields.nonce = value.parse().ok();
            } else if let Some(value) = field.strip_prefix("epoch=") {
                fields.epoch = value.parse().ok();
            } else if let Some(value) = field.strip_prefix("at=") {
                fields.at_millis = value.parse().ok();
            }
        }
        fields
    }

    fn owner(self) -> Option<Owner> {
        let (nonce, epoch) = match (self.nonce, self.epoch) {
            (Some(nonce), Some(epoch)) => (nonce, epoch),
            (None, None) => (0, 0),
            _ => return None,
        };
        Some(Owner {
            worker: WorkerId::new(self.worker?),
            nonce,
            epoch,
            at_millis: self.at_millis?,
        })
    }
}

/// Creates a lease nonce unique to this acquisition without adding a random
/// dependency to the core.
///
/// Nonces name the append ticket, sidecars and revoke markers, so they must
/// differ across processes that share a journal directory, including
/// processes on other hosts or in other PID namespaces, and a restarted
/// container whose worker reuses the previous incarnation's process id.
/// The seed comes from the standard library's per-process random hash keys
/// ([`RandomState`]), mixed with the process id and the wall clock. Within a
/// process, the counter added to the seed passes through a bijective mix, so
/// one process never repeats a nonce. Exclusive file creation still turns
/// any cross-process collision into a retry with the next nonce. Import
/// shadows and snapshot staging files take their names from it for the same
/// reason.
pub(super) fn next_nonce() -> u64 {
    use std::hash::{BuildHasher as _, Hasher as _};
    let seed = *NONCE_SEED.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(process::id());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos()),
        );
        hasher.finish()
    });
    let counter = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
    let nonce = mix64(seed.wrapping_add(counter));
    if nonce == 0 { 1 } else { nonce }
}

/// `SplitMix64`'s finalizer: a bijection on `u64` that spreads nearby inputs.
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `<path>.candidate-<nonce>` is built completely before publication.
fn candidate_path(path: &Path, nonce: u64) -> PathBuf {
    append_suffix(path, &format!(".candidate-{nonce}"))
}

/// `<path>.lease-<nonce>` is the renewable sidecar outside the published
/// directory. Its name is never reused by a successor.
fn heartbeat_path(path: &Path, nonce: u64) -> PathBuf {
    append_suffix(path, &format!(".lease-{nonce}"))
}

/// `<path>/lease-<nonce>` is the immutable, nonce-specific claim name.
fn claim_path(path: &Path, nonce: u64) -> PathBuf {
    path.join(format!("lease-{nonce}"))
}

/// `<path>.append-<nonce>` is the one source pathname a generation may publish.
/// It is created before the lease is visible and is never recreated by append.
fn append_ticket_path(path: &Path, nonce: u64) -> PathBuf {
    append_suffix(path, &format!(".append-{nonce}"))
}

/// `<path>.revoke-<nonce>-<epoch>` fences the epoch a stale breaker observed.
fn revoke_path(path: &Path, nonce: u64, epoch: u64) -> PathBuf {
    append_suffix(path, &format!(".revoke-{nonce}-{epoch}"))
}

/// Cleans revoke markers, heartbeat sidecars and heartbeat renewal temps
/// whose generation has no published or in-flight lease. An append ticket
/// protects a generation from ticket creation until release, a candidate
/// covers the same window, and the current owner is always retained. This
/// includes an incomplete revoke marker: once its generation has no ticket
/// or candidate, no breaker can still be writing it. One directory scan, so
/// it runs once per open, never per mutation.
fn sweep_orphan_sidecars(path: &Path, active_nonce: u64) {
    let Some((name, entries)) = super::scan_beside(path) else {
        return;
    };
    let lease_prefix = format!("{name}.lease-");
    let revoke_prefix = format!("{name}.revoke-");
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        let nonce = file_name
            .strip_prefix(&lease_prefix)
            .or_else(|| file_name.strip_prefix(&revoke_prefix))
            // `<nonce>`, `<nonce>-<epoch>` or `<nonce>.renew-<epoch>`.
            .and_then(|suffix| suffix.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|value| value.parse::<u64>().ok());
        let Some(nonce) = nonce else {
            continue;
        };
        if nonce == active_nonce
            || append_ticket_path(path, nonce).symlink_metadata().is_ok()
            || candidate_path(path, nonce).symlink_metadata().is_ok()
        {
            continue;
        }
        let _ = fs::remove_file(entry.path());
    }
}

/// The result of inspecting a generation-specific revoke marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RevokeMarkerState {
    /// The marker path is definitely absent.
    Missing,
    /// The marker is a regular file containing the observed identity/epoch.
    Matching,
    /// The path exists but is not an unambiguous matching marker, or changed
    /// while it was being read. All such cases fail closed.
    Ambiguous,
}

/// Whether the published path is a new directory lease rather than a legacy
/// symlink/file. `symlink_metadata` deliberately sees dangling symlinks.
fn is_lease_directory(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|metadata| metadata.file_type().is_dir())
}

/// Removes a published lease directory only when the filesystem confirms it is
/// empty. The non-recursive operation is the final race check: a successor
/// published after the directory observation is non-empty and remains intact.
fn remove_empty_lease_directory(path: &Path) -> bool {
    if !is_lease_directory(path) {
        return false;
    }
    match fs::remove_dir(path) {
        Ok(()) => true,
        Err(err) if err.kind() == ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

/// Validates one revoke marker without following a symlink at the initial or
/// final metadata check. A marker that disappears, changes type, is not UTF-8,
/// or contains another identity is ambiguity, never absence.
///
/// # Errors
///
/// Any other I/O failure, which leaves the marker's presence unknown.
/// Every caller that needs [`RevokeMarkerState::Matching`] or
/// [`RevokeMarkerState::Missing`] treats it as neither.
fn revoke_marker_state(
    path: &Path,
    identity: LeaseIdentity,
    epoch: u64,
) -> io::Result<RevokeMarkerState> {
    let first = match marker_text(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(RevokeMarkerState::Missing),
        first => first?,
    };
    // Once the marker has been seen, its vanishing is a change while reading.
    let Some(first) = first else {
        return Ok(RevokeMarkerState::Ambiguous);
    };
    let Some(second) = found(marker_text(path))?.flatten() else {
        return Ok(RevokeMarkerState::Ambiguous);
    };
    Ok(match Owner::decode(&first) {
        Some(owner) if first == second && owner.matches(identity) && owner.epoch == epoch => {
            RevokeMarkerState::Matching
        }
        Some(_) | None => RevokeMarkerState::Ambiguous,
    })
}

/// One look at a revoke marker, without following a symlink: its text, or
/// `None` when it is not a regular file, vanished while being read, or is not
/// UTF-8.
///
/// # Errors
///
/// The metadata's own failure, `NotFound` included, or any other read failure.
fn marker_text(path: &Path) -> io::Result<Option<String>> {
    if !path.symlink_metadata()?.file_type().is_file() {
        return Ok(None);
    }
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::InvalidData) => Ok(None),
        Err(err) => Err(err),
    }
}

/// `Ok(None)` for a definite `NotFound`, so a caller can tell absence from an
/// I/O failure that proves nothing.
fn found<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

/// Creates or validates the marker for one observed epoch. An error from
/// `create_new` is recoverable only when the path can be read back as the same
/// marker; every other result aborts reclamation.
fn ensure_revoke_marker(path: &Path, owner: &Owner) -> bool {
    match create_owner_file(path, owner) {
        Ok(()) => true,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => matches!(
            revoke_marker_state(
                path,
                LeaseIdentity {
                    worker: owner.worker,
                    nonce: owner.nonce,
                },
                owner.epoch,
            ),
            Ok(RevokeMarkerState::Matching)
        ),
        Err(_) => false,
    }
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Creates the sidecar, candidate directory and claim in the safe order.
fn prepare_candidate(candidate: &Path, heartbeat: &Path, owner: &Owner) -> io::Result<()> {
    create_owner_file(heartbeat, owner)?;
    if let Err(err) = fs::create_dir(candidate) {
        let _ = fs::remove_file(heartbeat);
        return Err(err);
    }
    let claim = claim_path(candidate, owner.nonce);
    if let Err(err) = create_owner_file(&claim, owner) {
        let _ = fs::remove_dir(candidate);
        let _ = fs::remove_file(heartbeat);
        return Err(err);
    }
    // The claim's *bytes* are durable (`create_owner_file` syncs them); its
    // name is an entry in `candidate`, and publication renames that directory
    // whole. So the directory's own metadata has to land before the rename can
    // publish a lease that contains it — otherwise a crash can leave a
    // published, empty lease directory, which is the one shape this protocol
    // reads as "not yet initialized". See `super::durable_dir`.
    if let Err(err) = durable_dir::sync_containing_dir(&claim) {
        let _ = fs::remove_file(&claim);
        let _ = fs::remove_dir(candidate);
        let _ = fs::remove_file(heartbeat);
        return Err(err);
    }
    Ok(())
}

/// Publishes a fully initialized candidate. `false` means another generation
/// already occupies `path`; `true` is the one-winner publication.
fn publish_candidate(candidate: &Path, path: &Path) -> io::Result<bool> {
    // `symlink_metadata` does not follow a legacy dangling symlink. The check
    // avoids replacing a pre-existing legacy lock with a directory; the
    // rename remains the publication race winner for new lease directories.
    if path.symlink_metadata().is_ok() {
        return Ok(false);
    }
    match fs::rename(candidate, path) {
        Ok(()) => {
            // Best-effort, and deliberately so. The rename has already WON: the
            // lease exists, this process holds it, and the caller's error path
            // discards `candidate` — which no longer exists — while unlinking
            // the heartbeat. Returning an error here would therefore strand a
            // published lease with no renewer behind it, and every other worker
            // would have to wait out the grace period for a lock nobody holds.
            //
            // What is given up is smaller than that by far: the entry's bytes
            // are already synced, so only a machine crash can lose the *name*,
            // and a lease lost that way reads as absent — free to claim, which
            // is right, because the worker that published it is the one the
            // crash just killed. See `super::durable_dir`.
            let _ = durable_dir::sync_containing_dir(path);
            Ok(true)
        }
        Err(_err) if path.symlink_metadata().is_ok() => Ok(false),
        Err(err) => Err(err),
    }
}

/// Creates a complete owner file with exclusive creation and a durable write.
fn create_owner_file(path: &Path, owner: &Owner) -> io::Result<()> {
    use std::io::Write as _;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(owner.encode().as_bytes())?;
    file.sync_data()
}

/// Creates an empty generation-bound append ticket before lease publication.
fn create_append_ticket(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.sync_data()
}

/// Replaces one sidecar atomically. The temporary file is outside the lock
/// directory, so a late old renewal cannot pollute a successor directory.
fn replace_owner_file(path: &Path, owner: &Owner) -> io::Result<()> {
    let temp = append_suffix(path, &format!(".renew-{}", owner.epoch));
    let result = (|| {
        create_owner_file(&temp, owner)?;
        fs::rename(&temp, path)
    })();
    if result.is_ok() {
        // After the rename, for the same reason as `publish_candidate`: the
        // caller turns any error from here into `status.lost = true`, so
        // propagating would drop a lease this process still holds in order to
        // report a durability it merely failed to *improve*. A crash that loses
        // the renewal reverts the sidecar to the previous epoch, which reads as
        // a lease closer to expiry than it is — a possible takeover, never a
        // wrong one. See `super::durable_dir`.
        let _ = durable_dir::sync_containing_dir(path);
    }
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Removes a losing candidate without recursively touching anything.
fn discard_candidate(candidate: &Path, heartbeat: &Path) {
    if let Ok(entries) = fs::read_dir(candidate) {
        for entry in entries.flatten() {
            let _ = fs::remove_file(entry.path());
        }
    }
    let _ = fs::remove_dir(candidate);
    let _ = fs::remove_file(heartbeat);
}

/// Reads the current lease from a published directory, or a legacy symlink/
/// file left by an older atune build. `None` when there is none, it cannot be
/// decoded, or it cannot be read: acquisition and stale breaking act only on
/// an owner they could read.
fn read_owner(path: &Path) -> Option<Owner> {
    read_owner_checked(path).ok().flatten()
}

/// [`read_owner`] for the holder's own checks, which must tell a lease that
/// is gone from one that could not be read. `Ok(None)` means the lease
/// is definitely absent (`NotFound`) or holds no decodable claim.
///
/// # Errors
///
/// Any other I/O failure reading the lease directory, claim or heartbeat.
fn read_owner_checked(path: &Path) -> io::Result<Option<Owner>> {
    let Some(metadata) = found(path.symlink_metadata())? else {
        return Ok(None);
    };
    if !metadata.file_type().is_dir() {
        return Ok(read_legacy_owner(path));
    }
    let Some(entries) = found(fs::read_dir(path))? else {
        return Ok(None);
    };
    for entry in entries {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with("lease-") {
            return read_claim(path, &entry.path());
        }
    }
    Ok(None)
}

/// The owner a published lease's claim names, at its heartbeat's epoch.
/// `Ok(None)` when the claim is gone or cannot be decoded.
///
/// # Errors
///
/// Any I/O failure but `NotFound` reading the claim or the heartbeat.
fn read_claim(lease: &Path, claim_path: &Path) -> io::Result<Option<Owner>> {
    let Some(claim) = found(fs::read_to_string(claim_path))?
        .as_deref()
        .and_then(Owner::decode)
    else {
        return Ok(None);
    };
    // A missing or foreign heartbeat leaves the claim's epoch; one that
    // cannot be read may hold a later epoch, so it is not guessed.
    let renewed = found(fs::read_to_string(heartbeat_path(lease, claim.nonce)))?
        .and_then(|text| Owner::decode(&text))
        .filter(|owner| {
            owner.matches(LeaseIdentity {
                worker: claim.worker,
                nonce: claim.nonce,
            })
        });
    Ok(Some(renewed.unwrap_or(claim)))
}

/// Reads the pre-lease owner representation for compatibility with a lock
/// planted by an older process/test. Legacy locks are never auto-reclaimed.
#[cfg(unix)]
fn read_legacy_owner(path: &Path) -> Option<Owner> {
    let target = fs::read_link(path).ok()?;
    Owner::decode(&target.to_string_lossy())
}

/// Reads the pre-lease owner representation for compatibility with a lock
/// planted by an older process/test. Legacy locks are never auto-reclaimed.
#[cfg(not(unix))]
fn read_legacy_owner(path: &Path) -> Option<Owner> {
    Owner::decode(&fs::read_to_string(path).ok()?)
}

/// Removes the source path that a generation could use for an atomic publish.
/// A missing ticket is already safe: it means the generation either committed
/// it or another breaker removed it first.
fn remove_append_ticket(path: &Path, nonce: u64) -> bool {
    match fs::remove_file(append_ticket_path(path, nonce)) {
        Ok(()) => true,
        Err(err) if err.kind() == ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

/// What one [`break_stale`] attempt achieved.
#[derive(Debug, Clone, PartialEq, Eq)]
enum StaleBreak {
    /// The observed generation is gone; publication may be retried at once.
    Broken,
    /// The observed generation was left in place: it renewed, a racing
    /// breaker or successor intervened, or a filesystem step failed.
    Kept,
    /// The observed epoch's revoke marker exists but is not a complete
    /// matching marker, so it is neither this breaker's fence nor absence. A
    /// breaker killed between creating and writing it leaves this state; only
    /// the open-time sweep removes it, once the observed generation's append
    /// ticket and candidate are gone.
    Blocked(PathBuf),
}

/// Fences and breaks a lease after the caller has proved that its identity and
/// epoch remained unchanged for the local grace period. The claim is unique
/// to `held.nonce`; the append ticket is removed before the claim, so a stale
/// writer cannot publish after the successor takes over. The final
/// `remove_dir` is intentionally not recursive, so a successor published
/// between the two operations remains intact.
///
/// Only [`StaleBreak::Broken`] means the old generation is gone. The caller
/// must not retry immediately after any other result.
fn break_stale(path: &Path, held: &Owner) -> StaleBreak {
    if !is_lease_directory(path) {
        return StaleBreak::Kept;
    }
    break_stale_directory(path, held)
}

fn break_stale_directory(path: &Path, held: &Owner) -> StaleBreak {
    let revoke = revoke_path(path, held.nonce, held.epoch);
    if !ensure_revoke_marker(&revoke, held) {
        return blocked_revoke(&revoke);
    }
    if !stale_revoke_matches(path, held, &revoke) {
        return StaleBreak::Kept;
    }
    // This is the hard append fence. A stale writer may still have an
    // already-open file descriptor, but its ticket pathname is gone and
    // append never recreates it; the later rename can therefore only fail.
    if !remove_append_ticket(path, held.nonce) || !stale_revoke_matches(path, held, &revoke) {
        return StaleBreak::Kept;
    }
    reclaim_stale_generation(path, held, &revoke)
}

fn blocked_revoke(revoke: &Path) -> StaleBreak {
    // `symlink_metadata` sees a dangling symlink too: any present
    // non-matching path blocks this epoch's reclaim until removed.
    if revoke.symlink_metadata().is_ok() {
        StaleBreak::Blocked(revoke.to_path_buf())
    } else {
        StaleBreak::Kept
    }
}

fn stale_revoke_matches(path: &Path, held: &Owner, revoke: &Path) -> bool {
    // A renewal increments the epoch. Re-reading after the revoke means a
    // successful renewal wins over the stale snapshot; a renewal racing
    // after this point sees the revoke marker and loses the lease.
    read_owner(path).is_some_and(|current| current == *held)
        && matches!(
            revoke_marker_state(
                revoke,
                LeaseIdentity {
                    worker: held.worker,
                    nonce: held.nonce,
                },
                held.epoch,
            ),
            Ok(RevokeMarkerState::Matching)
        )
}

fn reclaim_stale_generation(path: &Path, held: &Owner, revoke: &Path) -> StaleBreak {
    // A renewal may have been in flight while the ticket was fenced. Do
    // not remove the claim unless the observed epoch is still unchanged.
    let _ = fs::remove_file(claim_path(path, held.nonce));
    if !old_generation_gone(path, held) {
        return StaleBreak::Kept;
    }
    let _ = fs::remove_file(heartbeat_path(path, held.nonce));
    if stale_revoke_matches_marker(held, revoke) {
        let _ = fs::remove_file(revoke);
    }
    StaleBreak::Broken
}

fn old_generation_gone(path: &Path, held: &Owner) -> bool {
    if fs::remove_dir(path).is_ok() {
        return true;
    }
    match path.symlink_metadata() {
        Err(err) if err.kind() == ErrorKind::NotFound => true,
        Ok(metadata) if metadata.file_type().is_dir() => read_owner(path).is_some_and(|current| {
            !current.matches(LeaseIdentity {
                worker: held.worker,
                nonce: held.nonce,
            })
        }),
        Ok(_) | Err(_) => false,
    }
}

fn stale_revoke_matches_marker(held: &Owner, revoke: &Path) -> bool {
    matches!(
        revoke_marker_state(
            revoke,
            LeaseIdentity {
                worker: held.worker,
                nonce: held.nonce,
            },
            held.epoch,
        ),
        Ok(RevokeMarkerState::Matching)
    )
}

#[cfg(test)]
mod tests {
    use super::{FileLock, Owner, StaleBreak};
    use crate::clock::{Clock, ManualClock};
    use crate::error;
    use crate::id::WorkerId;
    use crate::telemetry::{METRICS_TARGET, tests};
    use std::fmt::Debug;
    use std::fs::File;
    #[cfg(unix)]
    use std::fs::Permissions;
    #[cfg(unix)]
    use std::os::unix;
    use std::path::Path;
    use std::sync::{Arc, Mutex, atomic, mpsc};
    use std::time::{Duration, Instant};
    use std::{fs, process, thread};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Record};
    use tracing::{Subscriber, span, subscriber};

    #[test]
    fn backoff_doubles_after_a_contended_retry() {
        let mut backoff = Duration::from_micros(200);

        super::sleep_with_backoff(&mut backoff);

        // The retry sequence doubles 200 µs to 400 µs before applying the cap.
        assert_eq!(backoff, Duration::from_micros(400));
    }

    #[derive(Debug)]
    struct PanicSubscriber;

    impl Subscriber for PanicSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {
            panic!("injected lock telemetry subscriber panic");
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    #[derive(Debug, Default)]
    struct CapturedOutcome {
        metric: String,
        outcome: String,
    }

    impl Visit for CapturedOutcome {
        fn record_debug(&mut self, _field: &Field, _value: &dyn Debug) {}

        fn record_str(&mut self, field: &Field, value: &str) {
            match field.name() {
                "metric" => self.metric = value.to_owned(),
                "outcome" => self.outcome = value.to_owned(),
                _ => {}
            }
        }
    }

    #[derive(Debug)]
    struct OutcomeCapture {
        events: Arc<Mutex<Vec<CapturedOutcome>>>,
    }

    impl Subscriber for OutcomeCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut captured = CapturedOutcome::default();
            event.record(&mut captured);
            self.events
                .lock()
                .expect("lock event capture mutex poisoned")
                .push(captured);
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    fn lock(path: &Path, worker: u64, clock: &Arc<ManualClock>, grace: u64) -> FileLock {
        let clock: Arc<dyn Clock> = Arc::<ManualClock>::clone(clock);
        FileLock::acquire(path, WorkerId::new(worker), &clock, grace, 50).unwrap()
    }

    fn stop_renewer(lock: &mut FileLock) {
        if let Some(stop) = lock.stop.take() {
            let _ = stop.send(());
        }
        if let Some(renewer) = lock.renewer.take() {
            let _ = renewer.join();
        }
    }

    fn wait_for_epoch(path: &Path, previous: u64) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while super::read_owner(path).is_none_or(|owner| owner.epoch <= previous) {
            assert!(
                Instant::now() < deadline,
                "lease renewer did not advance epoch"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn candidate_owner() -> Owner {
        Owner {
            worker: WorkerId::new(7),
            nonce: 41,
            epoch: 1,
            at_millis: 1_000,
        }
    }

    #[test]
    fn prepare_lock_candidate_creates_all_generation_files() {
        let dir = super::super::tests::temp_dir("lock-prepare-candidate");
        let path = dir.path().join("study.jsonl.lock");
        let candidate = super::candidate_path(&path, 41);
        let heartbeat = super::heartbeat_path(&path, 41);
        let ticket = super::append_ticket_path(&path, 41);

        assert!(
            super::prepare_lock_candidate(
                &path,
                &candidate,
                &heartbeat,
                &ticket,
                &candidate_owner(),
                Instant::now(),
            )
            .unwrap()
        );
        assert_eq!(
            super::read_owner(&candidate).unwrap().worker,
            WorkerId::new(7)
        );
        assert!(super::read_owner(&path).is_none());
        assert!(heartbeat.is_file());
        assert!(ticket.is_file());
    }

    #[test]
    fn prepare_lock_candidate_ticket_collision_retries_without_touching_it() {
        let dir = super::super::tests::temp_dir("lock-prepare-ticket-collision");
        let path = dir.path().join("study.jsonl.lock");
        let candidate = super::candidate_path(&path, 41);
        let heartbeat = super::heartbeat_path(&path, 41);
        let ticket = super::append_ticket_path(&path, 41);
        fs::write(&ticket, b"old ticket").unwrap();

        assert!(
            !super::prepare_lock_candidate(
                &path,
                &candidate,
                &heartbeat,
                &ticket,
                &candidate_owner(),
                Instant::now(),
            )
            .unwrap()
        );
        assert_eq!(fs::read(&ticket).unwrap(), b"old ticket");
        assert!(!candidate.exists());
        assert!(!heartbeat.exists());
    }

    #[test]
    fn prepare_lock_candidate_sidecar_collisions_preserve_existing_state() {
        let dir = super::super::tests::temp_dir("lock-prepare-sidecar-collision");
        let path = dir.path().join("study.jsonl.lock");
        let owner = candidate_owner();
        let candidate = super::candidate_path(&path, owner.nonce);
        let heartbeat = super::heartbeat_path(&path, owner.nonce);
        let ticket = super::append_ticket_path(&path, owner.nonce);

        fs::write(&heartbeat, b"existing heartbeat").unwrap();
        assert!(
            !super::prepare_lock_candidate(
                &path,
                &candidate,
                &heartbeat,
                &ticket,
                &owner,
                Instant::now(),
            )
            .unwrap()
        );
        assert_eq!(fs::read(&heartbeat).unwrap(), b"existing heartbeat");
        assert!(!ticket.exists());
        assert!(!candidate.exists());

        fs::remove_file(&heartbeat).unwrap();
        fs::create_dir(&candidate).unwrap();
        fs::write(candidate.join("sentinel"), b"keep").unwrap();
        assert!(
            !super::prepare_lock_candidate(
                &path,
                &candidate,
                &heartbeat,
                &ticket,
                &owner,
                Instant::now(),
            )
            .unwrap()
        );
        assert_eq!(fs::read(candidate.join("sentinel")).unwrap(), b"keep");
        assert!(!heartbeat.exists());
        assert!(!ticket.exists());
    }

    #[test]
    fn prepare_lock_candidate_setup_errors_are_reported_and_cleaned_up() {
        let dir = super::super::tests::temp_dir("lock-prepare-errors");
        let path = dir.path().join("study.jsonl.lock");
        let owner = candidate_owner();
        let ticket = dir.path().join("missing-parent/ticket");
        let error = super::prepare_lock_candidate(
            &path,
            &super::candidate_path(&path, owner.nonce),
            &super::heartbeat_path(&path, owner.nonce),
            &ticket,
            &owner,
            Instant::now(),
        )
        .unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));

        let blocker = dir.path().join("not-a-directory");
        fs::write(&blocker, b"file").unwrap();
        let ticket = dir.path().join("candidate-error.append");
        let heartbeat = blocker.join("heartbeat");
        let candidate = blocker.join("candidate");
        let error = super::prepare_lock_candidate(
            &path,
            &candidate,
            &heartbeat,
            &ticket,
            &owner,
            Instant::now(),
        )
        .unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(!ticket.exists());
        assert!(!candidate.exists());
    }

    #[test]
    fn old_generation_gone_removes_only_the_observed_generation() {
        let dir = super::super::tests::temp_dir("lock-old-generation-gone");
        let path = dir.path().join("study.jsonl.lock");
        let held = candidate_owner();

        fs::create_dir(&path).unwrap();
        assert!(super::old_generation_gone(&path, &held));
        assert!(!path.exists());
        assert!(super::old_generation_gone(&path, &held));

        fs::create_dir(&path).unwrap();
        super::create_owner_file(&super::claim_path(&path, held.nonce), &held).unwrap();
        assert!(!super::old_generation_gone(&path, &held));
        assert!(path.is_dir());

        fs::remove_file(super::claim_path(&path, held.nonce)).unwrap();
        let successor = Owner {
            worker: WorkerId::new(8),
            nonce: held.nonce + 1,
            ..held
        };
        super::create_owner_file(&super::claim_path(&path, successor.nonce), &successor).unwrap();
        assert!(super::old_generation_gone(&path, &held));
        assert_eq!(super::read_owner(&path).unwrap().worker, successor.worker);

        fs::remove_dir_all(&path).unwrap();
        fs::write(&path, b"legacy lock").unwrap();
        assert!(!super::old_generation_gone(&path, &held));
        assert_eq!(fs::read(&path).unwrap(), b"legacy lock");
    }

    #[test]
    fn subscriber_panic_after_lock_acquisition_releases_the_lease() {
        tests::open_global_gates();
        let dir = super::super::tests::temp_dir("lock-telemetry-panic");
        let path = dir.path().join("study.jsonl.lock");
        let thread_path = path.clone();
        let clock = Arc::new(ManualClock::new(2_000));
        let result = thread::spawn(move || {
            let clock_dyn: Arc<dyn Clock> = clock;
            subscriber::with_default(PanicSubscriber, || {
                let _ = FileLock::acquire(&thread_path, WorkerId::new(1), &clock_dyn, 10, 50);
            });
        })
        .join();
        result.expect_err("lock telemetry panic must propagate");
        path.symlink_metadata()
            .expect_err("RAII lock must release after a success-record panic");
    }

    #[test]
    fn stale_takeover_records_a_contended_success() {
        tests::open_global_gates();
        let events = Arc::new(Mutex::new(Vec::new()));
        let dir = super::super::tests::temp_dir("lock-contended-success");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(3_000));
        let clock_dyn: Arc<dyn Clock> = clock;
        subscriber::with_default(
            OutcomeCapture {
                events: Arc::clone(&events),
            },
            || {
                let mut held =
                    FileLock::acquire(&path, WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
                held.stop_renewer_for_test();
                let stolen = FileLock::acquire(&path, WorkerId::new(2), &clock_dyn, 0, 50)
                    .expect("zero grace permits deterministic stale takeover");
                drop(held);
                drop(stolen);
            },
        );
        let outcomes: Vec<String> = events
            .lock()
            .expect("lock event capture mutex poisoned")
            .iter()
            .filter(|event| event.metric == "journal_lock_wait")
            .map(|event| event.outcome.clone())
            .collect();
        assert_eq!(outcomes, ["ok", "contended"]);
    }

    #[test]
    fn owner_strings_round_trip() {
        let owner = Owner {
            worker: WorkerId::new(7),
            nonce: 42,
            epoch: 9,
            at_millis: 1_234,
        };
        assert_eq!(Owner::decode(&owner.encode()), Some(owner));
        assert_eq!(
            Owner::decode("atune-journal-lock worker=7 at=1234"),
            Some(Owner {
                nonce: 0,
                epoch: 0,
                ..owner
            })
        );
        assert_eq!(Owner::decode("garbage"), None);
        assert_eq!(
            Owner::decode("worker=1"),
            None,
            "a partial owner is not one"
        );
        assert!(owner.describe().contains("worker#7"));
    }

    #[test]
    fn versioned_owner_requires_nonce_and_epoch() {
        let owner = Owner {
            worker: WorkerId::new(7),
            nonce: 42,
            epoch: 9,
            at_millis: 1_234,
        };
        assert_eq!(
            Owner::decode("atune-journal-lock worker=7 nonce=42 epoch=9 at=1234"),
            Some(owner),
            "a complete versioned owner decodes with all fields"
        );
        assert_eq!(
            Owner::decode("worker=7 nonce=42 at=1234"),
            None,
            "a versioned owner needs both nonce and epoch"
        );
        assert_eq!(
            Owner::decode("worker=7 epoch=9 at=1234"),
            None,
            "an epoch without a nonce is incomplete"
        );
    }

    #[test]
    fn deterministic_empty_published_directory_is_recovered() {
        let dir = super::super::tests::temp_dir("lock-empty-recovery");
        let path = dir.path().join("study.jsonl.lock");
        fs::create_dir(&path).unwrap();
        let clock = Arc::new(ManualClock::new(1_500));

        let recovered = lock(&path, 2, &clock, 10);
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(2));
        drop(recovered);
    }

    #[test]
    fn empty_directory_recovery_starts_epoch_one_and_records_contention() {
        tests::open_global_gates();
        let events = Arc::new(Mutex::new(Vec::new()));
        let dir = super::super::tests::temp_dir("lock-empty-recovery-outcome");
        let path = dir.path().join("study.jsonl.lock");
        fs::create_dir(&path).unwrap();
        let clock = Arc::new(ManualClock::new(1_550));

        subscriber::with_default(
            OutcomeCapture {
                events: Arc::clone(&events),
            },
            || {
                let recovered = lock(&path, 2, &clock, 10);
                assert_eq!(super::read_owner(&path).unwrap().epoch, 1);
                drop(recovered);
            },
        );

        let outcomes: Vec<String> = events
            .lock()
            .expect("lock event capture mutex poisoned")
            .iter()
            .filter(|event| event.metric == "journal_lock_wait")
            .map(|event| event.outcome.clone())
            .collect();
        assert_eq!(outcomes, ["contended"]);
    }

    #[test]
    fn unreadable_nonempty_directory_times_out_without_waiting() {
        let dir = super::super::tests::temp_dir("lock-unreadable-zero-timeout");
        let path = dir.path().join("study.jsonl.lock");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("unreadable-owner"), b"not an owner").unwrap();
        let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(1_575));

        let error = FileLock::acquire(&path, WorkerId::new(2), &clock, 10, 0)
            .expect_err("a nonempty directory without an owner is not recoverable");
        let message = error.to_string();
        assert!(
            message.contains("is unreadable: timed out after 0 ms"),
            "{message}"
        );
        assert_eq!(
            fs::read(path.join("unreadable-owner")).unwrap(),
            b"not an owner"
        );
    }

    #[test]
    fn released_generations_stale_epoch_marker_is_swept_at_next_open() {
        let dir = super::super::tests::temp_dir("lock-release-revoke-cleanup");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(1_750));
        let held = lock(&path, 1, &clock, 10);
        let stale_marker = super::revoke_path(&path, held.lease.identity.nonce, 99);
        fs::write(&stale_marker, b"stale epoch").unwrap();

        drop(held);
        assert!(
            stale_marker.symlink_metadata().is_ok(),
            "release stays O(1): it removes only the current epoch's marker"
        );

        let next = lock(&path, 2, &clock, 10);
        next.sweep_orphan_sidecars();
        assert!(
            stale_marker.symlink_metadata().is_err(),
            "the open sweep must collect a released generation's older markers"
        );
        drop(next);
    }

    #[test]
    fn acquire_alone_never_scans_for_sidecars() {
        let dir = super::super::tests::temp_dir("lock-acquire-no-sweep");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(1_775));
        let orphan = super::heartbeat_path(&path, u64::MAX - 3);
        fs::write(&orphan, b"orphan").unwrap();

        let held = lock(&path, 1, &clock, 10);

        assert!(
            orphan.symlink_metadata().is_ok(),
            "a per-mutation acquire must not pay for a directory scan"
        );
        drop(held);
    }

    #[test]
    fn open_sweep_removes_orphan_sidecars_and_keeps_live_generations() {
        let dir = super::super::tests::temp_dir("lock-open-sidecar-sweep");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(1_800));
        let orphan_nonce = u64::MAX - 17;
        let orphan_owner = Owner {
            worker: WorkerId::new(99),
            nonce: orphan_nonce,
            epoch: 1,
            at_millis: 1_000,
        };
        let heartbeat = super::heartbeat_path(&path, orphan_nonce);
        let revoke = super::revoke_path(&path, orphan_nonce, 1);
        let renew_temp = super::append_suffix(&heartbeat, ".renew-4");
        fs::write(&heartbeat, orphan_owner.encode()).unwrap();
        fs::write(&revoke, orphan_owner.encode()).unwrap();
        fs::write(&renew_temp, orphan_owner.encode()).unwrap();

        // A contender between ticket creation and publication, and one
        // still building its candidate: both keep their sidecars.
        let ticketed = u64::MAX - 29;
        let ticketed_heartbeat = super::heartbeat_path(&path, ticketed);
        fs::write(super::append_ticket_path(&path, ticketed), b"").unwrap();
        fs::write(&ticketed_heartbeat, b"live").unwrap();
        let building = u64::MAX - 31;
        let building_revoke = super::revoke_path(&path, building, 2);
        fs::create_dir(super::candidate_path(&path, building)).unwrap();
        fs::write(&building_revoke, b"live").unwrap();

        let held = lock(&path, 1, &clock, 10);
        held.sweep_orphan_sidecars();

        for (orphan, what) in [
            (&heartbeat, "heartbeat"),
            (&revoke, "revoke marker"),
            (&renew_temp, "heartbeat renewal temp"),
        ] {
            assert!(
                orphan.symlink_metadata().is_err(),
                "the open sweep must remove an orphan generation's {what}"
            );
        }
        assert!(
            ticketed_heartbeat.symlink_metadata().is_ok(),
            "a generation holding an append ticket keeps its heartbeat"
        );
        assert!(
            building_revoke.symlink_metadata().is_ok(),
            "a generation with a candidate keeps its revoke marker"
        );
        assert!(
            held.lease.heartbeat_path.symlink_metadata().is_ok(),
            "the sweeping owner keeps its own heartbeat"
        );
        drop(held);
    }

    #[test]
    fn deterministic_delayed_empty_cleanup_cannot_remove_successor() {
        let dir = super::super::tests::temp_dir("lock-empty-successor");
        let path = dir.path().join("study.jsonl.lock");
        fs::create_dir(&path).unwrap();
        fs::remove_dir(&path).unwrap();

        let clock = Arc::new(ManualClock::new(1_600));
        let successor = lock(&path, 2, &clock, 10);

        assert!(!super::remove_empty_lease_directory(&path));
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(2));
        drop(successor);
    }

    #[test]
    fn deterministic_a_delayed_drop_cannot_remove_successor() {
        let dir = super::super::tests::temp_dir("lock-delayed-drop");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(1_000));

        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        // Model a killed holder so this delayed-drop identity/fencing test does
        // not depend on scheduler progress through a real-time grace window.
        fs::remove_file(&old.lease.heartbeat_path).unwrap();
        clock.set(1_011);
        let clock_dyn: Arc<dyn Clock> = clock;
        let successor = FileLock::acquire(&path, WorkerId::new(2), &clock_dyn, 0, 50)
            .expect("zero grace makes stale hand-off deterministic");

        // The old lease is delayed until after stale-break/reacquire. Its
        // nonce-specific claim and non-recursive directory release must not
        // touch the successor.
        drop(old);
        let owner = super::read_owner(&path).expect("the successor still owns the lock");
        assert_eq!(owner.worker, WorkerId::new(2));
        drop(successor);
    }

    #[test]
    fn deterministic_b_stale_breaker_cannot_unlink_a_new_epoch() {
        let dir = super::super::tests::temp_dir("lock-break-race");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(2_000));

        let mut old = lock(&path, 1, &clock, 10);
        let observed = super::read_owner(&path).unwrap();
        stop_renewer(&mut old);
        // Model a killed holder the way the `deterministic_c_late_old_writer`
        // test below already does, and for the reason its comment gives. Left as it was -- heartbeat sidecar still on disk and
        // a non-zero grace -- the successor's acquisition depends on scheduler
        // progress through a real-time observation window, while the `lock`
        // helper allows only a 50 ms acquire budget. That is not a budget a
        // loaded runner honours. This setup used to depend on scheduler
        // progress through a real-time observation window.
        //
        // What this test is about is the identity/epoch recheck in
        // `break_stale`, which the assertions below still make in full. Only
        // the hand-off that sets them up stops depending on wall-clock timing.
        fs::remove_file(&old.lease.heartbeat_path).unwrap();
        clock.set(2_011);
        let clock_dyn: Arc<dyn Clock> = clock;
        let successor = FileLock::acquire(&path, WorkerId::new(2), &clock_dyn, 0, 50)
            .expect("zero grace makes stale hand-off deterministic");

        // This is a stale breaker that retained an old observation and runs
        // after the successor has been published. The identity/epoch recheck
        // must make it a no-op.
        assert_eq!(super::break_stale(&path, &observed), StaleBreak::Kept);
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(2));
        assert_ne!(super::read_owner(&path).unwrap().nonce, observed.nonce);
        drop(old);
        drop(successor);
    }

    #[test]
    fn deterministic_c_late_old_writer_is_fenced_before_mutation() {
        let dir = super::super::tests::temp_dir("lock-late-writer");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(3_000));

        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        // Model a killed holder: the renewer has stopped and its heartbeat
        // sidecar is gone. The successor uses explicit zero grace so this
        // hand-off does not depend on scheduler progress through a real-time
        // observation window.
        fs::remove_file(&old.lease.heartbeat_path).unwrap();
        clock.set(3_011);
        let clock_dyn: Arc<dyn Clock> = clock;
        let successor = FileLock::acquire(&path, WorkerId::new(2), &clock_dyn, 0, 50)
            .expect("zero grace makes stale hand-off deterministic");

        assert!(
            !old.append_ticket_path().exists(),
            "stale takeover removes the old append ticket before publishing a successor"
        );
        assert!(matches!(old.assert_current(), Err(error::Error::LeaseLost)));
        drop(old);
        drop(successor);
    }

    #[test]
    fn stale_break_keeps_owner_when_append_ticket_cannot_be_unlinked() {
        let dir = super::super::tests::temp_dir("lock-ticket-unlink-failure");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(3_500));
        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        let held = super::read_owner(&path).unwrap();
        fs::remove_file(old.append_ticket_path()).unwrap();
        fs::create_dir(old.append_ticket_path()).unwrap();

        assert_eq!(super::break_stale(&path, &held), StaleBreak::Kept);
        assert_eq!(super::read_owner(&path).unwrap(), held);
        assert!(old.append_ticket_path().is_dir());
        drop(old);
    }

    /// A restarted container's worker often has the same process id as the
    /// incarnation before it. Revoke markers that incarnation left behind are
    /// named by `(nonce, epoch)`, so a nonce derived only from the process id
    /// and a per-process counter would make the new lease read one of them as
    /// its own fence and lose itself on the first renewal.
    #[test]
    fn a_previous_same_pid_incarnations_revoke_markers_do_not_fence_a_new_lease() {
        let dir = super::super::tests::temp_dir("lock-same-pid-incarnation");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(7_000));
        let pid = u64::from(process::id());
        // The counter values a previous incarnation with this pid used,
        // generously around this process's current position (other tests
        // acquire concurrently).
        let start = super::NEXT_NONCE.load(atomic::Ordering::SeqCst);
        for counter in start..start + 4096 {
            let nonce = (pid << 32) ^ counter;
            let stale = Owner {
                worker: WorkerId::new(1),
                nonce,
                epoch: 1,
                at_millis: 1_000,
            };
            fs::write(super::revoke_path(&path, nonce, 1), stale.encode()).unwrap();
        }
        let mut lease = lock(&path, 1, &clock, 10_000);
        stop_renewer(&mut lease);
        lease
            .lease
            .renew()
            .expect("a fresh lease is not fenced by an earlier incarnation's marker");
        drop(lease);
    }

    #[test]
    fn revoke_marker_creation_failure_cannot_break_the_observed_owner() {
        let dir = super::super::tests::temp_dir("lock-revoke-create-failure");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(5_000));
        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        let held = super::read_owner(&path).unwrap();

        // An existing malformed marker makes create_new fail. The breaker must
        // not treat that failure as proof that it fenced this epoch.
        fs::write(
            super::revoke_path(&path, held.nonce, held.epoch),
            b"not an owner",
        )
        .unwrap();
        clock.set(5_011);
        assert_eq!(
            super::break_stale(&path, &held),
            StaleBreak::Blocked(super::revoke_path(&path, held.nonce, held.epoch))
        );

        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(1));
        drop(old);
    }

    #[test]
    fn existing_matching_revoke_marker_is_the_only_recoverable_create_error() {
        let dir = super::super::tests::temp_dir("lock-revoke-existing");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(5_500));
        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        let held = super::read_owner(&path).unwrap();
        let revoke = super::revoke_path(&path, held.nonce, held.epoch);
        fs::write(&revoke, held.encode()).unwrap();

        // create_new reports AlreadyExists, so an exact read-back match may
        // be reused by a second breaker.
        assert!(super::ensure_revoke_marker(&revoke, &held));

        // A different creation error is never converted into a read-back
        // success, even if the path shape is otherwise plausible.
        let parent_file = dir.path().join("marker-parent");
        fs::write(&parent_file, b"not a directory").unwrap();
        let impossible_marker = parent_file.join("revoke");
        assert!(!super::ensure_revoke_marker(&impossible_marker, &held));
        drop(old);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_revoke_marker_fails_closed_during_renewal() {
        let dir = super::super::tests::temp_dir("lock-revoke-dangling");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(6_000));
        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        let held = super::read_owner(&path).unwrap();

        // `Path::exists()` is false for this path, even though the marker is
        // present and ambiguous. Renewal must not cross that ambiguity.
        unix::fs::symlink(
            dir.path().join("missing-revoke-target"),
            super::revoke_path(&path, held.nonce, held.epoch),
        )
        .unwrap();
        let _ = old
            .lease
            .renew()
            .expect_err("an expired lease cannot renew");
        assert_eq!(
            super::break_stale(&path, &held),
            StaleBreak::Blocked(super::revoke_path(&path, held.nonce, held.epoch))
        );
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(1));
        drop(old);
    }

    #[test]
    fn empty_revoke_marker_for_a_stale_lease_times_out_naming_the_marker() {
        const TIMEOUT_MILLIS: u64 = 50;
        // Slack for a loaded host. A contender that never returns fails the
        // test at this deadline instead of hanging the suite.
        const SLACK: Duration = Duration::from_secs(30);
        let dir = super::super::tests::temp_dir("lock-revoke-empty");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(6_500));
        let mut old = lock(&path, 1, &clock, 10);
        stop_renewer(&mut old);
        let held = super::read_owner(&path).unwrap();

        // A breaker killed between `create_new` and the write leaves an empty
        // marker for the epoch it observed. Zero grace makes every attempt a
        // stale-break attempt, so the contender meets that marker on its first
        // observation instead of depending on a real-time grace window.
        let marker = super::revoke_path(&path, held.nonce, held.epoch);
        File::create(&marker).unwrap();
        let (done, outcome) = mpsc::channel();
        let contender_path = path.clone();
        let contender_clock: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
        let started = Instant::now();
        thread::spawn(move || {
            let result = FileLock::acquire(
                &contender_path,
                WorkerId::new(2),
                &contender_clock,
                0,
                TIMEOUT_MILLIS,
            )
            .map(drop);
            let _ = done.send(result);
        });
        let err = outcome
            .recv_timeout(Duration::from_millis(TIMEOUT_MILLIS) + SLACK)
            .expect("acquire must return its timeout error, not spin on the marker")
            .expect_err("an incomplete revoke marker is never a fence");
        assert!(started.elapsed() >= Duration::from_millis(TIMEOUT_MILLIS));
        let message = err.to_string();
        assert!(
            message.contains(&format!("timed out after {TIMEOUT_MILLIS} ms")),
            "{message}"
        );
        assert!(
            message.contains(&marker.display().to_string()),
            "the timeout names the marker an operator must remove: {message}"
        );
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(1));

        // Removing the named marker is the whole manual recovery.
        fs::remove_file(&marker).unwrap();
        let clock_dyn: Arc<dyn Clock> = clock;
        let reclaimed = FileLock::acquire(&path, WorkerId::new(2), &clock_dyn, 0, TIMEOUT_MILLIS)
            .expect("zero grace reclaims once the marker is gone");
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(2));
        drop(old);
        drop(reclaimed);
    }

    #[test]
    fn extreme_clock_skew_does_not_steal_a_renewing_owner() {
        let dir = super::super::tests::temp_dir("lock-clock-skew");
        let path = dir.path().join("study.jsonl.lock");
        let owner_clock = Arc::new(ManualClock::new(0));
        // Grace periods leave a loaded host's scheduler headroom; each
        // contender waits longer than one grace window.
        let mut owner = lock(&path, 1, &owner_clock, 300);
        wait_for_epoch(&path, 1);

        // The observer's wall clock is maximally ahead, but reclaim is based
        // on the observed owner identity/epoch remaining unchanged locally.
        let observer_clock = Arc::new(ManualClock::new(u64::MAX));
        let observer: Arc<dyn Clock> = observer_clock;
        let blocked = FileLock::acquire(&path, WorkerId::new(2), &observer, 300, 900);
        let _ = blocked.expect_err("a renewing owner must not be stolen");

        // Once renewal really stops, the same observer may reclaim after its
        // local grace period; no wall-clock jump is needed.
        stop_renewer(&mut owner);
        let reclaimed = FileLock::acquire(&path, WorkerId::new(2), &observer, 300, 30_000)
            .expect("an abandoned owner remains reclaimable");
        assert_eq!(super::read_owner(&path).unwrap().worker, WorkerId::new(2));
        drop(owner);
        drop(reclaimed);
    }

    #[test]
    fn long_mutation_renewal_keeps_a_lease_fresh() {
        let dir = super::super::tests::temp_dir("lock-renew");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(4_000));
        let old = lock(&path, 1, &clock, 300);

        // Model a mutation longer than the grace period. The real renewal
        // thread must advance the epoch and heartbeat while the same lock
        // remains held; no test-only direct renewal is used here.
        for now in [4_150, 4_300, 4_450, 4_600] {
            let previous = super::read_owner(&path).unwrap().epoch;
            clock.set(now);
            wait_for_epoch(&path, previous);
        }
        old.assert_current().unwrap();

        let blocked_clock: Arc<dyn Clock> = clock;
        // The contender waits past a full grace window while renewal continues.
        let blocked = FileLock::acquire(&path, WorkerId::new(2), &blocked_clock, 300, 900);
        let _ = blocked.expect_err("a renewed long mutation must not be stolen");
        drop(old);
    }

    #[test]
    fn a_held_lock_blocks_and_a_stale_one_is_broken() {
        let dir = super::super::tests::temp_dir("lock");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(1_000));

        let mut held = lock(&path, 1, &clock, 10);
        stop_renewer(&mut held);
        // Model a killed holder: once its renewer has stopped, remove the
        // heartbeat sidecar so the contender observes only the immutable
        // claim left in the lease directory. This keeps the stale takeover
        // proof independent of a scheduler race with the renewal interval.
        fs::remove_file(&held.lease.heartbeat_path).unwrap();
        // Same clock reading, so the lock is nowhere near stale: the second
        // acquisition must time out rather than steal it.
        let held_clock: Arc<dyn Clock> = clock;
        let err = FileLock::acquire(&path, WorkerId::new(2), &held_clock, 60_000, 5).unwrap_err();
        assert!(err.to_string().contains("worker#1"), "{err}");

        // A zero grace makes the second unchanged observation sufficient. The
        // acquisition still uses its bounded retry timeout, but assumes no
        // elapsed wall-clock grace interval.
        let stolen = FileLock::acquire(&path, WorkerId::new(2), &held_clock, 0, 50)
            .expect("zero grace makes stale handoff deterministic");
        // `held` is now a lock the holder no longer owns; dropping it is the
        // documented residual of breaking, and it must not panic.
        drop(held);
        drop(stolen);
        path.symlink_metadata()
            .expect_err("releasing the lock must remove it");
    }

    /// Whether permission bits deny this test process, probed in `dir`. A
    /// root or capability-holding runner bypasses them, and the permission
    /// faults below then skip rather than pass vacuously.
    #[cfg(unix)]
    fn permissions_are_enforced(dir: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt as _;
        let canary = dir.join("permission-canary");
        fs::write(&canary, b"").unwrap();
        fs::set_permissions(&canary, Permissions::from_mode(0o000)).unwrap();
        let denied = File::open(&canary).is_err();
        fs::remove_file(&canary).unwrap();
        denied
    }

    /// Runs `probe` while `path` has permission bits `mode`, then restores
    /// them.
    #[cfg(unix)]
    fn with_mode<T>(path: &Path, mode: u32, probe: impl FnOnce() -> T) -> T {
        use std::os::unix::fs::PermissionsExt as _;
        let original = fs::metadata(path).unwrap().permissions();
        fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
        let outcome = probe();
        fs::set_permissions(path, original).unwrap();
        outcome
    }

    /// an I/O error reading the holder's own claim, heartbeat or
    /// revoke marker proves nothing about the lease. It is a storage error the
    /// caller may retry, never `LeaseLost`, which the study treats as proof
    /// and answers by discarding the trial's result.
    #[cfg(unix)]
    #[test]
    fn unreadable_lease_files_are_a_storage_error_not_a_lost_lease() {
        use crate::error::Error;
        let dir = super::super::tests::temp_dir("lock-unreadable");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(8_000));
        let mut held = lock(&path, 1, &clock, 10_000);
        stop_renewer(&mut held);
        // Past the claim's epoch, so a heartbeat that cannot be read is never
        // silently answered by the older claim either.
        held.lease.renew().unwrap();

        // Each fault is a real `EACCES`: the lease directory cannot be listed,
        // the heartbeat cannot be read, and the journal directory cannot be
        // searched, so even the revoke marker cannot be checked.
        if !permissions_are_enforced(dir.path()) {
            return;
        }
        let claim = with_mode(&path, 0o000, || held.assert_current());
        let heartbeat = with_mode(&held.lease.heartbeat_path, 0o000, || held.assert_current());
        let marker = with_mode(dir.path(), 0o600, || held.assert_current());
        for (what, outcome) in [
            ("claim", claim),
            ("heartbeat", heartbeat),
            ("marker", marker),
        ] {
            assert!(
                matches!(outcome, Err(Error::Storage(_))),
                "an unreadable {what} must be a storage error: {outcome:?}"
            );
        }
        held.assert_current()
            .expect("the same lease is current once its files read again");

        // Proof is still proof: the generation's claim and directory are gone.
        fs::remove_file(&held.lease.claim_path).unwrap();
        fs::remove_dir(&path).unwrap();
        assert!(matches!(held.assert_current(), Err(Error::LeaseLost)));
    }

    /// a renewal that fails on I/O neither proves nor causes a
    /// lost lease, so it must not latch the lease as lost.
    #[cfg(unix)]
    #[test]
    fn a_renewal_io_fault_leaves_the_lease_held() {
        use crate::error::Error;
        let dir = super::super::tests::temp_dir("lock-renew-fault");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(9_000));
        let mut held = lock(&path, 1, &clock, 10_000);
        stop_renewer(&mut held);

        // The lease cannot be read, then the heartbeat cannot be replaced.
        if !permissions_are_enforced(dir.path()) {
            return;
        }
        let unreadable = with_mode(&path, 0o000, || held.lease.renew());
        let unwritable = with_mode(dir.path(), 0o500, || held.lease.renew());
        assert!(
            matches!(unreadable, Err(Error::Storage(_))),
            "{unreadable:?}"
        );
        assert!(
            matches!(unwritable, Err(Error::Storage(_))),
            "{unwritable:?}"
        );
        held.assert_current()
            .expect("a failed renewal is not a lost lease");
        held.lease
            .renew()
            .expect("renewal resumes once the fault clears");
        held.assert_current().unwrap();
    }

    /// A breaker that fences the epoch a renewal is about to publish wins:
    /// the renewal that finds its marker after replacing the heartbeat is
    /// lost, and stays lost even once the marker is gone; the lease loss is
    /// latched as soon as it is proven.
    #[test]
    fn a_renewal_fenced_after_its_replacement_stays_lost() {
        use crate::error::Error;
        let dir = super::super::tests::temp_dir("lock-renew-fenced-next");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(9_200));
        let mut held = lock(&path, 1, &clock, 10_000);
        stop_renewer(&mut held);
        let current = super::read_owner(&path).unwrap();
        let next = Owner {
            epoch: current.epoch + 1,
            ..current
        };
        let marker = super::revoke_path(&path, next.nonce, next.epoch);
        fs::write(&marker, next.encode()).unwrap();

        assert!(matches!(held.lease.renew(), Err(Error::LeaseLost)));
        assert_eq!(
            super::read_owner(&path).unwrap().epoch,
            next.epoch,
            "the marker was found after the heartbeat was replaced"
        );
        fs::remove_file(&marker).unwrap();
        assert!(matches!(held.assert_current(), Err(Error::LeaseLost)));
        assert!(matches!(held.lease.renew(), Err(Error::LeaseLost)));
    }

    /// A revoke marker that vanishes while it is being validated is a change
    /// under the reader, which fails closed as ambiguity, never as an I/O
    /// error. The vanishing needs a race, so a second thread churns
    /// the marker while this one validates it many times.
    #[test]
    fn a_revoke_marker_vanishing_mid_check_is_ambiguous_not_an_error() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = super::super::tests::temp_dir("lock-revoke-churn");
        let path = dir.path().join("study.jsonl.lock");
        let owner = Owner {
            worker: WorkerId::new(1),
            nonce: 7,
            epoch: 3,
            at_millis: 1_000,
        };
        let marker = super::revoke_path(&path, owner.nonce, owner.epoch);
        let identity = super::LeaseIdentity {
            worker: owner.worker,
            nonce: owner.nonce,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let churn = {
            let stop = Arc::clone(&stop);
            let marker = marker.clone();
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let _ = fs::write(&marker, owner.encode());
                    let _ = fs::remove_file(&marker);
                }
            })
        };
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut failure = None;
        while failure.is_none() && Instant::now() < deadline {
            for _ in 0..1_000 {
                if let Err(err) = super::revoke_marker_state(&marker, identity, owner.epoch) {
                    failure = Some(err);
                    break;
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        churn.join().unwrap();
        assert!(failure.is_none(), "{failure:?}");
    }

    /// A marker counts as this generation's only when it names this worker,
    /// nonce and epoch: any other stable content is ambiguity, never a match.
    #[test]
    fn a_revoke_marker_naming_another_owner_or_epoch_is_ambiguous() {
        let dir = super::super::tests::temp_dir("lock-revoke-foreign");
        let path = dir.path().join("study.jsonl.lock");
        let owner = Owner {
            worker: WorkerId::new(1),
            nonce: 7,
            epoch: 3,
            at_millis: 1_000,
        };
        let identity = super::LeaseIdentity {
            worker: owner.worker,
            nonce: owner.nonce,
        };
        let marker = super::revoke_path(&path, owner.nonce, owner.epoch);
        let state = |content: &Owner| {
            fs::write(&marker, content.encode()).unwrap();
            super::revoke_marker_state(&marker, identity, owner.epoch).unwrap()
        };
        assert!(matches!(state(&owner), super::RevokeMarkerState::Matching));
        let other_worker = Owner {
            worker: WorkerId::new(2),
            ..owner
        };
        let other_epoch = Owner { epoch: 4, ..owner };
        for content in [other_worker, other_epoch] {
            assert!(
                matches!(state(&content), super::RevokeMarkerState::Ambiguous),
                "{content:?}"
            );
        }
    }

    /// the renewal thread outlives a transient fault. A renewer
    /// that stopped at the first failed renewal would leave a healthy holder
    /// to be broken as stale one grace period later.
    #[cfg(unix)]
    #[test]
    fn the_renewer_survives_a_transient_renewal_fault() {
        let dir = super::super::tests::temp_dir("lock-renewer-fault");
        let path = dir.path().join("study.jsonl.lock");
        let clock = Arc::new(ManualClock::new(9_500));
        // A 300 ms grace renews every 100 ms.
        if !permissions_are_enforced(dir.path()) {
            return;
        }
        let held = lock(&path, 1, &clock, 300);
        wait_for_epoch(&path, 1);
        // Several renewal intervals with an unwritable heartbeat directory.
        let previous = with_mode(dir.path(), 0o500, || {
            thread::sleep(Duration::from_secs(1));
            super::read_owner(&path).unwrap().epoch
        });
        wait_for_epoch(&path, previous);
        held.assert_current().unwrap();
    }
}
