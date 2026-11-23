//! Process-level recovery checks for abandoned Journal finalization owners.
#![cfg(feature = "system")]

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::objective::Outcome;
use atune_core::sampler::{Random, Sampler, SamplerState};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, JournalOptions,
    JournalStorage, LeaseObservation, OutboxPhase, ParamWrite, RenewRequest, ReservationOutcome,
    ReserveAndCreateRequest, Scope, StateBlob, Storage, SyncPage, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::study::{Budget, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialRecord, TrialState, TrialTemplate};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::result::Result as StdResult;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{env, io, process, thread};

mod support;

const CALLBACK_MARKER: &str = "ATUNE_FINALIZATION_CALLBACK:";
type ChildStdoutReader = (
    mpsc::Receiver<StdResult<String, String>>,
    thread::JoinHandle<()>,
);

/// How long the parent waits for the child to reach its callback, and then
/// for the child's first claim renewal. Both are bounds, not delays: on an
/// idle machine each wait ends within a second. Starting the child process
/// and its durable writes took longer than 10 s on a machine loaded by other
/// work, so the bound is generous.
const CHILD_WAIT: Duration = Duration::from_secs(30);

/// How long the child holds its callback open. The parent kills the child
/// as soon as it has checked the live owner, so this only has to outlast
/// both [`CHILD_WAIT`]s and the parent's checks.
const CHILD_BLOCK_SECS: u64 = 120;

fn is_callback_marker_line(line: &str) -> bool {
    line.split_whitespace()
        .any(|field| field == CALLBACK_MARKER)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "direct use as `map_err` callback keeps process errors concise"
)]
fn io_error(error: io::Error) -> Error {
    Error::Storage(error.to_string())
}

struct ChildGuard(Child);

impl ChildGuard {
    fn stop(&mut self) -> Result<()> {
        if self.0.try_wait().map_err(io_error)?.is_none() {
            self.0.kill().map_err(io_error)?;
            self.0.wait().map_err(io_error)?;
        }
        Ok(())
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn open_journal(path: &str, worker: u64) -> Result<JournalStorage> {
    JournalStorage::try_new_with_options(
        path,
        JournalOptions::new()
            .worker(WorkerId::new(worker))
            .lock_grace_millis(1_000)
            // A bound on waiting for the live child's journal lock, whose
            // durable writes outlasted 2 s on a loaded machine.
            .lock_timeout_millis(10_000),
    )
}

/// Journal adapter that renews a live owner immediately before the one
/// compare-and-acquire call. This pins the race boundary without timing sleeps.
struct RecoveryRaceStorage {
    inner: Arc<JournalStorage>,
    lifecycle: RecoveryRaceLifecycle,
}

impl RecoveryRaceStorage {
    fn new(inner: Arc<JournalStorage>) -> Self {
        Self {
            lifecycle: RecoveryRaceLifecycle {
                inner: Arc::clone(&inner),
                owner: Mutex::new(None),
                armed: AtomicBool::new(false),
            },
            inner,
        }
    }

    fn arm(&self, owner: FinalizationToken) -> Result<()> {
        *self
            .lifecycle
            .owner
            .lock()
            .map_err(|_| Error::Storage("recovery race owner mutex poisoned".into()))? =
            Some(owner);
        self.lifecycle.armed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

impl Storage for RecoveryRaceStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

struct RecoveryRaceLifecycle {
    inner: Arc<JournalStorage>,
    owner: Mutex<Option<FinalizationToken>>,
    armed: AtomicBool,
}

impl RecoveryRaceLifecycle {
    fn delegate(&self) -> Result<&dyn TrialLifecycleStorage> {
        self.inner
            .trial_lifecycle()
            .ok_or_else(|| Error::Unsupported("Journal lifecycle capability".into()))
    }
}

impl TrialLifecycleStorage for RecoveryRaceLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        self.delegate()?.reserve_and_create_if_budget(request)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        self.delegate()?.abandon(request)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.delegate()?.observe(trial)
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.delegate()?.observe_finalization(study)
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        if self.armed.swap(false, Ordering::SeqCst) {
            let owner = self
                .owner
                .lock()
                .map_err(|_| Error::Storage("recovery race owner mutex poisoned".into()))?
                .as_ref()
                .copied()
                .ok_or_else(|| Error::Storage("recovery race was armed without an owner".into()))?;
            self.delegate()?.renew_finalization(owner)?;
        }
        self.delegate()?.acquire_finalization(request)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.delegate()?.claim(request)
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.delegate()?.renew(request)
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        self.delegate()?.fail_stale(request)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.delegate()?.fenced_mutate(request)
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.delegate()?.terminal(request)
    }
}

#[derive(Default)]
struct BlockingSampler {
    after_trial_calls: AtomicU64,
}

impl Sampler for BlockingSampler {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Random::new().infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        Random::new().sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().sample_independent(study, trial, name, dist)
    }

    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        self.after_trial_calls.fetch_add(1, Ordering::SeqCst);
        if env::var_os("ATUNE_FINALIZATION_CHILD_BLOCK").is_some() {
            println!("{CALLBACK_MARKER}");
            io::stdout().flush().map_err(io_error)?;
            for _ in 0..CHILD_BLOCK_SECS {
                thread::sleep(Duration::from_secs(1));
            }
        }
        Ok(())
    }

    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(Some(StateBlob::new(
            "finalization-recovery-test",
            1,
            serde_json::json!({
                "after_trial_calls": self.after_trial_calls.load(Ordering::SeqCst)
            }),
        )))
    }

    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        if !blob.is("finalization-recovery-test", 1) {
            return Err(Error::Incompatible {
                param: "finalization recovery test sampler state".into(),
                reason: "unexpected sampler state schema".into(),
            });
        }
        let calls = blob.data["after_trial_calls"]
            .as_u64()
            .ok_or_else(|| Error::Storage("invalid sampler callback count".into()))?;
        self.after_trial_calls.store(calls, Ordering::SeqCst);
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

fn run_child(path: &str, study_id: StudyId) -> Result<()> {
    let storage = Arc::new(open_journal(path, 1)?);
    let study = Study::builder()
        .storage(storage)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(1))
        .load(study_id)?;
    let context = study
        .ask()?
        .ok_or_else(|| Error::Storage("no trial".into()))?;
    study.tell(context, 1.0.into())
}

#[test]
fn abandoned_claim_child() {
    let Ok(path) = env::var("ATUNE_FINALIZATION_JOURNAL") else {
        return;
    };
    let study = StudyId::new(
        env::var("ATUNE_FINALIZATION_STUDY")
            .expect("child study id")
            .parse()
            .expect("valid child study id"),
    );
    if let Err(error) = run_child(&path, study) {
        eprintln!("finalization child failed: {error}");
        process::exit(2);
    }
}

fn wait_for_callback(child: &mut ChildGuard) -> Result<()> {
    let (line_rx, reader) = read_child_stdout(child)?;
    let result = await_callback_marker(child, &line_rx);
    if result.is_err() {
        let _ = child.stop();
    }
    drop(line_rx);
    let joined = reader
        .join()
        .map_err(|_| Error::Storage("child stdout reader panicked".into()));
    result?;
    joined?;
    Ok(())
}

fn read_child_stdout(child: &mut ChildGuard) -> Result<ChildStdoutReader> {
    let stdout = child
        .0
        .stdout
        .take()
        .ok_or_else(|| Error::Storage("child stdout missing".into()))?;
    let (line_tx, line_rx) = mpsc::sync_channel(1);
    let reader = thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let is_marker = is_callback_marker_line(&line);
                    if line_tx.send(Ok(line)).is_err() {
                        break;
                    }
                    if is_marker {
                        break;
                    }
                }
                Err(error) => {
                    let _ = line_tx.send(Err(error.to_string()));
                    break;
                }
            }
        }
    });
    Ok((line_rx, reader))
}

fn await_callback_marker(
    child: &mut ChildGuard,
    line_rx: &mpsc::Receiver<StdResult<String, String>>,
) -> Result<()> {
    let deadline = Instant::now() + CHILD_WAIT;
    let mut observed = Vec::new();
    loop {
        if poll_callback_marker(child, line_rx, &mut observed)? {
            break Ok(());
        }
        if Instant::now() >= deadline {
            return Err(Error::Storage(format!(
                "timed out waiting for child callback; observed stdout: {observed:?}"
            )));
        }
    }
}

fn poll_callback_marker(
    child: &mut ChildGuard,
    line_rx: &mpsc::Receiver<StdResult<String, String>>,
    observed: &mut Vec<String>,
) -> Result<bool> {
    match line_rx.recv_timeout(Duration::from_millis(100)) {
        Ok(Ok(line)) if is_callback_marker_line(&line) => Ok(true),
        Ok(Ok(line)) => {
            observed.push(line.trim_end().to_owned());
            Ok(false)
        }
        Ok(Err(error)) => Err(Error::Storage(format!("reading child stdout: {error}"))),
        Err(RecvTimeoutError::Disconnected) => Err(Error::Storage(
            "child exited before entering finalization callback".into(),
        )),
        Err(RecvTimeoutError::Timeout) => {
            if let Some(status) = child.0.try_wait().map_err(io_error)? {
                return Err(Error::Storage(format!(
                    "child exited before callback: {status}"
                )));
            }
            Ok(false)
        }
    }
}

fn require_backpressure(result: &Result<()>, context: &str) {
    assert!(
        matches!(result, Err(Error::Backpressure(_))),
        "{context} must reject the actively renewing owner; got {result:?}"
    );
}

/// an actively renewing owner is live, so a writable load opens the
/// study and leaves that owner's claim and outbox to it.
fn require_load_beside_live_owner(path: &str, study_id: StudyId) -> Result<()> {
    let opened = Study::builder()
        .storage(Arc::new(open_journal(path, 3)?) as Arc<dyn Storage>)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(3))
        .load(study_id);
    assert!(
        opened.is_ok(),
        "writable load must open beside the actively renewing owner; got {:?}",
        opened.as_ref().err()
    );
    let current = JournalStorage::try_new_read_only(path)?
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("lifecycle".into()))?
        .observe_finalization(study_id)?;
    assert!(current.held(), "the load must not take the live claim");
    Ok(())
}

fn exercise_abandoned_claim(load_after_crash: bool) -> Result<()> {
    let directory = support::TempDir::new("finalization-recovery");
    let path = directory.join("study.atj").to_string_lossy().into_owned();
    let storage = Arc::new(open_journal(&path, 0)?);
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(0))
        .create(StudyConfig::new("abandoned-finalizer"))?;
    let study_id = study.id();
    let child = start_child_with_live_claim(&path, study_id)?;
    finish_abandoned_claim(load_after_crash, &path, study_id, &study, &storage, child)
}

fn start_child_with_live_claim(path: &str, study_id: StudyId) -> Result<ChildGuard> {
    let mut child = spawn_abandoned_claim_child(path, study_id)?;
    wait_for_callback(&mut child)?;

    let initial = observe_finalization_claim(path, study_id)?;
    assert!(initial.held(), "child callback must hold durable claim");
    await_claim_renewal(path, study_id, initial)?;
    Ok(child)
}

fn observe_finalization_claim(path: &str, study_id: StudyId) -> Result<FinalizationObservation> {
    JournalStorage::try_new_read_only(path)?
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("lifecycle".into()))?
        .observe_finalization(study_id)
}

fn await_claim_renewal(
    path: &str,
    study_id: StudyId,
    initial: FinalizationObservation,
) -> Result<()> {
    let renewal_deadline = Instant::now() + CHILD_WAIT;
    loop {
        thread::sleep(Duration::from_millis(100));
        let current = observe_finalization_claim(path, study_id)?;
        if current.heartbeat_seq() > initial.heartbeat_seq() {
            return Ok(());
        }
        if Instant::now() >= renewal_deadline {
            return Err(Error::Storage(
                "active child did not renew its finalization claim".into(),
            ));
        }
    }
}

fn spawn_abandoned_claim_child(path: &str, study_id: StudyId) -> Result<ChildGuard> {
    let executable = env::current_exe().map_err(io_error)?;
    Ok(ChildGuard(
        Command::new(executable)
            .arg("--exact")
            .arg("abandoned_claim_child")
            .arg("--nocapture")
            .env("ATUNE_FINALIZATION_JOURNAL", path)
            .env("ATUNE_FINALIZATION_STUDY", study_id.get().to_string())
            .env("ATUNE_FINALIZATION_CHILD_BLOCK", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(io_error)?,
    ))
}

fn finish_abandoned_claim(
    load_after_crash: bool,
    path: &str,
    study_id: StudyId,
    study: &Study,
    storage: &JournalStorage,
    mut child: ChildGuard,
) -> Result<()> {
    if load_after_crash {
        require_load_beside_live_owner(path, study_id)?;
    } else {
        require_backpressure(&study.recover_finalizations(), "recovery");
    }

    child.stop()?;

    if load_after_crash {
        let recovered = Study::builder()
            .storage(Arc::new(open_journal(path, 4)?) as Arc<dyn Storage>)
            .sampler(Arc::new(BlockingSampler::default()))
            .worker(WorkerId::new(4))
            .load(study_id)?;
        assert_eq!(recovered.trial_count()?, 1);
    } else {
        study.recover_finalizations()?;
    }

    assert_recovered_claim(storage, study_id)?;
    Ok(())
}

fn assert_recovered_claim(storage: &JournalStorage, study_id: StudyId) -> Result<()> {
    let lifecycle = storage
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("lifecycle".into()))?;
    let outboxes = lifecycle.list_outbox()?;
    let [outbox] = outboxes.as_slice() else {
        return Err(Error::Storage(format!(
            "terminal commit must have one outbox (expected length 1, got {})",
            outboxes.len()
        )));
    };
    assert_eq!(outbox.phase, OutboxPhase::Done);
    assert_eq!(
        storage.get_trial(outbox.key.trial_id())?.state,
        TrialState::Complete
    );
    let sampler_state = storage
        .get_state(&Scope::Sampler(study_id))?
        .ok_or_else(|| Error::Storage("recovery did not persist sampler state".into()))?;
    assert_eq!(sampler_state.kind, "finalization-recovery-test");
    assert_eq!(sampler_state.data["after_trial_calls"], 1);
    let released = lifecycle.observe_finalization(study_id)?;
    assert!(!released.held(), "recovery must release the durable claim");
    assert!(released.fence() > 0, "ownership activation must persist");
    Ok(())
}

#[test]
fn public_recovery_maps_heartbeat_cas_race_to_backpressure() -> Result<()> {
    let directory = support::TempDir::new("finalization-recovery-cas-race");
    let path = directory.join("study.atj").to_string_lossy().into_owned();
    let base = Arc::new(open_journal(&path, 10)?);
    let race = Arc::new(RecoveryRaceStorage::new(Arc::clone(&base)));
    let study = Study::builder()
        .storage(Arc::clone(&race) as Arc<dyn Storage>)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(10))
        .create(StudyConfig::new("recovery-cas-race"))?;
    let lifecycle = base
        .trial_lifecycle()
        .ok_or(Error::Unsupported("lifecycle".into()))?;
    let owner = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study.id()))?;
    race.arm(owner)?;

    let recovered = study.recover_finalizations();
    assert!(
        matches!(recovered, Err(Error::Backpressure(_))),
        "recovery must report active-owner backpressure, got {recovered:?}"
    );
    lifecycle.release_finalization(owner)?;
    Ok(())
}

/// An owner that renews between the load's observation and its
/// compare-and-acquire is live; the load opens and leaves the claim to it.
#[test]
fn writable_load_opens_beside_a_heartbeat_cas_race() -> Result<()> {
    let directory = support::TempDir::new("finalization-load-cas-race");
    let path = directory.join("study.atj").to_string_lossy().into_owned();
    let base = Arc::new(open_journal(&path, 20)?);
    let study_id = base.create_study(StudyConfig::new("load-cas-race"))?;
    let lifecycle = base
        .trial_lifecycle()
        .ok_or(Error::Unsupported("lifecycle".into()))?;
    let owner = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study_id))?;
    let race = Arc::new(RecoveryRaceStorage::new(Arc::clone(&base)));
    race.arm(owner)?;

    let loaded = Study::builder()
        .storage(Arc::clone(&race) as Arc<dyn Storage>)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(21))
        .load(study_id);
    assert!(
        loaded.is_ok(),
        "writable load must open beside a live owner, got {:?}",
        loaded.as_ref().err()
    );
    assert!(
        !race.lifecycle.armed.load(Ordering::SeqCst),
        "the renewal must land inside the load's acquisition"
    );
    let current = lifecycle.observe_finalization(study_id)?;
    assert!(
        current.held() && current.fence() == owner.fence(),
        "the live owner keeps its claim: {current:?}"
    );
    lifecycle.release_finalization(owner)?;
    Ok(())
}

/// while another process's finalization owner keeps renewing its claim,
/// a committed `tell` hands its outbox to recovery, and that recovery reports
/// the renewal as backpressure. The trial's result is already durable, so
/// `optimize` keeps spending its budget, and the deferred outboxes drain once
/// the owner releases.
#[test]
fn optimize_outlives_recovery_backpressure_after_a_committed_tell() -> Result<()> {
    let directory = support::TempDir::new("finalization-optimize-backpressure");
    let path = directory.join("study.atj").to_string_lossy().into_owned();
    let base = Arc::new(open_journal(&path, 30)?);
    let study = Study::builder()
        .storage(Arc::clone(&base) as Arc<dyn Storage>)
        .worker(WorkerId::new(30))
        .budget(Budget::new_with_trials(3))
        .create(StudyConfig::new("optimize-backpressure"))?;
    let lifecycle = base
        .trial_lifecycle()
        .ok_or(Error::Unsupported("lifecycle".into()))?;
    let owner = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study.id()))?;
    let release = AtomicBool::new(false);
    let evaluated = AtomicU64::new(0);

    let optimized = run_optimize_with_owner(&study, lifecycle, owner, &release, &evaluated)?;

    assert_optimize_outlived_backpressure(&optimized, &evaluated, &study, lifecycle)?;
    Ok(())
}

fn run_optimize_with_owner(
    study: &Study,
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    release: &AtomicBool,
    evaluated: &AtomicU64,
) -> Result<Result<()>> {
    thread::scope(|scope| {
        let holder = scope.spawn(|| -> Result<()> {
            while !release.load(Ordering::SeqCst) {
                lifecycle.renew_finalization(owner)?;
                thread::sleep(Duration::from_millis(20));
            }
            lifecycle.release_finalization(owner)
        });
        let optimized = study.optimize(|_ctx| Ok(backpressure_objective(release, evaluated)));
        release.store(true, Ordering::SeqCst);
        holder
            .join()
            .map_err(|_| Error::Storage("claim holder panicked".into()))??;
        Ok::<_, Error>(optimized)
    })
}

fn backpressure_objective(release: &AtomicBool, evaluated: &AtomicU64) -> Outcome {
    // The second evaluation proves the worker outlived the first
    // tell's recovery backpressure; the owner may now release.
    if evaluated.fetch_add(1, Ordering::SeqCst) == 1 {
        release.store(true, Ordering::SeqCst);
    }
    0.0.into()
}

fn assert_optimize_outlived_backpressure(
    optimized: &Result<()>,
    evaluated: &AtomicU64,
    study: &Study,
    lifecycle: &dyn TrialLifecycleStorage,
) -> Result<()> {
    assert!(
        optimized.is_ok(),
        "a committed trial's recovery backpressure must not end optimize, got {optimized:?}"
    );
    assert_eq!(evaluated.load(Ordering::SeqCst), 3);
    assert_eq!(study.view()?.completed().count(), 3);
    assert!(
        lifecycle
            .list_outbox()?
            .iter()
            .all(|record| record.phase == OutboxPhase::Done),
        "the deferred outboxes drain once the owner releases"
    );
    Ok(())
}

#[test]
fn recovery_reclaims_a_claim_abandoned_by_a_killed_journal_owner() {
    exercise_abandoned_claim(false).expect("recovery should reclaim and replay after owner death");
}

#[test]
fn writable_load_reclaims_a_claim_abandoned_by_a_killed_journal_owner() {
    exercise_abandoned_claim(true)
        .expect("writable load should reclaim and replay after owner death");
}
