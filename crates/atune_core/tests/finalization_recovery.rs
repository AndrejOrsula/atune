//! Process-level recovery checks for abandoned Journal finalization owners.
#![cfg(feature = "system")]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "the process-level recovery fixture uses assertions to expose protocol failures"
)]

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, WorkerId};
use atune_core::sampler::{Random, Sampler, SamplerState};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::storage::{JournalOptions, JournalStorage, OutboxPhase, Scope, StateBlob, Storage};
use atune_core::study::{Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CALLBACK_MARKER: &str = "ATUNE_FINALIZATION_CALLBACK:";

#[allow(
    clippy::needless_pass_by_value,
    reason = "direct use as `map_err` callback keeps process errors concise"
)]
fn io_error(error: std::io::Error) -> Error {
    Error::Storage(error.to_string())
}

struct JournalDir(std::path::PathBuf);

impl JournalDir {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock is after UNIX_EPOCH")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "atune-finalization-recovery-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create isolated journal directory");
        Self(path)
    }

    fn journal(&self) -> String {
        self.0.join("study.atj").to_string_lossy().into_owned()
    }
}

impl Drop for JournalDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Child);

impl ChildGuard {
    fn stop(&mut self) -> Result<()> {
        if self.0.try_wait().map_err(io_error)?.is_some() {
            Ok(())
        } else {
            self.0.kill().map_err(io_error)?;
            self.0.wait().map_err(io_error)?;
            Ok(())
        }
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
    JournalStorage::with_options(
        path,
        JournalOptions::new()
            .worker(WorkerId::new(worker))
            .lock_grace_millis(1_000)
            .lock_timeout_millis(2_000),
    )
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
        if std::env::var_os("ATUNE_FINALIZATION_CHILD_BLOCK").is_some() {
            println!("{CALLBACK_MARKER}");
            std::io::stdout().flush().map_err(io_error)?;
            for _ in 0..30 {
                std::thread::sleep(Duration::from_secs(1));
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
    let Ok(path) = std::env::var("ATUNE_FINALIZATION_JOURNAL") else {
        return;
    };
    let study = StudyId::new(
        std::env::var("ATUNE_FINALIZATION_STUDY")
            .expect("child study id")
            .parse()
            .expect("valid child study id"),
    );
    if let Err(error) = run_child(&path, study) {
        eprintln!("finalization child failed: {error}");
        std::process::exit(2);
    }
}

fn wait_for_callback(child: &mut ChildGuard) -> Result<()> {
    let stdout = child
        .0
        .stdout
        .take()
        .ok_or_else(|| Error::Storage("child stdout missing".into()))?;
    let (line_tx, line_rx) = mpsc::sync_channel(1);
    let reader = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let is_marker = line.trim() == CALLBACK_MARKER;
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
    let deadline = Instant::now() + Duration::from_secs(10);
    let result = (|| loop {
        match line_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Ok(line)) if line.trim() == CALLBACK_MARKER => break Ok(()),
            Ok(Ok(_)) => {}
            Ok(Err(error)) => {
                return Err(Error::Storage(format!("reading child stdout: {error}")));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(Error::Storage(
                    "child exited before entering finalization callback".into(),
                ));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(status) = child.0.try_wait().map_err(io_error)? {
                    return Err(Error::Storage(format!(
                        "child exited before callback: {status}"
                    )));
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(Error::Storage(
                "timed out waiting for child callback".into(),
            ));
        }
    })();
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

fn require_backpressure(result: &Result<()>, context: &str) {
    assert!(
        matches!(result, Err(Error::Backpressure(_))),
        "{context} must reject the actively renewing owner; got {result:?}"
    );
}

fn exercise_abandoned_claim(load_after_crash: bool) -> Result<()> {
    let directory = JournalDir::new();
    let path = directory.journal();
    let storage = Arc::new(open_journal(&path, 0)?);
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(BlockingSampler::default()))
        .worker(WorkerId::new(0))
        .create(StudyConfig::new("abandoned-finalizer"))?;
    let study_id = study.id();
    let executable = std::env::current_exe().map_err(io_error)?;
    let mut child = ChildGuard(
        Command::new(executable)
            .arg("--exact")
            .arg("abandoned_claim_child")
            .arg("--nocapture")
            .env("ATUNE_FINALIZATION_JOURNAL", &path)
            .env("ATUNE_FINALIZATION_STUDY", study_id.get().to_string())
            .env("ATUNE_FINALIZATION_CHILD_BLOCK", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(io_error)?,
    );
    wait_for_callback(&mut child)?;

    let initial = JournalStorage::open_read_only(&path)?
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("lifecycle".into()))?
        .observe_finalization(study_id)?;
    assert!(initial.held(), "child callback must hold durable claim");
    let renewal_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let current = JournalStorage::open_read_only(&path)?
            .trial_lifecycle()
            .ok_or_else(|| Error::Unsupported("lifecycle".into()))?
            .observe_finalization(study_id)?;
        if current.heartbeat_seq() > initial.heartbeat_seq() {
            break;
        }
        if Instant::now() >= renewal_deadline {
            return Err(Error::Storage(
                "active child did not renew its finalization claim".into(),
            ));
        }
    }

    if load_after_crash {
        require_backpressure(
            &Study::builder()
                .storage(Arc::new(open_journal(&path, 3)?) as Arc<dyn Storage>)
                .sampler(Arc::new(BlockingSampler::default()))
                .worker(WorkerId::new(3))
                .load(study_id)
                .map(|_| ()),
            "writable load",
        );
    } else {
        require_backpressure(&study.recover_finalizations(), "recovery");
    }

    child.stop()?;

    if load_after_crash {
        let recovered = Study::builder()
            .storage(Arc::new(open_journal(&path, 4)?) as Arc<dyn Storage>)
            .sampler(Arc::new(BlockingSampler::default()))
            .worker(WorkerId::new(4))
            .load(study_id)?;
        assert_eq!(recovered.trial_count()?, 1);
    } else {
        study.recover_finalizations()?;
    }

    let lifecycle = storage
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("lifecycle".into()))?;
    let outboxes = lifecycle.list_outbox()?;
    assert_eq!(outboxes.len(), 1, "terminal commit must have one outbox");
    assert_eq!(outboxes[0].phase, OutboxPhase::Done);
    assert_eq!(
        storage.get_trial(outboxes[0].key.trial_id())?.state,
        TrialState::Complete
    );
    let sampler_state = storage
        .get_state(Scope::Sampler(study_id))?
        .ok_or_else(|| Error::Storage("recovery did not persist sampler state".into()))?;
    assert_eq!(sampler_state.kind, "finalization-recovery-test");
    assert_eq!(sampler_state.data["after_trial_calls"], 1);
    let released = lifecycle.observe_finalization(study_id)?;
    assert!(!released.held(), "recovery must release the durable claim");
    assert!(released.fence() > 0, "ownership activation must persist");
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
