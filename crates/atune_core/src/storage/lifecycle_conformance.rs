//! Backend-independent conformance checks for [`super::TrialLifecycleStorage`].
//!
//! The checks use only the public `Storage` and lifecycle capability seams, so
//! journal, `SQLite`, and remote adapters can reuse them without sharing the
//! memory backend's private maps.  A factory must return a fresh backend whose
//! `Storage::trial_lifecycle` is present.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "conformance checks report violations by panicking"
)]

use crate::id::{StudyId, WorkerId};
use crate::storage::Storage;
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, ReservationOutcome, ReserveAndCreateRequest, TrialLifecycleStorage,
};
use crate::study::{Direction, StudyConfig};

mod finalization;
mod ownership;
mod state_compatibility;

pub use finalization::{
    check_fail_stale_outbox_atomicity, check_finalized_state, check_outbox_atomic_intent,
    check_outbox_fault_order_and_replay, check_terminal_atomicity,
};
pub use ownership::{
    check_abandon, check_budget_concurrency, check_claim_and_heartbeat, check_constraint_arity,
    check_pause_and_reclaim_epoch, check_pause_with_state_atomicity,
    check_raw_mutators_reject_lifecycle_records, check_renew_vs_stale_fail_race,
    check_stale_token_rejection,
};
pub use state_compatibility::check_state_compatibility_matrix;

fn lifecycle(storage: &dyn Storage) -> &dyn TrialLifecycleStorage {
    storage
        .trial_lifecycle()
        .unwrap_or_else(|| panic!("storage has no trial lifecycle capability"))
}

fn make_study(storage: &dyn Storage, name: &str, directions: &[Direction]) -> StudyId {
    let cfg = StudyConfig::new(name)
        .with_directions(directions.iter().copied())
        .expect("directions are valid");
    storage.create_study(cfg).expect("create study")
}

fn make_reservation(
    storage: &dyn Storage,
    study: StudyId,
    max_trials: Option<u64>,
) -> crate::storage::TrialReservation {
    match lifecycle(storage)
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, max_trials))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unexpected exhausted budget"),
    }
}

fn claim(
    storage: &dyn Storage,
    trial: crate::storage::TrialReservation,
    worker: u64,
    heartbeat_millis: u64,
) -> crate::storage::TrialOwnerToken {
    lifecycle(storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(trial),
            WorkerId::new(worker),
            heartbeat_millis,
        ))
        .expect("claim trial")
}

/// Runs the -OUTBOX and finalized-state checks against a fresh backend.
pub fn run_outbox_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    check_outbox_atomic_intent(new_storage);
    check_outbox_fault_order_and_replay(new_storage);
    check_finalized_state(new_storage);
    check_fail_stale_outbox_atomicity(new_storage);
}

/// Runs every lifecycle invariant against a fresh backend for each check.
pub fn run_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    check_budget_concurrency(new_storage);
    check_claim_and_heartbeat(new_storage);
    check_abandon(new_storage);
    check_raw_mutators_reject_lifecycle_records(new_storage);
    check_renew_vs_stale_fail_race(new_storage);
    check_stale_token_rejection(new_storage);
    check_constraint_arity(new_storage);
    check_pause_and_reclaim_epoch(new_storage);
    check_pause_with_state_atomicity(new_storage);
    check_terminal_atomicity(new_storage);
    check_state_compatibility_matrix(new_storage);
    run_outbox_all(new_storage);
}

/// Generates one test per lifecycle invariant for a backend factory.
#[macro_export]
macro_rules! lifecycle_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::lifecycle_conformance_tests!(
            @emit $factory,
            check_budget_concurrency,
            check_claim_and_heartbeat,
            check_abandon,
            check_raw_mutators_reject_lifecycle_records,
            check_renew_vs_stale_fail_race,
            check_stale_token_rejection,
            check_constraint_arity,
            check_pause_and_reclaim_epoch,
            check_terminal_atomicity,
            check_state_compatibility_matrix,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the -OUTBOX checks for an adapter that implements the outbox
/// extension of the lifecycle capability.
///
/// The extension is separate from the older lifecycle macro so an adapter can
/// land ownership first and opt into terminal finalization only once its
/// durable outbox is implemented.
#[macro_export]
macro_rules! outbox_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::outbox_conformance_tests!(
            @emit $factory,
            check_outbox_atomic_intent,
            check_outbox_fault_order_and_replay,
            check_finalized_state,
            check_fail_stale_outbox_atomicity,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the additive pause-with-state checks for an adapter that supports
/// atomic seam-state persistence on the fenced pause operation.
#[macro_export]
macro_rules! lifecycle_state_conformance_tests {
    ($factory:expr $(,)?) => {
        #[test]
        fn check_pause_with_state_atomicity() {
            let factory = $factory;
            $crate::storage::lifecycle_conformance::check_pause_with_state_atomicity(&factory);
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{Error, Result};
    use crate::id::TrialId;
    use crate::storage::{Cursor, MemStorage, ParamWrite, Scope, StateBlob};
    use crate::trial::TrialState;

    #[test]
    fn the_memory_oracle_passes_the_lifecycle_suite() {
        run_all(&(|| Box::new(MemStorage::new()) as Box<dyn Storage>));
    }

    #[cfg(feature = "system")]
    mod journal_durability {
        use super::*;
        use crate::storage::lifecycle::{
            FailStaleRequest, FencedMutation, FencedMutationRequest, FinalizedStateRequest,
            TerminalOutcome, TerminalRequest,
        };
        use crate::storage::lifecycle_conformance::state_compatibility::{
            STATE_MISMATCHES, StateMismatch, StateSlot, hostile_state,
        };
        use crate::storage::{
            FinalizationIntent, JournalStorage, OutboxAdvanceRequest, OutboxEffectIntent,
            OutboxKey, OutboxPhase, ReplacementSpec, TrialReservation,
        };
        use crate::trial::TrialTemplate;
        use std::path::{Path, PathBuf};
        use std::sync::atomic::{AtomicU64, Ordering};

        fn journal(tag: &str) -> (JournalStorage, PathBuf, PathBuf) {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "atune-lifecycle-journal-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&root).expect("create journal test directory");
            let path = root.join("study.jsonl");
            let storage = JournalStorage::open(&path).expect("open journal");
            (storage, root, path)
        }

        fn directory_snapshot(root: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
            fn visit(root: &Path, directory: &Path, entries: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
                for entry in std::fs::read_dir(directory).expect("read journal test directory") {
                    let entry = entry.expect("read journal directory entry");
                    let path = entry.path();
                    let relative = path
                        .strip_prefix(root)
                        .expect("journal path is under its test directory")
                        .to_path_buf();
                    if entry.file_type().expect("journal test entry type").is_dir() {
                        entries.push((relative.clone(), None));
                        visit(root, &path, entries);
                    } else {
                        entries.push((relative, Some(std::fs::read(path).expect("read journal"))));
                    }
                }
            }

            let mut entries = Vec::new();
            visit(root, root, &mut entries);
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            entries
        }

        fn preserve_on_incompatible<T>(
            storage: &JournalStorage,
            root: &Path,
            operation: impl FnOnce(&JournalStorage) -> Result<T>,
        ) {
            storage.snapshot().expect("write baseline journal snapshot");
            let before = directory_snapshot(root);
            let result = operation(storage);
            match result {
                Err(Error::Incompatible { .. }) => {}
                Err(error) => panic!("expected incompatible rejection, got {error:?}"),
                Ok(_) => panic!("incompatible lifecycle request unexpectedly succeeded"),
            }
            assert_eq!(
                directory_snapshot(root),
                before,
                "rejected lifecycle request changed journal bytes or sidecars"
            );
        }

        fn reservation(
            storage: &JournalStorage,
            study: StudyId,
            max_trials: u64,
        ) -> TrialReservation {
            match storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(max_trials)))
                .expect("reserve journal trial")
            {
                ReservationOutcome::Created(reservation) => reservation,
                ReservationOutcome::Exhausted => {
                    panic!("journal reservation unexpectedly exhausted")
                }
            }
        }

        fn claim(
            storage: &JournalStorage,
            reservation: TrialReservation,
        ) -> crate::storage::TrialOwnerToken {
            storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(7),
                    10,
                ))
                .expect("claim journal trial")
        }

        fn seed_seams(storage: &JournalStorage, study: StudyId) {
            storage
                .put_state(
                    Scope::Sampler(study),
                    StateBlob::new("sampler", 1, serde_json::json!({"generation": 1})),
                )
                .expect("seed sampler state");
            storage
                .put_state(
                    Scope::Scheduler(study),
                    StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1})),
                )
                .expect("seed scheduler state");
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "one durable journal matrix covers every state-bearing lifecycle rejection"
        )]
        fn incompatible_lifecycle_requests_preserve_journal_bytes_and_sidecars() {
            {
                let (storage, root, _) = journal("claim");
                let study = make_study(&storage, "journal-claim-durable", &[Direction::Minimize]);
                let seed = storage.create_trial(study, None).expect("seed trial");
                let predicted = TrialId::new(seed.id.get() + 1);
                let scope = crate::checkpoint::checkpoint_scope(study, predicted);
                storage
                    .put_state(
                        scope.clone(),
                        StateBlob::new("checkpoint", 1, serde_json::json!({"refs": {}})),
                    )
                    .expect("seed claim state");
                let reservation = reservation(&storage, study, 2);
                assert_eq!(reservation.trial_id(), predicted);
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage.trial_lifecycle().expect("journal lifecycle").claim(
                        ClaimRequest::new(
                            ClaimTarget::Reservation(reservation),
                            WorkerId::new(7),
                            10,
                        )
                        .with_state(
                            scope,
                            StateBlob::new("other-checkpoint", 1, serde_json::json!({})),
                        ),
                    )
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove claim journal directory");
            }

            {
                let (storage, root, _) = journal("fenced");
                let study = make_study(&storage, "journal-fenced-durable", &[Direction::Minimize]);
                seed_seams(&storage, study);
                let token = claim(&storage, reservation(&storage, study, 1));
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .fenced_mutate(FencedMutationRequest::new(
                            token,
                            FencedMutation::PauseWithState {
                                sampler_state: Some(StateBlob::new(
                                    "other-sampler",
                                    1,
                                    serde_json::json!({}),
                                )),
                                scheduler_state: Some(StateBlob::new(
                                    "scheduler",
                                    2,
                                    serde_json::json!({}),
                                )),
                            },
                        ))
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove fenced journal directory");
            }

            {
                let (storage, root, _) = journal("terminal");
                let study =
                    make_study(&storage, "journal-terminal-durable", &[Direction::Minimize]);
                seed_seams(&storage, study);
                let token = claim(&storage, reservation(&storage, study, 1));
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .terminal_with_intent(
                            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                            FinalizationIntent::new().with_sampler_state(StateBlob::new(
                                "other-sampler",
                                1,
                                serde_json::json!({}),
                            )),
                        )
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove terminal journal directory");
            }

            {
                let (storage, root, _) = journal("stale");
                let study = make_study(&storage, "journal-stale-durable", &[Direction::Minimize]);
                seed_seams(&storage, study);
                let reservation = reservation(&storage, study, 1);
                let token = claim(&storage, reservation);
                let observation = storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .observe(token.trial_id())
                    .expect("observe journal trial");
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .fail_stale(
                            FailStaleRequest::new(observation, 100, 1, "stale").with_intent(
                                FinalizationIntent::new().with_scheduler_state(StateBlob::new(
                                    "other-scheduler",
                                    1,
                                    serde_json::json!({}),
                                )),
                            ),
                        )
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove stale journal directory");
            }

            {
                let (storage, root, _) = journal("advance");
                let study = make_study(&storage, "journal-advance-durable", &[Direction::Minimize]);
                seed_seams(&storage, study);
                let token = claim(&storage, reservation(&storage, study, 1));
                let key = storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .terminal_with_intent(
                        TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                        FinalizationIntent::new()
                            .with_sampler_state(StateBlob::new(
                                "sampler",
                                1,
                                serde_json::json!({"generation": 1}),
                            ))
                            .with_scheduler_state(StateBlob::new(
                                "scheduler",
                                1,
                                serde_json::json!({"rung": 1}),
                            )),
                    )
                    .expect("terminal intent");
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .advance_outbox(
                            OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                                .with_sampler_state(StateBlob::new(
                                    "other-sampler",
                                    1,
                                    serde_json::json!({}),
                                )),
                        )
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove advance journal directory");
            }

            {
                let (storage, root, _) = journal("replacement");
                let study = make_study(
                    &storage,
                    "journal-replacement-durable",
                    &[Direction::Minimize],
                );
                let reservation = reservation(&storage, study, 2);
                let trial = reservation.trial_id();
                let token = claim(&storage, reservation);
                let effect = OutboxEffectIntent::replacement(
                    1,
                    ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
                );
                let key = storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .terminal_with_intent(
                        TerminalRequest::new(token, TerminalOutcome::Failed("retry".into())),
                        FinalizationIntent::new().with_effect(effect.clone()),
                    )
                    .expect("replacement intent");
                let scope = crate::storage::replacement_scope(study, TrialId::new(trial.get() + 1));
                storage
                    .put_state(
                        scope,
                        StateBlob::new("other-replacement", 1, serde_json::json!({})),
                    )
                    .expect("seed replacement state");
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .create_replacement(effect.key(key))
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove replacement journal directory");
            }

            {
                let (storage, root, _) = journal("finalized");
                let study = make_study(
                    &storage,
                    "journal-finalized-durable",
                    &[Direction::Minimize],
                );
                let reservation = reservation(&storage, study, 1);
                let trial = reservation.trial_id();
                let token = claim(&storage, reservation);
                storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .terminal(TerminalRequest::new(
                        token,
                        TerminalOutcome::Complete(vec![0.5]),
                    ))
                    .expect("terminal");
                let scope = Scope::Trial(trial);
                storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .put_finalized_state(FinalizedStateRequest::new(
                        trial,
                        scope.clone(),
                        StateBlob::new("fan", 1, serde_json::json!({"held_out": []})),
                    ))
                    .expect("finalized baseline");
                preserve_on_incompatible(&storage, &root, |storage| {
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .put_finalized_state(FinalizedStateRequest::new(
                            trial,
                            scope,
                            StateBlob::new("other-fan", 1, serde_json::json!({})),
                        ))
                });
                drop(storage);
                std::fs::remove_dir_all(root).expect("remove finalized journal directory");
            }
        }

        fn journal_pause_hostile(slot: StateSlot, mismatch: StateMismatch) {
            let (storage, root, _) = journal("matrix-pause");
            let study = make_study(&storage, "journal-matrix-pause", &[Direction::Minimize]);
            seed_seams(&storage, study);
            let reservation = reservation(&storage, study, 1);
            let token = claim(&storage, reservation);
            let hostile = hostile_state(slot, mismatch);
            let request = match slot {
                StateSlot::Sampler => FencedMutationRequest::new(
                    token,
                    FencedMutation::PauseWithState {
                        sampler_state: Some(hostile),
                        scheduler_state: None,
                    },
                ),
                StateSlot::Scheduler => FencedMutationRequest::new(
                    token,
                    FencedMutation::PauseWithState {
                        sampler_state: None,
                        scheduler_state: Some(hostile),
                    },
                ),
            };
            preserve_on_incompatible(&storage, &root, |storage| {
                storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .fenced_mutate(request)
            });
            drop(storage);
            std::fs::remove_dir_all(root).expect("remove matrix pause journal directory");
        }

        fn journal_advance_to_phase(
            storage: &JournalStorage,
            key: OutboxKey,
            phase: OutboxPhase,
            sampler: &StateBlob,
            scheduler: &StateBlob,
        ) {
            if phase >= OutboxPhase::Sampler {
                assert_eq!(
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .advance_outbox(
                            OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                                .with_sampler_state(sampler.clone())
                                .with_scheduler_state(scheduler.clone()),
                        )
                        .expect("advance journal initial phase"),
                    OutboxPhase::Sampler
                );
            }
            if phase >= OutboxPhase::Scheduler {
                assert_eq!(
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .advance_outbox(
                            OutboxAdvanceRequest::new(key, OutboxPhase::Sampler)
                                .with_sampler_state(sampler.clone()),
                        )
                        .expect("advance journal sampler phase"),
                    OutboxPhase::Scheduler
                );
            }
        }

        fn journal_outbox_hostile(phase: OutboxPhase, slot: StateSlot, mismatch: StateMismatch) {
            let (storage, root, _) = journal("matrix-outbox");
            let study = make_study(&storage, "journal-matrix-outbox", &[Direction::Minimize]);
            seed_seams(&storage, study);
            let reservation = reservation(&storage, study, 2);
            let trial = reservation.trial_id();
            let token = claim(&storage, reservation);
            let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
            let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
            let effect = OutboxEffectIntent::replacement(
                7,
                ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
            );
            let key = storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .terminal_with_intent(
                    TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                    FinalizationIntent::new()
                        .with_sampler_state(sampler.clone())
                        .with_scheduler_state(scheduler.clone())
                        .with_effect(effect),
                )
                .expect("journal terminal intent");
            journal_advance_to_phase(&storage, key, phase, &sampler, &scheduler);
            let hostile = hostile_state(slot, mismatch);
            let request = match (phase, slot) {
                (OutboxPhase::Initial, StateSlot::Sampler) => OutboxAdvanceRequest::new(key, phase)
                    .with_sampler_state(hostile)
                    .with_scheduler_state(scheduler),
                (OutboxPhase::Initial, StateSlot::Scheduler) => {
                    OutboxAdvanceRequest::new(key, phase)
                        .with_sampler_state(sampler)
                        .with_scheduler_state(hostile)
                }
                (OutboxPhase::Sampler, StateSlot::Sampler) => {
                    OutboxAdvanceRequest::new(key, phase).with_sampler_state(hostile)
                }
                (OutboxPhase::Scheduler, StateSlot::Scheduler) => {
                    OutboxAdvanceRequest::new(key, phase).with_scheduler_state(hostile)
                }
                _ => panic!("invalid hostile outbox matrix case"),
            };
            preserve_on_incompatible(&storage, &root, |storage| {
                storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .advance_outbox(request)
            });
            drop(storage);
            std::fs::remove_dir_all(root).expect("remove matrix outbox journal directory");
        }

        #[test]
        fn hostile_pause_and_outbox_matrix_preserves_journal_durability() {
            for slot in [StateSlot::Sampler, StateSlot::Scheduler] {
                for mismatch in STATE_MISMATCHES {
                    journal_pause_hostile(slot, mismatch);
                }
            }
            for (phase, slot) in [
                (OutboxPhase::Initial, StateSlot::Sampler),
                (OutboxPhase::Initial, StateSlot::Scheduler),
                (OutboxPhase::Sampler, StateSlot::Sampler),
                (OutboxPhase::Scheduler, StateSlot::Scheduler),
            ] {
                for mismatch in STATE_MISMATCHES {
                    journal_outbox_hostile(phase, slot, mismatch);
                }
            }
        }

        fn corrupt_complete_payload(bytes: &[u8]) -> Vec<u8> {
            let mut changed = false;
            let mut output = Vec::with_capacity(bytes.len());
            for line in bytes.split_inclusive(|byte| *byte == b'\n') {
                let newline = line.ends_with(b"\n");
                let body = line.strip_suffix(b"\n").unwrap_or(line);
                let mut value: serde_json::Value =
                    serde_json::from_slice(body).expect("valid journal line");
                if value
                    .get("op")
                    .and_then(|op| op.get("kind"))
                    .and_then(serde_json::Value::as_str)
                    == Some("lifecycle-terminal")
                {
                    value["op"]["outcome"]["kind"] = serde_json::Value::String("complete".into());
                    value["op"]["outcome"]["values"] = serde_json::Value::Array(Vec::new());
                    output.extend(serde_json::to_vec(&value).expect("encode corrupt journal line"));
                    changed = true;
                } else {
                    output.extend_from_slice(body);
                }
                if newline {
                    output.push(b'\n');
                }
            }
            assert!(changed, "journal contains a terminal lifecycle record");
            output
        }

        fn forge_terminal_sampler_schema(bytes: &[u8]) -> Vec<u8> {
            let mut changed = false;
            let mut output = Vec::with_capacity(bytes.len());
            for line in bytes.split_inclusive(|byte| *byte == b'\n') {
                let newline = line.ends_with(b"\n");
                let body = line.strip_suffix(b"\n").unwrap_or(line);
                let mut value: serde_json::Value =
                    serde_json::from_slice(body).expect("valid journal line");
                if value
                    .get("op")
                    .and_then(|op| op.get("kind"))
                    .and_then(serde_json::Value::as_str)
                    == Some("lifecycle-terminal")
                {
                    let state = value
                        .get_mut("op")
                        .and_then(|op| op.get_mut("intent"))
                        .and_then(|intent| intent.get_mut("sampler_state"))
                        .and_then(serde_json::Value::as_object_mut)
                        .expect("terminal record carries sampler state");
                    state.insert(
                        "kind".into(),
                        serde_json::Value::String("forged-sampler".into()),
                    );
                    state.insert(
                        "version".into(),
                        serde_json::Value::Number(serde_json::Number::from(99)),
                    );
                    output.extend(serde_json::to_vec(&value).expect("encode forged journal line"));
                    changed = true;
                } else {
                    output.extend_from_slice(body);
                }
                if newline {
                    output.push(b'\n');
                }
            }
            assert!(changed, "journal contains a terminal lifecycle record");
            output
        }

        #[test]
        fn malformed_complete_outbox_payload_does_not_mutate_journal_files() {
            let (storage, root, path) = journal("malformed-outbox");
            let study = make_study(&storage, "journal-malformed-outbox", &[Direction::Minimize]);
            let reservation = reservation(&storage, study, 1);
            let token = claim(&storage, reservation);
            storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .terminal(TerminalRequest::new(
                    token,
                    TerminalOutcome::Complete(vec![0.5]),
                ))
                .expect("terminal");
            storage.snapshot().expect("write journal snapshot");
            drop(storage);

            let corrupted = corrupt_complete_payload(
                &crate::storage::journal::test_support::virtual_bytes(&path),
            );
            crate::storage::journal::test_support::write_v6(&path, &corrupted);
            let before = directory_snapshot(&root);
            let result = JournalStorage::open(&path);
            match result {
                Err(Error::Conflict(_)) => {}
                Err(error) => panic!("unexpected malformed-payload error: {error:?}"),
                Ok(_) => panic!("malformed complete payload unexpectedly opened"),
            }
            assert_eq!(
                directory_snapshot(&root),
                before,
                "malformed outbox payload changed journal bytes or sidecars"
            );
            std::fs::remove_dir_all(root).expect("remove malformed journal directory");
        }

        #[test]
        fn forged_incompatible_lifecycle_state_is_rejected_without_snapshot_mutation() {
            let (storage, root, path) = journal("forged-state");
            let study = make_study(&storage, "journal-forged-state", &[Direction::Minimize]);
            seed_seams(&storage, study);
            let token = claim(&storage, reservation(&storage, study, 1));
            storage.snapshot().expect("write pre-terminal snapshot");
            storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .terminal_with_intent(
                    TerminalRequest::new(token, TerminalOutcome::Failed("forged".into())),
                    FinalizationIntent::new().with_sampler_state(StateBlob::new(
                        "sampler",
                        1,
                        serde_json::json!({"generation": 1}),
                    )),
                )
                .expect("terminal intent");
            drop(storage);

            let forged = forge_terminal_sampler_schema(
                &crate::storage::journal::test_support::virtual_bytes(&path),
            );
            crate::storage::journal::test_support::write_v6(&path, &forged);
            let before = directory_snapshot(&root);
            let result = JournalStorage::open(&path);
            assert!(
                matches!(result, Err(Error::Incompatible { .. })),
                "got {result:?}"
            );
            assert_eq!(
                directory_snapshot(&root),
                before,
                "rejected replay changed journal bytes or snapshot sidecar"
            );
            std::fs::remove_dir_all(root).expect("remove forged journal directory");
        }

        #[test]
        fn newly_discovered_effect_keeps_journal_outbox_pending() {
            let (storage, root, _) = journal("new-effect");
            let study = make_study(&storage, "journal-new-effect", &[Direction::Minimize]);
            let reservation = reservation(&storage, study, 2);
            let trial = reservation.trial_id();
            let token = claim(&storage, reservation);
            let key = storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .terminal_with_intent(
                    TerminalRequest::new(token, TerminalOutcome::Failed("retry".into())),
                    FinalizationIntent::default(),
                )
                .expect("terminal");
            for phase in [
                OutboxPhase::Initial,
                OutboxPhase::Sampler,
                OutboxPhase::Scheduler,
                OutboxPhase::Resume,
            ] {
                assert_eq!(
                    storage
                        .trial_lifecycle()
                        .expect("journal lifecycle")
                        .advance_outbox(OutboxAdvanceRequest::new(key, phase))
                        .expect("advance journal phase"),
                    phase.next().expect("phase has a successor")
                );
            }
            let effect = OutboxEffectIntent::replacement(
                1,
                ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
            );
            assert_eq!(
                storage
                    .trial_lifecycle()
                    .expect("journal lifecycle")
                    .advance_outbox(
                        OutboxAdvanceRequest::new(key, OutboxPhase::Effects)
                            .with_effect(effect.clone()),
                    )
                    .expect("discover journal effect"),
                OutboxPhase::Effects
            );
            let record = storage
                .trial_lifecycle()
                .expect("journal lifecycle")
                .get_outbox(key)
                .expect("read journal outbox")
                .expect("journal outbox");
            assert_eq!(record.phase, OutboxPhase::Effects);
            assert_eq!(record.intent.effects, vec![effect]);
            assert_eq!(
                record.completed_effects,
                [] as [crate::storage::outbox::OutboxEffectKey; 0]
            );
            drop(storage);
            std::fs::remove_dir_all(root).expect("remove new-effect journal directory");
        }
    }

    #[derive(Debug, Default)]
    struct DefaultOnlyStorage;

    impl Storage for DefaultOnlyStorage {
        fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn create_trial(
            &self,
            _study: StudyId,
            _template: Option<crate::trial::TrialTemplate>,
        ) -> Result<crate::trial::TrialRecord> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn try_transition(
            &self,
            _trial: TrialId,
            _from: TrialState,
            _to: TrialState,
        ) -> Result<bool> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn get_state(&self, _scope: Scope) -> Result<Option<StateBlob>> {
            Ok(None)
        }

        fn sync(
            &self,
            _study: StudyId,
            _cursor: Cursor,
        ) -> Result<(Vec<crate::trial::TrialDelta>, Cursor)> {
            Ok((Vec::new(), Cursor::BEGIN))
        }

        fn get_trial(&self, _trial: TrialId) -> Result<crate::trial::FrozenTrial> {
            Err(Error::Unsupported("test storage".into()))
        }
    }

    #[test]
    fn an_adapter_without_the_capability_is_explicitly_unsupported() {
        let storage = DefaultOnlyStorage;
        let object: &dyn Storage = &storage;
        assert!(object.trial_lifecycle().is_none());
    }
}
