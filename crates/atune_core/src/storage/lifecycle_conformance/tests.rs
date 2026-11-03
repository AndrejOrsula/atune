use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::space::{Distribution, ParamValue};
use crate::storage::{Cursor, MemStorage, Scope, StateBlob, Storage};
use crate::study::StudyConfig;
use crate::trial::TrialState;

#[test]
fn the_memory_oracle_passes_the_lifecycle_suite() {
    super::run_all(&(|| Box::new(MemStorage::new()) as Box<dyn Storage>));
}

/// The location lifecycle checks reject a location whose handles share
/// nothing: every handle opens a fresh, empty store, as a backend whose
/// acknowledged writes never reach its file would.
#[test]
fn the_location_lifecycle_checks_reject_a_location_that_keeps_nothing() {
    fn amnesiac() -> Box<dyn Fn() -> Box<dyn Storage>> {
        Box::new(|| Box::new(MemStorage::new()) as Box<dyn Storage>)
    }
    for (name, check) in [
        (
            "check_budget_is_global_across_handles",
            super::check_budget_is_global_across_handles as fn(&dyn Fn() -> _),
        ),
        (
            "check_one_owner_across_handles",
            super::check_one_owner_across_handles,
        ),
    ] {
        let outcome = std::thread::spawn(move || check(&amnesiac)).join();
        assert!(
            outcome.is_err(),
            "{name} passed against a location that keeps nothing — the check does not bite"
        );
    }
}

#[cfg(feature = "system")]
mod journal_durability {
    use super::super::support;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::storage::lifecycle::{
        ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
        FinalizedStateRequest, ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome,
        TerminalRequest,
    };
    use crate::storage::lifecycle_conformance::state_compatibility::{
        STATE_MISMATCHES, StateMismatch, StateSlot,
    };
    use crate::storage::{
        FinalizationIntent, JournalStorage, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey,
        OutboxPhase, ReplacementSpec, TrialReservation,
    };
    use crate::storage::{Scope, StateBlob, Storage};
    use crate::study::Direction;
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
        let storage = JournalStorage::try_new(&path).expect("open journal");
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

    fn reservation(storage: &JournalStorage, study: StudyId, max_trials: u64) -> TrialReservation {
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
            let study =
                support::make_study(&storage, "journal-claim-durable", &[Direction::Minimize]);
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
                    ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(7), 10)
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
            let study =
                support::make_study(&storage, "journal-fenced-durable", &[Direction::Minimize]);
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
                support::make_study(&storage, "journal-terminal-durable", &[Direction::Minimize]);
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
            let study =
                support::make_study(&storage, "journal-stale-durable", &[Direction::Minimize]);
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
            let study =
                support::make_study(&storage, "journal-advance-durable", &[Direction::Minimize]);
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
                        OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_sampler_state(
                            StateBlob::new("other-sampler", 1, serde_json::json!({})),
                        ),
                    )
            });
            drop(storage);
            std::fs::remove_dir_all(root).expect("remove advance journal directory");
        }

        {
            let (storage, root, _) = journal("replacement");
            let study = support::make_study(
                &storage,
                "journal-replacement-durable",
                &[Direction::Minimize],
            );
            let reservation = reservation(&storage, study, 2);
            let trial = reservation.trial_id();
            let token = claim(&storage, reservation);
            let effect = OutboxEffectIntent::new_with_replacement(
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
            let study = support::make_study(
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
        let study = support::make_study(&storage, "journal-matrix-pause", &[Direction::Minimize]);
        seed_seams(&storage, study);
        let reservation = reservation(&storage, study, 1);
        let token = claim(&storage, reservation);
        let hostile = crate::storage::lifecycle_conformance::state_compatibility::hostile_state(
            slot, mismatch,
        );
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
        let study = support::make_study(&storage, "journal-matrix-outbox", &[Direction::Minimize]);
        seed_seams(&storage, study);
        let reservation = reservation(&storage, study, 2);
        let trial = reservation.trial_id();
        let token = claim(&storage, reservation);
        let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
        let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
        let effect = OutboxEffectIntent::new_with_replacement(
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
        let hostile = crate::storage::lifecycle_conformance::state_compatibility::hostile_state(
            slot, mismatch,
        );
        let request = match (phase, slot) {
            (OutboxPhase::Initial, StateSlot::Sampler) => OutboxAdvanceRequest::new(key, phase)
                .with_sampler_state(hostile)
                .with_scheduler_state(scheduler),
            (OutboxPhase::Initial, StateSlot::Scheduler) => OutboxAdvanceRequest::new(key, phase)
                .with_sampler_state(sampler)
                .with_scheduler_state(hostile),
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
        let study =
            support::make_study(&storage, "journal-malformed-outbox", &[Direction::Minimize]);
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

        let corrupted =
            corrupt_complete_payload(&crate::storage::journal::test_support::virtual_bytes(&path));
        crate::storage::journal::test_support::write_v6(&path, &corrupted);
        let before = directory_snapshot(&root);
        let result = JournalStorage::try_new(&path);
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
        let study = support::make_study(&storage, "journal-forged-state", &[Direction::Minimize]);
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
        let result = JournalStorage::try_new(&path);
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
        let study = support::make_study(&storage, "journal-new-effect", &[Direction::Minimize]);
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
        let effect = OutboxEffectIntent::new_with_replacement(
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

    fn try_transition(&self, _trial: TrialId, _from: TrialState, _to: TrialState) -> Result<bool> {
        Err(Error::Unsupported("test storage".into()))
    }

    fn write_params(
        &self,
        _trial: TrialId,
        _batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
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
