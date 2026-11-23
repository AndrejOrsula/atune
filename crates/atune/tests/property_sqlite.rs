#![allow(
    missing_docs,
    reason = "without the `sqlite` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "sqlite")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a failing assertion is the point of a test"
)]
//! `SqliteStorage` against `MemStorage`, over a **generated** history.
//!
//! The law is the one [`property_journal.rs`] asserts for the journal: two
//! backends fed the same sequence of operations must answer every call the same
//! way and end in the same observable state. Here it is asserted for the third
//! `Storage` implementation, which had no randomized coverage — `SQLite` is a
//! separate transactional rewrite of every rule the other two encode in Rust,
//! so the shapes that break it are the ones a hand-written case does not think
//! to write down: a conditional `UPDATE` whose `WHERE` is one clause short, a
//! row read outside the transaction that decides on it, an epoch fence spelled
//! in SQL rather than in a match.
//!
//! # How this complements `sqlite_storage.rs`
//!
//! That file runs the **deterministic conformance suites** — the shared
//! `Storage` and `TrialLifecycleStorage` batteries, plus the backend's own
//! concerns (`busy_timeout`, read-only handles, on-disk reopen). Every case in
//! it is one someone chose. This chooses none of them: it interleaves the two
//! languages — raw CRUD and the ownership ladder of reserve, claim, renew,
//! fence, heartbeat, stale-failure, terminal and the finalization outbox —
//! and compares after *every* operation, not only at the end.
//!
//! # What is compared
//!
//! Per operation: the returned value, rendered through `Debug`; the number of
//! identities each language is holding; and [`digest`], a full rendering of both
//! backends' observable state. At the end, [`canonical`]. A divergence is
//! therefore attributed to the operation that caused it rather than to the
//! sequence as a whole.
//!
//! # The two normalizations, and why each is not a hole
//!
//! **Identities are compared as ranks.** A backend picks its own ids and the
//! contract lets it: `MemStorage` numbers studies and trials from `0`, while
//! `SqliteStorage` numbers them from `1` because they are rowids. Every id in a
//! rendering — including the ones nested inside owner tokens, reservations and
//! outbox effect payloads — is rewritten to the position of that identity in
//! creation order, so the *relationships* are compared and the numbering is not.
//! Nothing is dropped: an operation that named the wrong trial still names a
//! different rank.
//!
//! **[`FrozenTrial::worker`] is blanked**, for the reason its own documentation
//! gives: the worker identity belongs to the handle, not to the history, so the
//! field is not a cross-backend record invariant. `SqliteStorage` has an
//! identity ([`SqliteOptions::worker`]) and stamps it; `MemStorage` has none and
//! writes the field only when a lifecycle claim names one. That rule is asserted
//! directly by [`the_worker_stamp_follows_the_backend_identity`] rather than
//! left implicit in the blanking.
//!
//! [`FrozenTrial::worker`]: atune_core::trial::FrozenTrial::worker
//! [`SqliteOptions::worker`]: atune::storage::SqliteOptions::worker
//! [`property_journal.rs`]: https://github.com/AndrejOrsula/atune

use atune::atune_core;
use atune::storage::{SqliteOptions, SqliteStorage};
use atune_core::clock::{Clock, ManualClock};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, LeaseObservation, MemStorage,
    OutboxAdvanceRequest, OutboxCursor, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPageRequest, OutboxPhase, ParamWrite, RenewRequest,
    ReplacementOutcome, ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope,
    StateBlob, Storage, TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    TrialReservation,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState, TrialTemplate};
mod support;
use proptest::arbitrary;
use proptest::prelude::{ProptestConfig, Strategy, prop, prop_assert_eq, prop_oneof, proptest};
use std::fmt::{Debug, Write as _};
use std::sync::Arc;
use support::TempDir;

const MAX_STUDIES: u64 = 8;
const RECENT: usize = 3;
const PARAMS: [&str; 4] = ["lr", "wd", "units", "opt"];
const ATTR_KEYS: [&str; 3] = ["dataset", "commit", "notes"];

const PROGRESS: [TrialState; 6] = [
    TrialState::Running,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Paused,
    TrialState::Waiting,
    TrialState::Failed,
];

// =========================================================================
// the two backends
// =========================================================================

fn backends() -> (Arc<ManualClock>, MemStorage, SqliteStorage) {
    let clock = Arc::new(ManualClock::new(1_000));
    let model = MemStorage::new_with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
    let options = SqliteOptions::new()
        .clock(Arc::clone(&clock) as Arc<dyn Clock>)
        .worker(WorkerId::new(0));
    let db = SqliteStorage::try_new_in_memory_with_options(options).expect("in-memory database");
    (clock, model, db)
}

#[test]
fn outbox_page_decodes_corrupt_anchor_state_before_sequence_conflict() {
    let directory = TempDir::new("outbox-corrupt-anchor");
    let path = directory.join("study.db");
    let storage = SqliteStorage::try_new(&path).expect("open SQLite storage");
    let study = storage
        .create_study(StudyConfig::new("corrupt-anchor"))
        .expect("create study");
    let lifecycle = storage.trial_lifecycle().expect("lifecycle support");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("initial budget admits one trial"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            10,
        ))
        .expect("claim reservation");
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("terminal".to_owned())),
            FinalizationIntent::new(),
        )
        .expect("write outbox record");

    let connection = rusqlite::Connection::open(&path).expect("open raw SQLite connection");
    connection
        .execute(
            "UPDATE trial SET seq = 8, state = 'bogus' WHERE id = ?1",
            [i64::try_from(key.trial_id().get()).expect("trial id fits SQLite integer")],
        )
        .expect("corrupt anchor row");
    connection
        .execute(
            "UPDATE study SET seq = 8 WHERE id = ?1",
            [i64::try_from(study.get()).expect("study id fits SQLite integer")],
        )
        .expect("extend history horizon for the corrupt anchor");

    let cursor = OutboxCursor::new(study, 8, 7, key);
    let error = lifecycle
        .list_outbox_page(OutboxPageRequest::new_with_defaults(study).with_after(cursor))
        .expect_err("corrupt anchor state must be decoded before sequence validation");
    assert!(
        error.to_string().contains("state"),
        "expected state decoding error, got {error}"
    );
}

// =========================================================================
// outcomes
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    Skipped,
    Bool(bool),
    Unit,
    Number(u64),
    Err(&'static str),
    Rendered(String),
}

fn label(error: &Error) -> &'static str {
    match error {
        Error::Conflict(_) => "Conflict",
        Error::NotFound(_) => "NotFound",
        Error::Incompatible { .. } => "Incompatible",
        Error::OutOfRange { .. } => "OutOfRange",
        Error::InvalidSpace(_) => "InvalidSpace",
        Error::Unsupported(_) => "Unsupported",
        Error::Storage(_) => "Storage",
        Error::LeaseLost => "LeaseLost",
        Error::LostRace => "LostRace",
        _ => "Other",
    }
}

fn outcome<T>(result: Result<T, Error>, ok: impl FnOnce(T) -> Outcome) -> Outcome {
    match result {
        Ok(value) => ok(value),
        Err(error) => Outcome::Err(label(&error)),
    }
}

fn rendered<T: Debug>(result: Result<T, Error>) -> Outcome {
    match result {
        Ok(value) => Outcome::Rendered(format!("{value:?}")),
        Err(error) => Outcome::Err(label(&error)),
    }
}

// =========================================================================
// the CRUD language
// =========================================================================

#[derive(Debug, Clone)]
enum Op {
    CreateTrial { study: u8 },
    Advance { trial: u8, choice: u8 },
    WriteParams { trial: u8, param: u8, raw: u8 },
    Report { trial: u8, step: u8, raw: u8 },
    SetValues { trial: u8, raw: u8 },
    SetError { trial: u8 },
    Heartbeat { trial: u8, at: u16 },
    PutState { trial: u8, scope: u8, version: u8 },
    StudyUserAttr { study: u8, key: u8 },
    TrialUserAttr { trial: u8, key: u8 },
}

fn param_entry(param: u8, raw: u8) -> (String, Distribution, ParamValue) {
    let index = usize::from(param) % PARAMS.len();
    let unit = f64::from(raw) / 255.0;
    let (dist, value) = match index {
        0 => (
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            ParamValue::F64(unit),
        ),
        1 => (
            Distribution::try_new_with_log_float(1e-6, 1e-1).unwrap(),
            ParamValue::F64(1e-6 * 10f64.powi(i32::from(raw % 6))),
        ),
        2 => (
            Distribution::try_new_with_int(1, 128).unwrap(),
            ParamValue::I64(i64::from(1 + raw % 128)),
        ),
        _ => (
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap(),
            ParamValue::Cat(u32::from(raw % 3)),
        ),
    };
    (PARAMS[index].to_owned(), dist, value)
}

fn lifecycle_param_write(param: u8, raw: u8) -> ParamWrite {
    let (name, distribution, value) = param_entry(param, raw);
    ParamWrite {
        name,
        distribution,
        value,
    }
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        5 => arbitrary::any::<u8>().prop_map(|study| Op::CreateTrial { study }),
        8 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(trial, choice)| Op::Advance { trial, choice }),
        6 => (arbitrary::any::<u8>(), arbitrary::any::<u8>(), arbitrary::any::<u8>())
            .prop_map(|(trial, param, raw)| Op::WriteParams { trial, param, raw }),
        4 => (arbitrary::any::<u8>(), 0u8..4, arbitrary::any::<u8>())
            .prop_map(|(trial, step, raw)| Op::Report { trial, step, raw }),
        3 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(trial, raw)| Op::SetValues { trial, raw }),
        2 => arbitrary::any::<u8>().prop_map(|trial| Op::SetError { trial }),
        2 => (arbitrary::any::<u8>(), arbitrary::any::<u16>()).prop_map(|(trial, at)| Op::Heartbeat { trial, at }),
        3 => (arbitrary::any::<u8>(), 0u8..4, 0u8..3)
            .prop_map(|(trial, scope, version)| Op::PutState { trial, scope, version }),
        2 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(study, key)| Op::StudyUserAttr { study, key }),
        2 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(trial, key)| Op::TrialUserAttr { trial, key }),
    ]
}

#[derive(Default)]
struct Ctx {
    studies: Vec<StudyId>,
    trials: Vec<TrialId>,
}

impl Ctx {
    fn trial(&self, raw: u8) -> Option<TrialId> {
        (!self.trials.is_empty()).then(|| self.trials[usize::from(raw) % self.trials.len()])
    }

    fn study(&self, raw: u8) -> StudyId {
        self.studies[usize::from(raw) % self.studies.len()]
    }
}

/// The two studies every sequence starts from.
///
/// The ids are **returned**, not assumed: `MemStorage` numbers studies from `0`
/// and `SqliteStorage` from `1` (its rowid), so a hard-coded `StudyId::new(0)`
/// addresses a different study on each backend — or none at all.
fn seed(storage: &dyn Storage) -> Vec<StudyId> {
    let mut ids = Vec::new();
    for (index, multi) in [(0usize, false), (1usize, true)] {
        let mut cfg = StudyConfig::new(format!("prop-{index}")).with_seed(index as u64);
        if multi {
            cfg = cfg
                .with_directions([Direction::Minimize, Direction::Maximize])
                .expect("two directions are valid");
        }
        ids.push(
            storage
                .create_study(cfg)
                .expect("a fresh study is creatable"),
        );
    }
    ids
}

fn apply(storage: &dyn Storage, ctx: &mut Ctx, op: &Op) -> Outcome {
    match *op {
        Op::CreateTrial { study } => apply_create_trial(storage, ctx, study),
        Op::Advance { trial, choice } => apply_advance(storage, ctx, trial, choice),
        Op::WriteParams { trial, param, raw } => {
            apply_write_params(storage, ctx, trial, param, raw)
        }
        Op::Report { trial, step, raw } => apply_report(storage, ctx, trial, step, raw),
        Op::SetValues { trial, raw } => apply_set_values(storage, ctx, trial, raw),
        Op::SetError { trial } => apply_set_error(storage, ctx, trial),
        Op::Heartbeat { trial, at } => apply_heartbeat(storage, ctx, trial, at),
        Op::PutState {
            trial,
            scope,
            version,
        } => apply_put_state(storage, ctx, trial, scope, version),
        Op::TrialUserAttr { trial, key } => apply_trial_attr(storage, ctx, trial, key),
        Op::StudyUserAttr { study, key } => apply_study_attr(storage, ctx, study, key),
    }
}

fn apply_create_trial(storage: &dyn Storage, ctx: &mut Ctx, raw: u8) -> Outcome {
    let study = ctx.study(raw);
    match storage.create_trial(study, None) {
        Ok(record) => {
            ctx.trials.push(record.id);
            Outcome::Number(record.number.get())
        }
        Err(error) => Outcome::Err(label(&error)),
    }
}

fn apply_advance(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8, choice: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let Ok(current) = storage.get_trial(trial).map(|frozen| frozen.state) else {
        return Outcome::Skipped;
    };
    let legal: Vec<TrialState> = PROGRESS
        .into_iter()
        .filter(|next| current.can_transition_to(*next))
        .collect();
    let Some(&first) = legal.first() else {
        return Outcome::Skipped;
    };
    let next = if choice < 128 {
        first
    } else {
        legal[usize::from(choice) % legal.len()]
    };
    outcome(storage.try_transition(trial, current, next), Outcome::Bool)
}

fn apply_write_params(
    storage: &dyn Storage,
    ctx: &mut Ctx,
    raw_trial: u8,
    param: u8,
    raw: u8,
) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(
        storage.write_params(trial, &[lifecycle_param_write(param, raw)]),
        |()| Outcome::Unit,
    )
}

fn apply_report(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8, step: u8, raw: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let values = match raw % 4 {
        0 => vec![f64::from(raw) / 32.0],
        1 => vec![f64::NAN],
        2 => vec![f64::NEG_INFINITY, f64::from(raw)],
        _ => vec![],
    };
    outcome(storage.report(trial, u64::from(step), &values), |()| {
        Outcome::Unit
    })
}

fn apply_set_values(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8, raw: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let arity = storage
        .get_trial(trial)
        .and_then(|frozen| storage.study_config(frozen.study))
        .map_or(1, |cfg| cfg.directions().len());
    let base = f64::from(raw) / 16.0;
    let values: Vec<f64> = (0..arity)
        .map(|i| if i == 0 { base } else { -base })
        .collect();
    outcome(storage.set_values(trial, &values), |()| Outcome::Unit)
}

fn apply_set_error(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(storage.set_error(trial, "generated failure"), |()| {
        Outcome::Unit
    })
}

fn apply_heartbeat(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8, at: u16) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(storage.heartbeat(trial, u64::from(at)), |()| Outcome::Unit)
}

fn apply_put_state(
    storage: &dyn Storage,
    ctx: &mut Ctx,
    raw_trial: u8,
    scope: u8,
    version: u8,
) -> Outcome {
    let Some(trial_id) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let Ok(study) = storage.get_trial(trial_id).map(|frozen| frozen.study) else {
        return Outcome::Skipped;
    };
    let scope = match scope {
        0 => Scope::Trial(trial_id),
        1 => Scope::Study(study),
        2 => Scope::Sampler(study),
        _ => Scope::Named(study, "prop-blob".to_owned()),
    };
    let blob = StateBlob::new(
        "prop",
        u32::from(version),
        serde_json::json!({ "v": version }),
    );
    outcome(storage.put_state(scope, blob), |()| Outcome::Unit)
}

fn apply_study_attr(storage: &dyn Storage, ctx: &mut Ctx, raw_study: u8, raw_key: u8) -> Outcome {
    let study = ctx.study(raw_study);
    let key = ATTR_KEYS[usize::from(raw_key) % ATTR_KEYS.len()];
    outcome(
        storage.set_study_user_attr(study, key, serde_json::json!({ "k": key })),
        |()| Outcome::Unit,
    )
}

fn apply_trial_attr(storage: &dyn Storage, ctx: &mut Ctx, raw_trial: u8, raw_key: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let key = ATTR_KEYS[usize::from(raw_key) % ATTR_KEYS.len()];
    outcome(
        storage.set_trial_user_attr(trial, key, serde_json::json!([key, 1])),
        |()| Outcome::Unit,
    )
}

// =========================================================================
// the lifecycle language
// =========================================================================

#[derive(Debug, Clone)]
enum LifeOp {
    Reserve {
        study: u8,
        budget: u8,
    },
    Abandon {
        trial: u8,
    },
    Claim {
        trial: u8,
        worker: u8,
        paused: bool,
        params: bool,
        state: bool,
    },
    Renew {
        token: u8,
        skew: u8,
    },
    Fenced {
        token: u8,
        skew: u8,
        mutation: u8,
        raw: u8,
    },
    Terminal {
        token: u8,
        skew: u8,
        outcome: u8,
        intent: bool,
    },
    FailStale {
        trial: u8,
        forge: bool,
    },
    AdvanceOutbox {
        key: u8,
        jump: bool,
        effects: bool,
    },
    CompleteEffect {
        key: u8,
        effect: u8,
    },
    CreateReplacement {
        key: u8,
        effect: u8,
    },
    FinalizedState {
        trial: u8,
        version: u8,
    },
}

fn life_op_strategy() -> impl Strategy<Value = LifeOp> {
    prop_oneof![
        4 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(study, budget)| LifeOp::Reserve { study, budget }),
        1 => arbitrary::any::<u8>().prop_map(|trial| LifeOp::Abandon { trial }),
        5 => (arbitrary::any::<u8>(), arbitrary::any::<u8>(), prop::bool::weighted(0.2), arbitrary::any::<bool>(), arbitrary::any::<bool>())
            .prop_map(|(trial, worker, paused, params, state)| LifeOp::Claim {
                trial, worker, paused, params, state,
            }),
        2 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(token, skew)| LifeOp::Renew { token, skew }),
        4 => (arbitrary::any::<u8>(), arbitrary::any::<u8>(), arbitrary::any::<u8>(), arbitrary::any::<u8>())
            .prop_map(|(token, skew, mutation, raw)| LifeOp::Fenced { token, skew, mutation, raw }),
        3 => (arbitrary::any::<u8>(), arbitrary::any::<u8>(), arbitrary::any::<u8>(), prop::bool::weighted(0.85))
            .prop_map(|(token, skew, outcome, intent)| LifeOp::Terminal { token, skew, outcome, intent }),
        2 => (arbitrary::any::<u8>(), arbitrary::any::<bool>()).prop_map(|(trial, forge)| LifeOp::FailStale { trial, forge }),
        4 => (arbitrary::any::<u8>(), prop::bool::weighted(0.25), arbitrary::any::<bool>())
            .prop_map(|(key, jump, effects)| LifeOp::AdvanceOutbox { key, jump, effects }),
        2 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(key, effect)| LifeOp::CompleteEffect { key, effect }),
        2 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(key, effect)| LifeOp::CreateReplacement { key, effect }),
        1 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(trial, version)| LifeOp::FinalizedState { trial, version }),
    ]
}

#[derive(Default)]
struct LifeCtx {
    studies: Vec<StudyId>,
    trials: Vec<TrialId>,
    tokens: Vec<TrialOwnerToken>,
    outboxes: Vec<OutboxKey>,
}

fn recent(len: usize, raw: u8) -> usize {
    let window = len.min(RECENT);
    len - 1 - (usize::from(raw) % window)
}

impl LifeCtx {
    fn trial(&self, raw: u8) -> Option<TrialId> {
        (!self.trials.is_empty()).then(|| self.trials[recent(self.trials.len(), raw)])
    }

    fn token(&self, raw: u8, skew: u8) -> Option<TrialOwnerToken> {
        if self.tokens.is_empty() {
            return None;
        }
        let live = self.tokens[recent(self.tokens.len(), raw)];
        Some(match skew % 4 {
            0 | 1 => live,
            2 => TrialOwnerToken::new(live.trial_id(), live.worker(), live.epoch().wrapping_add(1)),
            _ => TrialOwnerToken::new(
                live.trial_id(),
                WorkerId::new(u64::from(skew) + 900),
                live.epoch(),
            ),
        })
    }

    fn outbox(&self, raw: u8) -> Option<OutboxKey> {
        (!self.outboxes.is_empty()).then(|| self.outboxes[recent(self.outboxes.len(), raw)])
    }

    fn study(&self, raw: u8) -> StudyId {
        self.studies[usize::from(raw) % self.studies.len()]
    }
}

fn life_blob(tag: &str, version: u8) -> StateBlob {
    StateBlob::new(tag, u32::from(version), serde_json::json!({ "v": version }))
}

fn apply_life(storage: &dyn Storage, ctx: &mut LifeCtx, op: &LifeOp) -> Outcome {
    let Some(life) = storage.trial_lifecycle() else {
        return Outcome::Err("Unsupported");
    };
    match *op {
        LifeOp::Reserve { study, budget } => life_reserve(life, ctx, study, budget),
        LifeOp::Abandon { trial } => life_abandon(life, ctx, trial),
        LifeOp::Claim {
            trial,
            worker,
            paused,
            params,
            state,
        } => life_claim(life, ctx, trial, worker, paused, params, state),
        LifeOp::Renew { token, skew } => life_renew(life, ctx, token, skew),
        LifeOp::Fenced {
            token,
            skew,
            mutation,
            raw,
        } => life_fenced(life, ctx, token, skew, mutation, raw),
        LifeOp::Terminal {
            token,
            skew,
            outcome,
            intent,
        } => life_terminal(life, ctx, token, skew, outcome, intent),
        LifeOp::FailStale { trial, forge } => life_fail_stale(life, ctx, trial, forge),
        LifeOp::AdvanceOutbox { key, jump, effects } => {
            life_advance_outbox(life, ctx, key, jump, effects)
        }
        LifeOp::CompleteEffect { key, effect } => life_complete_effect(life, ctx, key, effect),
        LifeOp::CreateReplacement { key, effect } => {
            life_create_replacement(life, ctx, key, effect)
        }
        LifeOp::FinalizedState { trial, version } => {
            life_finalized_state(life, ctx, trial, version)
        }
    }
}

type Lifecycle<'a> = dyn TrialLifecycleStorage + 'a;

fn life_reserve(life: &Lifecycle<'_>, ctx: &mut LifeCtx, raw_study: u8, budget: u8) -> Outcome {
    let study = ctx.study(raw_study);
    let max = (!budget.is_multiple_of(3)).then(|| u64::from(budget % 9));
    let result = life.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, max));
    if let Ok(ReservationOutcome::Created(reservation)) = &result {
        ctx.trials.push(reservation.trial_id());
    }
    rendered(result)
}

fn life_abandon(life: &Lifecycle<'_>, ctx: &LifeCtx, raw_trial: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    rendered(life.abandon(AbandonRequest::new(
        TrialReservation::new(trial),
        "generated abandon",
    )))
}

fn life_claim(
    life: &Lifecycle<'_>,
    ctx: &mut LifeCtx,
    raw_trial: u8,
    worker: u8,
    paused: bool,
    params: bool,
    state: bool,
) -> Outcome {
    let Some(id) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let target = if paused {
        ClaimTarget::Paused(id)
    } else {
        ClaimTarget::Reservation(TrialReservation::new(id))
    };
    let mut request = ClaimRequest::new(target, WorkerId::new(u64::from(worker) % 4), 1_000);
    if params {
        request = request.with_params(vec![lifecycle_param_write(worker, raw_trial)]);
    }
    if state {
        request = request.with_state(Scope::Trial(id), life_blob("prop-life", worker % 3));
    }
    let result = life.claim(request);
    if let Ok(token) = &result {
        ctx.tokens.push(*token);
    }
    rendered(result)
}

fn life_renew(life: &Lifecycle<'_>, ctx: &LifeCtx, raw_token: u8, skew: u8) -> Outcome {
    let Some(token) = ctx.token(raw_token, skew) else {
        return Outcome::Skipped;
    };
    rendered(life.renew(RenewRequest::new(token, 2_000 + u64::from(skew))))
}

fn life_fenced(
    life: &Lifecycle<'_>,
    ctx: &LifeCtx,
    raw_token: u8,
    skew: u8,
    mutation: u8,
    raw: u8,
) -> Outcome {
    let Some(token) = ctx.token(raw_token, skew) else {
        return Outcome::Skipped;
    };
    let mutation = match mutation % 6 {
        0 => FencedMutation::WriteParams(vec![lifecycle_param_write(raw, mutation)]),
        1 => FencedMutation::Report {
            step: u64::from(raw % 4),
            values: vec![f64::from(raw) / 8.0],
        },
        2 => FencedMutation::SetUserAttr {
            key: ATTR_KEYS[usize::from(raw) % ATTR_KEYS.len()].to_owned(),
            value: serde_json::json!({ "raw": raw }),
        },
        3 => FencedMutation::PutState {
            scope: Scope::Trial(token.trial_id()),
            blob: life_blob("prop-life", raw % 3),
        },
        4 => FencedMutation::Pause,
        _ => FencedMutation::PauseWithState {
            sampler_state: Some(life_blob("prop-sampler", raw % 3)),
            scheduler_state: Some(life_blob("prop-scheduler", raw % 3)),
        },
    };
    rendered(life.fenced_mutate(FencedMutationRequest::new(token, mutation)))
}

fn life_terminal(
    life: &Lifecycle<'_>,
    ctx: &mut LifeCtx,
    raw_token: u8,
    skew: u8,
    outcome: u8,
    intent: bool,
) -> Outcome {
    let Some(token) = ctx.token(raw_token, skew) else {
        return Outcome::Skipped;
    };
    let terminal = match outcome % 3 {
        0 => TerminalOutcome::Complete(vec![f64::from(outcome) / 4.0]),
        1 => TerminalOutcome::Pruned(None),
        _ => TerminalOutcome::Failed("generated failure".to_owned()),
    };
    let request = TerminalRequest::new(token, terminal);
    if !intent {
        return rendered(life.terminal(request));
    }
    let finalization = FinalizationIntent::new()
        .with_sampler_state(life_blob("prop-sampler", outcome % 3))
        .with_effect(OutboxEffectIntent::new_with_resume(0, token.trial_id()))
        .with_effect(OutboxEffectIntent::new_with_replacement(
            1,
            ReplacementSpec::new(
                TrialTemplate::default(),
                u32::from(outcome % 3),
                Some(token.trial_id()),
            )
            .with_max_trials(outcome.is_multiple_of(4).then_some(4)),
        ));
    let result = life.terminal_with_intent(request, finalization);
    if let Ok(key) = &result {
        ctx.outboxes.push(*key);
    }
    rendered(result)
}

fn life_fail_stale(life: &Lifecycle<'_>, ctx: &LifeCtx, raw_trial: u8, forge: bool) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let Ok(observation) = life.observe(trial) else {
        return Outcome::Skipped;
    };
    let observation = if forge {
        LeaseObservation::new(
            observation.trial_id(),
            observation.state(),
            observation.owner(),
            observation.epoch().wrapping_add(1),
            observation.heartbeat_millis(),
            observation.heartbeat_seq(),
        )
    } else {
        observation
    };
    rendered(life.fail_stale(FailStaleRequest::new(
        observation,
        10_000,
        1_000,
        "generated stale failure",
    )))
}

fn life_advance_outbox(
    life: &Lifecycle<'_>,
    ctx: &LifeCtx,
    raw_key: u8,
    jump: bool,
    effects: bool,
) -> Outcome {
    let Some(key) = ctx.outbox(raw_key) else {
        return Outcome::Skipped;
    };
    let phase = match life.get_outbox(key) {
        Ok(Some(record)) if !jump => record.phase,
        Ok(Some(record)) => record.phase.next().unwrap_or(OutboxPhase::Done),
        _ => OutboxPhase::Initial,
    };
    let mut request = OutboxAdvanceRequest::new(key, phase);
    if effects {
        request
            .effects
            .push(OutboxEffectIntent::new_with_resume(7, key.trial_id()));
    }
    rendered(life.advance_outbox(request))
}

fn life_complete_effect(life: &Lifecycle<'_>, ctx: &LifeCtx, raw_key: u8, effect: u8) -> Outcome {
    let Some(key) = ctx.outbox(raw_key) else {
        return Outcome::Skipped;
    };
    rendered(
        life.complete_outbox_effect(OutboxEffectCompletion::new(OutboxEffectKey::new(
            key,
            u32::from(effect),
        ))),
    )
}

fn life_create_replacement(
    life: &Lifecycle<'_>,
    ctx: &mut LifeCtx,
    raw_key: u8,
    effect: u8,
) -> Outcome {
    let Some(key) = ctx.outbox(raw_key) else {
        return Outcome::Skipped;
    };
    let result = life.create_replacement(OutboxEffectKey::new(key, u32::from(effect)));
    if let Ok(
        ReplacementOutcome::Created(reservation) | ReplacementOutcome::AlreadyCreated(reservation),
    ) = &result
        && !ctx.trials.contains(&reservation.trial_id())
    {
        ctx.trials.push(reservation.trial_id());
    }
    rendered(result)
}

fn life_finalized_state(
    life: &Lifecycle<'_>,
    ctx: &LifeCtx,
    raw_trial: u8,
    version: u8,
) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    rendered(life.put_finalized_state(FinalizedStateRequest::new(
        trial,
        Scope::Trial(trial),
        life_blob("prop-final", version),
    )))
}

// =========================================================================
// rendering
// =========================================================================

/// Everything a reader can observe, with `worker` blanked.
///
/// `MemStorage` never writes `FrozenTrial::worker`; `SqliteStorage` stamps its
/// handle's id. That disagreement is a `Storage`-contract question, not a
/// backend-fidelity one, and it is reported separately by
/// [`worker_field_divergence`] rather than being allowed to mask everything else.
/// Rewrites every backend-assigned identity as its **rank**.
///
/// `MemStorage` numbers studies and trials from `0`; `SqliteStorage` numbers
/// them from `1`, because they are rowids. Both are legal — the `Storage`
/// contract lets a backend choose its identities — so a differential has to
/// compare structure rather than the numbers themselves. Both backends run the
/// same sequence and assign monotonically, so ascending id order is the same
/// correspondence on each, and replacing largest-first keeps `TrialId(1)` from
/// matching inside `TrialId(12)`.
fn normalize_ids(text: &str, studies: &[u64], trials: &[u64]) -> String {
    let mut out = text.to_owned();
    for (rank, id) in studies.iter().enumerate().rev() {
        out = out.replace(&format!("StudyId({id})"), &format!("StudyId(#{rank})"));
    }
    for (rank, id) in trials.iter().enumerate().rev() {
        out = out.replace(&format!("TrialId({id})"), &format!("TrialId(#{rank})"));
    }
    out
}

/// Every study and trial identity the storage currently holds, ascending.
fn identities(storage: &dyn Storage) -> (Vec<u64>, Vec<u64>) {
    let mut studies = Vec::new();
    let mut trials = Vec::new();
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        if storage.study_config(study).is_err() {
            continue;
        }
        studies.push(raw);
        let page = storage.sync(study, Cursor::BEGIN).expect("sync succeeds");
        trials.extend(page.deltas.iter().map(|delta| delta.trial.id.get()));
    }
    trials.sort_unstable();
    trials.dedup();
    (studies, trials)
}

fn render(storage: &dyn Storage, deep: bool) -> String {
    let (studies, trials) = identities(storage);
    let mut out = String::new();
    let life = storage.trial_lifecycle();
    for (rank, raw) in studies.iter().enumerate() {
        render_study(&mut out, storage, *raw, rank, deep, life);
    }
    render_outbox(&mut out, life);
    render_global_states(&mut out, storage, &studies);
    normalize_ids(&out, &studies, &trials)
}

fn render_study(
    out: &mut String,
    storage: &dyn Storage,
    raw: u64,
    rank: usize,
    deep: bool,
    life: Option<&dyn TrialLifecycleStorage>,
) {
    let study = StudyId::new(raw);
    let Ok(cfg) = storage.study_config(study) else {
        return;
    };
    let mut page = storage
        .sync(study, Cursor::BEGIN)
        .expect("sync of a study that has a config must succeed");
    page.deltas.sort_by_key(|delta| delta.trial.number.get());
    let _ = writeln!(
        out,
        "[#{rank}] {cfg:?} cursor_present={}",
        page.cursor != Cursor::BEGIN
    );
    for delta in page.deltas {
        render_trial(out, storage, delta.trial, deep, life);
    }
    let _ = writeln!(out, "  attrs = {:?}", storage.study_user_attrs(study).ok());
}

fn render_trial(
    out: &mut String,
    storage: &dyn Storage,
    mut frozen: FrozenTrial,
    deep: bool,
    life: Option<&dyn TrialLifecycleStorage>,
) {
    let trial = frozen.id;
    frozen.worker = None;
    let _ = writeln!(out, "  {frozen:?}");
    if !deep {
        return;
    }
    if let Some(life) = life {
        let _ = writeln!(
            out,
            "    observe = {:?}",
            life.observe(trial).map_err(|error| label(&error))
        );
    }
    let _ = writeln!(
        out,
        "    state = {:?}",
        storage
            .get_state(&Scope::Trial(trial))
            .map_err(|error| label(&error))
    );
}

fn render_outbox(out: &mut String, life: Option<&dyn TrialLifecycleStorage>) {
    if let Some(life) = life {
        let mut listed = life.list_outbox().map_err(|error| label(&error));
        if let Ok(records) = &mut listed {
            records.sort_by_key(|record| (record.key.trial_id().get(), record.key.epoch()));
        }
        let _ = writeln!(out, "  outbox = {listed:?}");
    }
}

fn render_global_states(out: &mut String, storage: &dyn Storage, studies: &[u64]) {
    for raw in studies {
        let study = StudyId::new(*raw);
        for scope in [Scope::Sampler(study), Scope::Scheduler(study)] {
            if let Ok(Some(blob)) = storage.get_state(&scope) {
                let _ = writeln!(out, "  {scope:?} = {blob:?}");
            }
        }
    }
}

fn canonical(storage: &dyn Storage) -> String {
    render(storage, true)
}

fn digest(storage: &dyn Storage) -> String {
    render(storage, false)
}

/// The `worker` field, which the two backends genuinely disagree about.
fn worker_field(storage: &dyn Storage) -> Vec<(u64, Option<u64>)> {
    let mut out = Vec::new();
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        if storage.study_config(study).is_err() {
            continue;
        }
        let page = storage.sync(study, Cursor::BEGIN).expect("sync succeeds");
        for delta in page.deltas {
            out.push((
                delta.trial.number.get(),
                delta.trial.worker.map(WorkerId::get),
            ));
        }
    }
    out.sort_unstable();
    out
}

/// A returned value with its backend's identities replaced by ranks, so two
/// backends that number their rows differently still compare.
fn normalize_outcome(outcome: Outcome, storage: &dyn Storage) -> Outcome {
    match outcome {
        Outcome::Rendered(text) => {
            let (studies, trials) = identities(storage);
            Outcome::Rendered(normalize_ids(&text, &studies, &trials))
        }
        other => other,
    }
}

// =========================================================================
// the woven language
// =========================================================================

#[derive(Debug, Clone)]
enum MixedOp {
    Crud(Op),
    Life(LifeOp),
}

fn interleave(ops: Vec<Op>, life_ops: Vec<LifeOp>) -> Vec<MixedOp> {
    let mut mixed = Vec::with_capacity(ops.len() + life_ops.len());
    let mut crud = ops.into_iter();
    let mut life = life_ops.into_iter();
    loop {
        let a = crud.next();
        let b = life.next();
        if a.is_none() && b.is_none() {
            break;
        }
        if let Some(op) = a {
            mixed.push(MixedOp::Crud(op));
        }
        if let Some(op) = b {
            mixed.push(MixedOp::Life(op));
        }
    }
    mixed
}

fn apply_mixed(
    storage: &dyn Storage,
    ctx: &mut Ctx,
    life_ctx: &mut LifeCtx,
    op: &MixedOp,
) -> Outcome {
    match op {
        MixedOp::Crud(op) => apply(storage, ctx, op),
        MixedOp::Life(op) => apply_life(storage, life_ctx, op),
    }
}

// =========================================================================
// the properties
// =========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `SqliteStorage` answers every generated call exactly as `MemStorage` does,
    /// and ends in the same observable state.
    #[test]
    fn sqlite_matches_the_memory_backend_over_a_generated_history(
        ops in prop::collection::vec(op_strategy(), 6..36),
        life_ops in prop::collection::vec(life_op_strategy(), 12..48),
    ) {
        let (_clock, model, db) = backends();
        let model_studies = seed(&model);
        let db_studies = seed(&db);

        let mut model_ctx = Ctx { studies: model_studies.clone(), trials: Vec::new() };
        let mut db_ctx = Ctx { studies: db_studies.clone(), trials: Vec::new() };
        let mut model_life = LifeCtx { studies: model_studies, ..LifeCtx::default() };
        let mut db_life = LifeCtx { studies: db_studies, ..LifeCtx::default() };

        for (index, op) in interleave(ops, life_ops).iter().enumerate() {
            let expected =
                normalize_outcome(apply_mixed(&model, &mut model_ctx, &mut model_life, op), &model);
            let actual =
                normalize_outcome(apply_mixed(&db, &mut db_ctx, &mut db_life, op), &db);
            prop_assert_eq!(
                &expected, &actual,
                "op {} {:?} diverged", index, op
            );
            prop_assert_eq!(
                model_ctx.trials.len(), db_ctx.trials.len(),
                "op {} {:?} left a different number of CRUD trials", index, op
            );
            prop_assert_eq!(
                (model_life.trials.len(), model_life.tokens.len(), model_life.outboxes.len()),
                (db_life.trials.len(), db_life.tokens.len(), db_life.outboxes.len()),
                "op {} {:?} left a different lifecycle identity count", index, op
            );
            prop_assert_eq!(
                digest(&model), digest(&db),
                "op {} {:?} left divergent observable state", index, op
            );
        }

        prop_assert_eq!(canonical(&model), canonical(&db), "final state diverged");
    }
}

/// The one field [`canonical`] blanks, asserted here instead so that the rule
/// [`FrozenTrial::worker`] documents cannot drift silently.
///
/// Four trials created and never leased. The `SQLite` handle has a worker
/// identity and stamps it on the row it inserts; the memory backend has none, so
/// nothing has named a worker yet and the field stays unset. Neither is a
/// defect, and asserting both is what makes the blanking above a *documented*
/// exemption rather than a swept-away divergence.
///
/// [`FrozenTrial::worker`]: atune_core::trial::FrozenTrial::worker
#[test]
fn the_worker_stamp_follows_the_backend_identity() {
    let (_clock, model, db) = backends();
    let mut model_ctx = Ctx {
        studies: seed(&model),
        trials: Vec::new(),
    };
    let mut db_ctx = Ctx {
        studies: seed(&db),
        trials: Vec::new(),
    };
    for study in 0..2u8 {
        for _ in 0..2 {
            apply(&model, &mut model_ctx, &Op::CreateTrial { study });
            apply(&db, &mut db_ctx, &Op::CreateTrial { study });
        }
    }

    let model_workers = worker_field(&model);
    assert_eq!(model_workers.len(), 4, "four trials were created");
    assert!(
        model_workers.iter().all(|(_, worker)| worker.is_none()),
        "no claim has named a worker, so the memory backend must leave the field \
         unset: {model_workers:?}"
    );

    let db_workers = worker_field(&db);
    assert_eq!(db_workers.len(), 4, "four trials were created");
    assert!(
        db_workers
            .iter()
            .all(|(_, worker)| *worker == Some(db.worker().get())),
        "the SQLite handle must stamp its own worker on every trial it creates: \
         {db_workers:?}"
    );
}
