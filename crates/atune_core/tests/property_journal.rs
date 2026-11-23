#![allow(
    missing_docs,
    reason = "without the `system` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "system")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a failing assertion is the point of a test"
)]
//! The journal as a **byte format read back from disk**.
//!
//! A journal file is externally shaped input in the only sense that matters: it
//! is bytes that outlive the process that wrote them, and the process that reads
//! them cannot assume anything about how the writer died, what a filesystem
//! flushed, or what a backup tool did to the file in between. The properties
//! here treat it that way.
//!
//! # The two histories
//!
//! [`replaying_a_journal_from_disk_reproduces_the_memory_backend_that_ran_the_same_operations`]
//! and the two fault properties generate **raw CRUD** histories.
//! [`a_journal_replays_the_lifecycle_history_the_memory_backend_performed`]
//! generates **ownership** histories — reserve, claim, renew, fence,
//! stale-failure, terminal and the finalization outbox — against the same
//! model. They are separate languages because a lifecycle-managed trial refuses
//! raw CRUD by design, so an interleaved sequence would spend most of its ops
//! bouncing off the `managed` marker; see [`LifeOp`] for the full argument and
//! for what that separation leaves uncovered.
//!
//! # How this complements `journal_recovery.rs`
//!
//! [`truncating_at_every_offset_recovers_the_exact_prefix`] is an *exhaustive*
//! sweep — every byte offset in the last few records, plus every record
//! boundary — of **one** history: `create_study`, then five trials each pushed
//! through the identical seven-op ladder. Along the offset axis it is complete
//! and nothing here improves on it.
//!
//! The axis it does not move along is the *history*. Its file contains exactly
//! six record kinds in exactly one order, so the record shapes replay never sees
//! there — a `put-state` blob, a user-attribute write, a trial that failed
//! instead of completing, two studies whose records interleave, a snapshot taken
//! mid-history — are simply not in the bytes being truncated. These properties
//! generate the history and sample the offsets, which is the complementary
//! trade: many shapes, some cuts each, rather than one shape and every cut.
//!
//! They also add the fault the sweep structurally cannot produce. Truncation
//! only ever *removes trailing bytes*, so a torn final record is the only
//! corruption it can make. `journal_recovery.rs` reaches past that with a
//! handful of hand-built cases (spliced garbage, a forged sequence number, five
//! forged state scopes, two forged snapshot fields) — each one a specific
//! mutation someone thought of. [`a_single_byte_change_anywhere_in_a_journal_is_a_typed_error_or_a_self_consistent_study`]
//! makes no such choice: it changes one arbitrary byte at an arbitrary offset of
//! an arbitrary journal, including inside the snapshot sidecar, and demands that
//! replay either refuses with a typed error or produces a study that does not
//! contradict itself.
//!
//! [`truncating_at_every_offset_recovers_the_exact_prefix`]: https://github.com/AndrejOrsula/atune

#[path = "support/journal.rs"]
mod journal_support;
mod support;

use atune_core::clock::{Clock, ManualClock};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizedStateRequest, LeaseObservation, ParamWrite, RenewRequest,
    ReserveAndCreateRequest, TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
    TrialOwnerToken, TrialReservation,
};
use atune_core::storage::{
    Cursor, Durability, FinalizationIntent, JournalOptions, JournalStorage, MemStorage,
    OutboxAdvanceRequest, OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
    OutboxPhase, ReplacementOutcome, ReplacementSpec, ReservationOutcome, Scope, StateBlob,
    Storage, SyncPage,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState, TrialTemplate};
use proptest::arbitrary;
use proptest::prelude::{
    Just, ProptestConfig, Strategy, TestCaseError, prop, prop_assert, prop_assert_eq,
    prop_assert_ne, prop_oneof, proptest,
};
use std::collections::BTreeSet;
use std::fmt::{Debug, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use support::TempDir;

// =========================================================================
// case counts
// =========================================================================

/// Cases for the model-equivalence property.
///
/// Every case writes a real file and reopens it, so a case costs real I/O
/// rather than the microseconds a `MemStorage` case costs — ~35 ms per case,
/// almost all of it filesystem work.
const EQUIVALENCE_CASES: u32 = 48;

/// Cases for the two fault properties.
///
/// Each case builds a journal **and then reopens it once per sampled fault**,
/// so the cost multiplier is `FAULT_CASES × FAULTS_PER_CASE` — 32 × up to 5 is
/// ~160 replays per property. Coverage here is
/// bought with the *product*, not with the case count alone, which is why the
/// case count is the lower of the two numbers: five cuts of one journal explore
/// more of the fault space than one cut of five journals costs less to reach.
///
/// Each case now builds its journal from **both** generated languages, so the
/// file is roughly twice as long and carries every lifecycle record kind; the
/// count is unchanged because the extra coverage came from the record mix, not
/// from more journals.
const FAULT_CASES: u32 = 32;

/// Sampled faults per generated journal — see [`FAULT_CASES`].
const FAULTS_PER_CASE: usize = 5;

fn options(clock: &Arc<ManualClock>) -> JournalOptions {
    JournalOptions::new()
        .worker(WorkerId::new(0))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        // `Os` is sufficient here: each case drops its handle before it reads
        // or damages the bytes, and no case claims evidence about a machine
        // crash. The recovery integration test covers the stronger Record
        // setting at the actual process-kill boundary.
        .durability(Durability::Os)
        // Automatic snapshots are off so that a `Snapshot` op is the *only*
        // thing that writes the sidecar: a property that samples faults needs
        // to know whether a sidecar exists, and an op-count trigger would make
        // that depend on how many ops the generator happened to emit.
        .snapshot_every(None)
}

// =========================================================================
// the generated operation language
// =========================================================================

/// The states in a fixed order, most *progress* first.
///
/// [`Op::Advance`] walks this order rather than picking a legal successor
/// uniformly, because `Failed` is legal from every non-terminal state and a
/// uniform walk therefore kills most trials on their first step — leaving a
/// journal whose records are almost all `create-trial` and `transition`, which
/// is precisely the narrow file the existing sweep already covers.
const PROGRESS: [TrialState; 6] = [
    TrialState::Running,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Paused,
    TrialState::Waiting,
    TrialState::Failed,
];

/// One generated call.
///
/// Unlike the `Storage`-contract properties next door, this language is biased
/// hard towards calls that are *accepted*: a rejected call writes no record, so
/// it adds nothing to the byte format under test. What matters here is that the
/// mix covers every **record kind** the format defines.
#[derive(Debug, Clone)]
enum Op {
    CreateStudy {
        multi: bool,
    },
    CreateTrial {
        study: u8,
    },
    Advance {
        trial: u8,
        choice: u8,
    },
    WriteParams {
        trial: u8,
        param: u8,
        raw: u8,
    },
    Report {
        trial: u8,
        step: u8,
        raw: u8,
    },
    SetValues {
        trial: u8,
        raw: u8,
    },
    SetError {
        trial: u8,
    },
    Heartbeat {
        trial: u8,
        at: u16,
    },
    PutState {
        trial: u8,
        scope: u8,
        version: u8,
    },
    StudyUserAttr {
        study: u8,
        key: u8,
    },
    TrialUserAttr {
        trial: u8,
        key: u8,
    },
    /// Fold the history into the sidecar. Only the journal can honour it; for
    /// the in-memory model it is a no-op, which is the whole claim — a snapshot
    /// must be invisible in the state it reconstructs.
    Snapshot,
}

const PARAMS: [&str; 4] = ["lr", "wd", "units", "opt"];
const ATTR_KEYS: [&str; 3] = ["dataset", "commit", "notes"];

/// A parameter entry that is always *inside* its own distribution.
///
/// Deliberately never incompatible: the compatibility gate is the `Storage`
/// contract's business (and is generated against next door), while what this
/// file needs from `write_params` is a *record on disk* carrying all four value
/// kinds — float, log-float, int and categorical — so that a corruption can
/// land in each of their encodings.
fn param_entry(param: u8, raw: u8) -> ParamWrite {
    let index = usize::from(param) % PARAMS.len();
    let unit = f64::from(raw) / 255.0;
    let (distribution, value) = match index {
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
    ParamWrite {
        name: PARAMS[index].to_owned(),
        distribution,
        value,
    }
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        1 => arbitrary::any::<bool>().prop_map(|multi| Op::CreateStudy { multi }),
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
        1 => Just(Op::Snapshot),
    ]
}

fn sequence_strategy() -> impl Strategy<Value = Vec<Op>> {
    prop::collection::vec(op_strategy(), 6..36)
}

// =========================================================================
// running a sequence against any backend
// =========================================================================

/// What one op did, in a form two *different backends* can be compared on.
///
/// Errors collapse to their variant name because the message is backend-specific
/// prose — a journal names the record it refused, `MemStorage` names the field —
/// while the variant is the contract both must honour.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    Skipped,
    Bool(bool),
    Unit,
    Number(u64),
    Study(u64),
    Err(&'static str),
    /// A lifecycle return rendered through `Debug`.
    ///
    /// The lifecycle entry points answer with eight different value types
    /// (tokens, observations, phases, reservation and replacement outcomes),
    /// every one of which is part of the contract both backends must honour.
    /// Rendering rather than enumerating them keeps the whole return value in
    /// the comparison — a backend that got the epoch right and the heartbeat
    /// sequence wrong would survive a variant-only check.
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
        // The two rejection variants the lifecycle surface is built on. Without
        // them both collapse into `Other` together with everything else, and a
        // backend that refused a forged token as `LostRace` where the model
        // refused it as `LeaseLost` would compare equal — which would defeat
        // the fencing half of
        // [`a_journal_replays_the_lifecycle_history_the_memory_backend_performed`],
        // the half that is the whole reason to generate forged tokens at all.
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

fn generated_report_values(raw: u8) -> Vec<f64> {
    match raw % 4 {
        0 => vec![f64::from(raw) / 32.0],
        1 => vec![f64::NAN],
        2 => vec![f64::NEG_INFINITY, f64::from(raw)],
        _ => vec![],
    }
}

fn generated_trial_values(raw: u8, arity: usize) -> Vec<f64> {
    let base = f64::from(raw) / 16.0;
    (0..arity)
        .map(|i| if i == 0 { base } else { -base })
        .collect()
}

fn generated_state_scope(scope: u8, trial: TrialId, study: StudyId) -> Scope {
    match scope {
        0 => Scope::Trial(trial),
        1 => Scope::Study(study),
        2 => Scope::Sampler(study),
        _ => Scope::Named(study, "prop-blob".to_owned()),
    }
}

/// [`outcome`] for the lifecycle returns, which have no shared shape to project
/// onto — see [`Outcome::Rendered`].
fn rendered<T: Debug>(result: Result<T, Error>) -> Outcome {
    match result {
        Ok(value) => Outcome::Rendered(format!("{value:?}")),
        Err(error) => Outcome::Err(label(&error)),
    }
}

/// The generated indices resolved against what a prefix actually created.
#[derive(Default)]
struct Ctx {
    studies: Vec<StudyId>,
    trials: Vec<TrialId>,
    next_name: usize,
}

impl Ctx {
    fn trial(&self, raw: u8) -> Option<TrialId> {
        (!self.trials.is_empty()).then(|| self.trials[usize::from(raw) % self.trials.len()])
    }

    fn study(&self, raw: u8) -> Option<StudyId> {
        (!self.studies.is_empty()).then(|| self.studies[usize::from(raw) % self.studies.len()])
    }
}

/// Creates the two studies every generated sequence starts from.
///
/// Not a convenience. With `CreateStudy` at its (deliberately low) weight, a
/// sequence of at most 36 ops contains one about 60% of the time and contains
/// it *early* far less often — so without seeding, most generated journals were
/// a header and nothing else, and the fault properties were sampling offsets in
/// an empty file. A tally taken while developing made that visible: 83 of ~103
/// truncations recovered the empty study, i.e. the property was passing without
/// testing anything. Seeding puts a single-objective and a two-objective study
/// on disk before the first generated op, so `set_values` arity, per-study
/// numbering and interleaved records are all reachable from op one.
fn seed(storage: &dyn Storage, ctx: &mut Ctx) {
    seed_with(storage, ctx, |_| {});
}

/// [`seed`], calling `after_each` once per study created.
///
/// The truncation property needs the state *between* the two seeded studies:
/// a cut can land inside the second `create-study` record, and the state that
/// leaves behind — one study, not two — is a prefix the writer really passed
/// through and must therefore be in the accepted set.
fn seed_with(storage: &dyn Storage, ctx: &mut Ctx, mut after_each: impl FnMut(&dyn Storage)) {
    for (name, directions) in [
        ("seed-single", vec![Direction::Minimize]),
        ("seed-multi", vec![Direction::Minimize, Direction::Maximize]),
    ] {
        let cfg = StudyConfig::new(name)
            .with_directions(directions)
            .expect("a seeded configuration must validate")
            .with_seed(ctx.next_name as u64);
        ctx.next_name += 1;
        let id = storage
            .create_study(cfg)
            .expect("seeding a study must succeed");
        ctx.studies.push(id);
        after_each(storage);
    }
}

fn apply(storage: &dyn Storage, ctx: &mut Ctx, op: &Op) -> Outcome {
    match *op {
        // The journal honours this; the model cannot and must not need to.
        Op::Snapshot => Outcome::Skipped,
        Op::CreateStudy { multi } => apply_create_study(storage, ctx, multi),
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
        Op::StudyUserAttr { study, key } => apply_study_user_attr(storage, ctx, study, key),
        Op::TrialUserAttr { trial, key } => apply_trial_user_attr(storage, ctx, trial, key),
    }
}

fn apply_create_trial(storage: &dyn Storage, ctx: &mut Ctx, raw_study: u8) -> Outcome {
    let Some(study) = ctx.study(raw_study) else {
        return Outcome::Skipped;
    };
    match storage.create_trial(study, None) {
        Ok(record) => {
            ctx.trials.push(record.id);
            Outcome::Number(record.number.get())
        }
        Err(error) => Outcome::Err(label(&error)),
    }
}

fn apply_write_params(
    storage: &dyn Storage,
    ctx: &Ctx,
    raw_trial: u8,
    param: u8,
    raw: u8,
) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(
        storage.write_params(trial, &[param_entry(param, raw)]),
        |()| Outcome::Unit,
    )
}

fn apply_report(storage: &dyn Storage, ctx: &Ctx, raw_trial: u8, step: u8, raw: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    // Non-finite reports are stored verbatim by contract, and their
    // journal encoding is a *string* rather than a JSON number — a
    // separate code path in the format, so it belongs in the bytes a
    // fault can land in.
    let values = generated_report_values(raw);
    outcome(storage.report(trial, u64::from(step), &values), |()| {
        Outcome::Unit
    })
}

fn apply_set_values(storage: &dyn Storage, ctx: &Ctx, raw_trial: u8, raw: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    // The arity must match the owning study's directions, so it is read
    // back rather than generated: a wrong-arity rejection writes no
    // record, and records are what this file is about.
    let arity = storage
        .get_trial(trial)
        .and_then(|frozen| storage.study_config(frozen.study))
        .map_or(1, |cfg| cfg.directions().len());
    let values = generated_trial_values(raw, arity);
    outcome(storage.set_values(trial, &values), |()| Outcome::Unit)
}

fn apply_set_error(storage: &dyn Storage, ctx: &Ctx, raw_trial: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(storage.set_error(trial, "generated failure"), |()| {
        Outcome::Unit
    })
}

fn apply_heartbeat(storage: &dyn Storage, ctx: &Ctx, raw_trial: u8, at: u16) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    outcome(storage.heartbeat(trial, u64::from(at)), |()| Outcome::Unit)
}

fn apply_put_state(
    storage: &dyn Storage,
    ctx: &Ctx,
    raw_trial: u8,
    raw_scope: u8,
    version: u8,
) -> Outcome {
    let Some(trial_id) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let Ok(study) = storage.get_trial(trial_id).map(|frozen| frozen.study) else {
        return Outcome::Skipped;
    };
    // All four scope kinds: replay validates each one's owner
    // separately, so each is its own encoding to corrupt.
    let scope = generated_state_scope(raw_scope, trial_id, study);
    let blob = StateBlob::new(
        "prop",
        u32::from(version),
        serde_json::json!({"v": version}),
    );
    outcome(storage.put_state(scope, blob), |()| Outcome::Unit)
}

fn apply_study_user_attr(storage: &dyn Storage, ctx: &Ctx, raw_study: u8, raw_key: u8) -> Outcome {
    let Some(study) = ctx.study(raw_study) else {
        return Outcome::Skipped;
    };
    let key = ATTR_KEYS[usize::from(raw_key) % ATTR_KEYS.len()];
    outcome(
        storage.set_study_user_attr(study, key, serde_json::json!({ "k": key })),
        |()| Outcome::Unit,
    )
}

fn apply_trial_user_attr(storage: &dyn Storage, ctx: &Ctx, raw_trial: u8, raw_key: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let key = ATTR_KEYS[usize::from(raw_key) % ATTR_KEYS.len()];
    outcome(
        storage.set_trial_user_attr(trial, key, serde_json::json!([key, 1])),
        |()| Outcome::Unit,
    )
}

fn apply_create_study(storage: &dyn Storage, ctx: &mut Ctx, multi: bool) -> Outcome {
    let mut cfg =
        StudyConfig::new(format!("prop-{}", ctx.next_name)).with_seed(ctx.next_name as u64);
    if multi {
        cfg = cfg
            .with_directions([Direction::Minimize, Direction::Maximize])
            .expect("two directions are a valid configuration");
    }
    ctx.next_name += 1;
    match storage.create_study(cfg) {
        Ok(id) => {
            ctx.studies.push(id);
            Outcome::Study(id.get())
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
    if legal.is_empty() {
        return Outcome::Skipped;
    }
    // Skewed towards the front of `PROGRESS`; see that constant.
    let next = if choice < 128 {
        legal[0]
    } else {
        legal[usize::from(choice) % legal.len()]
    };
    outcome(storage.try_transition(trial, current, next), Outcome::Bool)
}

// =========================================================================
// reading a journal back
// =========================================================================

/// How many studies a generated sequence can possibly have created.
///
/// A recovered journal has no "list the studies" call on the frozen `Storage`
/// seam, so a canonical dump probes the first few ids and keeps the ones that
/// exist. The generator's `CreateStudy` weight bounds the real count well below
/// this.
const MAX_STUDIES: u64 = 8;

/// A canonical, deterministic dump of everything a reader can observe.
///
/// Rendered through `Debug` rather than compared with `PartialEq` because a
/// generated history deliberately stores `NaN` — storage must keep non-finite
/// values verbatim — and `NaN != NaN` would make a trial differ from itself.
/// Every map involved is a sorted `BTreeMap`, so the rendering is stable, and
/// unlike a float comparison it keeps `-0.0` distinct from `0.0`.
///
/// # The one field that is normalized away, and why
///
/// [`FrozenTrial::worker`] is blanked before rendering, because the two
/// reference backends legitimately disagree on it. `JournalStorage` stamps it —
/// the appending worker on `create_trial`, and again on every transition into
/// `Running` ("ownership moves with the transition") — while `MemStorage` has no
/// worker identity of its own to stamp and writes the field only when a
/// lifecycle claim names one. That is a documented property of the field rather
/// than a defect: the identity belongs to the *handle*, not to the history, so
/// it is not a cross-backend record invariant and `FrozenTrial::worker` says as
/// much. Comparing it would make this property fail on the very first generated
/// `create_trial` for a reason that has nothing to do with replay fidelity,
/// which is what it is here to measure.
///
/// [`FrozenTrial::worker`]: atune_core::trial::FrozenTrial::worker
fn canonical(storage: &dyn Storage) -> String {
    let mut out = String::new();
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        let Ok(cfg) = storage.study_config(study) else {
            continue;
        };
        let SyncPage { mut deltas, .. } = storage
            .sync(study, Cursor::BEGIN)
            .expect("sync of a study that has a config must succeed");
        deltas.sort_by_key(|delta| delta.trial.number.get());
        let trials: Vec<_> = deltas
            .into_iter()
            .map(|delta| {
                let mut trial = delta.trial;
                trial.worker = None;
                trial
            })
            .collect();
        let attrs = storage.study_user_attrs(study).ok();
        let _ = writeln!(out, "[{raw}] {cfg:?} || {attrs:?} || {trials:?}");
    }
    out
}

/// Every invariant a study must satisfy for a reader to be entitled to trust it,
/// stated without reference to what the writer intended.
///
/// This is what "never silently produces a study a reader would trust" is
/// cashed out as: after an arbitrary fault, a journal that *opens* must hand
/// back something internally consistent, or it must have refused.
fn self_consistent(storage: &dyn Storage) -> Result<(), String> {
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        let Ok(cfg) = storage.study_config(study) else {
            continue;
        };
        let SyncPage { deltas, .. } = storage
            .sync(study, Cursor::BEGIN)
            .map_err(|err| format!("sync of study {raw} failed: {err}"))?;

        let mut numbers: Vec<u64> = deltas.iter().map(|d| d.trial.number.get()).collect();
        numbers.sort_unstable();
        let expected: Vec<u64> = (0..numbers.len() as u64).collect();
        if numbers != expected {
            return Err(format!(
                "study {raw} has non-contiguous trial numbers {numbers:?}"
            ));
        }

        for delta in &deltas {
            check_trial_consistency(storage, study, raw, cfg.directions().len(), &delta.trial)?;
        }
    }
    check_outboxes_name_known_trials(storage)?;
    Ok(())
}

fn check_outboxes_name_known_trials(storage: &dyn Storage) -> Result<(), String> {
    // A finalization outbox is keyed by the trial it finalizes, and the snapshot
    // persists the outbox array separately from the trial array — so a record
    // naming a trial no study reports is a study contradicting itself, however
    // well-formed each half is on its own.
    if let Some(life) = storage.trial_lifecycle() {
        let mut known = BTreeSet::new();
        for raw in 0..MAX_STUDIES {
            let study = StudyId::new(raw);
            if storage.study_config(study).is_err() {
                continue;
            }
            let SyncPage { deltas, .. } = storage
                .sync(study, Cursor::BEGIN)
                .map_err(|err| format!("sync of study {raw} failed: {err}"))?;
            known.extend(deltas.iter().map(|delta| delta.trial.id));
        }
        let records = life
            .list_outbox()
            .map_err(|err| format!("list_outbox failed: {err}"))?;
        for record in records {
            if !known.contains(&record.key.trial_id()) {
                return Err(format!(
                    "outbox {:?} finalizes trial {} that no study reports",
                    record.key,
                    record.key.trial_id().get()
                ));
            }
        }
    }
    Ok(())
}

fn check_trial_consistency(
    storage: &dyn Storage,
    study: StudyId,
    raw: u64,
    arity: usize,
    trial: &FrozenTrial,
) -> Result<(), String> {
    // The two read paths must not disagree about the same trial.
    let point = storage
        .get_trial(trial.id)
        .map_err(|err| format!("get_trial({}) failed: {err}", trial.id.get()))?;
    if format!("{point:?}") != format!("{trial:?}") {
        return Err(format!(
            "get_trial and sync disagree about trial {}",
            trial.id.get()
        ));
    }
    if trial.study != study {
        return Err(format!(
            "study {raw} carries a trial that claims study {}",
            trial.study.get()
        ));
    }
    // The *third* read path. A lease observation is assembled from the
    // durable ownership block, which a snapshot persists as an array
    // separate from the trial records — so this is a comparison one
    // corrupted byte in the sidecar can break without breaking either
    // record's own grammar. Every trial has an observation, managed or
    // not; an unmanaged one reads as the zero lease, which is why the
    // observation must at least *exist* for a trial the feed reports.
    //
    // Only one direction of the owner comparison is a law, and the
    // asymmetry is the point. A claim writes the lease owner and the
    // trial's `worker` together, so a lease that names an owner pins
    // the record's worker. The converse is false twice over: a raw
    // `try_transition` into `Running` stamps `worker` with the *writing*
    // worker and creates no lease at all, and `terminal`, `pause` and
    // `fail_stale` each clear the lease owner while leaving `worker` as
    // the provenance of who last ran the trial. Asserting the converse
    // would fail on an ordinary finished trial.
    if let Some(life) = storage.trial_lifecycle() {
        let observed = life
            .observe(trial.id)
            .map_err(|err| format!("observe({}) failed: {err}", trial.id.get()))?;
        if let Some(owner) = observed.owner()
            && trial.worker != Some(owner)
        {
            return Err(format!(
                "trial {} is leased to {owner:?} but its record names worker {:?}",
                trial.id.get(),
                trial.worker
            ));
        }
    }
    // A trial's objective arity is the study's direction count. Replay
    // validates this explicitly, so a study that opens must honour it.
    if let Some(values) = &trial.values
        && values.len() != arity
    {
        return Err(format!(
            "trial {} has {} values for a {}-objective study",
            trial.id.get(),
            values.len(),
            arity
        ));
    }
    check_trial_parameters(trial)?;
    Ok(())
}

fn check_trial_parameters(trial: &FrozenTrial) -> Result<(), String> {
    // A parameter must lie inside the distribution recorded *with it*.
    // Bound drift is legal, so the check is against the trial's own
    // recorded distribution, never the study's first one.
    for (name, value) in &trial.params {
        if let Some(dist) = trial.distributions.get(name)
            && !dist.contains(value)
        {
            return Err(format!(
                "trial {} records {name} = {value:?}, outside its own {dist:?}",
                trial.id.get()
            ));
        }
    }
    Ok(())
}

/// Opens a journal read-write, then drops it — the reopen path a reader takes.
fn reopen(path: &Path, clock: &Arc<ManualClock>) -> Result<JournalStorage, Error> {
    JournalStorage::try_new_with_options(path, options(clock))
}

fn claim_reserved_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: TrialReservation,
    worker: WorkerId,
) -> Result<TrialOwnerToken, Error> {
    let token = lifecycle.claim(ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        worker,
        1_000,
    ))?;
    Ok(token)
}

fn corrupt_worker_key(snapshot_path: &Path) -> String {
    const FIELD: &str = "\"worker\":0";
    const CORRUPTED_FIELD: &str = "\"worher\":0";

    let original = fs::read(snapshot_path).expect("read snapshot for corruption");
    let original_text = String::from_utf8(original).expect("snapshot is UTF-8 JSON");
    assert_eq!(
        original_text.matches(FIELD).count(),
        1,
        "the fixture must have exactly one worker-zero trial field"
    );
    let field_offset = original_text.find(FIELD).expect("unique worker field");
    assert_eq!(original_text.as_bytes()[field_offset + 4], b'k');
    let corrupted_text = original_text.replacen(FIELD, CORRUPTED_FIELD, 1);
    assert_ne!(
        corrupted_text, original_text,
        "the byte mutation must occur"
    );
    assert_eq!(corrupted_text.as_bytes()[field_offset + 4], b'h');
    assert_eq!(
        original_text
            .as_bytes()
            .iter()
            .zip(corrupted_text.as_bytes())
            .filter(|(original, corrupted)| original != corrupted)
            .count(),
        1,
        "the corrupted snapshot must differ by exactly one byte"
    );
    fs::write(snapshot_path, corrupted_text.as_bytes()).expect("write corrupted snapshot");
    corrupted_text
}

enum CorruptSnapshotOpen {
    StorageError,
    OtherError(Error),
    Opened,
}

fn reopen_corrupted_snapshot(path: &Path, clock: &Arc<ManualClock>) -> CorruptSnapshotOpen {
    match reopen(path, clock) {
        Err(Error::Storage(_)) => CorruptSnapshotOpen::StorageError,
        Err(error) => CorruptSnapshotOpen::OtherError(error),
        Ok(_) => CorruptSnapshotOpen::Opened,
    }
}

fn create_leased_worker_snapshot(
    dir: &TempDir,
    clock: &Arc<ManualClock>,
) -> Result<Option<(PathBuf, PathBuf, TrialId, WorkerId)>, Error> {
    let path = dir.join("study.jsonl");
    let journal = JournalStorage::try_new_with_options(&path, options(clock))?;
    let study = journal.create_study(StudyConfig::new("snapshot-worker-key"))?;
    let lifecycle = journal
        .trial_lifecycle()
        .expect("Journal exposes lifecycle storage");
    let worker = WorkerId::new(0);
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))? {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => return Ok(None),
        };
    let token = claim_reserved_trial(lifecycle, reservation, worker)?;
    let trial = token.trial_id();
    journal.snapshot()?;
    let snapshot_path = journal.snapshot_path().to_path_buf();
    drop(journal);
    Ok(Some((path, snapshot_path, trial, worker)))
}

#[test]
fn a_snapshot_cannot_drop_a_leased_trials_worker_by_renaming_its_json_key() -> Result<(), Error> {
    let dir = TempDir::new("snapshot-worker-key");
    let clock = Arc::new(ManualClock::new(1_000));
    let (path, snapshot_path, trial, worker) = match create_leased_worker_snapshot(&dir, &clock) {
        Ok(Some(snapshot)) => snapshot,
        Ok(None) => panic!("unbounded reservation must be created"),
        Err(error) => return Err(error),
    };

    // The unmodified sidecar is the legitimate matching-worker control at the
    // same public open seam used below.
    let reopened = reopen(&path, &clock)?;
    let observed = reopened
        .trial_lifecycle()
        .expect("Journal exposes lifecycle storage")
        .observe(trial)?;
    assert_eq!(observed.owner(), Some(worker));
    assert_eq!(reopened.get_trial(trial)?.worker, Some(worker));
    drop(reopened);

    let corrupted_text = corrupt_worker_key(&snapshot_path);

    match reopen_corrupted_snapshot(&path, &clock) {
        CorruptSnapshotOpen::StorageError => {}
        CorruptSnapshotOpen::OtherError(error) => {
            panic!("corrupt snapshot must be rejected as storage error: {error}")
        }
        CorruptSnapshotOpen::Opened => {
            panic!("corrupt snapshot opened with a lease owner and no trial worker")
        }
    }
    assert_eq!(
        fs::read(&snapshot_path).expect("read refused snapshot"),
        corrupted_text.as_bytes(),
        "a refused open must preserve the damaged snapshot for repair"
    );
    Ok(())
}

#[test]
fn a_snapshot_preserves_worker_provenance_without_a_lease_owner() -> Result<(), Error> {
    let dir = TempDir::new("snapshot-owner-none");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let journal = JournalStorage::try_new_with_options(&path, options(&clock))?;
    let study = journal.create_study(StudyConfig::new("snapshot-owner-none"))?;

    // Raw CRUD may mark a trial Running and record its worker without creating
    // lifecycle ownership metadata.
    let raw = journal.create_trial(study, None)?;
    assert!(journal.try_transition(raw.id, TrialState::Waiting, TrialState::Running)?);

    // A managed terminal record clears its lease owner but retains the worker
    // as provenance for who last ran it.
    let lifecycle = journal
        .trial_lifecycle()
        .expect("Journal exposes lifecycle storage");
    let worker = WorkerId::new(0);
    let ReservationOutcome::Created(reservation) =
        lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))?
    else {
        panic!("unbounded reservation must be created");
    };
    let token = claim_reserved_trial(lifecycle, reservation, worker)?;
    let terminal = token.trial_id();
    lifecycle.terminal(TerminalRequest::new(
        token,
        TerminalOutcome::Complete(vec![0.25]),
    ))?;

    journal.snapshot()?;
    drop(journal);

    let reopened = reopen(&path, &clock)?;
    let lifecycle = reopened
        .trial_lifecycle()
        .expect("Journal exposes lifecycle storage");
    assert_eq!(reopened.get_trial(raw.id)?.state, TrialState::Running);
    assert_eq!(reopened.get_trial(raw.id)?.worker, Some(worker));
    assert_eq!(lifecycle.observe(raw.id)?.owner(), None);
    assert_eq!(reopened.get_trial(terminal)?.state, TrialState::Complete);
    assert_eq!(reopened.get_trial(terminal)?.worker, Some(worker));
    assert_eq!(lifecycle.observe(terminal)?.owner(), None);
    Ok(())
}

// =========================================================================
// the properties
// =========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(EQUIVALENCE_CASES))]

    /// **Invariant.** For any sequence of legal operations, a journal replayed
    /// from disk *is* the in-memory backend that performed them: every call
    /// returns the same thing on both, and the state a fresh process recovers
    /// from the bytes equals the state the reference backend holds in RAM.
    ///
    /// This is the journal's whole promise ("a resumed study IS the interrupted
    /// one") stated as an equality between a model and an implementation, rather
    /// than as a list of fields somebody remembered to compare. The comparison
    /// deliberately runs on a *fresh handle*, so nothing carried in the writer's
    /// memory can mask a record that was never written or that replays wrong.
    ///
    /// Both backends share one [`ManualClock`], which is what makes
    /// `created_at_millis`, `finished_at_millis` and the heartbeat comparable at
    /// all: storage never reads a clock of its own choosing, so with the same
    /// clock at the same op index the two must agree exactly.
    #[test]
    fn replaying_a_journal_from_disk_reproduces_the_memory_backend_that_ran_the_same_operations(
        ops in sequence_strategy(),
    ) {
        let dir = TempDir::new("equivalence");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        let model = MemStorage::new_with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
        let journal = JournalStorage::try_new_with_options(&path, options(&clock))?;

        let mut model_ctx = Ctx::default();
        let mut journal_ctx = Ctx::default();
        seed(&model, &mut model_ctx);
        seed(&journal, &mut journal_ctx);
        for (index, op) in ops.iter().enumerate() {
            let expected = apply(&model, &mut model_ctx, op);
            let observed = apply(&journal, &mut journal_ctx, op);
            prop_assert_eq!(
                &expected,
                &observed,
                "op {} ({:?}) differed between the model and the journal",
                index,
                op
            );
            if matches!(op, Op::Snapshot) {
                journal.snapshot()?;
            }
            // Time only ever moves forward, and it moves for both at once.
            clock.advance(10);
        }

        let in_memory = canonical(&model);
        drop(journal);

        let recovered = reopen(&path, &clock)?;
        prop_assert_eq!(
            canonical(&recovered),
            in_memory,
            "a journal replayed from disk must be the study the model holds"
        );

        // State blobs are keyed off the trait's read path rather than the sync
        // feed, so they need their own comparison.
        for study_raw in 0..MAX_STUDIES {
            let study = StudyId::new(study_raw);
            if model.study_config(study).is_err() {
                continue;
            }
            for scope in [
                Scope::Study(study),
                Scope::Sampler(study),
                Scope::Scheduler(study),
                Scope::Named(study, "prop-blob".to_owned()),
            ] {
                prop_assert_eq!(
                    format!("{:?}", recovered.get_state(&scope)?),
                    format!("{:?}", model.get_state(&scope)?),
                    "state blob at {:?} did not survive replay",
                    scope
                );
            }
        }
        for &trial in &model_ctx.trials {
            prop_assert_eq!(
                format!("{:?}", recovered.get_state(&Scope::Trial(trial))?),
                format!("{:?}", model.get_state(&Scope::Trial(trial))?),
                "per-trial state blob for {:?} did not survive replay",
                trial
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(FAULT_CASES))]

    /// **Invariant.** Cutting an arbitrary journal at an arbitrary byte offset
    /// at or past the header always reopens, and always reopens as *a prefix of
    /// the history that was written* — never a state no writer ever held, never
    /// a panic.
    ///
    /// The exhaustive sweep in `journal_recovery.rs` proves this for every
    /// offset of one history; this proves it for sampled offsets of many. The
    /// membership form is what lets it generalise: rather than compute which
    /// record a given offset tore (which needs the writer's byte-length table,
    /// and therefore a fixed history), it asserts the recovered state is one of
    /// the states the writer actually passed through. That statement is exactly
    /// "a record that was never finished is a record that never happened",
    /// independent of how many records there are or what they contain.
    ///
    /// The history is woven from **both** generated languages (see [`MixedOp`]),
    /// so the record kinds a cut can tear include the lifecycle ones — a claim
    /// carrying its initial parameters and state, a fence, a stale-failure with
    /// its finalization intent, a terminal with its outbox — and the state
    /// membership is checked through [`lifecycle_canonical`], which keeps the
    /// owner, the lease observation and the outbox listing that [`canonical`]
    /// drops.
    #[test]
    fn cutting_a_generated_journal_at_any_offset_recovers_a_state_the_writer_actually_held(
        ops in sequence_strategy(),
        life_ops in life_sequence_strategy(),
        cuts in prop::collection::vec(0u16..=u16::MAX, 1..=FAULTS_PER_CASE),
    ) {
        let dir = TempDir::new("truncate");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        // A snapshot sidecar would let a cut log recover a state *longer* than
        // the surviving records, which is correct but is a different claim; the
        // sweep this complements also runs snapshot-free.
        let ops: Vec<Op> = ops.into_iter().filter(|op| !matches!(op, Op::Snapshot)).collect();
        let ops = interleave(ops, life_ops);

        let journal = JournalStorage::try_new_with_options(&path, options(&clock))?;
        let mut ctx = Ctx::default();
        let mut life_ctx = LifeCtx::default();
        // Every state the writer passed through, starting from the empty one a
        // header-only file recovers — the seeding writes records too, and a cut
        // can land inside them.
        let mut prefixes = vec![lifecycle_canonical(&journal)];
        seed_with(&journal, &mut ctx, |storage| prefixes.push(lifecycle_canonical(storage)));
        for op in &ops {
            apply_mixed(&journal, &mut ctx, &mut life_ctx, op);
            prefixes.push(lifecycle_canonical(&journal));
            clock.advance(10);
        }
        drop(journal);

        let full = journal_support::legacy_bytes(&path);
        // The header is the one region a cut is *not* required to survive: a
        // half-written header is a file that was never a journal, and
        // `journal_recovery.rs` pins that case by hand.
        let header_len = full
            .iter()
            .position(|&byte| byte == b'\n')
            .map_or(full.len(), |pos| pos + 1);

        let work = TempDir::new("truncate-work");
        for (nth, cut) in cuts.iter().enumerate() {
            let span = full.len() - header_len + 1;
            let at = header_len + usize::from(*cut) * span / (usize::from(u16::MAX) + 1);
            let cut_path = work.join(&format!("cut-{nth}.jsonl"));
            fs::write(&cut_path, &full[..at])?;

            let recovered = reopen(&cut_path, &clock)
                .map_err(|err| TestCaseError::fail(format!(
                    "a journal cut to {at} of {} bytes must still open: {err}", full.len()
                )))?;
            let observed = lifecycle_canonical(&recovered);
            prop_assert!(
                prefixes.contains(&observed),
                "cutting to {} bytes recovered a state the writer never held:\n{}",
                at,
                observed
            );
            // A recovered journal is not a museum piece: it must be writable,
            // and the write must itself survive a reopen.
            let before = lifecycle_canonical(&recovered);
            drop(recovered);
            let again = reopen(&cut_path, &clock)?;
            prop_assert_eq!(
                lifecycle_canonical(&again),
                before,
                "replaying the same cut file twice gave two different studies"
            );
            drop(again);
            let _ = fs::remove_file(&cut_path);
            let _ = fs::remove_file(work.join(&format!("cut-{nth}.jsonl.lock")));
        }
    }

    /// **Invariant.** Changing one arbitrary byte of a journal — in the log or
    /// in the snapshot sidecar — makes replay either refuse with a **typed**
    /// error or produce a study that does not contradict itself. Never a panic,
    /// never a study whose own fields disagree.
    ///
    /// Truncation can only remove trailing bytes, so no amount of it produces
    /// the fault a bit-rotted disk, a partial `rsync`, or an editor that
    /// "helpfully" rewrote a line produces: a *complete* file whose content is
    /// wrong. `journal_recovery.rs` reaches a handful of those by hand, one
    /// mutation per test, each chosen by someone who already suspected it. This
    /// picks the offset and the byte at random, so it also lands in the places
    /// nobody nominated — a float's exponent, a sequence number's leading digit,
    /// a key's spelling, the sidecar's structure.
    ///
    /// # Why the accepting branch stops at *self-consistent*
    ///
    /// It would be nicer to demand that an accepted study equal the pristine
    /// one — corruption detected or nothing changed. That is not what the format
    /// promises and the property must not pretend otherwise: JSONL records carry
    /// no checksum, so a byte that turns `0.5` into `0.9` inside a value that
    /// stays type-valid and semantically legal is indistinguishable from a
    /// number the writer meant. A measurement taken while developing puts a
    /// number on how rare that is: of ~85 sampled single-byte changes to the
    /// **log**, 84 were refused outright with `Error::Storage` and exactly one
    /// was accepted with the study silently altered. The sequence chain, the
    /// strict record grammar and the semantic replay checks are doing almost all
    /// of the work; the residue is the format's documented trust model, not a
    /// defect this test can assert away.
    ///
    /// [`self_consistent`] is where "a study a reader would trust" is made
    /// checkable: contiguous numbering, the two read paths agreeing, objective
    /// arity matching the study's directions, and every parameter inside the
    /// distribution recorded alongside it.
    #[test]
    fn a_single_byte_change_anywhere_in_a_journal_is_a_typed_error_or_a_self_consistent_study(
        ops in sequence_strategy(),
        life_ops in life_sequence_strategy(),
        faults in prop::collection::vec((0u16..=u16::MAX, arbitrary::any::<u8>(), arbitrary::any::<bool>()), 1..=FAULTS_PER_CASE),
    ) {
        let dir = TempDir::new("corrupt");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        // Both languages (see [`MixedOp`]), so the byte under the mutation can
        // belong to an owner epoch, a heartbeat sequence, an outbox phase or a
        // finalization intent as readily as to a parameter value — and, in the
        // sidecar, to the durable ownership block a snapshot persists
        // *separately* from the trial record, which is the one place a single
        // byte can make two read paths disagree.
        let ops = interleave(ops, life_ops);

        let journal = JournalStorage::try_new_with_options(&path, options(&clock))?;
        let mut ctx = Ctx::default();
        let mut life_ctx = LifeCtx::default();
        seed(&journal, &mut ctx);
        for op in &ops {
            apply_mixed(&journal, &mut ctx, &mut life_ctx, op);
            if matches!(op, MixedOp::Crud(Op::Snapshot)) {
                journal.snapshot()?;
            }
            clock.advance(10);
        }
        let snapshot_path = journal.snapshot_path().to_path_buf();
        drop(journal);

        let log = fs::read(&path)?;
        let sidecar = fs::read(&snapshot_path).ok();

        let work = TempDir::new("corrupt-work");
        for (nth, (offset, byte, hit_sidecar)) in faults.iter().enumerate() {
            // The sidecar only exists when the generator emitted a `Snapshot`;
            // when it did not, the fault falls back to the log rather than
            // silently doing nothing.
            let sidecar_source = sidecar.as_ref().filter(|_| *hit_sidecar);
            let target_sidecar = sidecar_source.is_some();
            let source = sidecar_source.unwrap_or(&log);
            if source.is_empty() {
                continue;
            }
            let index = usize::from(*offset) * source.len() / (usize::from(u16::MAX) + 1);
            let mut corrupted = source.clone();
            // A byte replaced by itself is not a fault; nudge it so every case
            // is a real mutation.
            corrupted[index] = if corrupted[index] == *byte {
                byte.wrapping_add(1)
            } else {
                *byte
            };

            let case_log = work.join(&format!("case-{nth}.jsonl"));
            let case_snapshot = work.join(&format!("case-{nth}.jsonl.snapshot"));
            journal_support::copy_data(&path, &case_log);
            if target_sidecar {
                fs::write(&case_log, &log)?;
                fs::write(&case_snapshot, &corrupted)?;
            } else {
                fs::write(&case_log, &corrupted)?;
                if let Some(sidecar) = &sidecar {
                    fs::write(&case_snapshot, sidecar)?;
                }
            }

            match reopen(&case_log, &clock) {
                Err(error) => {
                    // Typed, and it says something. `Other` would mean a variant
                    // this file does not know about reached a caller who cannot
                    // match on it.
                    prop_assert_ne!(
                        label(&error),
                        "Other",
                        "corrupting byte {} produced an untyped error: {}",
                        index,
                        error
                    );
                    prop_assert!(!error.to_string().is_empty(), "a refusal must say why");
                    // A refusal must not eat the evidence. Replay *does* truncate
                    // a torn trailing record before appending, so "open, then
                    // rewrite the file" is a real code path here; if it ever ran
                    // on the failure branch, the operator whose journal was
                    // refused would find it altered by the very call that told
                    // them it was broken, and hand repair would be impossible.
                    let on_disk = if target_sidecar {
                        fs::read(&case_snapshot)?
                    } else {
                        fs::read(&case_log)?
                    };
                    prop_assert_eq!(
                        on_disk,
                        corrupted.clone(),
                        "a refused open rewrote the file it refused"
                    );
                }
                Ok(recovered) => {
                    if let Err(why) = self_consistent(&recovered) {
                        return Err(TestCaseError::fail(format!(
                            "corrupting byte {index} (sidecar={target_sidecar}) opened a study \
                             that contradicts itself: {why}"
                        )));
                    }
                    // And the damage is stable: reading it again gives the same
                    // study, rather than a second, different reading of the same
                    // broken bytes.
                    let first = canonical(&recovered);
                    drop(recovered);
                    if let Ok(second) = reopen(&case_log, &clock) {
                        prop_assert_eq!(
                            canonical(&second),
                            first,
                            "two replays of the same corrupted file disagreed"
                        );
                    }
                }
            }
            let _ = fs::remove_file(&case_log);
            let _ = fs::remove_file(&case_snapshot);
            let _ = fs::remove_file(work.join(&format!("case-{nth}.jsonl.lock")));
        }
    }
}

// =========================================================================
// the lifecycle language
// =========================================================================

/// Cases for the lifecycle-equivalence property.
///
/// A case costs what an [`EQUIVALENCE_CASES`] case costs plus the mid-history
/// reopens its sequence asks for, and it runs every op twice — once per
/// backend. All four properties together measure at ~7.5 s.
///
/// Higher than the other three because the surface needs a *chain* before it
/// says anything: an outbox record exists only after a reserve, a claim and a
/// terminal-with-intent have all landed on the same trial, and the phase
/// ladder, the effect-key idempotency and the external acknowledgement all sit
/// behind that record. At 32 cases the whole outbox half of the property was
/// reached about a dozen times; the tally on [`life_op_strategy`] is what this
/// count buys.
const LIFECYCLE_CASES: u32 = 96;

/// One generated lifecycle call.
///
/// Kept separate from [`Op`] rather than folded into it, for two reasons. The
/// smaller one is that [`op_strategy`]'s weights are pinned by a measurement
/// and by a checked-in regression seed, and any change to that strategy
/// silently repoints the seed at a different sequence. The larger one is that
/// the two languages barely mix: a lifecycle-managed trial refuses raw CRUD by
/// design, so an interleaved sequence would spend most of its ops being
/// rejected on the `managed` marker rather than exercising either surface.
///
/// The bound that leaves is worth stating: the two fault properties above
/// generate their journals from [`op_strategy`], so the lifecycle record kinds
/// — reserve, claim, renew, fence, stale-failure, terminal, outbox — are
/// covered here against *replay* but are not yet covered against *truncation
/// and corruption*. Extending the fault properties to a second generator is the
/// natural next step and is not done here.
///
/// Unlike [`Op`], this language deliberately generates rejections as well as
/// acceptances. Fencing is the whole point of the surface: a token that should
/// be refused and is not is the failure mode, and it is only observable if
/// forged tokens are generated. `skew` selects between the live token and three
/// forgeries — a bumped epoch, a stale epoch, and a foreign worker.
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
    /// Drop the handle and replay the file. The model is untouched, which is
    /// the claim: a reopen must be invisible in the state it reconstructs.
    Reopen,
}

/// The op mix.
///
/// The weights and the two skewed booleans were tuned against a tally of every
/// op's outcome, printed once during development and then deleted, exactly as
/// [`op_strategy`]'s were. At these weights it reads, over one run of the
/// property:
///
/// - **`Claim`** — 264 accepted against 308 `LeaseLost`, so the single-owner
///   rule is exercised from both sides rather than one;
/// - **the fences** — 612 `LeaseLost` refusals across `renew`, `fenced_mutate`
///   and `terminal`, against 80 + 46 + 80 accepted, which is the ratio the
///   forged-token generation is there to produce;
/// - **`Terminal`** — 66 reaching `terminal_with_intent`, i.e. 66 outbox
///   records for the outbox ops to work on;
/// - **the outbox** — 28 phase advances (`Sampler`, `Scheduler` and `Resume`
///   all reached) against 62 skip conflicts, 26 effect acknowledgements, and 8
///   replacements created with 2 idempotent replays — the effect key doing its
///   job as the idempotency key;
/// - **`fail_stale`** — 26 race wins against 200 losses, the conditional
///   holding in both directions.
///
/// The bound that leaves: the ladder's last two phases (`Effects`, `Done`) need
/// a five-op chain *after* an outbox exists and are reached rarely. The
/// deterministic walk in the conformance suite covers them; this property
/// covers the interleavings around them.
///
/// Two of the numbers are not obvious and neither is decoration.
///
/// `paused` is skewed hard towards `false` because a uniform coin sent half of
/// every claim at [`ClaimTarget::Paused`], and a trial is only paused if a
/// `Fenced`/`Pause` happened to land on it first — so half the claims were
/// spent on a target that almost never existed. The paused arm is the
/// epoch-advancing reclaim and has to stay reachable, which is why it is skewed
/// rather than dropped.
///
/// `intent` is skewed towards `true` because [`Self::terminal_with_intent`] is
/// the *only* way an outbox record comes into existence, and every one of
/// `AdvanceOutbox`, `CompleteEffect` and `CreateReplacement` is a no-op without
/// one. At a uniform coin the whole outbox surface — the phase ladder, the
/// effect-key idempotency, the external acknowledgement — was reached a handful
/// of times in the entire property.
fn life_op_strategy() -> impl Strategy<Value = LifeOp> {
    prop_oneof![
        4 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(study, budget)| LifeOp::Reserve { study, budget }),
        1 => arbitrary::any::<u8>().prop_map(|trial| LifeOp::Abandon { trial }),
        5 => (arbitrary::any::<u8>(), arbitrary::any::<u8>(), prop::bool::weighted(0.2), arbitrary::any::<bool>(), arbitrary::any::<bool>())
            .prop_map(|(trial, worker, paused, params, state)| LifeOp::Claim {
                trial,
                worker,
                paused,
                params,
                state,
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
        1 => Just(LifeOp::Reopen),
    ]
}

fn life_sequence_strategy() -> impl Strategy<Value = Vec<LifeOp>> {
    prop::collection::vec(life_op_strategy(), 12..48)
}

/// The generated indices resolved against what a lifecycle prefix created.
///
/// Both backends run the same sequence and derive identities the same way, so
/// the two contexts stay in lockstep; keeping them separate (rather than
/// sharing one) is what makes a divergence in *identity* visible as a
/// divergence in outcome rather than silently steering both backends to the
/// same trial.
#[derive(Default)]
struct LifeCtx {
    trials: Vec<TrialId>,
    tokens: Vec<TrialOwnerToken>,
    outboxes: Vec<OutboxKey>,
}

/// How many studies [`seed`] puts on disk before the first generated op.
const SEEDED_STUDIES: u64 = 2;

/// How far back a generated index may reach.
///
/// A uniform pick over everything a prefix ever created looks fair and starves
/// the property: a trial is claimable once and a token is live until its trial
/// terminates, so as the history grows, a uniform pick lands on a spent one
/// almost every time. Measured over the same sequences, uniform gave 64
/// accepted claims against 132 refusals and reached `terminal_with_intent` four
/// times in the whole property — leaving the outbox ladder, the replacement
/// idempotency key and the effect acknowledgements essentially untested, since
/// every one of them needs an outbox record to exist first.
///
/// Reaching only into the last few keeps the accepted path fed without
/// weakening the rejected one: `skew` decides whether a token is forged, and it
/// is generated independently of which token is picked.
const RECENT: usize = 3;

/// The index `raw` selects, counting back from the newest — see [`RECENT`].
fn recent(len: usize, raw: u8) -> usize {
    let window = len.min(RECENT);
    len - 1 - (usize::from(raw) % window)
}

impl LifeCtx {
    fn trial(&self, raw: u8) -> Option<TrialId> {
        (!self.trials.is_empty()).then(|| self.trials[recent(self.trials.len(), raw)])
    }

    /// The token at `raw`, forged according to `skew`.
    ///
    /// Two of the four cases return the live token so the accepted path stays
    /// well fed; the other two are the fences.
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
}

/// A lifecycle parameter write, always inside its own distribution.
fn life_param(param: u8, raw: u8) -> ParamWrite {
    param_entry(param, raw)
}

fn life_blob(tag: &str, version: u8) -> StateBlob {
    StateBlob::new(tag, u32::from(version), serde_json::json!({ "v": version }))
}

fn generated_fenced_mutation(mutation: u8, raw: u8, trial: TrialId) -> FencedMutation {
    // One arm per `FencedMutation` variant: each is its own record kind.
    match mutation % 6 {
        0 => FencedMutation::WriteParams(vec![life_param(raw, mutation)]),
        1 => FencedMutation::Report {
            step: u64::from(raw % 4),
            values: vec![f64::from(raw) / 8.0],
        },
        2 => FencedMutation::SetUserAttr {
            key: ATTR_KEYS[usize::from(raw) % ATTR_KEYS.len()].to_owned(),
            value: serde_json::json!({ "raw": raw }),
        },
        3 => FencedMutation::PutState {
            scope: Scope::Trial(trial),
            blob: life_blob("prop-life", raw % 3),
        },
        4 => FencedMutation::Pause,
        _ => FencedMutation::PauseWithState {
            sampler_state: Some(life_blob("prop-sampler", raw % 3)),
            scheduler_state: Some(life_blob("prop-scheduler", raw % 3)),
        },
    }
}

fn generated_terminal_outcome(outcome: u8) -> TerminalOutcome {
    match outcome % 3 {
        0 => TerminalOutcome::Complete(vec![f64::from(outcome) / 4.0]),
        1 => TerminalOutcome::Pruned(None),
        _ => TerminalOutcome::Failed("generated failure".to_owned()),
    }
}

fn apply_life(storage: &dyn Storage, ctx: &mut LifeCtx, op: &LifeOp) -> Outcome {
    match *op {
        // The journal honours a reopen; the model cannot and must not need to.
        LifeOp::Reopen => Outcome::Skipped,
        LifeOp::Reserve { study, budget } => {
            with_lifecycle(storage, |life| apply_reserve(life, ctx, study, budget))
        }
        LifeOp::Abandon { trial } => {
            with_lifecycle(storage, |life| apply_abandon(life, ctx, trial))
        }
        LifeOp::Claim {
            trial,
            worker,
            paused,
            params,
            state,
        } => with_lifecycle(storage, |life| {
            apply_claim(life, ctx, trial, worker, paused, params, state)
        }),
        LifeOp::Renew { token, skew } => {
            with_lifecycle(storage, |life| apply_renew(life, ctx, token, skew))
        }
        LifeOp::Fenced {
            token,
            skew,
            mutation,
            raw,
        } => with_lifecycle(storage, |life| {
            apply_fenced(life, ctx, token, skew, mutation, raw)
        }),
        LifeOp::Terminal {
            token,
            skew,
            outcome,
            intent,
        } => with_lifecycle(storage, |life| {
            apply_terminal(life, ctx, token, skew, outcome, intent)
        }),
        LifeOp::FailStale { trial, forge } => {
            with_lifecycle(storage, |life| apply_fail_stale(life, ctx, trial, forge))
        }
        LifeOp::AdvanceOutbox { key, jump, effects } => with_lifecycle(storage, |life| {
            apply_advance_outbox(life, ctx, key, jump, effects)
        }),
        LifeOp::CompleteEffect { key, effect } => with_lifecycle(storage, |life| {
            apply_complete_effect(life, ctx, key, effect)
        }),
        LifeOp::CreateReplacement { key, effect } => with_lifecycle(storage, |life| {
            apply_create_replacement(life, ctx, key, effect)
        }),
        LifeOp::FinalizedState { trial, version } => with_lifecycle(storage, |life| {
            apply_finalized_state(life, ctx, trial, version)
        }),
    }
}

fn with_lifecycle(
    storage: &dyn Storage,
    apply: impl FnOnce(&dyn TrialLifecycleStorage) -> Outcome,
) -> Outcome {
    let Some(life) = storage.trial_lifecycle() else {
        return Outcome::Err("Unsupported");
    };
    apply(life)
}

fn apply_reserve(
    life: &dyn TrialLifecycleStorage,
    ctx: &mut LifeCtx,
    study: u8,
    budget: u8,
) -> Outcome {
    // Both seeded studies, so a generated `Complete` meets a
    // single-objective study and a two-objective one alike: the arity
    // check on a terminal outcome is a rejection both backends have to
    // agree on, and it is only reachable if reservations land on both.
    let study = StudyId::new(u64::from(study) % SEEDED_STUDIES);
    // A `None` budget always creates; a small one exercises `Exhausted`,
    // which is a durable-record decision and therefore a replay concern.
    let max = (!budget.is_multiple_of(3)).then(|| u64::from(budget % 9));
    let result = life.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, max));
    if let Ok(ReservationOutcome::Created(reservation)) = &result {
        ctx.trials.push(reservation.trial_id());
    }
    rendered(result)
}

fn apply_abandon(life: &dyn TrialLifecycleStorage, ctx: &mut LifeCtx, raw_trial: u8) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    rendered(life.abandon(AbandonRequest::new(
        TrialReservation::new(trial),
        "generated abandon",
    )))
}

fn apply_renew(
    life: &dyn TrialLifecycleStorage,
    ctx: &LifeCtx,
    raw_token: u8,
    skew: u8,
) -> Outcome {
    let Some(token) = ctx.token(raw_token, skew) else {
        return Outcome::Skipped;
    };
    rendered(life.renew(RenewRequest::new(token, 2_000 + u64::from(skew))))
}

fn apply_fenced(
    life: &dyn TrialLifecycleStorage,
    ctx: &LifeCtx,
    raw_token: u8,
    skew: u8,
    mutation: u8,
    raw: u8,
) -> Outcome {
    let Some(token) = ctx.token(raw_token, skew) else {
        return Outcome::Skipped;
    };
    let mutation = generated_fenced_mutation(mutation, raw, token.trial_id());
    rendered(life.fenced_mutate(FencedMutationRequest::new(token, mutation)))
}

fn apply_fail_stale(
    life: &dyn TrialLifecycleStorage,
    ctx: &LifeCtx,
    raw_trial: u8,
    forge: bool,
) -> Outcome {
    let Some(trial) = ctx.trial(raw_trial) else {
        return Outcome::Skipped;
    };
    let Ok(observation) = life.observe(trial) else {
        return Outcome::Skipped;
    };
    // A forged observation is a lost race, which must commit nothing —
    // the other half of the conditional's contract.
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

fn apply_finalized_state(
    life: &dyn TrialLifecycleStorage,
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

fn apply_advance_outbox(
    life: &dyn TrialLifecycleStorage,
    ctx: &LifeCtx,
    raw_key: u8,
    jump: bool,
    effects: bool,
) -> Outcome {
    let Some(key) = ctx.outbox(raw_key) else {
        return Outcome::Skipped;
    };
    // The request names the phase being *committed*, so walking the
    // ladder means passing the record's own cursor. `jump` names a
    // later one instead, which must be the documented skip conflict.
    let phase = match life.get_outbox(key) {
        Ok(Some(record)) if !jump => record.phase,
        Ok(Some(record)) => record.phase.next().unwrap_or(OutboxPhase::Done),
        _ => OutboxPhase::Initial,
    };
    let mut request = OutboxAdvanceRequest::new(key, phase);
    if effects {
        // Id 7 rather than 0 or 1: reusing an id with a different
        // payload is a *different* rule (replay divergence), and mixing
        // the two would make this op's outcome depend on which fired.
        request
            .effects
            .push(OutboxEffectIntent::new_with_resume(7, key.trial_id()));
    }
    rendered(life.advance_outbox(request))
}

fn apply_complete_effect(
    life: &dyn TrialLifecycleStorage,
    ctx: &LifeCtx,
    raw_key: u8,
    effect: u8,
) -> Outcome {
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

fn apply_create_replacement(
    life: &dyn TrialLifecycleStorage,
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

fn apply_claim(
    life: &dyn TrialLifecycleStorage,
    ctx: &mut LifeCtx,
    trial: u8,
    worker: u8,
    paused: bool,
    params: bool,
    state: bool,
) -> Outcome {
    let Some(id) = ctx.trial(trial) else {
        return Outcome::Skipped;
    };
    let target = if paused {
        ClaimTarget::Paused(id)
    } else {
        ClaimTarget::Reservation(TrialReservation::new(id))
    };
    let mut request = ClaimRequest::new(target, WorkerId::new(u64::from(worker) % 4), 1_000);
    if params {
        request = request.with_params(vec![life_param(worker, trial)]);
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

fn apply_terminal(
    life: &dyn TrialLifecycleStorage,
    ctx: &mut LifeCtx,
    token_index: u8,
    skew: u8,
    outcome: u8,
    intent: bool,
) -> Outcome {
    let Some(token) = ctx.token(token_index, skew) else {
        return Outcome::Skipped;
    };
    let result = generated_terminal_outcome(outcome);
    let request = TerminalRequest::new(token, result);
    if !intent {
        return rendered(life.terminal(request));
    }
    // Both effect kinds, so the outbox ops below have something of each
    // to reach: a resume is acknowledged externally, a replacement is
    // executed through `create_replacement`.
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

/// Everything a reader can observe of a lifecycle study.
///
/// Deliberately **not** [`canonical`], which blanks `FrozenTrial::worker` before
/// comparing. That masking is sound for [`Op`] sequences — nothing in that
/// language can set an owner, so the field is always `None` — but a claim is
/// precisely a write to it, and comparing a lifecycle history through
/// `canonical` would drop the one field the surface exists to maintain. The
/// lease observation and the outbox listing are added for the same reason: they
/// are durable state with no route into the `sync` feed.
///
/// A pure function of the storage, with no [`LifeCtx`] to tell it which trials
/// exist — it takes them from the `sync` feed. That is what lets the fault
/// properties use it: the set of states a writer passed through has to be
/// rendered the same way as the state a *damaged* file recovers, and a damaged
/// file has no writer's context to hand.
fn lifecycle_canonical(storage: &dyn Storage) -> String {
    render_lifecycle(storage, true)
}

/// [`lifecycle_canonical`] without the per-trial reads.
///
/// The full render costs a `observe` and a `get_state` **per trial**, so using
/// it after every op makes the comparison `O(ops × trials)` and dominated the
/// property's wall clock (12.3 s of it). The digest keeps everything the `sync`
/// feed carries — which already includes `worker`, `state` and the heartbeat —
/// plus the one whole-storage outbox listing, and drops only the lease's
/// `epoch`/`heartbeat_seq` and the per-trial blobs.
///
/// Those two are not left unchecked. An epoch or heartbeat-sequence divergence
/// is returned *by value* from the very next `claim`, `renew` or `observe`, and
/// the outcome of every op is compared; and the full render still runs at every
/// mid-history reopen and at the end of every case, which is where a divergence
/// that never surfaced through a return value would be caught.
fn lifecycle_digest(storage: &dyn Storage) -> String {
    render_lifecycle(storage, false)
}

fn render_lifecycle(storage: &dyn Storage, deep: bool) -> String {
    let mut out = String::new();
    let life = storage.trial_lifecycle();
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        let Ok(cfg) = storage.study_config(study) else {
            continue;
        };
        let SyncPage {
            mut deltas, cursor, ..
        } = storage
            .sync(study, Cursor::BEGIN)
            .expect("sync of a study that has a config must succeed");
        deltas.sort_by_key(|delta| delta.trial.number.get());
        let _ = writeln!(out, "[{raw}] {cfg:?} cursor={cursor:?}");
        for delta in deltas {
            let trial = delta.trial.id;
            let _ = writeln!(out, "  seq={} {:?}", delta.seq, delta.trial);
            if !deep {
                continue;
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
    }
    if let Some(life) = life {
        let _ = writeln!(
            out,
            "  outbox = {:?}",
            life.list_outbox().map_err(|error| label(&error))
        );
    }
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        for scope in [Scope::Sampler(study), Scope::Scheduler(study)] {
            if let Ok(Some(blob)) = storage.get_state(&scope) {
                let _ = writeln!(out, "  {scope:?} = {blob:?}");
            }
        }
    }
    out
}

// =========================================================================
// the two languages, woven together for the fault properties
// =========================================================================

/// One op from either language.
///
/// The equivalence properties keep the two languages apart, because a
/// lifecycle-managed trial refuses raw CRUD and an interleaved *contract* test
/// would mostly be measuring that refusal. The **fault** properties want the
/// opposite: what they damage is a file, and a file that carries only one
/// record family leaves the other family's encodings untested. Weaving the two
/// also puts lifecycle records everywhere in the byte stream rather than in a
/// trailing block, so a sampled cut or a sampled byte lands inside a claim, a
/// fence or an outbox record as readily as inside a `create-trial`.
///
/// The two families act on disjoint trials — CRUD on the ones `create_trial`
/// made, lifecycle on the ones `reserve_and_create_if_budget` reserved — so
/// weaving them changes what is *on disk* without changing what either language
/// means.
#[derive(Debug, Clone)]
enum MixedOp {
    Crud(Op),
    Life(LifeOp),
}

/// Weaves the two generated sequences into one history, alternating.
///
/// `Op::Snapshot` survives (the corruption property needs a sidecar to damage);
/// `LifeOp::Reopen` does not, because it writes no record and the fault
/// properties own the journal handle themselves.
fn interleave(ops: Vec<Op>, life_ops: Vec<LifeOp>) -> Vec<MixedOp> {
    let mut out = Vec::with_capacity(ops.len() + life_ops.len());
    let mut crud = ops.into_iter();
    let mut life = life_ops
        .into_iter()
        .filter(|op| !matches!(op, LifeOp::Reopen));
    loop {
        let (next_crud, next_life) = (crud.next(), life.next());
        if next_crud.is_none() && next_life.is_none() {
            return out;
        }
        out.extend(next_crud.map(MixedOp::Crud));
        out.extend(next_life.map(MixedOp::Life));
    }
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(LIFECYCLE_CASES))]

    /// **Invariant.** The equivalence above, extended to the **lifecycle**
    /// surface: for any sequence of ownership operations, the journal returns
    /// what `MemStorage` returns, and a journal replayed from disk — at any
    /// point in the sequence, not only at its end — is the backend that
    /// performed them.
    ///
    /// This is the concurrency-critical half of the storage contract and it was
    /// the half no generated sequence reached. `property_storage.rs` runs its
    /// generator against `MemStorage` alone, so the journal's lifecycle records
    /// were never compared against a model; the sequences next door in this
    /// file never emit a lifecycle op at all. What covered leases, epochs,
    /// fences and the finalization outbox was the scripted conformance suite —
    /// one fixed history, which is the right shape for pinning a rule and the
    /// wrong shape for finding the interleaving nobody wrote down.
    ///
    /// The generated forgeries are what make the fencing rules observable:
    /// roughly half the tokens handed to `renew`, `fenced_mutate` and
    /// `terminal` carry a bumped epoch, a stale epoch or a foreign worker, and
    /// a backend that accepted one would diverge from the model that refused
    /// it. The same holds for the observation `fail_stale` compares: a forged
    /// one must lose the race and commit nothing, on both backends alike.
    #[test]
    fn a_journal_replays_the_lifecycle_history_the_memory_backend_performed(
        ops in life_sequence_strategy(),
    ) {
        let dir = TempDir::new("lifecycle");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        let model = MemStorage::new_with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
        let mut journal = JournalStorage::try_new_with_options(&path, options(&clock))?;

        let mut model_ctx = Ctx::default();
        let mut journal_ctx = Ctx::default();
        seed(&model, &mut model_ctx);
        seed(&journal, &mut journal_ctx);

        let mut model_life = LifeCtx::default();
        let mut journal_life = LifeCtx::default();

        for (index, op) in ops.iter().enumerate() {
            if matches!(op, LifeOp::Reopen) {
                drop(journal);
                journal = reopen(&path, &clock)?;
                prop_assert_eq!(
                    lifecycle_canonical(&journal),
                    lifecycle_canonical(&model),
                    "op {}: a journal reopened mid-history is not the state the writer held",
                    index
                );
                continue;
            }

            let expected = apply_life(&model, &mut model_life, op);
            let observed = apply_life(&journal, &mut journal_life, op);
            prop_assert_eq!(
                &expected,
                &observed,
                "op {} ({:?}) differed between the model and the journal",
                index,
                op
            );
            // A divergence in derived identity would otherwise steer the two
            // backends onto different trials from here on, turning one wrong
            // answer into a flood of unrelated ones.
            prop_assert_eq!(
                (model_life.trials.len(), model_life.tokens.len(), model_life.outboxes.len()),
                (journal_life.trials.len(), journal_life.tokens.len(), journal_life.outboxes.len()),
                "op {} left the two backends holding different identities",
                index
            );
            prop_assert_eq!(
                lifecycle_digest(&journal),
                lifecycle_digest(&model),
                "op {} ({:?}) left the journal in a different state from the model",
                index,
                op
            );
            clock.advance(10);
        }

        let in_memory = lifecycle_canonical(&model);
        drop(journal);
        let recovered = reopen(&path, &clock)?;
        prop_assert_eq!(
            lifecycle_canonical(&recovered),
            in_memory,
            "a lifecycle journal replayed from disk must be the study the model holds"
        );
    }
}
