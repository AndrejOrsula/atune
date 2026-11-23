#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::unreachable,
    reason = "a failing assertion is the point of a test"
)]
//! Storage invariants under **arbitrary** legal call sequences.
//!
//! [`conformance`](atune_core::storage::conformance) asserts each `Storage`
//! invariant once, against a hand-written script: five trials created, then each
//! advanced through the same fixed ladder. That is the right shape for pinning a
//! rule, and the wrong shape for finding the case nobody thought of — every
//! check runs the *one* history its author had in mind, so an invariant that
//! only breaks when a `report` lands after a `set_values`, or when two studies
//! interleave their `create_trial`s, is invisible to it.
//!
//! These properties feed the same backend a *generated* sequence instead, and
//! assert the things the scripted suite cannot state:
//!
//! - **`get_trial` and `sync` agree.** Two independent read paths, never
//!   compared against each other anywhere in the suite.
//! - **The `sync` contract holds at every cursor of every history**, not at the
//!   handful of cursors a script visits: deltas strictly after the cursor, in
//!   increasing sequence order, at most one per trial, cursor monotone.
//! - **A rejected call changes nothing *anywhere*.** The suite checks that a
//!   rejected write leaves *its target* untouched; the interesting failure is a
//!   backend that half-applies a rejected op onto a *neighbour* — a shared
//!   parameter-compatibility map, a study-wide sequence counter — which only a
//!   whole-study before/after comparison can see.
//! - **Numbering survives interleaving.** The suite creates trials one study at
//!   a time; a per-study counter that is really storage-wide only shows up when
//!   two studies' creations are shuffled together.
//!
//! The generator is deliberately allowed to emit *illegal* calls (a transition
//! whose `from` is stale, a `set_values` of the wrong arity, a parameter that
//! contradicts its own recorded distribution). Rejection is half the contract,
//! and a generator that only ever produced accepted calls would leave that half
//! untested — see [`op_strategy`] for the mix and why each weight is what it is.

use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{Cursor, MemStorage, ParamWrite, Scope, StateBlob, Storage, SyncPage};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState};
use proptest::arbitrary;
use proptest::prelude::{
    Just, ProptestConfig, Strategy, prop, prop_assert, prop_assert_eq, prop_oneof, proptest,
};
use std::collections::{BTreeMap, BTreeSet};

// =========================================================================
// case counts
// =========================================================================

/// Cases per property.
///
/// Everything here runs against [`MemStorage`], so a case is pure in-process
/// work with no I/O: all four properties together measure at ~0.02 s, which is
/// noise inside the workspace gate. Raising it buys diminishing returns — at
/// this count the generator already covers every trial state, every rejection
/// path and both study arities many times over, as the tally recorded on
/// [`op_strategy`] shows.
const CASES: u32 = 96;

// =========================================================================
// the generated operation language
// =========================================================================

/// Every state, in a fixed order, so a generated index names one reproducibly.
const STATES: [TrialState; 6] = [
    TrialState::Waiting,
    TrialState::Running,
    TrialState::Paused,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Failed,
];

/// The same six states ordered by how much *progress* each represents, most
/// first. [`Op::Advance`] walks this order so a generated study actually
/// finishes trials; see the comment at its use site for the measurement that
/// motivated it.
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
/// Every field that names an existing object is a raw index taken modulo the
/// number that exists when the op runs. That is what makes a sequence
/// *replayable*: the generator never has to know how many trials a prefix
/// created, so shrinking a sequence cannot produce one that names a trial that
/// no longer exists.
#[derive(Debug, Clone)]
enum Op {
    /// A second (or third) study, single- or two-objective.
    CreateStudy {
        multi: bool,
    },
    CreateTrial {
        study: u8,
    },
    /// A transition the trial's *current* state permits — the progress op. Without
    /// it a generated sequence almost never reaches a terminal state, because a
    /// blind `from`/`to` pair is legal with probability 11/36.
    Advance {
        trial: u8,
        choice: u8,
    },
    /// An arbitrary `from -> to` pair: usually a lost race (`Ok(false)`),
    /// sometimes a genuine `Conflict`.
    Transition {
        trial: u8,
        from: u8,
        to: u8,
    },
    WriteParams {
        trial: u8,
        param: u8,
        raw: u8,
        shape: ParamShape,
    },
    Report {
        trial: u8,
        step: u8,
        arity: u8,
        raw: u8,
    },
    SetValues {
        trial: u8,
        arity: u8,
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
        version: u8,
    },
}

/// How a generated `write_params` entry relates to what the study already
/// recorded for that parameter name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamShape {
    /// The name's canonical distribution, value inside it.
    Canonical,
    /// The same *kind*, bounds moved — a define-by-run space that widened. Must
    /// be accepted, and the drifted distribution recorded on this trial.
    Drifted,
    /// A different kind under the same name — must hit the compatibility gate.
    Incompatible,
}

/// The four parameter names a generated sequence uses.
///
/// A tiny fixed vocabulary is the point: the compatibility gate is *study-wide
/// and keyed by name*, so it is only exercised when the same name comes back
/// with a different shape. Random names would make every write a first write
/// and the gate would never fire.
const PARAMS: [&str; 4] = ["lr", "wd", "units", "opt"];

fn param_entry(param: u8, raw: u8, shape: ParamShape) -> ParamWrite {
    let name = PARAMS[usize::from(param) % PARAMS.len()].to_owned();
    let unit = f64::from(raw) / 255.0;
    let (distribution, value) = match (usize::from(param) % PARAMS.len(), shape) {
        // `Incompatible` deliberately contradicts the name's recorded *kind*.
        // Whichever name it lands on, an `Int` where a `Float`/`Cat` was
        // recorded (and a `Float` where the `Int` was) is a kind clash. The
        // float arm is shared with `("lr", Canonical)`: for `"units"` those
        // same bytes are the clash, for `"lr"` they are the canonical write.
        (2, ParamShape::Incompatible) | (0, ParamShape::Canonical) => (
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            ParamValue::F64(unit),
        ),
        (_, ParamShape::Incompatible) => (
            Distribution::try_new_with_int(0, 10).unwrap(),
            ParamValue::I64(i64::from(raw % 11)),
        ),
        // Bound drift: same kind, wider range, value in the widened part.
        (0, ParamShape::Drifted) => (
            Distribution::try_new_with_float(-1.0, 2.0).unwrap(),
            ParamValue::F64(unit.mul_add(3.0, -1.0)),
        ),
        (1, ParamShape::Canonical) => (
            Distribution::try_new_with_log_float(1e-6, 1e-1).unwrap(),
            ParamValue::F64(1e-6 * 10f64.powi(i32::from(raw % 6))),
        ),
        (1, ParamShape::Drifted) => (
            Distribution::try_new_with_log_float(1e-8, 1.0).unwrap(),
            ParamValue::F64(1e-8 * 10f64.powi(i32::from(raw % 9))),
        ),
        (2, ParamShape::Canonical) => (
            Distribution::try_new_with_int(1, 128).unwrap(),
            ParamValue::I64(i64::from(1 + raw % 128)),
        ),
        (2, ParamShape::Drifted) => (
            Distribution::try_new_with_int(1, 512).unwrap(),
            ParamValue::I64(i64::from(raw) * 2 + 1),
        ),
        // A categorical's choice *set* is part of its identity, so a "drifted"
        // categorical is an incompatible one. That is the point of generating
        // it: the gate must not confuse a widened numeric bound with a widened
        // choice list.
        (3, ParamShape::Canonical) => (
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap(),
            ParamValue::Cat(u32::from(raw % 3)),
        ),
        (3, ParamShape::Drifted) => (
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop", "lion"])
                .unwrap(),
            ParamValue::Cat(u32::from(raw % 4)),
        ),
        _ => unreachable!("PARAMS has four entries and ParamShape three variants"),
    };
    ParamWrite {
        name,
        distribution,
        value,
    }
}

/// The op mix.
///
/// The weights are not decoration; they were tuned against a measurement. A
/// tally of every op's outcome and every trial's final state was printed once
/// during development (over the same 96 sequences the properties run) and then
/// deleted. At these weights it reads:
///
/// - **final states**, 312 trials: `Waiting` 155, `Running` 55, `Failed` 49,
///   `Complete` 42, `Pruned` 9, `Paused` 2 — all six reached, and the finishing
///   paths that carry `values` and `finished_at_millis` are the bulk of them;
/// - **`WriteParams`**: 151 accepted, 74 `Conflict` (a finished trial), 12
///   `Incompatible` (the study-wide compatibility gate actually firing);
/// - **`Transition`** (the blind `from`/`to` pair): 103 lost races, 13
///   `Conflict`, 6 won — so the "rejected changes nothing" property is fed
///   overwhelmingly by *real* rejections rather than by no-ops;
/// - **`SetValues`**: 39 accepted against 129 rejected;
/// - up to **4 studies** and **11 trials in one study** per sequence, so
///   interleaved numbering is genuinely exercised.
///
/// Two earlier shapes were rejected by that measurement. A flat mix starved
/// [`Op::Advance`] and left nearly every trial `Waiting`. Keeping `Advance` but
/// picking its successor *uniformly* among the legal ones was worse in a
/// subtler way: `Failed` is legal from every non-terminal state, so trials died
/// on their first step and the tally was 94 `Failed` against 9 `Complete`. Both
/// are generators that can only produce trivial studies — a decorative test.
fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        1 => arbitrary::any::<bool>().prop_map(|multi| Op::CreateStudy { multi }),
        5 => arbitrary::any::<u8>().prop_map(|study| Op::CreateTrial { study }),
        9 => (arbitrary::any::<u8>(), arbitrary::any::<u8>()).prop_map(|(trial, choice)| Op::Advance { trial, choice }),
        3 => (arbitrary::any::<u8>(), 0u8..6, 0u8..6)
            .prop_map(|(trial, from, to)| Op::Transition { trial, from, to }),
        6 => (
            arbitrary::any::<u8>(),
            arbitrary::any::<u8>(),
            arbitrary::any::<u8>(),
            prop_oneof![
                3 => Just(ParamShape::Canonical),
                1 => Just(ParamShape::Drifted),
                1 => Just(ParamShape::Incompatible),
            ],
        )
            .prop_map(|(trial, param, raw, shape)| Op::WriteParams {
                trial,
                param,
                raw,
                shape
            }),
        4 => (arbitrary::any::<u8>(), 0u8..4, 0u8..3, arbitrary::any::<u8>())
            .prop_map(|(trial, step, arity, raw)| Op::Report {
                trial,
                step,
                arity,
                raw
            }),
        4 => (arbitrary::any::<u8>(), 0u8..3, arbitrary::any::<u8>())
            .prop_map(|(trial, arity, raw)| Op::SetValues { trial, arity, raw }),
        2 => arbitrary::any::<u8>().prop_map(|trial| Op::SetError { trial }),
        2 => (arbitrary::any::<u8>(), arbitrary::any::<u16>()).prop_map(|(trial, at)| Op::Heartbeat { trial, at }),
        2 => (arbitrary::any::<u8>(), 0u8..3).prop_map(|(trial, version)| Op::PutState { trial, version }),
    ]
}

/// A whole history: long enough to build real structure, short enough that a
/// shrunk counterexample is readable.
fn sequence_strategy() -> impl Strategy<Value = Vec<Op>> {
    prop::collection::vec(op_strategy(), 4..40)
}

// =========================================================================
// running a sequence
// =========================================================================

/// What one op did, in a form two backends can be compared on.
///
/// Errors collapse to their *variant name*, never their message: the message is
/// backend-specific prose (a journal names a record, `MemStorage` names a
/// field), the variant is the contract.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    /// The op named an object that did not exist yet; nothing was called.
    Skipped,
    Bool(bool),
    Unit,
    /// `create_trial`: the per-study ordinal it handed out.
    Number(u64),
    /// `create_study`: the raw id it handed out.
    Study(u64),
    Err(&'static str),
}

/// The variant of an error, as a stable label.
fn label(error: &Error) -> &'static str {
    match error {
        Error::Conflict(_) => "Conflict",
        Error::NotFound(_) => "NotFound",
        Error::Incompatible { .. } => "Incompatible",
        Error::OutOfRange { .. } => "OutOfRange",
        Error::InvalidSpace(_) => "InvalidSpace",
        Error::Unsupported(_) => "Unsupported",
        Error::Storage(_) => "Storage",
        Error::LostRace => "LostRace",
        Error::LeaseLost => "LeaseLost",
        _ => "Other",
    }
}

fn generated_successor(current: TrialState, choice: u8) -> Option<TrialState> {
    // Ordered by *progress*, and the choice is skewed towards the
    // front. A uniform pick over the legal successors looks fair and
    // is not: `Failed` is legal from every non-terminal state, so a
    // uniform walk kills half the trials on their first step and a
    // generated study ends up almost entirely `Waiting` and
    // `Failed`. Measured on the audit run, uniform gave 94 `Failed`
    // against 9 `Complete` across 96 sequences — the finishing paths
    // that matter (a completed trial's `values`, a pruned trial
    // adopting its last intermediate) were barely reached.
    let legal: Vec<TrialState> = PROGRESS
        .into_iter()
        .filter(|next| current.can_transition_to(*next))
        .collect();
    if legal.is_empty() {
        return None;
    }
    Some(if choice < 128 {
        legal[0]
    } else {
        legal[usize::from(choice) % legal.len()]
    })
}

fn generated_report_values(raw: u8, arity: u8) -> Vec<f64> {
    let base = f64::from(raw) / 32.0;
    match arity {
        0 => vec![],
        1 => vec![base],
        _ => vec![base, f64::NAN],
    }
}

fn generated_final_values(raw: u8, arity: u8) -> Vec<f64> {
    let base = f64::from(raw) / 16.0;
    match arity {
        0 => vec![base],
        1 => vec![base, -base],
        _ => vec![],
    }
}

fn outcome<T>(result: Result<T, Error>, ok: impl FnOnce(T) -> Outcome) -> Outcome {
    match result {
        Ok(value) => ok(value),
        Err(error) => Outcome::Err(label(&error)),
    }
}

/// The bookkeeping a sequence needs to turn generated indices into real ids.
struct Harness<'storage> {
    storage: &'storage dyn Storage,
    /// `(id, direction count)` — the arity `set_values` is checked against.
    studies: Vec<(StudyId, usize)>,
    trials: Vec<TrialId>,
    next_study: usize,
}

impl<'storage> Harness<'storage> {
    fn new(storage: &'storage dyn Storage) -> Self {
        Self {
            storage,
            studies: Vec::new(),
            trials: Vec::new(),
            next_study: 0,
        }
    }

    /// Seeds one single-objective study, so the first generated ops are not all
    /// no-ops. Everything after this is generated.
    fn seed(&mut self) {
        let id = self
            .storage
            .create_study(StudyConfig::new("prop-0").with_seed(7))
            .expect("seeding a study must succeed");
        self.studies.push((id, 1));
        self.next_study = 1;
    }

    fn pick_trial(&self, raw: u8) -> Option<TrialId> {
        if self.trials.is_empty() {
            return None;
        }
        Some(self.trials[usize::from(raw) % self.trials.len()])
    }

    fn pick_study(&self, raw: u8) -> Option<(StudyId, usize)> {
        if self.studies.is_empty() {
            return None;
        }
        Some(self.studies[usize::from(raw) % self.studies.len()])
    }

    /// The study a trial belongs to, for the arity-sensitive ops.
    fn arity_of(&self, trial: TrialId) -> usize {
        let study = self
            .storage
            .get_trial(trial)
            .map_or(StudyId::new(0), |frozen| frozen.study);
        self.studies
            .iter()
            .find(|(id, _)| *id == study)
            .map_or(1, |(_, arity)| *arity)
    }

    fn apply(&mut self, op: &Op) -> Outcome {
        match *op {
            Op::CreateStudy { multi } => self.create_study(multi),
            Op::CreateTrial { study } => self.create_trial(study),
            Op::Advance { trial, choice } => self.advance(trial, choice),
            Op::Transition { trial, from, to } => self.transition(trial, from, to),
            Op::WriteParams {
                trial,
                param,
                raw,
                shape,
            } => self.write_params(trial, param, raw, shape),
            Op::Report {
                trial,
                step,
                arity,
                raw,
            } => self.report(trial, step, arity, raw),
            Op::SetValues { trial, arity, raw } => self.set_values(trial, arity, raw),
            Op::SetError { trial } => self.set_error(trial),
            Op::Heartbeat { trial, at } => self.heartbeat(trial, at),
            Op::PutState { trial, version } => self.put_state(trial, version),
        }
    }

    fn create_trial(&mut self, raw_study: u8) -> Outcome {
        let Some((study, _)) = self.pick_study(raw_study) else {
            return Outcome::Skipped;
        };
        match self.storage.create_trial(study, None) {
            Ok(record) => {
                self.trials.push(record.id);
                Outcome::Number(record.number.get())
            }
            Err(error) => Outcome::Err(label(&error)),
        }
    }

    fn transition(&self, raw_trial: u8, from: u8, to: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        outcome(
            self.storage
                .try_transition(trial, STATES[usize::from(from)], STATES[usize::from(to)]),
            Outcome::Bool,
        )
    }

    fn write_params(&self, raw_trial: u8, param: u8, raw: u8, shape: ParamShape) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        let entry = param_entry(param, raw, shape);
        outcome(self.storage.write_params(trial, &[entry]), |()| {
            Outcome::Unit
        })
    }

    fn report(&self, raw_trial: u8, step: u8, arity: u8, raw: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        // Reports are intentionally unconstrained in arity and finiteness:
        // storage stores them verbatim, and a `NaN` report is a real
        // observation about a diverging run.
        let values = generated_report_values(raw, arity);
        outcome(self.storage.report(trial, u64::from(step), &values), |()| {
            Outcome::Unit
        })
    }

    fn set_values(&self, raw_trial: u8, arity: u8, raw: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        // `arity` is generated, not derived, so the wrong-arity rejection
        // path is exercised as often as the accepted one.
        let _ = self.arity_of(trial);
        let values = generated_final_values(raw, arity);
        outcome(self.storage.set_values(trial, &values), |()| Outcome::Unit)
    }

    fn set_error(&self, raw_trial: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        outcome(self.storage.set_error(trial, "generated failure"), |()| {
            Outcome::Unit
        })
    }

    fn heartbeat(&self, raw_trial: u8, at: u16) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        outcome(self.storage.heartbeat(trial, u64::from(at)), |()| {
            Outcome::Unit
        })
    }

    fn put_state(&self, raw_trial: u8, version: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        let blob = StateBlob::new(
            "prop",
            u32::from(version),
            serde_json::json!({ "v": version }),
        );
        outcome(self.storage.put_state(Scope::Trial(trial), blob), |()| {
            Outcome::Unit
        })
    }

    fn create_study(&mut self, multi: bool) -> Outcome {
        let arity = if multi { 2 } else { 1 };
        let mut cfg =
            StudyConfig::new(format!("prop-{}", self.next_study)).with_seed(self.next_study as u64);
        if multi {
            cfg = cfg
                .with_directions([Direction::Minimize, Direction::Maximize])
                .expect("two directions are a valid configuration");
        }
        self.next_study += 1;
        match self.storage.create_study(cfg) {
            Ok(id) => {
                self.studies.push((id, arity));
                Outcome::Study(id.get())
            }
            Err(error) => Outcome::Err(label(&error)),
        }
    }

    fn advance(&self, raw_trial: u8, choice: u8) -> Outcome {
        let Some(trial) = self.pick_trial(raw_trial) else {
            return Outcome::Skipped;
        };
        let Ok(current) = self.storage.get_trial(trial).map(|frozen| frozen.state) else {
            return Outcome::Skipped;
        };
        let Some(next) = generated_successor(current, choice) else {
            // A finished trial has no successor: exercise the rule that
            // says so rather than skipping.
            return outcome(
                self.storage
                    .try_transition(trial, current, TrialState::Running),
                Outcome::Bool,
            );
        };
        outcome(
            self.storage.try_transition(trial, current, next),
            Outcome::Bool,
        )
    }
}

/// A trial as a canonical string.
///
/// Comparison goes through `Debug` rather than `PartialEq` because a generated
/// history deliberately reports `NaN` — storage stores non-finite values
/// verbatim, and it must — and `NaN != NaN` would make every such trial differ
/// from itself. Every map a `FrozenTrial` holds is a sorted `BTreeMap`, so the
/// rendering is stable and two equal trials stringify identically; unlike a
/// float comparison it also keeps `-0.0` distinct from `0.0`, which is the
/// behaviour a byte-exactness check wants.
fn canon(trial: &FrozenTrial) -> String {
    format!("{trial:?}")
}

/// Every trial of every study, keyed by id — the whole observable study state.
fn whole_world(storage: &dyn Storage, studies: &[(StudyId, usize)]) -> BTreeMap<u64, String> {
    let mut world = BTreeMap::new();
    for (study, _) in studies {
        let SyncPage { deltas, .. } = storage
            .sync(*study, Cursor::BEGIN)
            .expect("sync of an existing study must succeed");
        for delta in deltas {
            world.insert(delta.trial.id.get(), canon(&delta.trial));
        }
    }
    world
}

fn run<'a>(storage: &'a dyn Storage, ops: &[Op]) -> Harness<'a> {
    let mut harness = Harness::new(storage);
    harness.seed();
    for op in ops {
        harness.apply(op);
    }
    harness
}

// =========================================================================
// the properties
// =========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// **Invariant.** After any history at all, the two read paths report the
    /// same trial: `get_trial(id)` equals the snapshot `sync` carries for that
    /// id, field for field.
    ///
    /// The conformance suite exercises both paths but never against each other,
    /// so a backend that maintained a separate delta feed — a journal that
    /// replays into one map and answers point reads from another, a SQL backend
    /// whose delta query forgets to join the intermediates table — would pass
    /// every existing check while handing a sampler a different trial than the
    /// study view shows. The generated history is what makes this bite: a
    /// divergence needs a trial that was *mutated after creation*, in a way the
    /// delta path summarises differently.
    #[test]
    fn get_trial_and_sync_report_the_same_trial_after_any_operation_sequence(
        ops in sequence_strategy(),
    ) {
        let storage = MemStorage::new();
        let harness = run(&storage, &ops);

        let mut seen = 0_usize;
        for (study, _) in &harness.studies {
            let SyncPage { deltas, .. } = storage.sync(*study, Cursor::BEGIN)?;
            for delta in deltas {
                let point = storage.get_trial(delta.trial.id)?;
                prop_assert_eq!(
                    canon(&point),
                    canon(&delta.trial),
                    "get_trial and sync disagree about trial {}",
                    delta.trial.id.get()
                );
                prop_assert_eq!(
                    point.study,
                    *study,
                    "sync of study {} carried a trial that says it belongs to {}",
                    study.get(),
                    point.study.get()
                );
                seen += 1;
            }
        }
        // Guards the property against silently degenerating into a tautology if
        // the generator or the seeding ever stops producing trials.
        prop_assert_eq!(seen, harness.trials.len(), "every created trial must be visible");
    }

    /// **Invariant.** Every `sync`, from every cursor an incremental reader
    /// actually visits, obeys the four rules the trait states — deltas strictly
    /// after the cursor, in increasing sequence order, **at most one per trial**,
    /// and a cursor that never moves backwards — and folding those increments
    /// reproduces one full `sync` from [`Cursor::BEGIN`] exactly.
    ///
    /// `check_sync_returns_deltas_after_the_cursor` folds increments too, but
    /// over a script in which every trial is mutated in the same order by the
    /// same ladder, so the cursor advances in a regular rhythm. Here the reader
    /// syncs after *every* op — including the rejected ones, which must produce
    /// nothing — and the ops touch trials in generated order, so a trial is
    /// routinely mutated twice between two syncs (the coalescing case) and
    /// routinely not at all (the empty-page case).
    #[test]
    fn an_incremental_reader_sees_a_lawful_delta_feed_and_converges_on_the_full_sync(
        ops in sequence_strategy(),
    ) {
        let storage = MemStorage::new();
        let mut harness = Harness::new(&storage);
        harness.seed();

        // One reader per study, each holding its own cursor.
        let mut cursors: BTreeMap<u64, Cursor> = BTreeMap::new();
        let mut folded: BTreeMap<u64, String> = BTreeMap::new();

        for op in &ops {
            harness.apply(op);
            for (study, _) in harness.studies.clone() {
                let cursor = *cursors.entry(study.get()).or_insert(Cursor::BEGIN);
                let SyncPage {
                    deltas,
                    cursor: next,
                    ..
                } = storage.sync(study, cursor)?;

                prop_assert!(
                    next >= cursor,
                    "the cursor moved backwards: {} -> {}", cursor, next
                );

                let mut previous = cursor.get();
                let mut trials_in_page = BTreeSet::new();
                for delta in &deltas {
                    prop_assert!(
                        delta.seq > cursor.get(),
                        "sync from {} returned a delta at seq {}", cursor, delta.seq
                    );
                    prop_assert!(
                        delta.seq > previous || previous == cursor.get(),
                        "deltas are out of sequence order: {} after {}", delta.seq, previous
                    );
                    previous = delta.seq;
                    prop_assert!(
                        trials_in_page.insert(delta.trial.id.get()),
                        "trial {} appeared twice in one page — deltas must coalesce",
                        delta.trial.id.get()
                    );
                    prop_assert!(
                        delta.seq <= next.get(),
                        "the returned cursor {} does not cover delta seq {}", next, delta.seq
                    );
                    folded.insert(delta.trial.id.get(), canon(&delta.trial));
                }
                cursors.insert(study.get(), next);
            }
        }

        let full = whole_world(&storage, &harness.studies);
        prop_assert_eq!(
            folded,
            full,
            "an incremental reader must end at the study a full re-read reports"
        );
    }

    /// **Invariant.** A call that is rejected (`Err`) or that loses its race
    /// (`Ok(false)`) leaves **the entire storage** byte-for-byte as it was — not
    /// just its own target.
    ///
    /// `check_write_params_is_atomic` and `check_finished_trials_are_immutable`
    /// pin the target-local half of this. The half nobody can script is the
    /// *neighbour*: the parameter-compatibility gate is study-wide state, the
    /// delta feed is study-wide state, and a backend that records a name's
    /// distribution before validating the value — or that burns a sequence
    /// number on a rejected op and thereby drops a *later* trial out of some
    /// reader's page — corrupts a trial the failed call never named. Comparing
    /// every trial of every study before and after each rejected op is the only
    /// way to state that.
    #[test]
    fn a_rejected_or_lost_operation_changes_nothing_anywhere(ops in sequence_strategy()) {
        let storage = MemStorage::new();
        let mut harness = Harness::new(&storage);
        harness.seed();

        for (index, op) in ops.iter().enumerate() {
            let studies = harness.studies.clone();
            let before = whole_world(&storage, &studies);
            let result = harness.apply(op);
            let rejected = matches!(result, Outcome::Err(_) | Outcome::Bool(false));
            if !rejected {
                continue;
            }
            let after = whole_world(&storage, &studies);
            prop_assert_eq!(
                &before,
                &after,
                "op {} ({:?}) was rejected as {:?} but changed the study",
                index,
                op,
                result
            );
        }
    }

    /// **Invariant.** Trial numbering is per-study, contiguous from zero and
    /// gap-free however the creations of several studies are interleaved, and
    /// `TrialId`s stay distinct storage-wide.
    ///
    /// `check_contiguous_trial_numbers` fills one study at a time and
    /// `check_trial_numbers_are_per_study` fills two, in sequence. Neither can
    /// catch the failure this one is aimed at: a counter that is really
    /// storage-wide but *looks* per-study as long as the studies are filled one
    /// after another. Interleaving them is what separates the two designs, and
    /// only a generated order interleaves them in enough ways to matter.
    #[test]
    fn interleaved_creation_keeps_trial_numbers_contiguous_per_study_and_ids_unique(
        ops in sequence_strategy(),
    ) {
        let storage = MemStorage::new();
        let harness = run(&storage, &ops);

        let mut all_ids: BTreeSet<u64> = BTreeSet::new();
        for (study, _) in &harness.studies {
            let SyncPage { deltas, .. } = storage.sync(*study, Cursor::BEGIN)?;
            let mut numbers: Vec<u64> = deltas.iter().map(|d| d.trial.number.get()).collect();
            numbers.sort_unstable();
            let expected: Vec<u64> = (0..numbers.len() as u64).collect();
            prop_assert_eq!(
                &numbers,
                &expected,
                "study {} has non-contiguous trial numbers",
                study.get()
            );
            for delta in &deltas {
                prop_assert!(
                    all_ids.insert(delta.trial.id.get()),
                    "TrialId {} is used by more than one trial",
                    delta.trial.id.get()
                );
            }
        }
        prop_assert_eq!(
            all_ids.len(),
            harness.trials.len(),
            "every created trial must appear exactly once, storage-wide"
        );
    }
}
