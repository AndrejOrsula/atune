// Without the `system` feature the journal backend does not exist and this
// whole file compiles away; keep the empty crate documentation-clean.
#![allow(missing_docs)]
#![cfg(feature = "system")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a failing assertion is the point of a test"
)]
//! The journal as a **byte format read back from disk**.
//!
//! A journal file is externally shaped input in the only sense that matters: it
//! is bytes that outlive the process that wrote them, and the process that reads
//! them cannot assume anything about how the writer died, what a filesystem
//! flushed, or what a backup tool did to the file in between. The three
//! properties here treat it that way.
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

use atune_core::clock::{Clock, ManualClock};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    Cursor, Durability, JournalOptions, JournalStorage, MemStorage, Scope, StateBlob, Storage,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::TrialState;
use proptest::prelude::*;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// =========================================================================
// case counts
// =========================================================================

/// Cases for the model-equivalence property.
///
/// Every case writes a real file and reopens it, so a case costs real I/O
/// rather than the microseconds a `MemStorage` case costs. Measured at 1.7 s
/// for the property, i.e. ~35 ms per case, almost all of it filesystem work.
const EQUIVALENCE_CASES: u32 = 48;

/// Cases for the two fault properties.
///
/// Each case builds a journal **and then reopens it once per sampled fault**,
/// so the cost multiplier is `FAULT_CASES × FAULTS_PER_CASE` — 32 × up to 5 is
/// ~160 replays per property, measured at 1.3 s and 2.6 s. Coverage here is
/// bought with the *product*, not with the case count alone, which is why the
/// case count is the lower of the two numbers: five cuts of one journal explore
/// more of the fault space than one cut of five journals costs less to reach.
const FAULT_CASES: u32 = 32;

/// Sampled faults per generated journal — see [`FAULT_CASES`].
const FAULTS_PER_CASE: usize = 5;

// =========================================================================
// a self-cleaning temp directory
// =========================================================================

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "atune-property-journal-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn options(clock: &Arc<ManualClock>) -> JournalOptions {
    JournalOptions::new()
        .worker(WorkerId::new(0))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        // `Os` rather than the default `Record`, and it costs these properties
        // nothing. `Record` `fsync`s after every single record, which is what
        // makes "a call that returned is on the disk" true for a process that
        // may be `SIGKILL`ed at any instant — and no property here is killed at
        // any instant. Each one builds a journal, *drops the handle* (which
        // flushes), and only then reads or damages the bytes, so the file
        // content under test is byte-identical either way. Keeping `Record`
        // cost 20 s of `fsync` round trips across the file against 5.7 s
        // without, for no additional coverage; `journal_recovery.rs` keeps
        // `Record`, where the real `kill -9` makes the difference observable.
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
fn param_entry(param: u8, raw: u8) -> (String, Distribution, ParamValue) {
    let index = usize::from(param) % PARAMS.len();
    let unit = f64::from(raw) / 255.0;
    let (dist, value) = match index {
        0 => (
            Distribution::float(0.0, 1.0).unwrap(),
            ParamValue::F64(unit),
        ),
        1 => (
            Distribution::float_log(1e-6, 1e-1).unwrap(),
            ParamValue::F64(1e-6 * 10f64.powi(i32::from(raw % 6))),
        ),
        2 => (
            Distribution::int(1, 128).unwrap(),
            ParamValue::I64(i64::from(1 + raw % 128)),
        ),
        _ => (
            Distribution::cat_labels(["adam", "sgd", "rmsprop"]).unwrap(),
            ParamValue::Cat(u32::from(raw % 3)),
        ),
    };
    (PARAMS[index].to_owned(), dist, value)
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        1 => any::<bool>().prop_map(|multi| Op::CreateStudy { multi }),
        5 => any::<u8>().prop_map(|study| Op::CreateTrial { study }),
        8 => (any::<u8>(), any::<u8>()).prop_map(|(trial, choice)| Op::Advance { trial, choice }),
        6 => (any::<u8>(), any::<u8>(), any::<u8>())
            .prop_map(|(trial, param, raw)| Op::WriteParams { trial, param, raw }),
        4 => (any::<u8>(), 0u8..4, any::<u8>())
            .prop_map(|(trial, step, raw)| Op::Report { trial, step, raw }),
        3 => (any::<u8>(), any::<u8>()).prop_map(|(trial, raw)| Op::SetValues { trial, raw }),
        2 => any::<u8>().prop_map(|trial| Op::SetError { trial }),
        2 => (any::<u8>(), any::<u16>()).prop_map(|(trial, at)| Op::Heartbeat { trial, at }),
        3 => (any::<u8>(), 0u8..4, 0u8..3)
            .prop_map(|(trial, scope, version)| Op::PutState { trial, scope, version }),
        2 => (any::<u8>(), 0u8..3).prop_map(|(study, key)| Op::StudyUserAttr { study, key }),
        2 => (any::<u8>(), 0u8..3).prop_map(|(trial, key)| Op::TrialUserAttr { trial, key }),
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
        _ => "Other",
    }
}

fn outcome<T>(result: Result<T, Error>, ok: impl FnOnce(T) -> Outcome) -> Outcome {
    match result {
        Ok(value) => ok(value),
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

#[allow(
    clippy::too_many_lines,
    reason = "one arm per generated operation; splitting the dispatch would hide \
              the language it implements"
)]
fn apply(storage: &dyn Storage, ctx: &mut Ctx, op: &Op) -> Outcome {
    match *op {
        // The journal honours this; the model cannot and must not need to.
        Op::Snapshot => Outcome::Skipped,
        Op::CreateStudy { multi } => {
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
        Op::CreateTrial { study } => {
            let Some(study) = ctx.study(study) else {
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
        Op::Advance { trial, choice } => {
            let Some(trial) = ctx.trial(trial) else {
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
        Op::WriteParams { trial, param, raw } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            outcome(
                storage.write_params(trial, &[param_entry(param, raw)]),
                |()| Outcome::Unit,
            )
        }
        Op::Report { trial, step, raw } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            // Non-finite reports are stored verbatim by contract, and their
            // journal encoding is a *string* rather than a JSON number — a
            // separate code path in the format, so it belongs in the bytes a
            // fault can land in.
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
        Op::SetValues { trial, raw } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            // The arity must match the owning study's directions, so it is read
            // back rather than generated: a wrong-arity rejection writes no
            // record, and records are what this file is about.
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
        Op::SetError { trial } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            outcome(storage.set_error(trial, "generated failure"), |()| {
                Outcome::Unit
            })
        }
        Op::Heartbeat { trial, at } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            outcome(storage.heartbeat(trial, u64::from(at)), |()| Outcome::Unit)
        }
        Op::PutState {
            trial,
            scope,
            version,
        } => {
            let Some(trial_id) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            let Ok(study) = storage.get_trial(trial_id).map(|frozen| frozen.study) else {
                return Outcome::Skipped;
            };
            // All four scope kinds: replay validates each one's owner
            // separately, so each is its own encoding to corrupt.
            let scope = match scope {
                0 => Scope::Trial(trial_id),
                1 => Scope::Study(study),
                2 => Scope::Sampler(study),
                _ => Scope::Named(study, "prop-blob".to_owned()),
            };
            let blob = StateBlob::new(
                "prop",
                u32::from(version),
                serde_json::json!({"v": version}),
            );
            outcome(storage.put_state(scope, blob), |()| Outcome::Unit)
        }
        Op::StudyUserAttr { study, key } => {
            let Some(study) = ctx.study(study) else {
                return Outcome::Skipped;
            };
            let key = ATTR_KEYS[usize::from(key) % ATTR_KEYS.len()];
            outcome(
                storage.set_study_user_attr(study, key, serde_json::json!({ "k": key })),
                |()| Outcome::Unit,
            )
        }
        Op::TrialUserAttr { trial, key } => {
            let Some(trial) = ctx.trial(trial) else {
                return Outcome::Skipped;
            };
            let key = ATTR_KEYS[usize::from(key) % ATTR_KEYS.len()];
            outcome(
                storage.set_trial_user_attr(trial, key, serde_json::json!([key, 1])),
                |()| Outcome::Unit,
            )
        }
    }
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
/// reference backends **do not agree on it** and this property is not the place
/// to decide which is right. `JournalStorage` stamps it — the appending worker
/// on `create_trial`, and again on every transition into `Running`
/// ("ownership moves with the transition") — while `MemStorage` never writes
/// the field at all, and `FrozenTrial::worker`'s own documentation still says
/// it is "**Reserved, and `None` on every trial the current implementation produces**". Comparing it
/// would make this property fail on the very first generated `create_trial` for
/// a reason that has nothing to do with replay fidelity, which is what it is
/// here to measure. The divergence itself is reported separately; it is a
/// `Storage`-contract question (a backend-independent field that two backends
/// fill differently), not a journal-format one.
///
/// [`FrozenTrial::worker`]: atune_core::trial::FrozenTrial::worker
fn canonical(storage: &dyn Storage) -> String {
    let mut out = String::new();
    for raw in 0..MAX_STUDIES {
        let study = StudyId::new(raw);
        let Ok(cfg) = storage.study_config(study) else {
            continue;
        };
        let (mut deltas, _) = storage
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
        let (deltas, _) = storage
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
            let trial = &delta.trial;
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
            // A trial's objective arity is the study's direction count. Replay
            // validates this explicitly, so a study that opens must honour it.
            if let Some(values) = &trial.values
                && values.len() != cfg.directions().len()
            {
                return Err(format!(
                    "trial {} has {} values for a {}-objective study",
                    trial.id.get(),
                    values.len(),
                    cfg.directions().len()
                ));
            }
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
        }
    }
    Ok(())
}

/// Opens a journal read-write, then drops it — the reopen path a reader takes.
fn reopen(path: &Path, clock: &Arc<ManualClock>) -> Result<JournalStorage, Error> {
    JournalStorage::with_options(path, options(clock))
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

        let model = MemStorage::with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
        let journal = JournalStorage::with_options(&path, options(&clock))?;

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
                    format!("{:?}", recovered.get_state(scope.clone())?),
                    format!("{:?}", model.get_state(scope.clone())?),
                    "state blob at {:?} did not survive replay",
                    scope
                );
            }
        }
        for &trial in &model_ctx.trials {
            prop_assert_eq!(
                format!("{:?}", recovered.get_state(Scope::Trial(trial))?),
                format!("{:?}", model.get_state(Scope::Trial(trial))?),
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
    #[test]
    fn cutting_a_generated_journal_at_any_offset_recovers_a_state_the_writer_actually_held(
        ops in sequence_strategy(),
        cuts in prop::collection::vec(0u16..=u16::MAX, 1..=FAULTS_PER_CASE),
    ) {
        let dir = TempDir::new("truncate");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        // A snapshot sidecar would let a cut log recover a state *longer* than
        // the surviving records, which is correct but is a different claim; the
        // sweep this complements also runs snapshot-free.
        let ops: Vec<Op> = ops.into_iter().filter(|op| !matches!(op, Op::Snapshot)).collect();

        let journal = JournalStorage::with_options(&path, options(&clock))?;
        let mut ctx = Ctx::default();
        // Every state the writer passed through, starting from the empty one a
        // header-only file recovers — the seeding writes records too, and a cut
        // can land inside them.
        let mut prefixes = vec![canonical(&journal)];
        seed_with(&journal, &mut ctx, |storage| prefixes.push(canonical(storage)));
        for op in &ops {
            apply(&journal, &mut ctx, op);
            prefixes.push(canonical(&journal));
            clock.advance(10);
        }
        drop(journal);

        let full = std::fs::read(&path)?;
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
            std::fs::write(&cut_path, &full[..at])?;

            let recovered = reopen(&cut_path, &clock)
                .map_err(|err| TestCaseError::fail(format!(
                    "a journal cut to {at} of {} bytes must still open: {err}", full.len()
                )))?;
            let observed = canonical(&recovered);
            prop_assert!(
                prefixes.contains(&observed),
                "cutting to {} bytes recovered a state the writer never held:\n{}",
                at,
                observed
            );
            // A recovered journal is not a museum piece: it must be writable,
            // and the write must itself survive a reopen.
            let before = canonical(&recovered);
            drop(recovered);
            let again = reopen(&cut_path, &clock)?;
            prop_assert_eq!(
                canonical(&again),
                before,
                "replaying the same cut file twice gave two different studies"
            );
            drop(again);
            let _ = std::fs::remove_file(&cut_path);
            let _ = std::fs::remove_file(work.join(&format!("cut-{nth}.jsonl.lock")));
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
        faults in prop::collection::vec((0u16..=u16::MAX, any::<u8>(), any::<bool>()), 1..=FAULTS_PER_CASE),
    ) {
        let dir = TempDir::new("corrupt");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));

        let journal = JournalStorage::with_options(&path, options(&clock))?;
        let mut ctx = Ctx::default();
        seed(&journal, &mut ctx);
        for op in &ops {
            apply(&journal, &mut ctx, op);
            if matches!(op, Op::Snapshot) {
                journal.snapshot()?;
            }
            clock.advance(10);
        }
        let snapshot_path = journal.snapshot_path().to_path_buf();
        drop(journal);

        let log = std::fs::read(&path)?;
        let sidecar = std::fs::read(&snapshot_path).ok();

        let work = TempDir::new("corrupt-work");
        for (nth, (offset, byte, hit_sidecar)) in faults.iter().enumerate() {
            // The sidecar only exists when the generator emitted a `Snapshot`;
            // when it did not, the fault falls back to the log rather than
            // silently doing nothing.
            let target_sidecar = *hit_sidecar && sidecar.is_some();
            let source = if target_sidecar {
                sidecar.as_ref().unwrap()
            } else {
                &log
            };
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
            if target_sidecar {
                std::fs::write(&case_log, &log)?;
                std::fs::write(&case_snapshot, &corrupted)?;
            } else {
                std::fs::write(&case_log, &corrupted)?;
                if let Some(sidecar) = &sidecar {
                    std::fs::write(&case_snapshot, sidecar)?;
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
                        std::fs::read(&case_snapshot)?
                    } else {
                        std::fs::read(&case_log)?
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
            let _ = std::fs::remove_file(&case_log);
            let _ = std::fs::remove_file(&case_snapshot);
            let _ = std::fs::remove_file(work.join(&format!("case-{nth}.jsonl.lock")));
        }
    }
}
