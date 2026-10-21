//! Studies: configuration, budgets, the read snapshot, and the loop.
//!
//! A study is a search space, a direction (or several), a seed, a budget and
//! the trials evaluated so far. This module owns both halves:
//!
//! - the *data*: the [`StudyConfig`] a study is created from, its [`Budget`],
//!   the raw [`StudyView`] samplers and schedulers see, and the hydrated
//!   [`StudySnapshot`] observers use;
//! - the *driving*: [`Study`], the handle that binds storage, sampler,
//!   scheduler and clock together and turns them into ask/tell and
//!   [`optimize`](Study::optimize).
//!
//! # One sync per decision point
//!
//! A handle keeps its view and advances it through a [`Cursor`]. `Study::view`
//! calls storage sync once from that cursor and folds in the returned deltas.
//! `ask` has this sync on its fresh-trial path; stop, budget, resume, and
//! replacement paths can return before it. The decision points are `ask` and
//! each terminal `tell`.
//!
//! Other reads ride beside the sync, each only when its feature is in use: a
//! full snapshot per `ask` when the study has a target, each newly reporting
//! trial's `atune.lineage` record, once, under a fidelity budget, and constraint
//! state for newly synced completed and pruned trials when the sampler reads
//! constraints. Resumes, replacements and forks also read the trial records and
//! checkpoints they start from.

pub(crate) mod finalization;
pub(crate) mod runtime;
pub(crate) mod space_policy;

mod estimate;
mod handle;
mod ledger;
mod lineage;
mod locator;
mod observer;
mod reader;
#[cfg(feature = "system")]
mod renewer;
mod snapshot;
mod stop;
mod view;

#[cfg(test)]
mod loop_tests;

pub use estimate::{
    ESTIMATE_BLOB_KIND, ESTIMATE_BLOB_VERSION, EstimateRecord, EstimateSource, Evaluation,
    TrialEstimates,
};
pub use handle::{FinalReport, ReevalEntry, RetryPolicy, RetryRecord, Study, StudyBuilder};
pub use ledger::{EvaluationStage, LedgerEntry, LedgerEvaluation, ResourceLedger};
pub use lineage::{
    ForkOrigin, LINEAGE_BLOB_KIND, LINEAGE_BLOB_VERSION, LineageEntry, RECIPE_SCHEMA,
    RECIPE_VERSION, Recipe, RecipeEvent, RecipeSegment, Restart, fork_lineage,
};
pub use locator::StudyLocator;
pub use observer::{StudyEvent, StudyObserver, TracingObserver};
pub use reader::StudyReader;
pub use snapshot::StudySnapshot;
pub use stop::StopHandle;
pub use view::{IncumbentPoint, StudyView};

// The identity data types live beside the storage capability, but are
// re-exported here because adapters meet them through `StudyLocator`.
pub use crate::storage::{StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary};

// Re-exported for convenience: a cursor is a storage concept, but almost every
// caller meets it through a `StudyView`.
pub use crate::storage::Cursor;

use crate::error::{Error, Result};
use crate::scheduler::ScriptedSchedulerCapability;
use crate::seed_protocol::{Aggregate, MAX_FAN_WIDTH, SeedProtocol};
use crate::space::SpaceSchema;
use serde::{Deserialize, Serialize};

/// Which way is better for one objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Direction {
    /// Smaller is better.
    Minimize,
    /// Larger is better.
    Maximize,
}

impl Direction {
    /// The stable lowercase spelling: `"minimize"` or `"maximize"`.
    ///
    /// Storage text columns, the Python API, and the CLI reports all use this
    /// spelling, so it is written out here rather than derived from `Debug`:
    /// a change to an unrelated derive must not be able to rewrite it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }

    /// `true` if `candidate` is strictly better than `incumbent`.
    ///
    /// NaN is never better than anything, and nothing is better than NaN —
    /// a NaN objective cannot silently win a comparison.
    #[must_use]
    pub fn is_better(self, candidate: f64, incumbent: f64) -> bool {
        if candidate.is_nan() || incumbent.is_nan() {
            return false;
        }
        match self {
            Self::Minimize => candidate < incumbent,
            Self::Maximize => candidate > incumbent,
        }
    }

    /// The value that any real objective beats.
    #[must_use]
    pub const fn worst_value(self) -> f64 {
        match self {
            Self::Minimize => f64::INFINITY,
            Self::Maximize => f64::NEG_INFINITY,
        }
    }
}

/// Writes [`as_str`](Direction::as_str).
impl core::fmt::Display for Direction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.pad(self.as_str())
    }
}

/// What the `step` of an intermediate report counts.
///
/// Declaring the unit is what makes multi-fidelity scheduling explicit instead
/// of "whatever `step` meant to the caller" ([report intermediate
/// values](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)):
/// a budget of 1e6 *steps* and a budget of 1e6 *episodes* are wildly different
/// runs, and a scheduler that rations fidelity has to know which it is.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResourceUnit {
    /// Environment steps — the RL default.
    #[default]
    Steps,
    /// Completed episodes.
    Episodes,
    /// Milliseconds of wall time.
    Walltime,
    /// A caller-defined unit (`"epochs"`, `"samples"`, …).
    Custom(String),
}

impl ResourceUnit {
    /// A short label, for logs and reports.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Steps => "steps",
            Self::Episodes => "episodes",
            Self::Walltime => "walltime_ms",
            Self::Custom(name) => name,
        }
    }
}

/// What a study is allowed to spend.
///
/// Every field is optional; `None` means unbounded. Budgets are enforced at
/// ask time and exposed to objectives through
/// [`TrialCtx::budget`](crate::objective::TrialCtx::budget), because an RL run
/// legitimately needs to know how many environment steps it may use ([the
/// budget](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// Maximum number of trials to create.
    pub max_trials: Option<u64>,
    /// Cooperative maximum total fidelity, in the study's [`ResourceUnit`],
    /// summed over durable trial reports.
    ///
    /// The gate is evaluated from a storage snapshot before new work starts.
    /// Already-running trials may therefore carry the durable total past this
    /// value when multiple handles execute concurrently. Use it as a stop
    /// signal, not as an atomic cross-process reservation.
    ///
    /// The overshoot is bounded, not unknown. Admission stops the instant the
    /// durable total reaches the limit, so everything above it is work that was
    /// already in flight: with at most `P` trials in flight at once, across all
    /// handles and each handle's
    /// [`parallelism`](crate::study::StudyBuilder::parallelism) workers, and a
    /// per-trial charge of at most `F` units, the total can exceed the limit by
    /// at most `P * F`. A handle running one trial at a time, alone, therefore
    /// overshoots by at most the one trial that crossed the line.
    ///
    /// A hard atomic reservation was considered and deliberately not built: it
    /// would need an owning cross-process protocol to reserve and settle units
    /// before every evaluation, and this budget stops a search rather than
    /// metering a paid resource, so the bound above is what the contract owes.
    pub max_fidelity_units: Option<u64>,
    /// Wall-clock deadline, in the study clock's milliseconds. Compared
    /// against a [`Clock`](crate::clock::Clock); never read from the OS here.
    pub deadline_millis: Option<u64>,
}

impl Budget {
    /// An unbounded budget.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_trials: None,
            max_fidelity_units: None,
            deadline_millis: None,
        }
    }

    /// A budget of `max_trials` trials.
    #[must_use]
    pub const fn trials(max_trials: u64) -> Self {
        Self {
            max_trials: Some(max_trials),
            ..Self::unbounded()
        }
    }

    /// Sets the cooperative fidelity budget.
    ///
    /// This is an ask-time stop signal based on durable reports, not an atomic
    /// reservation. Concurrent in-flight trials can overshoot it.
    #[must_use]
    pub const fn with_fidelity_units(mut self, units: u64) -> Self {
        self.max_fidelity_units = Some(units);
        self
    }

    /// Sets the deadline, in the study clock's milliseconds.
    #[must_use]
    pub const fn with_deadline_millis(mut self, millis: u64) -> Self {
        self.deadline_millis = Some(millis);
        self
    }

    /// `true` if nothing is limited.
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        self.max_trials.is_none()
            && self.max_fidelity_units.is_none()
            && self.deadline_millis.is_none()
    }

    /// `true` if the budget is exhausted at `(trials, fidelity_units, now)`.
    ///
    /// `now_millis` comes from the study's [`Clock`](crate::clock::Clock).
    #[must_use]
    pub fn is_exhausted(&self, trials: u64, fidelity_units: u64, now_millis: u64) -> bool {
        self.max_trials.is_some_and(|limit| trials >= limit)
            || self
                .max_fidelity_units
                .is_some_and(|limit| fidelity_units >= limit)
            || self.deadline_millis.is_some_and(|at| now_millis >= at)
    }
}

/// Everything a study is created from.
///
/// The seed is part of the configuration, not of the runtime: reproducing a
/// study means reading this back from storage and running again.
///
/// ```
/// use atune_core::study::{Direction, StudyConfig};
///
/// let cfg = StudyConfig::new("ppo-cartpole")
///     .with_seed(42)
///     .with_directions([Direction::Maximize])
///     .unwrap();
///
/// assert_eq!(cfg.seed(), 42);
/// assert!(!cfg.is_multi_objective());
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StudyConfigRepr", into = "StudyConfigRepr")]
pub struct StudyConfig {
    name: String,
    directions: Vec<Direction>,
    seed: u64,
    space: Option<SpaceSchema>,
    resource_unit: ResourceUnit,
    metric_names: Option<Vec<String>>,
    seed_protocol: SeedProtocol,
    /// The scheduler capability recorded when a `StudyBuilder` creates this
    /// study. `None` is intentionally ambiguous and is rejected by the
    /// scripted CLI, which keeps legacy/direct-storage studies fail-closed.
    scheduler_capability: Option<ScriptedSchedulerCapability>,
}

impl StudyConfig {
    /// A single-objective, minimizing study with seed `0` and no declared
    /// space.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            directions: vec![Direction::Minimize],
            seed: 0,
            space: None,
            resource_unit: ResourceUnit::default(),
            metric_names: None,
            seed_protocol: SeedProtocol::new(),
            scheduler_capability: None,
        }
    }

    /// Sets the objective directions.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the list is empty — a study without a
    /// direction cannot rank anything.
    pub fn with_directions<I>(mut self, directions: I) -> Result<Self>
    where
        I: IntoIterator<Item = Direction>,
    {
        self.directions = directions.into_iter().collect();
        self.validate()?;
        Ok(self)
    }

    /// Sets the study seed — the root of every derived seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Attaches a statically declared search space.
    ///
    /// When a space is attached, the relative (joint) space is exact rather
    /// than inferred from history ([two ways to write a
    /// space](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)).
    #[must_use]
    pub fn with_space(mut self, space: SpaceSchema) -> Self {
        self.space = Some(space);
        self
    }

    /// Declares what intermediate `step` values count.
    #[must_use]
    pub fn with_resource_unit(mut self, unit: ResourceUnit) -> Self {
        self.resource_unit = unit;
        self
    }

    /// Attaches the multi-seed [`SeedProtocol`].
    ///
    /// The protocol is a **persisted property of the study**, exactly like the
    /// seed and the directions: a study created with a fan (or a tune/test seed
    /// split) records it here, so a later resume — even a plain one that passes
    /// no seed flags — evaluates its trials under the *same* protocol rather than
    /// silently reverting to single-seed draws and mixing two objective
    /// semantics in one study ([multi-seed
    /// protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)). The default
    /// is [`SeedProtocol::new`] (single-seed, no fan), which serializes to
    /// nothing and leaves a non-RL study's on-disk form unchanged.
    #[must_use]
    pub const fn with_seed_protocol(mut self, protocol: SeedProtocol) -> Self {
        self.seed_protocol = protocol;
        self
    }

    /// Names the objectives, for reports and dashboards.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the number of names does not match the
    /// number of directions.
    pub fn with_metric_names<I, S>(mut self, names: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.metric_names = Some(names.into_iter().map(Into::into).collect());
        self.validate()?;
        Ok(self)
    }

    /// The study's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The objective directions; at least one.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        &self.directions
    }

    /// The study seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// The statically declared search space, if there is one.
    #[must_use]
    pub const fn space(&self) -> Option<&SpaceSchema> {
        self.space.as_ref()
    }

    /// What intermediate `step` values count.
    #[must_use]
    pub const fn resource_unit(&self) -> &ResourceUnit {
        &self.resource_unit
    }

    /// The multi-seed protocol the study evaluates its trials under.
    ///
    /// The single source of truth for the protocol: a study built with
    /// [`StudyBuilder::seed_protocol`](crate::study::StudyBuilder::seed_protocol)
    /// carries it here, storage persists it verbatim as part of this config, and
    /// a resumed study reads it back from here rather than from the resuming
    /// caller. The default is [`SeedProtocol::new`] (single-seed, no fan).
    #[must_use]
    pub const fn seed_protocol(&self) -> SeedProtocol {
        self.seed_protocol
    }

    /// The exact scheduler capability recorded at study creation, if any.
    ///
    /// `None` means the study predates this marker or was written directly to
    /// storage without a [`StudyBuilder`]. It is
    /// intentionally not interpreted as the no-op scheduler by consumers.
    #[must_use]
    pub const fn scheduler_capability(&self) -> Option<ScriptedSchedulerCapability> {
        self.scheduler_capability
    }

    /// The objective names, if they were declared.
    #[must_use]
    pub fn metric_names(&self) -> Option<&[String]> {
        self.metric_names.as_deref()
    }

    /// `true` if the study has more than one objective.
    #[must_use]
    pub fn is_multi_objective(&self) -> bool {
        self.directions.len() > 1
    }

    /// Checks the configuration's invariants.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there is no direction, if the metric names do
    /// not match the directions one for one, or if the seed protocol's
    /// [`MeanMinusStd`](Aggregate::MeanMinusStd) risk-aversion λ is not finite
    /// (`with_aggregate` is an unvalidated `const fn`, so a `NaN`/`±inf` λ can
    /// reach here — it is never meaningful data and, left unchecked, serializes
    /// to JSON `null`, breaking the remote round-trip; every backend rejects it
    /// identically).
    pub fn validate(&self) -> Result<()> {
        if self.directions.is_empty() {
            return Err(Error::InvalidSpace(
                "a study needs at least one direction".into(),
            ));
        }
        if let Some(names) = &self.metric_names
            && names.len() != self.directions.len()
        {
            return Err(Error::InvalidSpace(format!(
                "{} metric names for {} directions",
                names.len(),
                self.directions.len()
            )));
        }
        if let Aggregate::MeanMinusStd(lambda) = self.seed_protocol.aggregate()
            && !lambda.is_finite()
        {
            return Err(Error::InvalidSpace(format!(
                "the MeanMinusStd risk-aversion λ must be finite, got {lambda}"
            )));
        }
        for (label, width) in [
            ("tune_seeds", self.seed_protocol.tune_seeds()),
            ("test_seeds", self.seed_protocol.test_seeds()),
        ] {
            if width > MAX_FAN_WIDTH {
                return Err(Error::InvalidSpace(format!(
                    "{label} = {width} exceeds the {MAX_FAN_WIDTH} fan-width cap; beyond it the \
                     tune and test seed streams stop being disjoint"
                )));
            }
        }
        Ok(())
    }

    /// Records the capability reported by the scheduler that will run this study.
    ///
    /// [`StudyBuilder::create`] applies this automatically. Callers that first
    /// persist a configuration through [`StudyCatalog`]
    /// must apply the result of [`Scheduler::scripted_capability`](crate::scheduler::Scheduler::scripted_capability)
    /// before the atomic catalog insertion, so later scripted clients can fail
    /// closed instead of guessing which scheduler created the study.
    #[must_use]
    pub const fn with_scheduler_capability(
        mut self,
        capability: ScriptedSchedulerCapability,
    ) -> Self {
        self.scheduler_capability = Some(capability);
        self
    }
}

/// Serialization mirror of [`StudyConfig`], so that deserialization runs the
/// same validation as the builder.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StudyConfigRepr {
    name: String,
    directions: Vec<Direction>,
    seed: u64,
    space: Option<SpaceSchema>,
    resource_unit: ResourceUnit,
    metric_names: Option<Vec<String>>,
    /// The multi-seed protocol.
    ///
    /// `#[serde(default)]` so a journal written before this field existed (v1,
    /// and any v2 record written for a fan-free study) deserializes to the
    /// single-seed default — exactly the fan-free behaviour, so old studies are
    /// unaffected. `skip_serializing_if` so the default serializes to *nothing*:
    /// a study that never sets a protocol is written byte-for-byte as before,
    /// keeping the on-disk goldens unchanged.
    #[serde(default, skip_serializing_if = "SeedProtocol::is_single_seed_default")]
    seed_protocol: SeedProtocol,
    /// Missing means legacy or direct-storage creation; consumers must fail
    /// closed rather than treating it as [`NopScheduler`](crate::scheduler::NopScheduler).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scheduler_capability: Option<ScriptedSchedulerCapability>,
}

impl TryFrom<StudyConfigRepr> for StudyConfig {
    type Error = Error;

    fn try_from(repr: StudyConfigRepr) -> Result<Self> {
        let cfg = Self {
            name: repr.name,
            directions: repr.directions,
            seed: repr.seed,
            space: repr.space,
            resource_unit: repr.resource_unit,
            metric_names: repr.metric_names,
            seed_protocol: repr.seed_protocol,
            scheduler_capability: repr.scheduler_capability,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

impl From<StudyConfig> for StudyConfigRepr {
    fn from(cfg: StudyConfig) -> Self {
        Self {
            name: cfg.name,
            directions: cfg.directions,
            seed: cfg.seed,
            space: cfg.space,
            resource_unit: cfg.resource_unit,
            metric_names: cfg.metric_names,
            seed_protocol: cfg.seed_protocol,
            scheduler_capability: cfg.scheduler_capability,
        }
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{Budget, Direction, ResourceUnit, StudyConfig};
    use crate::error::Error;
    use crate::seed_protocol::{Aggregate, SeedProtocol};
    use crate::space::{Distribution, ParamSpec, SpaceSchema};

    #[test]
    fn direction_spellings_are_stable() {
        for (direction, text) in [
            (Direction::Minimize, "minimize"),
            (Direction::Maximize, "maximize"),
        ] {
            assert_eq!(direction.as_str(), text);
            assert_eq!(direction.to_string(), text);
        }
    }

    #[test]
    fn direction_comparisons_are_nan_safe() {
        assert!(Direction::Minimize.is_better(1.0, 2.0));
        assert!(!Direction::Minimize.is_better(2.0, 1.0));
        assert!(
            !Direction::Minimize.is_better(1.0, 1.0),
            "ties are not better"
        );
        assert!(Direction::Maximize.is_better(2.0, 1.0));
        assert!(!Direction::Maximize.is_better(f64::NAN, 1.0));
        assert!(!Direction::Maximize.is_better(1.0, f64::NAN));
        assert_eq!(Direction::Minimize.worst_value(), f64::INFINITY);
        assert_eq!(Direction::Maximize.worst_value(), f64::NEG_INFINITY);
    }

    #[test]
    fn resource_units_carry_a_label() {
        assert_eq!(ResourceUnit::default(), ResourceUnit::Steps);
        assert_eq!(ResourceUnit::Steps.label(), "steps");
        assert_eq!(ResourceUnit::Walltime.label(), "walltime_ms");
        assert_eq!(ResourceUnit::Custom("epochs".into()).label(), "epochs");
    }

    #[test]
    fn budgets_are_unbounded_until_set() {
        assert!(Budget::default().is_unbounded());
        assert!(!Budget::default().is_exhausted(u64::MAX, u64::MAX, u64::MAX));

        let budget = Budget::trials(10)
            .with_fidelity_units(1_000)
            .with_deadline_millis(5_000);
        assert!(!budget.is_unbounded());
        assert!(!budget.is_exhausted(9, 999, 4_999));
        assert!(budget.is_exhausted(10, 0, 0), "trial limit");
        assert!(budget.is_exhausted(0, 1_000, 0), "fidelity limit");
        assert!(budget.is_exhausted(0, 0, 5_000), "deadline");
    }

    #[test]
    fn config_defaults_are_single_objective_minimizing() {
        let cfg = StudyConfig::new("s");
        assert_eq!(cfg.name(), "s");
        assert_eq!(cfg.directions(), [Direction::Minimize]);
        assert_eq!(cfg.seed(), 0);
        assert_eq!(cfg.space(), None);
        assert_eq!(cfg.resource_unit(), &ResourceUnit::Steps);
        assert_eq!(cfg.metric_names(), None);
        assert!(!cfg.is_multi_objective());
    }

    #[test]
    fn config_builder_validates() {
        let space =
            SpaceSchema::new(
                [ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()],
            )
            .unwrap();
        let cfg = StudyConfig::new("s")
            .with_seed(7)
            .with_space(space.clone())
            .with_resource_unit(ResourceUnit::Episodes)
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap()
            .with_metric_names(["loss", "reward"])
            .unwrap();
        assert_eq!(cfg.seed(), 7);
        assert_eq!(cfg.space(), Some(&space));
        assert!(cfg.is_multi_objective());
        assert_eq!(cfg.metric_names().unwrap().len(), 2);

        assert!(matches!(
            StudyConfig::new("s").with_directions([]),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            StudyConfig::new("s").with_metric_names(["a", "b"]),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn config_serde_round_trips_and_validates() {
        let cfg = StudyConfig::new("s")
            .with_seed(3)
            .with_directions([Direction::Maximize])
            .unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: StudyConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);

        let bad = r#"{"name":"s","directions":[],"seed":0,"resource_unit":"Steps","space":null,"metric_names":null}"#;
        serde_json::from_str::<StudyConfig>(bad)
            .expect_err("study config without objective directions is invalid");
    }

    /// A non-finite `MeanMinusStd` risk-aversion λ is rejected by `validate`, so
    /// every backend refuses it identically and it never reaches the wire as a
    /// JSON `null` (FIX B). A finite λ is unaffected.
    #[test]
    fn a_non_finite_risk_aversion_lambda_is_rejected() {
        let good = StudyConfig::new("s")
            .with_seed_protocol(SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(0.5)));
        good.validate().expect("a finite λ is valid");

        for lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = StudyConfig::new("s").with_seed_protocol(
                SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(lambda)),
            );
            assert!(
                matches!(bad.validate(), Err(Error::InvalidSpace(_))),
                "a non-finite λ ({lambda}) must be InvalidSpace"
            );
        }
    }

    /// Above the cap the tune and test replicate streams stop being disjoint,
    /// so a configuration could be *tested* on a seed it was *tuned* on — the
    /// one thing the two-stream split exists to prevent. Configuration is
    /// where that has to fail, because by sampling time the seed is already
    /// wrong and nothing downstream can tell.
    #[test]
    fn a_fan_wider_than_the_cap_is_rejected_before_it_can_alias_a_seed() {
        use crate::seed_protocol::MAX_FAN_WIDTH;

        let widest = StudyConfig::new("s").with_seed_protocol(
            SeedProtocol::new()
                .with_tune_seeds(MAX_FAN_WIDTH)
                .with_test_seeds(MAX_FAN_WIDTH),
        );
        widest.validate().expect("the cap itself is legal");

        for protocol in [
            SeedProtocol::new().with_tune_seeds(MAX_FAN_WIDTH + 1),
            SeedProtocol::new().with_test_seeds(MAX_FAN_WIDTH + 1),
            SeedProtocol::new().with_tune_seeds(u32::MAX),
        ] {
            let cfg = StudyConfig::new("s").with_seed_protocol(protocol);
            assert!(
                matches!(cfg.validate(), Err(Error::InvalidSpace(_))),
                "a fan of {}/{} must be rejected",
                protocol.tune_seeds(),
                protocol.test_seeds()
            );
        }
    }

    #[test]
    fn config_carries_the_default_seed_protocol() {
        let cfg = StudyConfig::new("s");
        assert_eq!(cfg.seed_protocol(), SeedProtocol::new());
        assert!(!cfg.seed_protocol().fans());
    }

    /// A non-default protocol round-trips through serde, and the default protocol
    /// serializes to *nothing* — so a fan-free study's bytes are unchanged and
    /// the on-disk goldens hold.
    #[test]
    fn seed_protocol_persists_and_the_default_is_omitted() {
        // The default protocol adds no `seed_protocol` key to the JSON.
        let plain = StudyConfig::new("s");
        let plain_json = serde_json::to_string(&plain).unwrap();
        assert!(
            !plain_json.contains("seed_protocol"),
            "the default protocol must not appear on disk: {plain_json}"
        );

        // A non-default protocol is written in full and read back verbatim.
        let protocol = SeedProtocol::new()
            .with_tune_seeds(3)
            .with_test_seeds(2)
            .with_aggregate(Aggregate::Iqm);
        let cfg = StudyConfig::new("s").with_seed_protocol(protocol);
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(
            json.contains("seed_protocol"),
            "a non-default protocol must be serialized: {json}"
        );
        let back: StudyConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.seed_protocol(), protocol);
    }

    /// A config written before the field existed (no `seed_protocol` key) reads
    /// back as the single-seed default — the fan-free behaviour.
    #[test]
    fn a_config_without_a_protocol_reads_as_single_seed() {
        let legacy = r#"{"name":"s","directions":["Minimize"],"seed":7,"space":null,"resource_unit":"Steps","metric_names":null}"#;
        let cfg: StudyConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(cfg.seed(), 7);
        assert_eq!(cfg.seed_protocol(), SeedProtocol::new());
        assert!(!cfg.seed_protocol().fans());
    }
}
