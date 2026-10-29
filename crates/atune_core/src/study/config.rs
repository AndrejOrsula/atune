use crate::error::{Error, Result};
use crate::scheduler::ScriptedSchedulerCapability;
use crate::seed_protocol::{Aggregate, MAX_FAN_WIDTH, SeedProtocol};
use crate::space::SpaceSchema;
use crate::study::{Direction, ResourceUnit};
use serde::{Deserialize, Serialize};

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
    /// The scheduler capability recorded when a [`StudyBuilder`](crate::study::StudyBuilder) creates this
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
    /// storage without a [`StudyBuilder`](crate::study::StudyBuilder). It is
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
    /// [`StudyBuilder::create`](crate::study::StudyBuilder::create) applies this automatically. Callers that first
    /// persist a configuration through [`StudyCatalog`](crate::study::StudyCatalog)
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
