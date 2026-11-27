use super::Aggregate;
use crate::seed;
use crate::seed::Stream;
use serde::{Deserialize, Serialize};

/// The fixed trial-number slot paired ([`Pairing::Paired`]) seeds are derived
/// from, in place of the real trial number.
///
/// Using a constant here is exactly what makes a paired replicate seed a pure
/// function of `(study_seed, replicate_index)` — independent of which trial is
/// being evaluated — and therefore identical across every trial. Its value is
/// part of the stability commitment: changing it resamples every paired study.
pub const PAIRED_TRIAL_SLOT: u64 = 0;

/// The offset added to a test replicate's index so the test seed stream is
/// disjoint from the tune stream.
///
/// Tune replicate *j* uses <code>[Stream::Replicate](crate::seed::Stream::Replicate)\(j)</code>; test replicate *j* uses
/// `Stream::Replicate(TEST_REPLICATE_OFFSET + j)`. As long as the tune fan
/// width stays below `2^31` (it always does — it is a handful of seeds) the two
/// streams can never overlap, so a configuration is never tested on a seed it
/// was tuned on. Part of the stability commitment.
pub const TEST_REPLICATE_OFFSET: u32 = 1 << 31;

/// The largest fan width, tune or test, a study configuration may declare.
///
/// Two limits meet here and the tighter one wins. The *correctness* limit is
/// [`TEST_REPLICATE_OFFSET`]: at or above it the tune stream would reach into
/// the test stream's replicate indices and a configuration could be tested on a
/// seed it was tuned on, while `test_seed`'s saturating add would collapse
/// every high replicate onto one stream. The *practical* limit is far lower —
/// every replicate in a fan is a whole evaluation of the objective, held in
/// memory together — so the enforced cap sits where a fan is still a fan rather
/// than an accident, and a study that wants more is asking for something the
/// aggregate was never meant to average.
pub const MAX_FAN_WIDTH: u32 = 4096;

/// How a replicate's seed depends on the trial it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Pairing {
    /// Common random numbers: replicate *j* uses the **same** seed in every
    /// trial, so two configurations are compared under identical randomness.
    ///
    /// This is the cheap-to-offer variance reduction the RL protocol calls
    /// out. The seed does not depend on the trial number.
    #[default]
    Paired,
    /// Every replicate of every trial draws a fresh seed: the trial number is
    /// folded into the derivation as well.
    Independent,
}

/// The seed protocol attached to a study: the fan width, the pairing and the
/// aggregate.
///
/// The default is single-seed — `tune_seeds = 1`, no fan — so a study that
/// never touches this type behaves exactly as it did before the protocol
/// existed. See the [module documentation](crate::seed_protocol) for the seed formulas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeedProtocol {
    /// The fan width `k`: how many tune seeds each trial is evaluated under.
    tune_seeds: u32,
    /// The number of disjoint seeds the final re-evaluation stage uses. `0`
    /// disables the stage.
    test_seeds: u32,
    /// How a replicate's seed depends on the trial.
    pairing: Pairing,
    /// How the per-seed values collapse into the sampler-visible objective.
    aggregate: Aggregate,
}

impl Default for SeedProtocol {
    /// Single-seed, no fan — see [`SeedProtocol::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl SeedProtocol {
    /// The single-seed default: `tune_seeds = 1`, no test seeds,
    /// [`Paired`](Pairing::Paired), [`Mean`](Aggregate::Mean).
    ///
    /// A study built with this protocol runs one evaluation per trial and takes
    /// the fast, fan-free path — byte-for-byte the behaviour of a study with no
    /// protocol at all.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tune_seeds: 1,
            test_seeds: 0,
            pairing: Pairing::Paired,
            aggregate: Aggregate::Mean,
        }
    }

    /// Sets the fan width `k` (the number of tune seeds per trial).
    ///
    /// `k <= 1` means "no fan": [`fans`](Self::fans) stays `false` and the study
    /// takes the single-evaluation path. `k = 0` is treated as `k = 1` rather
    /// than being an error — a documented total, not a panic.
    #[must_use]
    pub const fn with_tune_seeds(mut self, tune_seeds: u32) -> Self {
        self.tune_seeds = tune_seeds;
        self
    }

    /// Sets the number of disjoint seeds the final re-evaluation stage uses.
    ///
    /// `0` (the default) disables the stage.
    #[must_use]
    pub const fn with_test_seeds(mut self, test_seeds: u32) -> Self {
        self.test_seeds = test_seeds;
        self
    }

    /// Sets how each replicate's seed depends on its trial (default
    /// [`Paired`](Pairing::Paired)).
    #[must_use]
    pub const fn with_pairing(mut self, pairing: Pairing) -> Self {
        self.pairing = pairing;
        self
    }

    /// Sets how a fan's per-seed values collapse into the sampler-visible
    /// objective (default [`Mean`](Aggregate::Mean)).
    #[must_use]
    pub const fn with_aggregate(mut self, aggregate: Aggregate) -> Self {
        self.aggregate = aggregate;
        self
    }

    /// The configured fan width, verbatim (`0` is possible).
    #[must_use]
    pub const fn tune_seeds(&self) -> u32 {
        self.tune_seeds
    }

    /// The number of test seeds; `0` when the re-evaluation stage is off.
    #[must_use]
    pub const fn test_seeds(&self) -> u32 {
        self.test_seeds
    }

    /// How each replicate's seed depends on its trial.
    #[must_use]
    pub const fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// How a fan's per-seed values collapse into the sampler-visible objective.
    #[must_use]
    pub const fn aggregate(&self) -> Aggregate {
        self.aggregate
    }

    /// The effective fan width: at least `1` (a `tune_seeds` of `0` counts as
    /// one single evaluation).
    #[must_use]
    pub const fn effective_tune_seeds(&self) -> usize {
        if self.tune_seeds < 1 {
            1
        } else {
            self.tune_seeds as usize
        }
    }

    /// `true` if this protocol produces a fan of more than one replicate.
    ///
    /// When this is `false` the study loop takes the fan-free path and produces
    /// exactly the same trace it would with no protocol at all.
    #[must_use]
    pub const fn fans(&self) -> bool {
        self.effective_tune_seeds() > 1
    }

    /// `true` if the final test-seed re-evaluation stage is enabled.
    #[must_use]
    pub const fn has_test_stage(&self) -> bool {
        self.test_seeds > 0
    }

    /// `true` if this is the single-seed default ([`SeedProtocol::new`]).
    ///
    /// A persisted [`StudyConfig`](crate::study::StudyConfig) tests this to keep
    /// the default protocol *out* of its serialized form: a fan-free study is
    /// written byte-for-byte as it was before the protocol became a config field,
    /// so saved journal bytes are unchanged. A non-default protocol is serialized in
    /// full and restored on resume.
    #[must_use]
    pub fn is_single_seed_default(&self) -> bool {
        *self == Self::new()
    }

    /// The **tune** seed of replicate `replicate` in trial `trial_number`.
    ///
    /// See the [module documentation](crate::seed_protocol) for the exact formula. Under
    /// [`Paired`](Pairing::Paired) the `trial_number` argument is ignored, which
    /// is what makes the seed common across trials.
    #[must_use]
    pub const fn tune_seed(&self, study_seed: u64, trial_number: u64, replicate: u32) -> u64 {
        seed::seed_for(
            study_seed,
            self.slot(trial_number),
            Stream::Replicate(replicate),
        )
    }

    /// The **test** seed of replicate `replicate` in trial `trial_number`.
    ///
    /// Uses the shifted replicate index <code>[TEST_REPLICATE_OFFSET] + replicate</code>,
    /// so the test stream is disjoint from the tune stream (see the [module
    /// documentation](crate::seed_protocol)).
    #[must_use]
    pub const fn test_seed(&self, study_seed: u64, trial_number: u64, replicate: u32) -> u64 {
        seed::seed_for(
            study_seed,
            self.slot(trial_number),
            Stream::Replicate(TEST_REPLICATE_OFFSET.saturating_add(replicate)),
        )
    }

    /// The trial-number slot the seed is mixed with, per the pairing.
    const fn slot(&self, trial_number: u64) -> u64 {
        match self.pairing {
            Pairing::Paired => PAIRED_TRIAL_SLOT,
            Pairing::Independent => trial_number,
        }
    }
}
