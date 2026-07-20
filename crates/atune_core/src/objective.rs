//! The objective seam: the user's code, and the handle it talks to.
//!
//! # Status
//!
//! **This module is a declared stub.** [`TrialCtx`]'s signatures are frozen
//! here so that samplers, schedulers and storage can be written against
//! them; the bodies that need the study loop
//! are currently `todo!()`. Every stub is
//! marked with a `# Panics` section. Nothing in this crate calls them.

use crate::error::Result;
use crate::seed::{Stream, seed_for};
use crate::space::{Distribution, ParamValue, Scale};
use crate::study::Budget;
use crate::trial::TrialMeta;
use core::ops::RangeInclusive;
use serde::{Deserialize, Serialize};

/// What an objective returns: one value per study direction.
///
/// Multi-objective from day one — a single-objective study simply has one
/// value.
///
/// ```
/// use atune_core::objective::Outcome;
///
/// let single: Outcome = 0.25.into();
/// assert_eq!(single.values(), [0.25]);
///
/// let multi: Outcome = vec![0.25, 10.0].into();
/// assert_eq!(multi.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Outcome {
    values: Vec<f64>,
}

impl Outcome {
    /// Wraps objective values.
    #[must_use]
    pub const fn new(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// The values, in the study's direction order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the outcome, yielding its values.
    #[must_use]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    /// How many objectives were reported.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` if no value was reported at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl From<f64> for Outcome {
    fn from(value: f64) -> Self {
        Self::new(vec![value])
    }
}

impl From<Vec<f64>> for Outcome {
    fn from(values: Vec<f64>) -> Self {
        Self::new(values)
    }
}

impl From<&[f64]> for Outcome {
    fn from(values: &[f64]) -> Self {
        Self::new(values.to_vec())
    }
}

/// The user's code under evaluation.
///
/// `Send + Sync` because `optimize` may run trials on several threads; the
/// blanket implementation below covers closures, which is how most objectives
/// are written.
///
/// ```
/// use atune_core::error::Result;
/// use atune_core::objective::{Objective, Outcome, TrialCtx};
///
/// fn takes_an_objective(_: impl Objective) {}
///
/// takes_an_objective(|_ctx: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) });
/// ```
pub trait Objective: Send + Sync {
    /// Evaluates one trial.
    ///
    /// # Errors
    ///
    /// [`Error::TrialPruned`](crate::error::Error::TrialPruned) — propagated from
    /// [`TrialCtx::should_stop`] with `?` — records the trial as pruned rather
    /// than failed. Any other error fails the trial, keeping the message in
    /// the trial record.
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome>;
}

impl<F> Objective for F
where
    F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
{
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self(ctx)
    }
}

/// The handle an objective uses to talk to the study.
///
/// It carries the trial's identity and seeds, the suggest API (the
/// define-by-run path), intermediate reporting, the prune signal, and a view
/// of the budget.
///
/// # Determinism
///
/// [`seed`](TrialCtx::seed) is the objective's supply of randomness. Use it —
/// `ctx.seed(Stream::Objective)` for the environment, `Stream::Replicate(k)`
/// for the *k*-th repetition of a multi-seed evaluation — rather than any
/// ambient entropy, and a trial becomes reproducible from `(study seed, trial
/// number)` alone.
#[derive(Debug)]
pub struct TrialCtx<'a> {
    meta: TrialMeta,
    study_seed: u64,
    budget: &'a Budget,
}

impl<'a> TrialCtx<'a> {
    /// Builds a context.
    ///
    /// **Crate-internal on purpose.** The study loop constructs contexts;
    /// user code receives one. The parameter list still has to grow
    /// (it needs storage, sampler, scheduler and clock handles), so
    /// keeping it unexported means that growth is not a breaking change —
    /// the frozen public contract is the *methods* below, which is what
    /// objectives actually call.
    #[must_use]
    #[allow(
        dead_code,
        reason = "the only caller is the study loop, which lands in slice"
    )]
    pub(crate) const fn new(meta: TrialMeta, study_seed: u64, budget: &'a Budget) -> Self {
        Self {
            meta,
            study_seed,
            budget,
        }
    }

    /// The trial's identity and precomputed sampler seed.
    #[must_use]
    pub const fn meta(&self) -> &TrialMeta {
        &self.meta
    }

    /// What this study is allowed to spend.
    ///
    /// RL objectives need it: a run that does not know its step budget cannot
    /// size its own schedule.
    #[must_use]
    pub const fn budget(&self) -> &Budget {
        self.budget
    }

    /// A seed for one of this trial's random streams.
    ///
    /// Equal to `seed_for(study_seed, trial_number, stream)` — a pure function
    /// of the trial *number*, so it does not depend on which worker ran the
    /// trial.
    #[must_use]
    pub const fn seed(&self, stream: Stream) -> u64 {
        seed_for(self.study_seed, self.meta.number.get(), stream)
    }

    /// Suggests a float in `range`.
    ///
    /// The first call for a name samples and persists the value; a repeat call
    /// replays the stored value after a compatibility check
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if the range is malformed (see
    /// [`Distribution::new_float`]); [`Error::Incompatible`](crate::error::Error::Incompatible) if the name was
    /// already used with an incompatible distribution;
    /// [`Error::TrialPruned`](crate::error::Error::TrialPruned) if the trial was pruned meanwhile.
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn suggest_f64(
        &mut self,
        name: &str,
        range: RangeInclusive<f64>,
        scale: Scale,
    ) -> Result<f64> {
        let _ = (name, range, scale);
        todo!("slice study loop")
    }

    /// Suggests an integer in `range`.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn suggest_int(
        &mut self,
        name: &str,
        range: RangeInclusive<i64>,
        scale: Scale,
    ) -> Result<i64> {
        let _ = (name, range, scale);
        todo!("slice study loop")
    }

    /// Suggests one of `choices`, returning its index.
    ///
    /// The index refers to `choices` as given; the labels are persisted with
    /// the trial, so a later run that passes a *different* choice set is
    /// rejected rather than silently reinterpreted.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64), plus
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `choices` is empty or contains duplicates.
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn suggest_cat(&mut self, name: &str, choices: &[&str]) -> Result<usize> {
        let _ = (name, choices);
        todo!("slice study loop")
    }

    /// Suggests a boolean.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn suggest_bool(&mut self, name: &str) -> Result<bool> {
        let _ = name;
        todo!("slice study loop")
    }

    /// Suggests a value from an explicit distribution.
    ///
    /// The primitive the typed helpers above are written in terms of; also the
    /// path a generated `impl Space` takes.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn suggest(&mut self, name: &str, dist: &Distribution) -> Result<ParamValue> {
        let _ = (name, dist);
        todo!("slice study loop")
    }

    /// Reports intermediate values at `step`.
    ///
    /// `step` counts the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit). Reporting also refreshes
    /// the trial's heartbeat and gives the scheduler its decision point;
    /// call [`should_stop`](TrialCtx::should_stop) right after to act on it.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`](crate::error::Error::Conflict) if the trial has already finished;
    /// [`Error::Storage`](crate::error::Error::Storage) on a backend fault.
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn report(&mut self, step: u64, values: &[f64]) -> Result<()> {
        let _ = (step, values);
        todo!("slice study loop")
    }

    /// Asks whether the trial should stop.
    ///
    /// Returns `Ok(())` to continue and [`Error::TrialPruned`](crate::error::Error::TrialPruned) to stop, so an
    /// objective can simply write `ctx.should_stop()?;` in its training loop
    /// and let `?` do the rest.
    ///
    /// ```no_run
    /// # use atune_core::error::Result;
    /// # use atune_core::objective::{Outcome, TrialCtx};
    /// fn train(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    ///     for step in 0..100_u32 {
    ///         let loss = 1.0 / f64::from(step + 1);
    ///         ctx.report(step.into(), &[loss])?;
    ///         ctx.should_stop()?; // returns `Error::TrialPruned` when pruned
    ///     }
    ///     Ok(0.0.into())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::TrialPruned`](crate::error::Error::TrialPruned) if a scheduler decided to stop this trial;
    /// [`Error::Storage`](crate::error::Error::Storage) on a backend fault.
    ///
    /// # Panics
    ///
    /// This remains unimplemented.
    pub fn should_stop(&mut self) -> Result<()> {
        todo!("slice study loop")
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{Objective, Outcome, TrialCtx};
    use crate::error::Result;
    use crate::id::{TrialId, TrialNumber};
    use crate::seed::{Stream, seed_for};
    use crate::study::Budget;
    use crate::trial::TrialMeta;

    fn ctx(budget: &Budget) -> TrialCtx<'_> {
        TrialCtx::new(
            TrialMeta::derive(TrialId::new(5), TrialNumber::new(2), 42),
            42,
            budget,
        )
    }

    #[test]
    fn outcomes_convert_from_the_obvious_shapes() {
        assert_eq!(Outcome::from(1.5).values(), [1.5]);
        assert_eq!(Outcome::from(vec![1.0, 2.0]).len(), 2);
        assert_eq!(Outcome::from(&[3.0][..]).values(), [3.0]);
        assert!(Outcome::default().is_empty());
        assert_eq!(Outcome::new(vec![1.0]).into_values(), vec![1.0]);

        let json = serde_json::to_string(&Outcome::from(vec![1.0, 2.0])).unwrap();
        assert_eq!(json, "[1.0,2.0]");
        assert_eq!(
            serde_json::from_str::<Outcome>(&json).unwrap(),
            Outcome::from(vec![1.0, 2.0])
        );
    }

    #[test]
    fn closures_are_objectives() {
        let budget = Budget::trials(1);
        let mut ctx = ctx(&budget);
        let objective = |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(f64::from(u32::try_from(ctx.meta().number.get()).unwrap()).into())
        };
        assert_eq!(objective.evaluate(&mut ctx).unwrap().values(), [2.0]);

        // And the trait is object-safe.
        let dynamic: &dyn Objective = &objective;
        assert_eq!(dynamic.evaluate(&mut ctx).unwrap().values(), [2.0]);
    }

    /// The seeds an objective draws must be pure functions of the trial
    /// number, and must differ per stream.
    #[test]
    fn context_seeds_are_derived_not_ambient() {
        let budget = Budget::unbounded();
        let ctx = ctx(&budget);
        assert_eq!(
            ctx.seed(Stream::Objective),
            seed_for(42, 2, Stream::Objective)
        );
        assert_ne!(ctx.seed(Stream::Objective), ctx.seed(Stream::Replicate(0)));
        assert_eq!(ctx.meta().sampler_seed, seed_for(42, 2, Stream::Sampler));
        assert_eq!(ctx.budget(), &Budget::unbounded());
    }
}
