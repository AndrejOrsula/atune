//! GP-EI's scalar sampling path and training-data collection.

use super::{DEPTH_CONSTRAINTS, Gp, GpEi, HyperFit, MAX_TRAIN, Result};
use atune_core::sampler::{Qmc, Random, Sampler, SamplerState};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::StudyView;
use atune_core::trial::{FrozenTrial, TrialMeta};

/// The space-filling fallback used below the warmup floor and for any study
/// GP-EI does not model (multi-objective, define-by-run): the deterministic
/// [`Qmc`] draw, in sorted-name dimension order. That order is GP-EI's own
/// established fallback, kept when `Qmc`'s default became declaration order.
pub(super) fn warmup_draw(
    study: &StudyView,
    trial: &TrialMeta,
    space: &SpaceSchema,
) -> Result<Assignment> {
    Qmc::new()
        .with_schema_order(false)
        .sample_relative(study, trial, space)
}

/// Collects the completed trials as `(unit-space input, objective)` training
/// pairs, keeping only trials that recorded every declared parameter with a
/// finite objective, capped at the most recent [`MAX_TRAIN`].
pub(super) fn training_data(study: &StudyView, space: &SpaceSchema) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut inputs: Vec<Vec<f64>> = Vec::new();
    let mut targets: Vec<f64> = Vec::new();
    for trial in study.completed() {
        let Some(value) = trial.single_objective_value() else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let mut point = Vec::with_capacity(space.len());
        let mut complete = true;
        for spec in space {
            let Some(recorded) = trial.params.get(spec.name()) else {
                complete = false;
                break;
            };
            let Ok(coord) = spec.distribution().to_unit(recorded) else {
                complete = false;
                break;
            };
            point.push(coord);
        }
        if complete {
            inputs.push(point);
            targets.push(value);
        }
    }
    if inputs.len() > MAX_TRAIN {
        let drop = inputs.len() - MAX_TRAIN;
        inputs.drain(0..drop);
        targets.drain(0..drop);
    }
    (inputs, targets)
}

impl Sampler for GpEi {
    /// The study's declared space, verbatim; an empty space for a define-by-run
    /// study (every parameter then routes through
    /// [`sample_independent`](Sampler::sample_independent)).
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Proposes the logEI-maximizing point of the refitted GP posterior, or the
    /// space-filling [`Qmc`] draw below the warmup floor (or for a study GP-EI
    /// does not model).
    ///
    /// Every returned value lies in its declared support: the acquisition winner
    /// is a unit coordinate mapped through
    /// [`Distribution::from_unit`](atune_core::space::Distribution::from_unit), so
    /// [`contains`](atune_core::space::Distribution::contains) holds for every
    /// kind.
    ///
    /// # Errors
    ///
    /// [`atune_core::error::Error::InvalidSpace`] if a declared distribution is
    /// malformed; [`atune_core::error::Error::Sampler`] propagated from the
    /// [`Qmc`] fallback.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if space.is_empty() {
            return Ok(Assignment::new());
        }
        if self.uses_extended_path() {
            return self.sample_extended(study, trial, space);
        }
        // Expected Improvement is a scalar acquisition: a multi-objective study
        // is not modeled, and falls back to the space-filling draw.
        let [direction] = study.directions() else {
            return warmup_draw(study, trial, space);
        };
        let direction = *direction;
        let dim = space.len();

        let (inputs, targets) = training_data(study, space);
        if inputs.len() < self.warmup(dim).max(2) {
            return warmup_draw(study, trial, space);
        }

        let fit = match self.config.hyper_fit {
            // MLE seeds its multi-start from the trial seed — deterministic,
            // never ambient entropy — and floors at the heuristic.
            HyperFit::Mle => Gp::try_new_with_mle(&inputs, &targets, trial.sampler_seed),
            HyperFit::MedianHeuristic => Gp::try_new(&inputs, &targets),
        };
        let Ok(gp) = fit else {
            // A pathological covariance: fall back rather than fail the trial.
            return warmup_draw(study, trial, space);
        };

        let winner = self.maximize_acquisition(&gp, dim, direction, trial.sampler_seed);

        let mut assignment = Assignment::new();
        for (axis, spec) in space.into_iter().enumerate() {
            let coord = winner.get(axis).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coord)?);
        }
        Ok(assignment)
    }

    /// The uniform [`Random`] draw for a parameter the relative space did not
    /// cover — keyed on `(sampler seed, name)`.
    ///
    /// # Errors
    ///
    /// [`atune_core::error::Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// A no-op: GP-EI recomputes the whole model from the [`StudyView`] each
    /// decision, so there is nothing to update on trial end.
    ///
    /// # Errors
    ///
    /// Never.
    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        Ok(())
    }

    /// `None`: GP-EI is stateless-by-recomputation and persists nothing, exactly
    /// as [`Tpe`](crate::Tpe) does.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    /// `true` exactly when [`GpEi::with_constraints`] is on.
    fn reads_constraints(&self) -> bool {
        self.config.has(DEPTH_CONSTRAINTS)
    }

    /// A no-op: GP-EI's only randomness is the acquisition candidate set, keyed on
    /// [`TrialMeta::sampler_seed`](atune_core::trial::TrialMeta::sampler_seed), so
    /// there is no auxiliary stream for a reseed to move — the same argument
    /// [`Tpe`](crate::Tpe) documents.
    fn reseed(&self, _seed: u64) {}
}
