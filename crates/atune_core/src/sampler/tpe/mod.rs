//! Tree-structured Parzen Estimator sampling — the first learning sampler.
//!
//! TPE is the workhorse of modern black-box optimization and the sampler most
//! worth getting right. Unlike [`Random`](crate::sampler::Random) and
//! [`Grid`](crate::sampler::Grid) it **learns from history**: it fits two
//! density models over the parameters seen so far — `l(x)` over the trials that
//! did well, `g(x)` over the rest — and proposes the point that most improves
//! the ratio `l(x) / g(x)`.
//!
//! The whole algorithm is **in-house**. The reference clones under
//! `references/` (Optuna, the `tpe` crate, `rust-optimizer`) informed the
//! design; none of their code is used.
//!
//! # What this implementation does, and where it matches Optuna
//!
//! | Ingredient | Choice here | Optuna |
//! |---|---|---|
//! | startup | first `n_startup_trials` (default 10) are uniform random | same default |
//! | split quantile | `n_good = ceil(gamma·√n)`, `gamma = 0.25` | Optuna's `hyperopt_default_gamma` (sub-linear) |
//! | numeric density | adaptive truncated-Gaussian mixture + broad prior at 0.5 | same (adaptive Parzen) |
//! | categorical density | weighted counts + uniform prior mass | same |
//! | recency weighting | old trials ramped from `1/n` to `1`, newest 25 flat | Optuna `default_weights` |
//! | candidates | `n_ei_candidates` (default 24) drawn from `l`, argmax of `log l − log g` | same default |
//! | multivariate | joint split, product of per-parameter marginals, joint candidate score | Optuna `multivariate=True` |
//! | group decomposition | parameters partitioned by which trials recorded them | Optuna `group=True` |
//! | pending awareness | **constant liar**: running trials imputed with the worst objective | Optuna `constant_liar=True` |
//! | constraints | opt-in [`with_constraints`](Tpe::with_constraints): feasible trials first by objective, infeasible ones after by total violation | Optuna `constraints_func` |
//!
//! ## Why the sub-linear split
//!
//! `ceil(gamma·√n)` keeps the "good" set small and sharply focused as the study
//! grows, so `l(x)` tracks the current best region rather than diluting across
//! a linearly-growing quantile. Optuna offers both this rule
//! (`hyperopt_default_gamma`) and a linear-capped one; the sub-linear form is
//! the one atune uses, and it is what the quality oracle in this module's tests
//! is tuned against.
//!
//! ## Group decomposition, precisely
//!
//! Two parameters are placed in the **same group** exactly when the set of
//! visible (`Complete`/`Pruned`) trials that recorded one is identical to the
//! set that recorded the other. Each group is modelled jointly (a shared
//! good/bad split over the trials that carry the whole group, then a Parzen
//! estimator per parameter); different groups are independent. A parameter that
//! no visible trial has recorded, or whose group has fewer than
//! `n_startup_trials` completed observations, falls back to a **uniform draw**,
//! bit-for-bit the one [`Random`](crate::sampler::Random) would make. For a
//! study with a declared [`SpaceSchema`](crate::space::SpaceSchema) — where
//! every trial records every parameter — this is a single group, i.e. ordinary
//! multivariate TPE.
//!
//! # Pending awareness (the constant liar), wired through the loop
//!
//! [`StudyView::running`](crate::study::StudyView::running) exposes the trials
//! other workers have in flight. TPE imputes each of them with the **worst
//! objective observed so far** and folds them into the split as if they were
//! completed. Because the worst value lands them in the "bad" set `g(x)`, the
//! acquisition is *repelled* from regions already being explored, so N parallel
//! workers spread out instead of piling onto the same optimum. This is the
//! specific machinery the `rust-optimizer` crate built and never plumbed into
//! its loop; here it runs on every relative and independent decision, and a
//! test with real running trials in the view proves it moves the sample.
//!
//! The worst-value liar (rather than the running mean) is deliberate: it is the
//! conservative choice — it never makes an in-flight region look *attractive*,
//! only unattractive — which is exactly the repulsion a parallel sweep wants.
//!
//! # Constraints, when asked to read them
//!
//! By default TPE models the objective alone, so a region that scores well
//! but violates its constraints attracts the search as strongly as any other.
//! [`with_constraints(true)`](Tpe::with_constraints) makes the split
//! feasibility-first: trials whose recorded constraints
//! ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints),
//! **`≤ 0` satisfied**) all hold are ordered by objective ahead of every
//! violating trial, and violating trials are ordered by
//! [`total_violation`](crate::pareto::total_violation). The good set `l(x)` is
//! therefore drawn from feasible trials while any exist, and from the least
//! violating ones otherwise. A trial that recorded no constraints counts as
//! feasible, so a study that records none samples exactly as before. Pending
//! trials take the worst observed violation along with the worst objective.
//! The setting opts the sampler into
//! [`reads_constraints`](crate::sampler::Sampler::reads_constraints), which is what makes the
//! study attach constraint values to its ask-time view.
//!
//! # State is data, not object innards
//!
//! TPE keeps **no hidden mutable state**. Every decision is recomputed from the
//! [`StudyView`](crate::study::StudyView) it is handed, which is itself a fold
//! of storage. [`state`](Sampler::state) therefore returns `None`, and
//! [`reseed`](Sampler::reseed) is a no-op: the candidate RNG is keyed on
//! [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), exactly
//! as the stateless samplers are. The consequence is the property that
//! matters: a study torn down and reopened (through
//! [`JournalStorage`](crate::storage::JournalStorage), say) **continues
//! identically**, because the reopened study replays the same history into the
//! same view and TPE draws the same conclusion. Nothing to persist means
//! nothing to desynchronize across processes.
//!
//! # Determinism
//!
//! TPE is **history-dependent**, so it does *not* get trial-number determinism
//! under parallelism: which trials
//! have completed — and therefore what `l` and `g` look like — depends on
//! completion order, which is thread scheduling. What it does promise:
//!
//! - **single-worker determinism** — one worker, a fixed seed, an empty
//!   template queue: the whole trace is reproducible, because each trial's
//!   candidates are seeded from its number and the history it sees is fixed;
//! - **replayability** — a parallel run's journal replays to exactly the study
//!   that ran, and parallelism cannot corrupt TPE's "state" because it has
//!   none.
//!
//! Both are asserted by this module's tests.
// Design provenance:
// the determinism contract — `docs/concepts/determinism.md`.

mod math;
mod parzen;

use crate::error::{Error, Result};
use crate::pareto::total_violation;
use crate::sampler::Random;
use crate::seed::{rng_from_seed, seed_for_name};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use parzen::{CategoricalParzen, NumericParzen};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

/// Default number of initial uniform-random trials before TPE engages.
const DEFAULT_STARTUP_TRIALS: usize = 10;

/// Default number of candidate points scored per decision.
const DEFAULT_EI_CANDIDATES: usize = 24;

/// Default split quantile: `n_good = ceil(gamma·√n)`.
const DEFAULT_GAMMA: f64 = 0.25;

/// Default weight of the prior in every Parzen estimator.
const DEFAULT_PRIOR_WEIGHT: f64 = 1.0;

/// A Tree-structured Parzen Estimator sampler.
///
/// Construct one with [`Tpe::new`] (Optuna-matching defaults) and hand it to a
/// study through [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler).
/// The knobs below are the only configuration; everything else is derived from
/// the study's history on each decision. See the module-level documentation
/// for the algorithm.
///
/// ```
/// use atune_core::sampler::Tpe;
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("x", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
///     ParamSpec::new("y", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// let study = Study::builder()
///     .sampler(Arc::new(Tpe::new()))
///     .budget(Budget::trials(60))
///     .create(StudyConfig::new("sphere").with_seed(0).with_space(space))
///     .unwrap();
///
/// study
///     .optimize(|ctx| {
///         let x = ctx.suggest_f64("x", -5.0..=5.0, atune_core::space::Scale::Linear)?;
///         let y = ctx.suggest_f64("y", -5.0..=5.0, atune_core::space::Scale::Linear)?;
///         Ok((x * x + y * y).into())
///     })
///     .unwrap();
///
/// // TPE concentrates near the origin, so the best is well below a random draw.
/// let best = study.best_trial().unwrap().unwrap();
/// assert!(best.single_objective_value().unwrap() < 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tpe {
    /// Trials sampled uniformly at random before TPE engages.
    startup_trials: usize,
    /// Candidate points drawn from `l` and scored per decision.
    ei_candidates: usize,
    /// The split quantile factor in `n_good = ceil(gamma·√n)`.
    gamma: f64,
    /// The prior's weight in every Parzen estimator.
    prior_weight: f64,
    /// Whether running trials are imputed with the worst objective (the liar).
    constant_liar: bool,
    /// Whether the split is feasibility-first over recorded constraints.
    constraints: bool,
}

impl Default for Tpe {
    fn default() -> Self {
        Self::new()
    }
}

impl Tpe {
    /// A TPE sampler with Optuna-matching defaults.
    ///
    /// `n_startup_trials = 10`, `n_ei_candidates = 24`, `gamma = 0.25`,
    /// `prior_weight = 1.0`, constant liar **on**, constraints **off**.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            startup_trials: DEFAULT_STARTUP_TRIALS,
            ei_candidates: DEFAULT_EI_CANDIDATES,
            gamma: DEFAULT_GAMMA,
            prior_weight: DEFAULT_PRIOR_WEIGHT,
            constant_liar: true,
            constraints: false,
        }
    }

    /// Sets how many initial trials are sampled uniformly before TPE engages.
    ///
    /// Too few and the first density models are fit on noise; the default of 10
    /// matches Optuna.
    #[must_use]
    pub const fn with_startup_trials(mut self, n: usize) -> Self {
        self.startup_trials = n;
        self
    }

    /// Sets how many candidate points are scored per decision.
    ///
    /// More candidates sharpen the argmax at linear cost; the default is 24.
    #[must_use]
    pub const fn with_ei_candidates(mut self, n: usize) -> Self {
        self.ei_candidates = if n == 0 { 1 } else { n };
        self
    }

    /// Sets the split quantile factor `gamma` in `n_good = ceil(gamma·√n)`.
    ///
    /// Larger `gamma` widens the "good" set. The raw value is retained by this
    /// infallible builder; it must be finite and in `(0, 1]` when sampling.
    #[must_use]
    pub const fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Sets the prior weight used in every Parzen estimator.
    #[must_use]
    pub const fn with_prior_weight(mut self, weight: f64) -> Self {
        self.prior_weight = weight;
        self
    }

    /// Turns the pending-aware constant liar on or off.
    ///
    /// On by default. With it off, running trials are ignored and parallel
    /// workers no longer repel from one another — useful only for isolating the
    /// effect in a test.
    #[must_use]
    pub const fn with_constant_liar(mut self, on: bool) -> Self {
        self.constant_liar = on;
        self
    }

    /// Turns the feasibility-first split over recorded constraints on or off.
    ///
    /// Off by default, which keeps the objective-only split and a raw ask-time
    /// view. On, trials whose recorded constraints all hold (**`≤ 0`
    /// satisfied**) are ordered by objective ahead of every violating trial,
    /// and violating trials are ordered by
    /// [`total_violation`](crate::pareto::total_violation), so the good set
    /// `l(x)` comes from feasible trials while any exist. A trial that recorded
    /// no constraints counts as feasible. The study then attaches constraint
    /// values to the ask-time view
    /// ([`reads_constraints`](crate::sampler::Sampler::reads_constraints)), at
    /// the cost of one state read per newly synced finished trial.
    #[must_use]
    pub const fn with_constraints(mut self, on: bool) -> Self {
        self.constraints = on;
        self
    }

    /// Whether the split is feasibility-first over recorded constraints.
    #[must_use]
    pub const fn constraints(&self) -> bool {
        self.constraints
    }

    /// Checks the configuration at the fallible sampler boundary.
    ///
    /// The public builders remain infallible for compatibility, so malformed
    /// floating-point knobs are rejected when a decision would use them. The
    /// candidate count has no arbitrary upper bound: a caller may deliberately
    /// select a large search budget, and TPE does not allocate a candidate
    /// vector proportional to that count.
    fn validate(&self) -> Result<()> {
        if self.ei_candidates == 0 {
            return Err(Error::InvalidSpace(
                "TPE EI candidate count must be at least 1".into(),
            ));
        }
        if !(self.gamma.is_finite() && self.gamma > 0.0 && self.gamma <= 1.0) {
            return Err(Error::InvalidSpace(format!(
                "TPE gamma must be finite and in (0, 1], got {}",
                self.gamma
            )));
        }
        if !self.prior_weight.is_finite() || self.prior_weight <= 0.0 {
            return Err(Error::InvalidSpace(format!(
                "TPE prior weight must be finite and positive, got {}",
                self.prior_weight
            )));
        }
        Ok(())
    }

    /// The single objective direction, or `None` if the study is not
    /// single-objective (TPE here models one objective; MOTPE is future work).
    fn single_direction(study: &StudyView) -> Option<Direction> {
        match study.directions() {
            [direction] => Some(*direction),
            _ => None,
        }
    }

    /// Gathers modelling observations for `params` from the view.
    ///
    /// Completed and pruned trials contribute their objective; running and
    /// paused trials contribute the **worst observed objective** (the constant
    /// liar) when it is enabled. A trial that recorded none of `params`, or
    /// whose objective is not finite, is skipped. With constraints on, each
    /// observation carries its total violation and pending ones the worst
    /// observed; otherwise every violation is zero.
    fn gather(&self, study: &StudyView, direction: Direction, params: &[Param<'_>]) -> Vec<Obs> {
        let mut observations = Vec::new();
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = 0.0_f64;

        for trial in study.visible() {
            let Some(value) = trial.single_objective_value() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let loss = normalize_loss(value, direction);
            worst_loss = worst_loss.max(loss);
            let violation = if self.constraints {
                total_violation(&trial.constraints)
            } else {
                0.0
            };
            worst_violation = worst_violation.max(violation);
            observations.push(Obs {
                number: trial.number.get(),
                loss,
                violation,
                coords: coords_of(trial, params),
                pending: false,
            });
        }

        if self.constant_liar && worst_loss.is_finite() {
            for trial in study.running() {
                observations.push(Obs {
                    number: trial.number.get(),
                    loss: worst_loss,
                    violation: worst_violation,
                    coords: coords_of(trial, params),
                    pending: true,
                });
            }
        }

        observations
    }

    /// Models one group of parameters jointly and returns their values.
    ///
    /// Assumes every observation in `group_obs` carries all of `params` and
    /// that there are at least [`startup_trials`](Tpe::startup_trials) completed
    /// ones — the caller checks both.
    fn model_group(
        &self,
        params: &[Param<'_>],
        mut group_obs: Vec<Obs>,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        // Split by violation, then objective: the best `n_good` are "good",
        // the rest "bad". Every violation is zero unless constraints are on,
        // which leaves the plain objective order.
        group_obs.sort_by(|a, b| {
            a.violation
                .total_cmp(&b.violation)
                .then(a.loss.total_cmp(&b.loss))
        });
        let n_good = split_point(group_obs.len(), self.gamma);
        let (good, bad) = group_obs.split_at(n_good);

        // The numeric bandwidth floor shrinks as the study accumulates
        // evidence: broad early estimates, sharp late ones (see the module
        // docs). Both `l` and `g` share it so the ratio stays well-conditioned.
        let sigma_min = sigma_floor(good.len() + bad.len());

        // Recency weights are assigned in chronological (trial-number) order,
        // so the newest trials in each set weigh most.
        let (good, good_weights) = weighted_by_recency(good);
        let (bad, bad_weights) = weighted_by_recency(bad);

        // One estimator pair per parameter, sharing the joint split.
        let mut estimators: Vec<(&str, &Distribution, ParamEstimator)> =
            Vec::with_capacity(params.len());
        for &(name, dist) in params {
            let good_draws = draws_for(name, &good, &good_weights);
            let bad_draws = draws_for(name, &bad, &bad_weights);
            let estimator =
                ParamEstimator::build(dist, &good_draws, &bad_draws, self.prior_weight, sigma_min);
            estimators.push((name, dist, estimator));
        }

        // Draw candidates from `l`, keep the one maximizing the summed log
        // ratio. The RNG is keyed on the trial number and the group's identity.
        let salt = params.first().map_or("__tpe__", |&(name, _)| name);
        let mut rng = rng_from_seed(seed_for_name(
            meta.sampler_seed,
            &format!("__tpe_relative__{salt}"),
        ));
        let mut best: Option<(f64, Vec<Draw>)> = None;
        for _ in 0..self.ei_candidates {
            let mut score = 0.0;
            let mut draws = Vec::with_capacity(estimators.len());
            for (_, _, estimator) in &estimators {
                let draw = estimator.sample(&mut rng);
                score += estimator.score(draw);
                draws.push(draw);
            }
            if best
                .as_ref()
                .is_none_or(|(best_score, _)| score > *best_score)
            {
                best = Some((score, draws));
            }
        }

        let chosen = best.map_or_else(Vec::new, |(_, draws)| draws);
        let mut values = Vec::with_capacity(estimators.len());
        for ((name, dist, _), draw) in estimators.iter().zip(chosen) {
            values.push(((*name).to_owned(), draw_to_value(dist, draw)?));
        }
        Ok(values)
    }

    /// The uniform draw for a parameter still in its startup phase — exactly
    /// what [`Random`](crate::sampler::Random) would produce.
    fn uniform(meta: &TrialMeta, name: &str, dist: &Distribution) -> Result<ParamValue> {
        Random::new().draw(meta.sampler_seed, name, dist)
    }
}

/// A parameter to model: its name and the distribution to model it in.
type Param<'a> = (&'a str, &'a Distribution);

/// One observation feeding the density models.
#[derive(Debug, Clone)]
struct Obs {
    /// The trial number, for recency ordering.
    number: u64,
    /// Direction-normalized objective (smaller is better); the liar's is the
    /// worst observed.
    loss: f64,
    /// Total constraint violation, `0` when feasible or not modelled; the
    /// liar's is the worst observed.
    violation: f64,
    /// This trial's coordinate for each modelled parameter, in the internal
    /// representation.
    coords: BTreeMap<String, Draw>,
    /// Whether this is an imputed running trial rather than a real one.
    pending: bool,
}

/// A parameter's coordinate in the representation the estimators consume.
#[derive(Debug, Clone, Copy)]
enum Draw {
    /// A numeric parameter's unit coordinate in `[0, 1]`.
    Unit(f64),
    /// A categorical or boolean parameter's choice index.
    Cat(u32),
}

/// A good/bad estimator pair for one parameter.
#[derive(Debug, Clone)]
enum ParamEstimator {
    /// A numeric parameter, modelled by truncated-Gaussian mixtures.
    Numeric {
        /// Density over the good trials.
        good: NumericParzen,
        /// Density over the bad trials.
        bad: NumericParzen,
    },
    /// A categorical or boolean parameter, modelled by weighted categoricals.
    Categorical {
        /// Density over the good trials.
        good: CategoricalParzen,
        /// Density over the bad trials.
        bad: CategoricalParzen,
    },
}

impl ParamEstimator {
    /// Builds the pair for `dist` from good and bad `(draw, weight)` sets.
    ///
    /// `sigma_min` is the numeric bandwidth floor (ignored for categoricals).
    fn build(
        dist: &Distribution,
        good: &[(Draw, f64)],
        bad: &[(Draw, f64)],
        prior_weight: f64,
        sigma_min: f64,
    ) -> Self {
        if let Some(k) = categories(dist) {
            let g: Vec<(u32, f64)> = good
                .iter()
                .filter_map(|&(d, w)| draw_cat(d).map(|c| (c, w)))
                .collect();
            let b: Vec<(u32, f64)> = bad
                .iter()
                .filter_map(|&(d, w)| draw_cat(d).map(|c| (c, w)))
                .collect();
            Self::Categorical {
                good: CategoricalParzen::build(&g, k, prior_weight),
                bad: CategoricalParzen::build(&b, k, prior_weight),
            }
        } else {
            let g: Vec<(f64, f64)> = good
                .iter()
                .filter_map(|&(d, w)| draw_unit(d).map(|u| (u, w)))
                .collect();
            let b: Vec<(f64, f64)> = bad
                .iter()
                .filter_map(|&(d, w)| draw_unit(d).map(|u| (u, w)))
                .collect();
            Self::Numeric {
                good: NumericParzen::build(&g, prior_weight, sigma_min),
                bad: NumericParzen::build(&b, prior_weight, sigma_min),
            }
        }
    }

    /// Draws a candidate from `l` (the good estimator).
    fn sample(&self, rng: &mut ChaCha8Rng) -> Draw {
        match self {
            Self::Numeric { good, .. } => Draw::Unit(good.sample(rng)),
            Self::Categorical { good, .. } => Draw::Cat(good.sample(rng)),
        }
    }

    /// The acquisition score `log l(x) − log g(x)` at `draw`.
    ///
    /// **Good density in the numerator**: a higher score is a point that looks
    /// more like the good trials and less like the bad ones. Maximizing this is
    /// the whole of TPE; a sign flip here would search *away* from the good
    /// region while still running, which is the classic silent TPE bug this
    /// crate unit-tests against.
    fn score(&self, draw: Draw) -> f64 {
        match (self, draw) {
            (Self::Numeric { good, bad }, Draw::Unit(x)) => {
                good.log_density(x) - bad.log_density(x)
            }
            (Self::Categorical { good, bad }, Draw::Cat(c)) => {
                good.log_density(c) - bad.log_density(c)
            }
            // Kind mismatch cannot arise (draws come from this same estimator);
            // scoring it neutrally keeps the function total.
            _ => 0.0,
        }
    }
}

impl super::Sampler for Tpe {
    /// [`with_constraints`](Tpe::with_constraints): only a feasibility-first
    /// split needs the recorded constraint values on its view.
    fn reads_constraints(&self) -> bool {
        self.constraints
    }

    /// The study's declared space, or the intersection of the visible trials'
    /// parameters for a define-by-run study.
    ///
    /// Identical in shape to [`Random`](crate::sampler::Random): a declared
    /// space is returned verbatim, and an inferred one keeps only the
    /// parameters every visible trial recorded compatibly, name-ordered. The
    /// group decomposition then runs inside
    /// [`sample_relative`](crate::sampler::Sampler::sample_relative); for a
    /// co-occurring space it is a single group.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a recorded
    /// parameter name is empty, which no writer of this crate produces, or if
    /// one of the sampler's configuration knobs is invalid.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.validate()?;
        match study.space() {
            Some(declared) => Ok(declared.clone()),
            None => intersection_space(study),
        }
    }

    /// Samples the joint space with multivariate, group-decomposed TPE.
    ///
    /// Each co-occurrence group is modelled jointly and the constant liar folds
    /// in the pending trials; a group short of `n_startup_trials` completed
    /// observations (including the whole study during startup) is drawn
    /// uniformly. Every returned value lies in its declared support, because it
    /// is produced through [`Distribution::from_unit`] or a valid choice index.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a declared
    /// distribution is malformed or one of the sampler's configuration knobs
    /// is invalid.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.validate()?;
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }

        let params: Vec<Param<'_>> = space
            .iter()
            .map(|spec| (spec.name(), spec.distribution()))
            .collect();

        // TPE models a single objective; anything else is uniform for now.
        let Some(direction) = Self::single_direction(study) else {
            for &(name, dist) in &params {
                assignment.insert(name, Self::uniform(trial, name, dist)?);
            }
            return Ok(assignment);
        };

        let observations = self.gather(study, direction, &params);
        let groups = decompose(&params, study);

        for group in groups {
            let group_params: Vec<Param<'_>> = group
                .iter()
                .filter_map(|name| space.distribution(name).map(|dist| (name.as_str(), dist)))
                .collect();

            let group_obs: Vec<Obs> = observations
                .iter()
                .filter(|obs| group.iter().all(|name| obs.coords.contains_key(name)))
                .cloned()
                .collect();
            let completed = group_obs.iter().filter(|obs| !obs.pending).count();

            if completed < self.startup_trials {
                for &(name, dist) in &group_params {
                    assignment.insert(name, Self::uniform(trial, name, dist)?);
                }
            } else {
                for (name, value) in self.model_group(&group_params, group_obs, trial)? {
                    assignment.insert(name, value);
                }
            }
        }

        Ok(assignment)
    }

    /// Samples one parameter with univariate TPE — the fallback for a parameter
    /// the relative space did not cover, or one outside any joint group.
    ///
    /// Uses the same joint split (by trial objective) and the same constant
    /// liar as the relative path, over the trials that recorded this parameter.
    /// Below the startup threshold it is the uniform
    /// [`Random`](crate::sampler::Random) draw.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
    /// malformed or one of the sampler's configuration knobs is invalid.
    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.validate()?;
        let Some(direction) = Self::single_direction(study) else {
            return Self::uniform(trial, name, dist);
        };

        let params = [(name, dist)];
        let observations = self.gather(study, direction, &params);
        let group_obs: Vec<Obs> = observations
            .into_iter()
            .filter(|obs| obs.coords.contains_key(name))
            .collect();
        let completed = group_obs.iter().filter(|obs| !obs.pending).count();

        if completed < self.startup_trials {
            return Self::uniform(trial, name, dist);
        }
        let mut values = self.model_group(&params, group_obs, trial)?;
        // Exactly one parameter was modelled.
        match values.pop() {
            Some((_, value)) => Ok(value),
            None => Self::uniform(trial, name, dist),
        }
    }

    /// A no-op, and deliberately so: TPE holds no persistable state.
    ///
    /// Everything it knows is recomputed from the
    /// [`StudyView`](crate::study::StudyView) each decision, so there is nothing
    /// to write. See the module-level documentation — this is what makes a
    /// journal reopen continue identically.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<crate::storage::StateBlob>> {
        Ok(None)
    }

    /// A no-op.
    ///
    /// TPE derives its candidate RNG from
    /// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), so
    /// there is no auxiliary randomness for a reseed to move — the same argument
    /// [`Random::reseed`](crate::sampler::Random) documents. Change the study
    /// seed to change what a study samples.
    fn reseed(&self, _seed: u64) {}
}

/// Maps an objective to a loss where **smaller is better**, per direction.
fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// This trial's coordinate for each of `params` it recorded.
fn coords_of(trial: &FrozenTrial, params: &[Param<'_>]) -> BTreeMap<String, Draw> {
    let mut coords = BTreeMap::new();
    for &(name, dist) in params {
        if let Some(value) = trial.params.get(name)
            && let Some(draw) = value_to_draw(dist, value)
        {
            coords.insert(name.to_owned(), draw);
        }
    }
    coords
}

/// Encodes a recorded value into the estimator representation, or `None` if it
/// cannot be placed in `dist` (a drifted bound, a kind mismatch).
fn value_to_draw(dist: &Distribution, value: &ParamValue) -> Option<Draw> {
    if categories(dist).is_some() {
        match value {
            ParamValue::Cat(index) => Some(Draw::Cat(*index)),
            ParamValue::Bool(flag) => Some(Draw::Cat(u32::from(*flag))),
            _ => None,
        }
    } else {
        dist.to_unit(value).ok().map(Draw::Unit)
    }
}

/// Decodes an estimator draw into a support value.
fn draw_to_value(dist: &Distribution, draw: Draw) -> Result<ParamValue> {
    match draw {
        Draw::Unit(u) => dist.from_unit(u),
        Draw::Cat(c) => match dist {
            Distribution::Bool => Ok(ParamValue::Bool(c == 1)),
            _ => Ok(ParamValue::Cat(c)),
        },
    }
}

/// The number of categories if `dist` is categorical or boolean, else `None`.
fn categories(dist: &Distribution) -> Option<u32> {
    match dist {
        Distribution::Cat { choices } => Some(choices.count()),
        Distribution::Bool => Some(2),
        Distribution::Float { .. } | Distribution::Int { .. } => None,
    }
}

/// The unit coordinate of a numeric draw.
const fn draw_unit(draw: Draw) -> Option<f64> {
    match draw {
        Draw::Unit(u) => Some(u),
        Draw::Cat(_) => None,
    }
}

/// The choice index of a categorical draw.
const fn draw_cat(draw: Draw) -> Option<u32> {
    match draw {
        Draw::Cat(c) => Some(c),
        Draw::Unit(_) => None,
    }
}

/// `n_good = ceil(gamma·√n)`, clamped so both sets are non-empty for `n ≥ 2`.
///
/// A `NaN` `gamma` is treated as the default rather than passed through.
/// [`f64::clamp`] returns `NaN` for a `NaN` input, and `NaN as usize` is `0`,
/// so the split would silently be *empty*: `l(x)` would collapse to its prior
/// while `g(x)` kept every observation, and maximizing `log l − log g` would
/// then search **away** from everything the study has learned. That is the
/// failure [`ParamEstimator::score`] warns about, reached through a knob whose
/// own documentation promises the value is "clamped into `(0, 1]`" — so make
/// that promise true here, where the clamp actually happens.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "trial counts are far below 2^53 and the value is clamped into [1, n-1] before the cast"
)]
fn split_point(n: usize, gamma: f64) -> usize {
    if n <= 1 {
        return n;
    }
    let gamma = if gamma.is_nan() { DEFAULT_GAMMA } else { gamma };
    let gamma = gamma.clamp(f64::MIN_POSITIVE, 1.0);
    let raw = (gamma * (n as f64).sqrt()).ceil();
    let clamped = raw.clamp(1.0, (n - 1) as f64);
    clamped as usize
}

/// The numeric bandwidth floor for a group of `n` observations.
///
/// Shrinks as `1/n`, clamped into `[0.005, 1]`: with little evidence the
/// estimators stay smooth (a broad minimum bandwidth), and as the study grows
/// they are allowed to sharpen onto a converging cluster. This is an in-house
/// choice — Optuna derives its base bandwidth differently — validated by the
/// quality oracle rather than by matching a formula.
#[allow(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
fn sigma_floor(n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    (1.0 / n as f64).clamp(0.005, 1.0)
}

/// Splits observations by trial number (oldest first) and attaches the recency
/// weight ramp Optuna's `default_weights` produces.
fn weighted_by_recency(set: &[Obs]) -> (Vec<Obs>, Vec<f64>) {
    let mut ordered = set.to_vec();
    ordered.sort_by_key(|obs| obs.number);
    let weights = recency_weights(ordered.len());
    (ordered, weights)
}

/// The recency weight ramp: the oldest trials rise linearly from `1/n` to `1`,
/// the newest 25 stay at `1`. Matches Optuna's `default_weights`.
#[allow(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
fn recency_weights(n: usize) -> Vec<f64> {
    /// The number of most-recent trials held at full weight.
    const FLAT: usize = 25;
    if n == 0 {
        return Vec::new();
    }
    if n < FLAT {
        return vec![1.0; n];
    }
    let ramp = n - FLAT;
    let start = 1.0 / (n as f64);
    let mut weights = Vec::with_capacity(n);
    for i in 0..ramp {
        // `np.linspace(start, 1.0, ramp)`: a single point is `start`.
        let value = if ramp == 1 {
            start
        } else {
            start + (i as f64 / (ramp as f64 - 1.0)) * (1.0 - start)
        };
        weights.push(value);
    }
    weights.resize(n, 1.0);
    weights
}

/// The `(draw, weight)` pairs of `name` across a weighted observation set.
fn draws_for(name: &str, set: &[Obs], weights: &[f64]) -> Vec<(Draw, f64)> {
    set.iter()
        .zip(weights)
        .filter_map(|(obs, &weight)| obs.coords.get(name).map(|&draw| (draw, weight)))
        .collect()
}

/// Partitions `params` into co-occurrence groups.
///
/// Two parameters share a group exactly when the set of visible trials that
/// recorded them is identical. The result is deterministic: groups are ordered
/// by their (sorted) trial-number signature, parameters within a group keep the
/// order of `params`.
fn decompose(params: &[Param<'_>], study: &StudyView) -> Vec<Vec<String>> {
    // Signature of each parameter: the visible trial numbers that recorded it.
    let mut groups: BTreeMap<Vec<u64>, Vec<String>> = BTreeMap::new();
    for &(name, _) in params {
        let signature: Vec<u64> = study
            .visible()
            .filter(|trial| trial.params.contains(name))
            .map(|trial| trial.number.get())
            .collect();
        groups.entry(signature).or_default().push(name.to_owned());
    }
    groups.into_values().collect()
}

/// The intersection of the parameter sets of the visible trials — the inferred
/// relative space for a define-by-run study, matching
/// [`Random`](crate::sampler::Random).
fn intersection_space(study: &StudyView) -> Result<SpaceSchema> {
    let mut visible = study.visible();
    let Some(first) = visible.next() else {
        return Ok(SpaceSchema::empty());
    };

    let mut common: BTreeMap<&str, &Distribution> = first
        .distributions
        .iter()
        .map(|(name, dist)| (name.as_str(), dist))
        .collect();

    for trial in visible {
        if common.is_empty() {
            break;
        }
        common.retain(|name, dist| {
            trial
                .distributions
                .get(*name)
                .is_some_and(|other| dist.is_compatible_with(other))
        });
    }

    let mut schema = SpaceSchema::empty();
    for (name, dist) in common {
        schema.declare(name, dist.clone())?;
    }
    Ok(schema)
}

#[cfg(test)]
mod tests;
