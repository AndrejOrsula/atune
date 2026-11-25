use super::Tpe;
use super::config::{DEFAULT_GAMMA, LINEAR_SPLIT_CAP, SHARPEN_AFTER};
use super::joint::{DimSpec, JointParzen};
use super::parzen::{Bandwidth, CategoricalParzen, NumericParzen};
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::pareto::ViolationRank;
use crate::sampler::{Random, Sampler};
use crate::seed;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::trial::{FrozenTrial, TrialMeta};
use crate::view::StudyView;
use rand_chacha::ChaCha8Rng;
use std::borrow::Borrow;
use std::collections::BTreeMap;

impl Tpe {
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

    /// Splits a group's observations into the good and bad sets.
    ///
    /// The split size is computed from the **completed** observations only,
    /// and an imputed pending row (the constant liar) ranks after every
    /// completed one, so a pending row never enters the good set — Optuna's
    /// rule, which counts `n_below` over non-running trials and appends running
    /// ones to the above set. Single-objective rows rank by violation, then
    /// objective (every violation is zero unless constraints are on, which
    /// leaves the plain objective order); the opt-in MOTPE split ranks by
    /// nondomination instead.
    fn split_good_bad<T: Borrow<Observation>>(
        &self,
        mut group_obs: Vec<T>,
    ) -> Result<(Vec<T>, Vec<T>)> {
        let n_ranked = group_obs
            .iter()
            .filter(|obs| !Borrow::<Observation>::borrow(*obs).pending)
            .count();
        let n_good = if self.linear_split {
            linear_split_point(n_ranked)
        } else {
            split_point(n_ranked, self.gamma)
        };
        if self.hssp
            && group_obs
                .first()
                .is_some_and(|obs| obs.borrow().losses.len() > 1)
        {
            return super::motpe::split_multi_objective(group_obs, n_good);
        }
        group_obs.sort_by(|a, b| {
            let (a, b) = (a.borrow(), b.borrow());
            a.pending
                .cmp(&b.pending)
                .then(a.violation.cmp(&b.violation))
                .then(a.loss.total_cmp(&b.loss))
        });
        let bad = group_obs.split_off(n_good);
        Ok((group_obs, bad))
    }

    /// Models one group of parameters jointly and returns their values.
    ///
    /// Assumes every observation in `group_obs` carries all of `params` and
    /// that there are at least [`startup_trials`](Tpe::startup_trials) completed
    /// ones — the caller checks both.
    fn model_group<T: Borrow<Observation>>(
        &self,
        params: &[Param<'_>],
        group_obs: Vec<T>,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        let (good, bad) = self.split_good_bad(group_obs)?;

        // With Optuna bandwidths off, the numeric bandwidth floor shrinks as
        // the study accumulates evidence: broad early estimates, sharp late
        // ones (see the module docs). Both `l` and `g` share it so the ratio
        // stays well-conditioned.
        // The default Optuna rule clips each estimator by its own count instead.
        let bandwidth = if self.optuna_bandwidth {
            Bandwidth::Optuna
        } else {
            Bandwidth::Floor(sigma_floor(good.len() + bad.len()))
        };

        // Recency weights are assigned in chronological (trial-number) order,
        // so the newest trials in each set weigh most.
        let (good, good_weights) = if self.hssp
            && good
                .first()
                .is_some_and(|obs| obs.borrow().losses.len() > 1)
        {
            let mut ordered = good;
            ordered.sort_by_key(|obs| obs.borrow().number);
            let weights = vec![1.0; ordered.len()];
            (ordered, weights)
        } else {
            weighted_by_recency(good)
        };
        let (bad, bad_weights) = weighted_by_recency(bad);

        if self.multivariate {
            return self.model_joint(
                params,
                (&good, &good_weights),
                (&bad, &bad_weights),
                bandwidth,
                meta,
            );
        }

        self.model_marginals(
            params,
            (&good, &good_weights),
            (&bad, &bad_weights),
            bandwidth,
            meta,
        )
    }

    fn model_marginals<T: Borrow<Observation>>(
        &self,
        params: &[Param<'_>],
        good: (&[T], &[f64]),
        bad: (&[T], &[f64]),
        bandwidth: Bandwidth,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        // One estimator pair per parameter, sharing the joint split.
        let mut estimators: Vec<(&str, &Distribution, ParamEstimator)> =
            Vec::with_capacity(params.len());
        for &(name, dist) in params {
            let good_draws = draws_for(name, good.0, good.1);
            let bad_draws = draws_for(name, bad.0, bad.1);
            let estimator = ParamEstimator::new_with_bandwidth_and_discrete_kernels(
                dist,
                &good_draws,
                &bad_draws,
                self.prior_weight,
                bandwidth,
                self.discrete_kernels,
            );
            estimators.push((name, dist, estimator));
        }

        // Draw candidates from `l`, keep the one maximizing the summed log
        // ratio. The RNG is keyed on the trial number and the group's identity.
        let mut rng = candidate_rng(params, meta);
        let mut best: Option<(f64, Vec<Draw>)> = None;
        for _ in 0..self.ei_candidates {
            let mut score = 0.0;
            let mut draws = Vec::with_capacity(estimators.len());
            for (_, _, estimator) in &estimators {
                let draw = estimator.sample(&mut rng);
                score += estimator.score_with(draw, self.log_scoring);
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

    /// The [`with_multivariate`](Tpe::with_multivariate) half of
    /// [`model_group`](Tpe::model_group): one mixture of product kernels over
    /// the good set and one over the bad set, candidates drawn jointly from
    /// `l`, the argmax of `log l − log g` kept.
    ///
    /// Takes the recency-ordered sets and weights the caller already built, and
    /// the same candidate RNG, so the split, the liar and the seeding are the
    /// per-parameter path's.
    fn model_joint<T: Borrow<Observation>>(
        &self,
        params: &[Param<'_>],
        good: (&[T], &[f64]),
        bad: (&[T], &[f64]),
        bandwidth: Bandwidth,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        let specs: Vec<DimSpec> = params
            .iter()
            .map(|&(_, dist)| dim_spec(dist, self.discrete_kernels))
            .collect();
        let l = JointParzen::new(
            &specs,
            &joint_rows(params, good.0, good.1),
            self.prior_weight,
            bandwidth,
        );
        let g = JointParzen::new(
            &specs,
            &joint_rows(params, bad.0, bad.1),
            self.prior_weight,
            bandwidth,
        );

        let mut rng = candidate_rng(params, meta);
        // Sharpening refines around the observed optimum, so it stands aside
        // once the space has moved: an open range that grew holds its optimum
        // outside the region observed so far, and narrow kernels would creep
        // toward it instead of jumping.
        let moved = good.0.iter().chain(bad.0).any(|obs| obs.borrow().moved);
        let sharpen = self.sharpening && !moved;
        let sharpened = if sharpen {
            // Sharpened twins once the group has the evidence; before that
            // the twins are `l` and `g` themselves.
            (good.0.len() + bad.0.len() >= SHARPEN_AFTER).then(|| {
                let bandwidth = Bandwidth::Sharpened(specs.len());
                (
                    JointParzen::new(
                        &specs,
                        &joint_rows(params, good.0, good.1),
                        self.prior_weight,
                        bandwidth,
                    ),
                    JointParzen::new(
                        &specs,
                        &joint_rows(params, bad.0, bad.1),
                        self.prior_weight,
                        bandwidth,
                    ),
                )
            })
        } else {
            None
        };
        let best = self.joint_candidates(&l, &g, sharpen, sharpened.as_ref(), &mut rng);

        let chosen = best.map_or_else(Vec::new, |(_, draws)| draws);
        let mut values = Vec::with_capacity(params.len());
        for (&(name, dist), draw) in params.iter().zip(chosen) {
            values.push((name.to_owned(), draw_to_value(dist, draw)?));
        }
        Ok(values)
    }

    fn joint_candidates(
        &self,
        l: &JointParzen,
        g: &JointParzen,
        sharpen: bool,
        sharpened: Option<&(JointParzen, JointParzen)>,
        rng: &mut ChaCha8Rng,
    ) -> Option<(f64, Vec<Draw>)> {
        let (sharp_l, sharp_g) = sharpened.map_or((l, g), |(l, g)| (l, g));
        let count = if sharpen {
            self.ei_candidates.saturating_mul(2)
        } else {
            self.ei_candidates
        };
        let mut best: Option<(f64, Vec<Draw>)> = None;
        for i in 0..count {
            let draws = if sharpen && i % 2 != 0 {
                sharp_l.sample(rng)
            } else {
                l.sample(rng)
            };
            let (score_l, score_g) = if sharpen { (sharp_l, sharp_g) } else { (l, g) };
            let score = score_l.log_density(&draws, self.log_scoring)
                - score_g.log_density(&draws, self.log_scoring);
            if best
                .as_ref()
                .is_none_or(|(best_score, _)| score > *best_score)
            {
                best = Some((score, draws));
            }
        }
        best
    }

    /// The uniform draw for a parameter still in its startup phase — exactly
    /// what [`Random`](crate::sampler::Random) would produce.
    pub(super) fn uniform(meta: &TrialMeta, name: &str, dist: &Distribution) -> Result<ParamValue> {
        Random::new().draw(meta.sampler_seed, name, dist)
    }
}

/// A parameter to model: its name and the distribution to model it in.
pub(super) type Param<'parameter> = (&'parameter str, &'parameter Distribution);

/// One observation feeding the density models.
#[derive(Debug, Clone)]
pub(super) struct Observation {
    /// The trial number, for recency ordering.
    pub(super) number: u64,
    /// Direction-normalized objective (smaller is better); the liar's is the
    /// worst observed.
    pub(super) loss: f64,
    /// Direction-normalized objective vector for the optional MOTPE split.
    pub(super) losses: Vec<f64>,
    /// Total constraint violation, `0` when feasible or not modelled; the
    /// liar's is the worst observed.
    pub(super) violation: ViolationRank,
    /// This trial's coordinate for each modelled parameter, in the internal
    /// representation.
    pub(super) coords: BTreeMap<String, Draw>,
    /// Whether this is an imputed running trial rather than a real one.
    pub(super) pending: bool,
    /// Whether the trial drew a modelled parameter from a distribution other
    /// than the one now modelled — a range that grew or moved since.
    pub(super) moved: bool,
}

/// A parameter's coordinate in the representation the estimators consume.
#[derive(Debug, Clone, Copy)]
pub(super) enum Draw {
    /// A numeric parameter's unit coordinate in `[0, 1]`.
    Unit(f64),
    /// A categorical or boolean parameter's choice index.
    Cat(u32),
}

/// A good/bad estimator pair for one parameter.
#[derive(Debug, Clone)]
pub(super) enum ParamEstimator {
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
    /// An integer, stepped, categorical or boolean parameter under
    /// [`with_discrete_kernels`](Tpe::with_discrete_kernels): a one-dimensional
    /// mixture of grid-cell or Aitchison–Aitken kernels.
    Kernel {
        /// Density over the good trials.
        good: JointParzen,
        /// Density over the bad trials.
        bad: JointParzen,
    },
}

impl ParamEstimator {
    /// [`new_with_bandwidth_and_discrete_kernels`](Self::new_with_bandwidth_and_discrete_kernels) with the default kernels.
    #[cfg(test)]
    fn new(
        dist: &Distribution,
        good: &[(Draw, f64)],
        bad: &[(Draw, f64)],
        prior_weight: f64,
        sigma_min: f64,
    ) -> Self {
        Self::new_with_bandwidth_and_discrete_kernels(
            dist,
            good,
            bad,
            prior_weight,
            sigma_min,
            false,
        )
    }

    /// Builds the pair for `dist` from good and bad `(draw, weight)` sets.
    ///
    /// `bandwidth` is the numeric bandwidth rule (ignored for categoricals).
    /// With `discrete_kernels` set, an integer, stepped, categorical or
    /// boolean parameter gets Optuna's grid-cell or Aitchison–Aitken kernels;
    /// a continuous float always gets the default estimator.
    pub(super) fn new_with_bandwidth_and_discrete_kernels(
        dist: &Distribution,
        good: &[(Draw, f64)],
        bad: &[(Draw, f64)],
        prior_weight: f64,
        bandwidth: impl Into<Bandwidth>,
        discrete_kernels: bool,
    ) -> Self {
        let bandwidth: Bandwidth = bandwidth.into();
        if discrete_kernels && (categories(dist).is_some() || is_discrete_numeric(dist)) {
            let spec = [dim_spec(dist, true)];
            let rows = |set: &[(Draw, f64)]| -> Vec<(Vec<Draw>, f64)> {
                set.iter()
                    .map(|&(draw, weight)| (vec![draw], weight))
                    .collect()
            };
            return Self::Kernel {
                good: JointParzen::new(&spec, &rows(good), prior_weight, bandwidth),
                bad: JointParzen::new(&spec, &rows(bad), prior_weight, bandwidth),
            };
        }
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
                good: CategoricalParzen::new(&g, k, prior_weight),
                bad: CategoricalParzen::new(&b, k, prior_weight),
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
                good: NumericParzen::new(&g, prior_weight, bandwidth),
                bad: NumericParzen::new(&b, prior_weight, bandwidth),
            }
        }
    }

    /// Draws a candidate from `l` (the good estimator).
    pub(super) fn sample(&self, rng: &mut ChaCha8Rng) -> Draw {
        match self {
            Self::Numeric { good, .. } => Draw::Unit(good.sample(rng)),
            Self::Categorical { good, .. } => Draw::Cat(good.sample(rng)),
            Self::Kernel { good, .. } => {
                good.sample(rng).first().copied().unwrap_or(Draw::Unit(0.5))
            }
        }
    }

    /// The linear-sum [`score_with`](Self::score_with), as the default
    /// sampler computes it.
    #[cfg(test)]
    fn score(&self, draw: Draw) -> f64 {
        self.score_with(draw, false)
    }

    /// The acquisition score `log l(x) − log g(x)` at `draw`.
    ///
    /// **Good density in the numerator**: a higher score is a point that looks
    /// more like the good trials and less like the bad ones. Maximizing this is
    /// the whole of TPE; a sign flip here would search *away* from the good
    /// region while still running, which is the classic silent TPE bug this
    /// crate unit-tests against.
    ///
    /// With `log_space` set ([`with_log_scoring`](Tpe::with_log_scoring)) each
    /// density is summed in log space rather than linearly.
    pub(super) fn score_with(&self, draw: Draw, log_space: bool) -> f64 {
        match (self, draw) {
            (Self::Numeric { good, bad }, Draw::Unit(x)) => {
                if log_space {
                    good.log_density_log_space(x) - bad.log_density_log_space(x)
                } else {
                    good.log_density(x) - bad.log_density(x)
                }
            }
            (Self::Categorical { good, bad }, Draw::Cat(c)) => {
                if log_space {
                    good.log_density_log_space(c) - bad.log_density_log_space(c)
                } else {
                    good.log_density(c) - bad.log_density(c)
                }
            }
            (Self::Kernel { good, bad }, draw) => {
                good.log_density(&[draw], log_space) - bad.log_density(&[draw], log_space)
            }
            // Kind mismatch cannot arise (draws come from this same estimator);
            // scoring it neutrally keeps the function total.
            _ => 0.0,
        }
    }
}

impl Sampler for Tpe {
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

        if let Some(value) = sample_single_relative(self, study, trial, &params)? {
            return Ok(value);
        }

        let Some(observations) = gather_relative(self, study, &params) else {
            for &(name, dist) in &params {
                assignment.insert(name, Self::uniform(trial, name, dist)?);
            }
            return Ok(assignment);
        };
        sample_groups(self, study, trial, space, &params, &observations)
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
            return sample_multi_independent(self, study, trial, name, dist);
        };

        if !self.multivariate {
            return self.sample_single(study, direction, trial, name, dist);
        }

        sample_joint_independent(self, study, direction, trial, name, dist)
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
    fn state(&self) -> Result<Option<StateBlob>> {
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

fn sample_single_relative(
    sampler: &Tpe,
    study: &StudyView,
    trial: &TrialMeta,
    params: &[Param<'_>],
) -> Result<Option<Assignment>> {
    if !sampler.multivariate
        && let [(name, dist)] = params
        && let Some(direction) = Tpe::single_direction(study)
    {
        let mut assignment = Assignment::new();
        assignment.insert(
            *name,
            sampler.sample_single(study, direction, trial, name, dist)?,
        );
        return Ok(Some(assignment));
    }
    Ok(None)
}

fn gather_relative(
    sampler: &Tpe,
    study: &StudyView,
    params: &[Param<'_>],
) -> Option<Vec<Observation>> {
    match Tpe::single_direction(study) {
        Some(direction) => Some(sampler.gather(study, direction, params)),
        None if sampler.hssp && study.directions().len() > 1 => {
            Some(sampler.gather_multi(study, params))
        }
        None => None,
    }
}

fn sample_groups(
    sampler: &Tpe,
    study: &StudyView,
    trial: &TrialMeta,
    space: &SpaceSchema,
    params: &[Param<'_>],
    observations: &[Observation],
) -> Result<Assignment> {
    let mut assignment = Assignment::new();
    let groups = decompose(params, study);
    for group in groups {
        let group_params: Vec<Param<'_>> = group
            .iter()
            .filter_map(|name| space.distribution(name).map(|dist| (name.as_str(), dist)))
            .collect();
        let group_obs: Vec<&Observation> = observations
            .iter()
            .filter(|obs| group.iter().all(|name| obs.coords.contains_key(name)))
            .collect();
        let completed = group_obs.iter().filter(|obs| !obs.pending).count();
        if completed < sampler.startup_trials {
            for &(name, dist) in &group_params {
                assignment.insert(name, Tpe::uniform(trial, name, dist)?);
            }
        } else {
            for (name, value) in sampler.model_group(&group_params, group_obs, trial)? {
                assignment.insert(name, value);
            }
        }
    }
    Ok(assignment)
}

fn sample_multi_independent(
    sampler: &Tpe,
    study: &StudyView,
    trial: &TrialMeta,
    name: &str,
    dist: &Distribution,
) -> Result<ParamValue> {
    if !sampler.hssp || study.directions().len() <= 1 {
        return Tpe::uniform(trial, name, dist);
    }
    let params = [(name, dist)];
    let observations = sampler.gather_multi(study, &params);
    let completed = observations.iter().filter(|obs| !obs.pending).count();
    if completed < sampler.startup_trials {
        return Tpe::uniform(trial, name, dist);
    }
    let mut values = sampler.model_group(&params, observations, trial)?;
    values
        .pop()
        .map_or_else(|| Tpe::uniform(trial, name, dist), |(_, value)| Ok(value))
}

fn sample_joint_independent(
    sampler: &Tpe,
    study: &StudyView,
    direction: Direction,
    trial: &TrialMeta,
    name: &str,
    dist: &Distribution,
) -> Result<ParamValue> {
    let params = [(name, dist)];
    let observations = sampler.gather(study, direction, &params);
    let group_obs: Vec<Observation> = observations
        .into_iter()
        .filter(|obs| obs.coords.contains_key(name))
        .collect();
    let completed = group_obs.iter().filter(|obs| !obs.pending).count();
    if completed < sampler.startup_trials {
        return Tpe::uniform(trial, name, dist);
    }
    let mut values = sampler.model_group(&params, group_obs, trial)?;
    // Exactly one parameter was modelled.
    match values.pop() {
        Some((_, value)) => Ok(value),
        None => Tpe::uniform(trial, name, dist),
    }
}

/// Maps an objective to a loss where **smaller is better**, per direction.
pub(super) fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// This trial's coordinate for each of `params` it recorded.
pub(super) fn coords_of(trial: &FrozenTrial, params: &[Param<'_>]) -> BTreeMap<String, Draw> {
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

/// Whether `trial` recorded any of `params` under a distribution other than
/// the one modelled now.
pub(super) fn moved(trial: &FrozenTrial, params: &[Param<'_>]) -> bool {
    params.iter().any(|&(name, dist)| {
        trial
            .distributions
            .get(name)
            .is_some_and(|recorded| recorded != dist)
    })
}

/// Encodes a recorded value into the estimator representation, or `None` if it
/// cannot be placed in `dist` (a drifted bound, a kind mismatch).
pub(super) fn value_to_draw(dist: &Distribution, value: &ParamValue) -> Option<Draw> {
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
pub(super) fn draw_to_value(dist: &Distribution, draw: Draw) -> Result<ParamValue> {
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

/// Whether `dist` is numeric with a finite grid: any integer, or a stepped
/// float.
const fn is_discrete_numeric(dist: &Distribution) -> bool {
    matches!(
        dist,
        Distribution::Int { .. } | Distribution::Float { step: Some(_), .. }
    )
}

/// The kernel a joint mixture uses for `dist`.
fn dim_spec(dist: &Distribution, discrete_kernels: bool) -> DimSpec {
    match categories(dist) {
        Some(count) => DimSpec::Categorical {
            count,
            aitchison_aitken: discrete_kernels,
        },
        None if discrete_kernels && is_discrete_numeric(dist) => DimSpec::Discrete(dist.clone()),
        None => DimSpec::Continuous,
    }
}

/// One `(draws, weight)` row per observation carrying every one of `params`,
/// draws in `params` order, for a [`JointParzen`].
fn joint_rows<T: Borrow<Observation>>(
    params: &[Param<'_>],
    set: &[T],
    weights: &[f64],
) -> Vec<(Vec<Draw>, f64)> {
    set.iter()
        .zip(weights)
        .filter_map(|(obs, &weight)| {
            let draws: Option<Vec<Draw>> = params
                .iter()
                .map(|&(name, _)| obs.borrow().coords.get(name).copied())
                .collect();
            draws.map(|draws| (draws, weight))
        })
        .collect()
}

/// The candidate RNG of one decision, keyed on the trial's sampler seed and
/// the group's first parameter.
pub(super) fn candidate_rng(params: &[Param<'_>], meta: &TrialMeta) -> ChaCha8Rng {
    let salt = params.first().map_or("__tpe__", |&(name, _)| name);
    seed::rng_from_seed(seed::seed_for_name(
        meta.sampler_seed,
        &format!("__tpe_relative__{salt}"),
    ))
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
/// Uncapped, unlike Optuna's `hyperopt_default_gamma`,
/// `min(ceil(0.25·√n), 25)`: this is atune's earlier default, which the
/// `false` builders restore bit for bit ("The two splits" in the module
/// documentation).
///
/// A `NaN` `gamma` is treated as the default rather than passed through.
/// [`f64::clamp`] returns `NaN` for a `NaN` input, and `NaN as usize` is `0`,
/// so the split would silently be *empty*: `l(x)` would collapse to its prior
/// while `g(x)` kept every observation, and maximizing `log l − log g` would
/// then search **away** from everything the study has learned. That is the
/// failure [`ParamEstimator::score_with`] warns about, reached through a knob whose
/// own documentation promises the value is "clamped into `(0, 1]`" — so make
/// that promise true here, where the clamp actually happens.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "trial counts are far below 2^53 and the value is clamped into [1, n-1] before the cast"
)]
pub(super) fn split_point(n: usize, gamma: f64) -> usize {
    if n <= 1 {
        return n;
    }
    let gamma = if gamma.is_nan() { DEFAULT_GAMMA } else { gamma };
    let gamma = gamma.clamp(f64::MIN_POSITIVE, 1.0);
    let raw = (gamma * (n as f64).sqrt()).ceil();
    let clamped = raw.clamp(1.0, (n - 1) as f64);
    clamped as usize
}

/// Optuna's `default_gamma`, `n_good = min(ceil(0.1·n), 25)`, clamped so both
/// sets are non-empty for `n ≥ 2`.
pub(super) const fn linear_split_point(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let raw = n.div_ceil(10);
    let capped = if raw < LINEAR_SPLIT_CAP {
        raw
    } else {
        LINEAR_SPLIT_CAP
    };
    if capped < n { capped } else { n - 1 }
}

/// The numeric bandwidth floor for a group of `n` observations.
///
/// Shrinks as `1/n`, clamped into `[0.005, 1]`: with little evidence the
/// estimators stay smooth (a broad minimum bandwidth), and as the study grows
/// they are allowed to sharpen onto a converging cluster. This is an in-house
/// choice — Optuna derives its base bandwidth differently — validated by the
/// quality oracle rather than by matching a formula.
#[expect(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
pub(super) fn sigma_floor(n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    (1.0 / n as f64).clamp(0.005, 1.0)
}

/// Splits observations by trial number (oldest first) and attaches the recency
/// weight ramp Optuna's `default_weights` produces.
fn weighted_by_recency<T: Borrow<Observation>>(mut ordered: Vec<T>) -> (Vec<T>, Vec<f64>) {
    ordered.sort_by_key(|obs| obs.borrow().number);
    let weights = recency_weights(ordered.len());
    (ordered, weights)
}

/// The recency weight ramp: the oldest trials rise linearly from `1/n` to `1`,
/// the newest 25 stay at `1`. Matches Optuna's `default_weights`.
#[expect(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
pub(super) fn recency_weights(n: usize) -> Vec<f64> {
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
fn draws_for<T: Borrow<Observation>>(name: &str, set: &[T], weights: &[f64]) -> Vec<(Draw, f64)> {
    set.iter()
        .zip(weights)
        .filter_map(|(obs, &weight)| obs.borrow().coords.get(name).map(|&draw| (draw, weight)))
        .collect()
}

/// Partitions `params` into co-occurrence groups.
///
/// Two parameters share a group exactly when the set of visible trials that
/// recorded them is identical. The result is deterministic: groups are ordered
/// by their (sorted) trial-number signature, parameters within a group keep the
/// order of `params`.
fn decompose(params: &[Param<'_>], study: &StudyView) -> Vec<Vec<String>> {
    // A single parameter forms the only group, whatever its signature.
    if let [(name, _)] = params {
        return vec![vec![(*name).to_owned()]];
    }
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
    // The persistent view maintains this same compatible-distribution
    // intersection in trial-number order, including the earliest bounds.
    study.intersection_space()
}

#[cfg(test)]
mod behavior_tests {
    use super::*;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::space::ParamSpec;

    #[test]
    fn one_choice_relative_space_returns_its_only_category() {
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_categorical_labels(["only"]).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let study = StudyView::new(
            StudyId::new(1),
            vec![Direction::Minimize],
            Some(space.clone()),
        );
        let trial = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(0), 7);
        let sampler = Tpe::new()
            .with_startup_trials(0)
            .with_ei_candidates(1)
            .with_sharpening(false);

        let assignment = sampler.sample_relative(&study, &trial, &space).unwrap();

        assert_eq!(assignment.get("x"), Some(&ParamValue::Cat(0)));
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "scale_tests.rs"]
mod scale_tests;
