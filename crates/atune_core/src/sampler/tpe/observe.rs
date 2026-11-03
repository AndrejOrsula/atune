//! Observation gathering and the compact single-parameter marginal path.
//!
//! [`Tpe::gather`] and [`Tpe::gather_multi`] turn the view's visible trials
//! (plus, with the constant liar, its running ones) into the modelling
//! observations the general path consumes. [`Tpe::sample_single`] is the
//! allocation-light equivalent for one independent parameter: it stores each
//! coordinate inline and must stay bit-identical to the general model, which
//! `scale_tests` pins.

use super::Tpe;
use super::model::{self, Draw, Obs, Param, ParamEstimator};
use crate::direction::Direction;
use crate::error::Result;
use crate::sampler::tpe::parzen::Bandwidth;
use crate::space::{Distribution, ParamValue};
use crate::trial::TrialMeta;
use crate::view::StudyView;

impl Tpe {
    /// Gathers modelling observations for `params` from the view.
    ///
    /// Completed and pruned trials contribute their objective; running and
    /// paused trials contribute the **worst observed objective** (the constant
    /// liar) when it is enabled. Trials with no finite objective are skipped.
    /// Trials with no recorded values for `params` may still contribute to the
    /// constant-liar maxima. With constraints on, each observation carries its
    /// total violation and pending ones the worst observed; otherwise every
    /// violation is zero.
    pub(super) fn gather(
        &self,
        study: &StudyView,
        direction: Direction,
        params: &[Param<'_>],
    ) -> Vec<Obs> {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = crate::pareto::ViolationRank::ZERO;

        for trial in study.visible() {
            let Some(value) = trial.single_objective_value() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let loss = model::normalize_loss(value, direction);
            worst_loss = worst_loss.max(loss);
            let violation = if self.constraints {
                crate::pareto::ViolationRank::from_constraints(&trial.constraints)
            } else {
                crate::pareto::ViolationRank::ZERO
            };
            if violation > worst_violation {
                worst_violation = violation.clone();
            }
            observations.push(Obs {
                number: trial.number.get(),
                loss,
                // The scalar loss is sufficient for a single-objective view.
                losses: Vec::new(),
                violation,
                coords: model::coords_of(trial, params),
                pending: false,
                moved: model::moved(trial, params),
            });
        }

        if self.constant_liar && worst_loss.is_finite() {
            for trial in study.running() {
                observations.push(Obs {
                    number: trial.number.get(),
                    loss: worst_loss,
                    losses: Vec::new(),
                    violation: worst_violation.clone(),
                    coords: model::coords_of(trial, params),
                    pending: true,
                    moved: model::moved(trial, params),
                });
            }
        }

        observations
    }

    /// Gathers full objective vectors for opt-in MOTPE. Directions are
    /// normalized here so Pareto ranking can use an all-minimize relation.
    pub(super) fn gather_multi(&self, study: &StudyView, params: &[Param<'_>]) -> Vec<Obs> {
        let directions = study.directions();
        let mut observations = Vec::new();
        let mut worst_losses = vec![f64::NEG_INFINITY; directions.len()];
        let mut worst_violation = crate::pareto::ViolationRank::ZERO;

        for trial in study.visible() {
            let Some(values) = trial.values.as_deref() else {
                continue;
            };
            if values.len() != directions.len() || values.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let losses: Vec<f64> = values
                .iter()
                .zip(directions)
                .map(|(&value, &direction)| model::normalize_loss(value, direction))
                .collect();
            for (worst, &loss) in worst_losses.iter_mut().zip(&losses) {
                *worst = worst.max(loss);
            }
            let violation = if self.constraints {
                crate::pareto::ViolationRank::from_constraints(&trial.constraints)
            } else {
                crate::pareto::ViolationRank::ZERO
            };
            if violation > worst_violation {
                worst_violation = violation.clone();
            }
            observations.push(Obs {
                number: trial.number.get(),
                loss: losses.first().copied().unwrap_or(0.0),
                losses,
                violation,
                coords: model::coords_of(trial, params),
                pending: false,
                moved: model::moved(trial, params),
            });
        }

        if self.constant_liar && worst_losses.iter().all(|loss| loss.is_finite()) {
            for trial in study.running() {
                observations.push(Obs {
                    number: trial.number.get(),
                    loss: worst_losses.first().copied().unwrap_or(0.0),
                    losses: worst_losses.clone(),
                    violation: worst_violation.clone(),
                    coords: model::coords_of(trial, params),
                    pending: true,
                    moved: model::moved(trial, params),
                });
            }
        }
        observations
    }

    /// Collects the same scalar observations and liar maxima as gather.
    fn gather_single(
        &self,
        study: &StudyView,
        direction: Direction,
        name: &str,
        dist: &Distribution,
    ) -> (Vec<ScalarObs>, usize) {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = crate::pareto::ViolationRank::ZERO;
        if matches!(dist, Distribution::Float { .. }) {
            for (number, state, value, recorded_violation, x) in study.scalar_float_history(name) {
                if !matches!(
                    state,
                    crate::trial::TrialState::Complete | crate::trial::TrialState::Pruned
                ) {
                    continue;
                }
                let Some(value) = value.filter(|v| v.is_finite()) else {
                    continue;
                };
                let loss = model::normalize_loss(value, direction);
                let violation = if self.constraints {
                    recorded_violation
                } else {
                    crate::pareto::ViolationRank::ZERO
                };
                worst_loss = worst_loss.max(loss);
                if violation > worst_violation {
                    worst_violation = violation.clone();
                }
                if let Some(draw) = x.and_then(|x| model::value_to_draw(dist, &ParamValue::F64(x)))
                {
                    observations.push((number, violation, loss, draw));
                }
            }
        } else {
            for trial in study.visible() {
                let Some(value) = trial.single_objective_value().filter(|v| v.is_finite()) else {
                    continue;
                };
                let loss = model::normalize_loss(value, direction);
                let violation = if self.constraints {
                    crate::pareto::ViolationRank::from_constraints(&trial.constraints)
                } else {
                    crate::pareto::ViolationRank::ZERO
                };
                // Include trials missing this parameter in the liar's maxima,
                // exactly as gather does before group membership is filtered.
                worst_loss = worst_loss.max(loss);
                if violation > worst_violation {
                    worst_violation = violation.clone();
                }
                if let Some(draw) = trial
                    .params
                    .get(name)
                    .and_then(|v| model::value_to_draw(dist, v))
                {
                    observations.push((trial.number.get(), violation, loss, draw));
                }
            }
        }
        let completed = observations.len();
        if self.constant_liar && worst_loss.is_finite() {
            for trial in study.running() {
                if let Some(draw) = trial
                    .params
                    .get(name)
                    .and_then(|v| model::value_to_draw(dist, v))
                {
                    observations.push((
                        trial.number.get(),
                        worst_violation.clone(),
                        worst_loss,
                        draw,
                    ));
                }
            }
        }
        (observations, completed)
    }

    /// Single-parameter marginal path, with coordinates stored inline instead
    /// of allocating a name map and objective vector for every observation.
    pub(super) fn sample_single(
        &self,
        study: &StudyView,
        direction: Direction,
        meta: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        let (observations, completed) = self.gather_single(study, direction, name, dist);
        if completed < self.startup_trials {
            return Self::uniform(meta, name, dist);
        }

        let n = observations.len();
        // The split size counts completed rows only, exactly as the general
        // path's `split_good_bad` does; pending rows rank after them.
        let n_good = if self.linear_split {
            model::linear_split_point(completed)
        } else {
            model::split_point(completed, self.gamma)
        };
        let (good, bad) = scalar_draws(observations, completed, n_good);
        let bandwidth = if self.optuna_bandwidth {
            Bandwidth::Optuna
        } else {
            Bandwidth::Floor(model::sigma_floor(n))
        };
        let estimator = ParamEstimator::new_with_bandwidth_and_discrete_kernels(
            dist,
            &good,
            &bad,
            self.prior_weight,
            bandwidth,
            self.discrete_kernels,
        );
        let mut rng = model::candidate_rng(&[(name, dist)], meta);
        let mut best = None;
        for _ in 0..self.ei_candidates {
            let draw = estimator.sample(&mut rng);
            // Preserve the one-dimension accumulation, including signed zero.
            let score = 0.0 + estimator.score_with(draw, self.log_scoring);
            if best
                .as_ref()
                .is_none_or(|&(best_score, _)| score > best_score)
            {
                best = Some((score, draw));
            }
        }
        match best {
            Some((_, draw)) => model::draw_to_value(dist, draw),
            None => Self::uniform(meta, name, dist),
        }
    }
}

/// One scalar observation: trial number, violation, loss, and coordinate.
type ScalarObs = (u64, crate::pareto::ViolationRank, f64, Draw);

/// Chronologically weighted coordinates of an estimator.
type WeightedDraws = Vec<(Draw, f64)>;

/// Selects the exact stable-rank good set, then restores chronological order.
///
/// The first `completed` observations are the completed rows and the rest
/// the constant liar's pending ones (the order [`Tpe::gather_single`] builds);
/// a pending row ranks after every completed one, as in the general path.
fn scalar_draws(
    observations: Vec<ScalarObs>,
    completed: usize,
    n_good: usize,
) -> (WeightedDraws, WeightedDraws) {
    // Select only membership: the original index breaks equal-rank ties
    // exactly like the stable objective sort. Estimators consume both
    // sets in trial-number order. Equal-number rows (possible through serde)
    // retain the preceding stable objective order as well.
    let n = observations.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n_good < n {
        order.select_nth_unstable_by(n_good, |&a, &b| {
            (a >= completed)
                .cmp(&(b >= completed))
                .then(observations[a].1.cmp(&observations[b].1))
                .then(observations[a].2.total_cmp(&observations[b].2))
                .then(a.cmp(&b))
        });
    }
    let mut selected = vec![false; n];
    for &index in &order[..n_good] {
        selected[index] = true;
    }
    let mut good = Vec::with_capacity(n_good);
    let mut bad = Vec::with_capacity(n - n_good);
    for (index, observation) in observations.into_iter().enumerate() {
        if selected[index] {
            good.push(observation);
        } else {
            bad.push(observation);
        }
    }
    // Input is visible trials by number, followed by pending trials by
    // number. Filtering before sorting retains these ordered runs.
    let chronological = |a: &ScalarObs, b: &ScalarObs| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))
    };
    good.sort_by(chronological);
    bad.sort_by(chronological);
    let draws = |set: &[(u64, crate::pareto::ViolationRank, f64, Draw)]| {
        set.iter()
            .zip(model::recency_weights(set.len()))
            .map(|(obs, weight)| (obs.3, weight))
            .collect::<Vec<_>>()
    };
    (draws(&good), draws(&bad))
}
