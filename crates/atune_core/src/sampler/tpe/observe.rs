//! Observation gathering and the compact single-parameter marginal path.
//!
//! [`Tpe::gather`] and [`Tpe::gather_multi`] turn the view's visible trials
//! (plus, with the constant liar, its running ones) into the modelling
//! observations the general path consumes. [`Tpe::sample_single`] is the
//! allocation-light equivalent for one independent parameter: it stores each
//! coordinate inline and must stay bit-identical to the general model, which
//! `scale_tests` pins.

use super::Tpe;
use super::model::{self, Draw, Observation, Param, ParamEstimator};
use crate::direction::Direction;
use crate::error::Result;
use crate::pareto::ViolationRank;
use crate::sampler::tpe::parzen::Bandwidth;
use crate::space::{Distribution, ParamValue};
use crate::trial::{TrialMeta, TrialState};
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
    ) -> Vec<Observation> {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = ViolationRank::ZERO;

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
                ViolationRank::from_constraints(&trial.constraints)
            } else {
                ViolationRank::ZERO
            };
            if violation > worst_violation {
                worst_violation = violation.clone();
            }
            observations.push(Observation {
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
                observations.push(Observation {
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
    pub(super) fn gather_multi(&self, study: &StudyView, params: &[Param<'_>]) -> Vec<Observation> {
        let directions = study.directions();
        let mut observations = Vec::new();
        let mut worst_losses = vec![f64::NEG_INFINITY; directions.len()];
        let mut worst_violation = ViolationRank::ZERO;

        for trial in study.visible() {
            let Some(values) = trial.values.as_deref() else {
                continue;
            };
            let Some(losses) = multi_losses(values, directions) else {
                continue;
            };
            for (worst, &loss) in worst_losses.iter_mut().zip(&losses) {
                *worst = worst.max(loss);
            }
            let violation = if self.constraints {
                ViolationRank::from_constraints(&trial.constraints)
            } else {
                ViolationRank::ZERO
            };
            if violation > worst_violation {
                worst_violation = violation.clone();
            }
            observations.push(Observation {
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
            append_multi_liars(
                &mut observations,
                study,
                params,
                &worst_losses,
                &worst_violation,
            );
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
    ) -> (Vec<ScalarObservation>, usize) {
        let (mut observations, worst) = if matches!(dist, Distribution::Float { .. }) {
            self.finished_float(study, direction, name, dist)
        } else {
            self.finished_visible(study, direction, name, dist)
        };
        let completed = observations.len();
        if self.constant_liar && worst.loss.is_finite() {
            for trial in study.running() {
                if let Some(draw) = trial
                    .params
                    .get(name)
                    .and_then(|v| model::value_to_draw(dist, v))
                {
                    observations.push(ScalarObservation {
                        number: trial.number.get(),
                        violation: worst.violation.clone(),
                        loss: worst.loss,
                        draw,
                    });
                }
            }
        }
        (observations, completed)
    }

    /// The finished rows of a float parameter, read from the view's cached
    /// scalar history, and the liar maxima over them.
    fn finished_float(
        &self,
        study: &StudyView,
        direction: Direction,
        name: &str,
        dist: &Distribution,
    ) -> (Vec<ScalarObservation>, Worst) {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst = Worst::new();
        for (number, state, value, recorded_violation, x) in study.scalar_float_history(name) {
            if !matches!(state, TrialState::Complete | TrialState::Pruned) {
                continue;
            }
            let Some(value) = value.filter(|v| v.is_finite()) else {
                continue;
            };
            let loss = model::normalize_loss(value, direction);
            let violation = if self.constraints {
                recorded_violation
            } else {
                ViolationRank::ZERO
            };
            worst.note(loss, &violation);
            if let Some(draw) = x.and_then(|x| model::value_to_draw(dist, &ParamValue::F64(x))) {
                observations.push(ScalarObservation {
                    number,
                    violation,
                    loss,
                    draw,
                });
            }
        }
        (observations, worst)
    }

    /// The finished rows of a non-float parameter, read from the visible
    /// trials, and the liar maxima over them.
    fn finished_visible(
        &self,
        study: &StudyView,
        direction: Direction,
        name: &str,
        dist: &Distribution,
    ) -> (Vec<ScalarObservation>, Worst) {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst = Worst::new();
        for trial in study.visible() {
            let Some(value) = trial.single_objective_value().filter(|v| v.is_finite()) else {
                continue;
            };
            let loss = model::normalize_loss(value, direction);
            let violation = if self.constraints {
                ViolationRank::from_constraints(&trial.constraints)
            } else {
                ViolationRank::ZERO
            };
            // Include trials missing this parameter in the liar's maxima,
            // exactly as gather does before group membership is filtered.
            worst.note(loss, &violation);
            if let Some(draw) = trial
                .params
                .get(name)
                .and_then(|v| model::value_to_draw(dist, v))
            {
                observations.push(ScalarObservation {
                    number: trial.number.get(),
                    violation,
                    loss,
                    draw,
                });
            }
        }
        (observations, worst)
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

fn multi_losses(values: &[f64], directions: &[Direction]) -> Option<Vec<f64>> {
    if values.len() != directions.len() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(
        values
            .iter()
            .zip(directions)
            .map(|(&value, &direction)| model::normalize_loss(value, direction))
            .collect(),
    )
}

fn append_multi_liars(
    observations: &mut Vec<Observation>,
    study: &StudyView,
    params: &[Param<'_>],
    worst_losses: &[f64],
    worst_violation: &ViolationRank,
) {
    for trial in study.running() {
        observations.push(Observation {
            number: trial.number.get(),
            loss: worst_losses.first().copied().unwrap_or(0.0),
            losses: worst_losses.to_vec(),
            violation: worst_violation.clone(),
            coords: model::coords_of(trial, params),
            pending: true,
            moved: model::moved(trial, params),
        });
    }
}

/// One scalar observation of a parameter.
struct ScalarObservation {
    /// The trial number, which orders observations chronologically.
    number: u64,
    /// The constraint violation; a lower rank sorts first.
    violation: ViolationRank,
    /// The direction-normalized loss.
    loss: f64,
    /// The parameter's coordinate.
    draw: Draw,
}

/// The constant liar's maxima: the worst loss and violation over every
/// finished observation, including trials that lack the modelled parameter.
struct Worst {
    /// The largest direction-normalized loss.
    loss: f64,
    /// The highest violation rank.
    violation: ViolationRank,
}

impl Worst {
    /// No observation yet: a loss below every finite one and no violation.
    fn new() -> Self {
        Self {
            loss: f64::NEG_INFINITY,
            violation: ViolationRank::ZERO,
        }
    }

    /// Raises the maxima to cover one finished observation.
    fn note(&mut self, loss: f64, violation: &ViolationRank) {
        self.loss = self.loss.max(loss);
        if *violation > self.violation {
            self.violation = violation.clone();
        }
    }
}

/// Chronologically weighted coordinates of an estimator.
type WeightedDraws = Vec<(Draw, f64)>;

/// Selects the exact stable-rank good set, then restores chronological order.
///
/// The first `completed` observations are the completed rows and the rest
/// the constant liar's pending ones (the order [`Tpe::gather_single`] builds);
/// a pending row ranks after every completed one, as in the general path.
fn scalar_draws(
    observations: Vec<ScalarObservation>,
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
                .then(observations[a].violation.cmp(&observations[b].violation))
                .then(observations[a].loss.total_cmp(&observations[b].loss))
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
    let chronological = |a: &ScalarObservation, b: &ScalarObservation| {
        a.number.cmp(&b.number).then_with(|| {
            a.violation
                .cmp(&b.violation)
                .then(a.loss.total_cmp(&b.loss))
        })
    };
    good.sort_by(chronological);
    bad.sort_by(chronological);
    let draws = |set: &[ScalarObservation]| {
        set.iter()
            .zip(model::recency_weights(set.len()))
            .map(|(obs, weight)| (obs.draw, weight))
            .collect::<Vec<_>>()
    };
    (draws(&good), draws(&bad))
}

#[cfg(test)]
mod tests {
    use super::{append_multi_liars, multi_losses};
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::pareto::ViolationRank;
    use crate::trial::{FrozenTrial, TrialState};
    use crate::view::StudyView;

    #[test]
    fn observer_rejects_malformed_multi_objective_values() {
        let directions = [Direction::Minimize, Direction::Maximize];
        assert_eq!(
            multi_losses(&[3.0, 7.0], &directions),
            Some(vec![3.0, -7.0])
        );
        assert_eq!(multi_losses(&[3.0], &directions), None);
        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(multi_losses(&[3.0, non_finite], &directions), None);
        }
    }

    #[test]
    fn observer_appends_one_pending_observation_per_running_trial() {
        let study_id = StudyId::new(1);
        let mut study = StudyView::new(
            study_id,
            vec![Direction::Minimize, Direction::Maximize],
            None,
        );
        for (number, state) in [
            TrialState::Complete,
            TrialState::Running,
            TrialState::Running,
        ]
        .into_iter()
        .enumerate()
        {
            let number = number as u64;
            let mut trial = FrozenTrial::new(
                TrialId::new(number + 1),
                TrialNumber::new(number),
                study_id,
                0,
            );
            trial.state = state;
            if state == TrialState::Complete {
                trial.values = Some(vec![1.0, 2.0]);
            }
            study.upsert(trial);
        }

        let violation = ViolationRank::from_constraints(&[0.5]);
        let mut observations = Vec::new();
        append_multi_liars(&mut observations, &study, &[], &[12.0, -4.0], &violation);

        assert_eq!(
            observations
                .iter()
                .map(|observation| observation.number)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        for observation in observations {
            assert!(observation.pending);
            assert_eq!(observation.loss.to_bits(), 12.0_f64.to_bits());
            assert_eq!(
                observation
                    .losses
                    .iter()
                    .map(|loss| loss.to_bits())
                    .collect::<Vec<_>>(),
                [12.0_f64.to_bits(), (-4.0_f64).to_bits()]
            );
            assert_eq!(observation.violation, violation);
            assert!(observation.coords.is_empty());
        }
    }
}
