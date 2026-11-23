//! What a run has learned about the function, as the page draws it.
//!
//! Three views, each computed from public atune state only:
//!
//! - [`Belief`] fits atune's Gaussian process ([`atune::gp::Gp`], the model
//!   behind GP-EI, with its closed-form median-heuristic hyperparameters) to
//!   the run's completed trials, collected exactly as GP-EI collects them. For
//!   a GP-EI run it is the model GP-EI fits for its next proposal; for any
//!   other sampler it is the same model applied to that run's results, not the
//!   sampler's own. The page maps its posterior mean, standard deviation, or
//!   expected improvement.
//! - [`tpe_good`] is the set of trials TPE's density `l(x)` is fitted to: the
//!   `min(⌈0.1·n⌉, 25)` lowest values, by TPE's own (linear) split rule.
//! - [`ellipse`] traces CMA-ES's search distribution from the sampler's own
//!   mean, step size and covariance
//!   ([`Controller::cmaes_distribution`]).

use atune::gp::{Gp, MAX_TRAIN, Posterior};
use atune::{Direction, ParamValue};

use crate::controller::{Controller, SamplerChoice, SchedulerChoice, SearchDistribution};
use atune::gp;
use core::f64::consts;

/// The fewest completed trials the page fits a model to.
pub const MIN_POINTS: usize = 3;

/// GP-EI's warmup: below this many completed trials it draws space-filling
/// points instead of consulting its model (the earlier search's floor for two
/// parameters, which the page builds GP-EI with).
pub const GP_WARMUP: usize = gp::MIN_WARMUP;

/// TPE's uniform startup trials before its model takes over
/// (`Tpe::new`'s default).
pub const TPE_STARTUP: usize = 10;

/// TPE's linear split: `n_good = min(⌈n / TPE_SPLIT_DIVISOR⌉, TPE_SPLIT_CAP)`
/// (`Tpe::new`'s default, Optuna's `default_gamma`).
pub const TPE_SPLIT_DIVISOR: usize = 10;

/// The cap on TPE's linear split.
pub const TPE_SPLIT_CAP: usize = 25;

/// Posterior prediction at one point in the unit square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    /// Predicted objective value, in the function's units.
    pub mean: f64,
    /// Posterior standard deviation, in the function's units.
    pub deviation: f64,
}

/// GP-EI's collected training points and their corresponding objective values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingData {
    /// Unit-square inputs, in trial order.
    pub inputs: Vec<Vec<f64>>,
    /// Objective values paired with `inputs` in the same order.
    pub targets: Vec<f64>,
}

/// What the model map shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelMap {
    /// No model map.
    Off,
    /// The posterior mean: the value the model predicts at each point.
    Mean,
    /// The posterior standard deviation: how unsure the model is.
    Deviation,
    /// Expected improvement over the lowest completed value, GP-EI's
    /// acquisition.
    Improvement,
}

impl ModelMap {
    /// Every choice, in display order.
    pub const ALL: [Self; 4] = [Self::Mean, Self::Deviation, Self::Improvement, Self::Off];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mean => "mean",
            Self::Deviation => "sd",
            Self::Improvement => "ei",
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|map| map.slug() == slug)
    }

    /// The map's title on the canvas.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::Mean => "Model: predicted f(x, y)",
            Self::Deviation => "Model: uncertainty (standard deviation)",
            Self::Improvement => "Model: expected improvement",
        }
    }

    /// How to read the map's colors.
    #[must_use]
    pub const fn reading(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::Mean => "same colors as f(x, y)",
            Self::Deviation => "brighter = less certain",
            Self::Improvement => "brighter = more promising",
        }
    }
}

/// A Gaussian process fitted to a run's completed trials.
#[derive(Debug)]
pub struct Belief {
    gp: Gp,
    best: f64,
}

impl Belief {
    /// Fits the model to `controller`'s completed trials, or returns `None`
    /// with fewer than [`MIN_POINTS`] of them or a fit that fails.
    ///
    /// The training data is GP-EI's: every completed trial with a finite
    /// value and both parameters, in trial-number order, mapped into the unit
    /// square through the declared space, capped at the newest
    /// [`MAX_TRAIN`]. For CARBS's two-objective study the value is the first
    /// objective.
    #[must_use]
    pub fn new(controller: &Controller) -> Option<Self> {
        let data = training_data(controller);
        Self::new_with_training_data(&data.inputs, &data.targets)
    }

    /// Fits GP-EI's collected training pairs without accessing a controller.
    /// Returns `None` for fewer than [`MIN_POINTS`], mismatched lengths, or
    /// a failed fit. Inputs must be unit-square points.
    #[must_use]
    pub fn new_with_training_data(inputs: &[Vec<f64>], targets: &[f64]) -> Option<Self> {
        if inputs.len() < MIN_POINTS || inputs.len() != targets.len() {
            return None;
        }
        let best = targets.iter().copied().fold(f64::INFINITY, f64::min);
        Gp::try_new(inputs, targets)
            .ok()
            .map(|gp| Self { gp, best })
    }

    /// How many trials the model was fitted to.
    #[must_use]
    pub fn points(&self) -> usize {
        self.gp.n_train()
    }

    /// The kernel lengthscale, in unit-square units.
    #[must_use]
    pub const fn lengthscale(&self) -> f64 {
        self.gp.lengthscale()
    }

    /// The lowest value the model was fitted to.
    #[must_use]
    pub const fn best(&self) -> f64 {
        self.best
    }

    /// The posterior mean and standard deviation at a unit-square point, in
    /// the function's units.
    #[must_use]
    pub fn predict(&self, unit: [f64; 2]) -> Prediction {
        let Posterior { mean, variance } = self.gp.posterior(&unit);
        Prediction {
            mean,
            deviation: variance.max(0.0).sqrt(),
        }
    }

    /// The natural log of the expected improvement over the lowest fitted
    /// value at a unit-square point (standardized units, as GP-EI scores it).
    #[must_use]
    pub fn log_ei(&self, unit: [f64; 2]) -> f64 {
        self.gp.log_ei(&unit, Direction::Minimize)
    }

    /// The value `map` shows at a unit-square point.
    #[must_use]
    pub fn sample(&self, map: ModelMap, unit: [f64; 2]) -> f64 {
        match map {
            ModelMap::Off => f64::NAN,
            ModelMap::Mean => self.predict(unit).mean,
            ModelMap::Deviation => self.predict(unit).deviation,
            ModelMap::Improvement => self.log_ei(unit),
        }
    }
}

/// GP-EI's training pairs for the controller's study (see [`Belief::new`]).
#[must_use]
pub fn training_data(controller: &Controller) -> TrainingData {
    let mut data = TrainingData::default();
    let Some(snapshot) = controller.snapshot() else {
        return data;
    };
    for trial in snapshot.view().completed() {
        let Some(&value) = trial.objective_value().and_then(<[f64]>::first) else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let point: Option<Vec<f64>> = controller
            .space()
            .into_iter()
            .map(|spec| {
                let recorded: &ParamValue = trial.params.get(spec.name())?;
                spec.distribution().to_unit(recorded).ok()
            })
            .collect();
        if let Some(point) = point {
            data.inputs.push(point);
            data.targets.push(value);
        }
    }
    if data.inputs.len() > MAX_TRAIN {
        let drop = data.inputs.len() - MAX_TRAIN;
        data.inputs.drain(0..drop);
        data.targets.drain(0..drop);
    }
    data
}

/// The trial numbers in TPE's "good" set for its next proposal, lowest value
/// first, or `None` when the run is not an unscheduled TPE run past its
/// startup.
///
/// TPE ranks the completed and pruned trials by value (ties in trial order)
/// and fits `l(x)` to the best `min(⌈0.1·n⌉, 25)`, at most `n − 1`.
/// Without a scheduler every trial completes and none is pending, so this is
/// exactly TPE's split; a scheduler adds partial and pending trials to it, so
/// the page shows the set only for unscheduled runs.
#[must_use]
pub fn tpe_good(controller: &Controller) -> Option<Vec<u64>> {
    let config = controller.config();
    if config.sampler != SamplerChoice::Tpe || config.scheduler != SchedulerChoice::None {
        return None;
    }
    let view = controller.snapshot()?.view();
    let mut observed: Vec<(u64, f64)> = view
        .visible()
        .filter_map(|trial| {
            let value = trial.single_objective_value()?;
            value.is_finite().then_some((trial.number.get(), value))
        })
        .collect();
    let n = observed.len();
    if n < TPE_STARTUP.max(2) {
        return None;
    }
    observed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let good = n.div_ceil(TPE_SPLIT_DIVISOR).min(TPE_SPLIT_CAP).min(n - 1);
    Some(observed[..good].iter().map(|(number, _)| *number).collect())
}

/// The ellipse of points `sigmas` standard deviations from the mean of
/// CMA-ES's search distribution, as `segments` unit-square points.
#[must_use]
pub fn ellipse(distribution: &SearchDistribution, sigmas: f64, segments: usize) -> Vec<[f64; 2]> {
    let [[var_x, cov], [_, var_y]] = distribution.covariance;
    // Eigen-decomposition of the symmetric 2 × 2 covariance.
    let mean = f64::midpoint(var_x, var_y);
    let spread = (0.25 * (var_x - var_y).powi(2) + cov * cov).sqrt();
    let (major, minor) = ((mean + spread).max(0.0), (mean - spread).max(0.0));
    let angle = 0.5 * (2.0 * cov).atan2(var_x - var_y);
    let (sin, cos) = angle.sin_cos();
    let (rx, ry) = (sigmas * major.sqrt(), sigmas * minor.sqrt());
    let [cx, cy] = distribution.mean;
    (0..=segments)
        .map(|index| {
            let turn = consts::TAU * f64::from(u32::try_from(index).unwrap_or(0))
                / f64::from(u32::try_from(segments.max(1)).unwrap_or(1));
            let (px, py) = (rx * turn.cos(), ry * turn.sin());
            [cx + px * cos - py * sin, cy + px * sin + py * cos]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Belief, ModelMap};
    use crate::controller::{
        Controller, RunConfig, SamplerChoice, SchedulerChoice, SearchDistribution, TrialOutcome,
    };
    use crate::heatmap;
    use crate::problem::Problem;

    fn run(sampler: SamplerChoice, scheduler: SchedulerChoice, trials: usize) -> Controller {
        let mut controller = Controller::try_new(RunConfig::new_with_demo(
            Problem::Rastrigin,
            sampler,
            scheduler,
        ))
        .unwrap();
        controller.start();
        while controller.records().len() < trials && controller.tick() {}
        controller
    }

    #[test]
    fn map_slugs_round_trip() {
        for map in ModelMap::ALL {
            assert_eq!(ModelMap::from_slug(map.slug()), Some(map));
        }
        assert_eq!(ModelMap::from_slug("nope"), None);
    }

    #[test]
    fn the_model_needs_three_completed_trials() {
        assert!(Belief::new(&run(SamplerChoice::Random, SchedulerChoice::None, 2)).is_none());
        let belief = Belief::new(&run(SamplerChoice::Random, SchedulerChoice::None, 3)).unwrap();
        assert_eq!(belief.points(), 3);
    }

    #[test]
    fn the_model_interpolates_its_completed_trials() {
        let controller = run(SamplerChoice::GpEi, SchedulerChoice::None, 20);
        let belief = Belief::new(&controller).unwrap();
        assert_eq!(belief.points(), 20);
        let problem = &controller.config().problem;
        let values = controller.records().iter().map(|record| record.value);
        let spread =
            values.clone().fold(f64::NEG_INFINITY, f64::max) - values.fold(f64::INFINITY, f64::min);
        for record in controller.records() {
            let unit = heatmap::unit_point(problem, &record.params).unwrap();
            let prediction = belief.predict(unit);
            let mean = prediction.mean;
            let sd = prediction.deviation;
            // A tiny noise term: the mean passes (nearly) through every
            // observation, where the model is (nearly) certain.
            assert!(
                (mean - record.value).abs() < 0.05 * spread,
                "trial {}: {mean} vs {}",
                record.number,
                record.value
            );
            assert!(sd < 0.05 * spread, "trial {}: sd {sd}", record.number);
            assert!(
                (belief.sample(ModelMap::Mean, unit) - mean).abs() < 1e-12
                    && (belief.sample(ModelMap::Deviation, unit) - sd).abs() < 1e-12
            );
        }
        let lowest = controller.best().unwrap().value;
        assert!((belief.best() - lowest).abs() < f64::EPSILON);
        // Expected improvement is a log, finite everywhere on the box.
        for unit in [[0.0, 0.0], [0.5, 0.5], [1.0, 0.25]] {
            assert!(belief.log_ei(unit).is_finite());
        }
    }

    #[test]
    fn pruned_trials_do_not_train_the_model() {
        let controller = run(SamplerChoice::Tpe, SchedulerChoice::Asha, 40);
        let complete = controller
            .records()
            .iter()
            .filter(|record| record.outcome == TrialOutcome::Complete)
            .count();
        assert!(complete < 40, "ASHA pruned nothing");
        assert_eq!(Belief::new(&controller).unwrap().points(), complete);
    }

    #[test]
    fn tpe_good_follows_the_split_rule() {
        assert_eq!(
            super::tpe_good(&run(SamplerChoice::Tpe, SchedulerChoice::None, 9)),
            None,
            "still in startup"
        );
        assert_eq!(
            super::tpe_good(&run(SamplerChoice::Random, SchedulerChoice::None, 20)),
            None
        );
        assert_eq!(
            super::tpe_good(&run(SamplerChoice::Tpe, SchedulerChoice::Median, 20)),
            None
        );
        // min(⌈0.1·n⌉, 25): 1 at 10 trials, 2 from 11 to 20, 3 at 21, and
        // 25 from 241 on.
        // The cap needs more than the page's default budget of trials.
        for (trials, expected) in [(10, 1), (11, 2), (20, 2), (21, 3), (64, 7), (250, 25)] {
            let config = RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Tpe,
                SchedulerChoice::None,
            )
            .with_budget(u64::try_from(trials).unwrap());
            let mut controller = Controller::try_new(config).unwrap();
            controller.start();
            while controller.records().len() < trials && controller.tick() {}
            let good = super::tpe_good(&controller).unwrap();
            assert_eq!(good.len(), expected, "{trials} trials");
            let mut values: Vec<f64> = controller.records().iter().map(|r| r.value).collect();
            values.sort_by(f64::total_cmp);
            let chosen: Vec<f64> = good
                .iter()
                .map(|n| controller.records()[usize::try_from(*n).unwrap()].value)
                .collect();
            assert_eq!(chosen, values[..expected]);
        }
    }

    #[test]
    fn cmaes_reports_its_distribution() {
        assert!(
            run(SamplerChoice::Random, SchedulerChoice::None, 5)
                .cmaes_distribution()
                .unwrap()
                .is_none()
        );
        let controller = run(SamplerChoice::Cmaes, SchedulerChoice::None, 30);
        let distribution = controller.cmaes_distribution().unwrap().unwrap();
        assert!(distribution.generation >= 1);
        let [[a, b], [c, d]] = distribution.covariance;
        assert!((b - c).abs() < 1e-12 && a > 0.0 && d > 0.0 && a * d - b * c > 0.0);
        let points = super::ellipse(&distribution, 1.0, 32);
        assert_eq!(points.len(), 33);
        assert_eq!(points.first(), points.last());
    }

    #[test]
    fn an_axis_aligned_ellipse_has_its_standard_deviations() {
        let distribution = SearchDistribution {
            mean: [0.5, 0.25],
            covariance: [[0.04, 0.0], [0.0, 0.01]],
            generation: 1,
        };
        let points = super::ellipse(&distribution, 2.0, 4);
        let close = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs() + (p[1] - q[1]).abs() < 1e-12;
        assert!(close(points[0], [0.9, 0.25]), "{points:?}");
        assert!(close(points[1], [0.5, 0.45]), "{points:?}");
        assert!(close(points[2], [0.1, 0.25]), "{points:?}");
    }
}
