//! The read-only study snapshot both `atune top` and `atune report` render.
//!
//! Neither viewer touches the study loop: they open the journal read-only, fold
//! it into a [`StudyView`], and reduce that to the handful of numbers a human
//! wants to see — the counts, the best trial, the optimization-history curve.
//! Keeping that reduction in one pure place ([`StudySummary::from_view`], which
//! needs no storage at all) is what makes the rendering testable without a
//! terminal or a temp file: a test builds a known [`StudyView`], summarizes it,
//! and asserts the numbers, and both viewers render exactly that summary.

use atune::space::{Distribution, ParamValue};
use atune::study::{Direction, Study, StudyConfig, StudyView};
use atune::trial::{FrozenTrial, TrialState};

use crate::common::{self, CliResult};

/// How many trials sit in each life-cycle state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StateCounts {
    /// Trials in any state.
    pub(crate) total: usize,
    /// `Waiting` trials (created, not yet picked up).
    pub(crate) waiting: usize,
    /// `Running` trials (a worker is evaluating them).
    pub(crate) running: usize,
    /// `Paused` trials (suspended by a scheduler).
    pub(crate) paused: usize,
    /// `Complete` trials (finished successfully).
    pub(crate) complete: usize,
    /// `Pruned` trials (stopped early by a scheduler).
    pub(crate) pruned: usize,
    /// `Failed` trials (stopped by an error).
    pub(crate) failed: usize,
}

impl StateCounts {
    /// Tallies the states of every trial in the view.
    fn tally<'a>(trials: impl Iterator<Item = &'a FrozenTrial>) -> Self {
        let mut counts = Self::default();
        for trial in trials {
            counts.total += 1;
            match trial.state {
                TrialState::Waiting => counts.waiting += 1,
                TrialState::Running => counts.running += 1,
                TrialState::Paused => counts.paused += 1,
                TrialState::Complete => counts.complete += 1,
                TrialState::Pruned => counts.pruned += 1,
                TrialState::Failed => counts.failed += 1,
            }
        }
        counts
    }
}

/// A reduced, render-ready snapshot of a study.
///
/// Built once for `atune report`, and rebuilt each refresh tick for `atune top`
/// (through [`from_study`](StudySummary::from_study), which re-syncs the handle's
/// [`StudyView`] incrementally — so a study being written by a concurrent
/// `atune run` simply shows its latest synced state).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StudySummary {
    /// The study name.
    pub(crate) name: String,
    /// The study seed.
    pub(crate) seed: u64,
    /// The objective directions (one, unless multi-objective).
    pub(crate) directions: Vec<Direction>,
    /// The declared objective names, if any.
    pub(crate) metric_names: Option<Vec<String>>,
    /// What an intermediate `step` counts (the resource-unit label).
    pub(crate) resource_unit: String,
    /// Every trial, ordered by trial number.
    pub(crate) trials: Vec<FrozenTrial>,
    /// The best trial (single-objective only; `None` otherwise or if empty).
    pub(crate) best: Option<FrozenTrial>,
    /// The per-state trial counts.
    pub(crate) counts: StateCounts,
    /// The best-value-so-far curve, as `(trial number, best value)` in trial
    /// order — the optimization history. Empty for a multi-objective study.
    pub(crate) history: Vec<(u64, f64)>,
    /// The parameter names, in declaration order when a space is declared, else
    /// the sorted union of every trial's parameter names.
    pub(crate) param_order: Vec<String>,
}

impl StudySummary {
    /// Re-syncs a study handle and summarizes it.
    ///
    /// This is the only storage-touching entry point; it calls
    /// [`Study::view`], which folds in every record appended since the last look
    /// (so `atune top` sees a concurrent writer's newest trials), and hands the
    /// rest to the pure [`from_view`](StudySummary::from_view).
    ///
    /// # Errors
    ///
    /// Whatever [`Study::view`] reports — a backend fault or a poisoned lock.
    pub(crate) fn from_study(study: &Study) -> CliResult<Self> {
        let view = study.view()?;
        Ok(Self::from_view(study.config(), &view))
    }

    /// Reduces a view to a summary — pure, no storage, no IO.
    pub(crate) fn from_view(config: &StudyConfig, view: &StudyView) -> Self {
        let mut trials: Vec<FrozenTrial> = view.all().cloned().collect();
        trials.sort_by_key(|trial| trial.number.get());

        let counts = StateCounts::tally(trials.iter());
        let best = view.best().cloned();
        let history = best_so_far_curve(&trials, config.directions());
        let param_order = param_order(config, &trials);

        Self {
            name: config.name().to_owned(),
            seed: config.seed(),
            directions: config.directions().to_vec(),
            metric_names: config.metric_names().map(<[String]>::to_vec),
            resource_unit: config.resource_unit().label().to_owned(),
            trials,
            best,
            counts,
            history,
            param_order,
        }
    }

    /// `true` if the study has more than one objective.
    pub(crate) fn is_multi_objective(&self) -> bool {
        self.directions.len() > 1
    }

    /// A human label for the study's direction(s), e.g. `maximize` or
    /// `minimize, maximize`.
    pub(crate) fn direction_label(&self) -> String {
        self.directions
            .iter()
            .map(|direction| match direction {
                Direction::Minimize => "minimize",
                Direction::Maximize => "maximize",
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The best trial's objective, formatted for display (single-objective).
    ///
    /// `None` when there is no best trial (empty, all-failed, or
    /// multi-objective — a Pareto front has no single best).
    pub(crate) fn best_objective_text(&self) -> Option<String> {
        self.best
            .as_ref()
            .and_then(FrozenTrial::single_objective_value)
            .map(format_f64)
    }
}

/// The best-value-so-far curve: for each visible trial in number order that has
/// a finite objective value, the incumbent best up to and including it.
///
/// Only meaningful for a single-objective study; a multi-objective one yields an
/// empty curve (there is no total order to take a running best in).
fn best_so_far_curve(trials: &[FrozenTrial], directions: &[Direction]) -> Vec<(u64, f64)> {
    let [direction] = directions else {
        return Vec::new();
    };
    let mut curve = Vec::new();
    let mut best: Option<f64> = None;
    for trial in trials {
        let Some(value) = trial.single_objective_value() else {
            continue;
        };
        // Skip any non-finite objective (a diverged trial can be `Complete`
        // with `±inf`, not only `NaN`): it cannot be plotted and would poison
        // the chart's min/max. Matches `top`'s finiteness guard.
        if !value.is_finite() {
            continue;
        }
        let incumbent = match best {
            Some(current) if !direction.is_better(value, current) => current,
            _ => value,
        };
        best = Some(incumbent);
        curve.push((trial.number.get(), incumbent));
    }
    curve
}

/// The parameter names to show, in a stable order: the declared space's
/// declaration order when there is one, else the sorted union of every trial's
/// parameter names (so a define-by-run study still lists them deterministically).
fn param_order(config: &StudyConfig, trials: &[FrozenTrial]) -> Vec<String> {
    if let Some(space) = config.space() {
        return space.names().map(ToOwned::to_owned).collect();
    }
    let mut names: Vec<String> = trials
        .iter()
        .flat_map(|trial| trial.params.iter().map(|(name, _)| name.clone()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Formats an `f64` the way both viewers show a value: shortest round-tripping
/// for a finite number, and readable words for the non-finite cases (a raw
/// `inf`/`NaN` is clearer in a report than a blank cell).
pub(crate) fn format_f64(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value < 0.0 { "-inf" } else { "inf" }.to_owned()
    } else {
        format!("{value}")
    }
}

/// A trial's objective, formatted for a one-line cell: `f = v` for a single
/// objective, `[a, b]` for several, `—` when it has none yet.
pub(crate) fn objective_cell(trial: &FrozenTrial) -> String {
    match trial.objective_value() {
        Some([value]) => format_f64(*value),
        Some(values) => format!(
            "[{}]",
            values
                .iter()
                .map(|v| format_f64(*v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "—".to_owned(),
    }
}

/// A trial's parameters as `name=value, …`, sorted by name, categoricals by
/// label — identical to what `atune best`/`run` render.
pub(crate) fn params_inline(trial: &FrozenTrial) -> String {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            format!(
                "{name}={}",
                common::render_value(trial.distributions.get(name), value)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// A short lower-case label for a trial state.
pub(crate) fn state_label(state: TrialState) -> &'static str {
    match state {
        TrialState::Waiting => "waiting",
        TrialState::Running => "running",
        TrialState::Paused => "paused",
        TrialState::Complete => "complete",
        TrialState::Pruned => "pruned",
        TrialState::Failed => "failed",
    }
}

/// A numeric x-coordinate and an axis label for one parameter value, for the
/// per-parameter scatter in `atune report`.
///
/// Numerics use their own value (log10 when the parameter is log-scaled and the
/// value is positive, so a log range spreads out rather than bunching against
/// zero); a boolean is `0`/`1`; a categorical is its choice index, labelled by
/// the choice name. Total: an unknown categorical index falls back to `#index`.
pub(crate) fn param_point(dist: Option<&Distribution>, value: &ParamValue) -> (f64, String) {
    match value {
        ParamValue::F64(v) => {
            let log = matches!(dist, Some(Distribution::Float { log: true, .. }));
            let x = if log && *v > 0.0 { v.log10() } else { *v };
            (x, format_f64(*v))
        }
        ParamValue::I64(v) => {
            let log = matches!(dist, Some(Distribution::Int { log: true, .. }));
            #[allow(clippy::cast_precision_loss, reason = "display coordinate only")]
            let raw = *v as f64;
            let x = if log && raw > 0.0 { raw.log10() } else { raw };
            (x, v.to_string())
        }
        ParamValue::Bool(b) => (if *b { 1.0 } else { 0.0 }, b.to_string()),
        ParamValue::Cat(index) => {
            let label = common::render_value(dist, value);
            (f64::from(*index), label)
        }
    }
}
