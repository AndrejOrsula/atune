//! In-house **PED-ANOVA** hyperparameter importance.
//!
//! [`param_importances`] answers "which hyperparameters mattered for reaching
//! the good trials?" as a closed-form, fully deterministic computation over a
//! study's completed trials — no external algorithm dependency, no RNG, no
//! surrogate model. It reimplements the algorithm of Optuna's
//! `PedAnovaImportanceEvaluator` (Watanabe et al., [*PED-ANOVA: Efficiently
//! Quantifying Hyperparameter Importance in Arbitrary
//! Subspaces*](https://arxiv.org/abs/2304.10255)) and matches it to
//! floating-point precision, which is what the module's goldens assert.
//!
//! # The algorithm
//!
//! For each parameter `p`, over the completed trials of one objective:
//!
//! ```text
//! importance[p] = quantile^2 * pearson_divergence(p)
//! quantile      = n_top / n_region
//! ```
//!
//! - The **top-target set** is the best `target_quantile` (`0.1`) fraction of
//!   trials by the canonical quality order: declared constraints first,
//!   feasible constraints next, and least total violation next. Objective
//!   value orders unconstrained or feasible ties; equal infeasible violations
//!   remain tied and use trial number as the member boundary. A floor of two
//!   keeps every objective tie at the cutoff; an equal-infeasible-violation
//!   tie uses that same trial-number boundary instead of expanding past it.
//!   When the input view has no attached constraints this degenerates to
//!   objective order. The **region** is every completed trial
//!   (`region_quantile = 1.0`), so `quantile = n_top / n_all`.
//! - Each parameter's values are folded onto an integer grid — numerics through
//!   the linear/log grid, categoricals by choice index — and a one-dimensional
//!   density is fitted to the top set and to the region (in the private
//!   `parzen` submodule). The Pearson divergence between them, weighted by
//!   `quantile^2`, is
//!   the importance: a parameter whose good-trial distribution looks just like
//!   its overall distribution did not matter and scores near zero.
//!
//! A parameter that took a single value, and a study of two or fewer trials or
//! an entirely single-valued space, all score `0.0` by construction — there is
//! nothing to distinguish.
//!
//! # Conditional parameters (opt-in)
//!
//! The default evaluator assesses only the intersection search space, so a
//! parameter that exists under one branch of a define-by-run space is dropped.
//! [`PedAnova::with_conditional`] switches to conditional PED-ANOVA (Ito et
//! al., [*Conditional PED-ANOVA: Hyperparameter Importance in Hierarchical &
//! Dynamic Search Spaces*](https://arxiv.org/abs/2601.20800), Theorem 4.2 and
//! Algorithm 1; Optuna's `optuna/importance/_ped_anova/evaluator.py`). Every
//! parameter any completed trial recorded is assessed. Each one partitions the
//! region into *regimes* by its recorded distribution, absence being one
//! regime of its own, and drops a regime of fewer than two trials:
//!
//! ```text
//! importance[p] = quantile^2 * sum_i (alpha_i^2 / beta_i) * pearson_i(p)
//! alpha_i       = n_top in regime i / n_top
//! beta_i        = n_region in regime i / n_region
//! ```
//!
//! The absent regime and a single-valued regime contribute nothing. With one
//! regime holding every trial (`alpha = beta = 1`) the sum reduces to the
//! default formula, so on a fixed search space both modes agree bit for bit.
//! Both modes select the top set the same way (above).
//!
//! # Determinism
//!
//! PED-ANOVA has no random component, and neither does this module: the result
//! is a pure function of the trials, their recorded distributions, and the
//! objective index. Trials are read in trial-number order
//! ([`StudyView::completed`]), and ties in the final ranking break by parameter
//! name, so two calls on the same view are byte-identical.
//!
//! # Example
//!
//! This example only compiles with the `importance` feature (the whole module
//! is gated on it):
//!
//! ```
//! use atune::prelude::*;
//!
//! let study = Study::builder()
//!     .budget(Budget::trials(64))
//!     .create(StudyConfig::new("importance-demo").with_seed(1))?;
//! study.optimize(|ctx| {
//!     let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
//!     let y = ctx.suggest_f64("y", -5.0..=5.0, Scale::Linear)?;
//!     Ok((x * x + 0.001 * y * y).into()) // x's contribution dwarfs y's
//! })?;
//!
//! let view = study.view()?;
//! let raw = atune::importance::param_importances(&view, 0)?;
//! // Both tuned parameters are assessed; `x` is by far the more important.
//! assert_eq!(raw.len(), 2);
//! assert_eq!(raw[0].0, "x");
//! # Ok::<(), atune::Error>(())
//! ```

use atune_core::error::{Error, Result};
use atune_core::pareto::{Point, constrained_dominates, is_feasible, total_violation};
use atune_core::space::{Distribution, ParamValue};
use atune_core::study::{Direction, Study, StudySnapshot, StudyView};
use atune_core::trial::FrozenTrial;
use std::collections::BTreeMap;

mod parzen;
use parzen::build_density;

/// `target_quantile` (`gamma'` in the paper): the fraction of trials that form
/// the top-target set.
const TARGET_QUANTILE: f64 = 0.1;

/// The minimum size of the top-target set — at least the two best trials are
/// always kept, so a density can be fitted.
const MIN_N_TOP_TRIALS: usize = 2;

/// The `+1e-12` floor added to every density before the ratio is taken, exactly
/// as Optuna does. It is why a "perfectly unimportant" parameter scores a
/// vanishing positive number rather than a hard zero.
const PDF_FLOOR: f64 = 1e-12;

/// The minimum number of region trials a conditional regime needs before its
/// densities are fitted (`_min_n_trials_in_regime` in Optuna). Smaller regimes
/// are dropped and contribute nothing.
const MIN_N_TRIALS_IN_REGIME: usize = 2;

/// PED-ANOVA evaluator settings.
///
/// [`PedAnova::new`] (also [`Default`]) is the evaluator behind
/// [`param_importances`]: same output, bit for bit. Each `with_*` setting is
/// off by default.
///
/// # Example
///
/// A parameter that exists only under one categorical branch is assessed once
/// [`with_conditional`](Self::with_conditional) is on; the default evaluator
/// drops it from the intersection search space. Here `sub` is recorded only by
/// the `kind = a` trials, and the two `a/p` trials are the best:
///
/// ```
/// use atune::id::{StudyId, TrialId, TrialNumber};
/// use atune::importance::PedAnova;
/// use atune::prelude::*;
/// use atune::space::Assignment;
/// use std::collections::BTreeMap;
///
/// let kind = Distribution::cat_labels(["a", "b"])?;
/// let sub = Distribution::cat_labels(["p", "q"])?;
/// let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
/// // (kind, sub under kind = a, objective)
/// let rows = [(0, Some(0), 0.0), (0, Some(1), 1.0), (0, Some(0), 0.0), (0, Some(1), 1.0)]
///     .into_iter()
///     .chain([(1, None, 2.0); 4]);
/// for (number, (k, branch, value)) in (0_u64..).zip(rows) {
///     let (id, num) = (TrialId::new(number), TrialNumber::new(number));
///     let mut trial = FrozenTrial::new(id, num, StudyId::new(1), 0);
///     trial.state = TrialState::Complete;
///     trial.values = Some(vec![value]);
///     let mut params = Assignment::new();
///     params.insert("kind", ParamValue::Cat(k));
///     let mut dists = BTreeMap::from([("kind".to_owned(), kind.clone())]);
///     if let Some(index) = branch {
///         params.insert("sub", ParamValue::Cat(index));
///         dists.insert("sub".to_owned(), sub.clone());
///     }
///     trial.params = params;
///     trial.distributions = dists;
///     view.upsert(trial);
/// }
///
/// let default = atune::importance::param_importances(&view, 0)?;
/// assert_eq!(default.len(), 1); // only `kind`
///
/// let conditional = PedAnova::new()
///     .with_conditional(true)
///     .param_importances(&view, 0)?;
/// assert_eq!(conditional[0].0, "sub");
/// assert!((conditional[0].1 - 1.0 / 72.0).abs() < 1e-9);
/// assert!((conditional[1].1 - 1.0 / 144.0).abs() < 1e-9);
/// # Ok::<(), atune::Error>(())
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PedAnova {
    conditional: bool,
}

impl PedAnova {
    /// The default evaluator, identical to [`param_importances`].
    #[must_use]
    pub const fn new() -> Self {
        Self { conditional: false }
    }

    /// Assess conditional parameters (absent from some completed trials, or
    /// recorded with different distributions) by conditional PED-ANOVA instead
    /// of dropping them; see the [module docs](self#conditional-parameters-opt-in).
    ///
    /// Off by default. Following Optuna's semantics, a trial missing the
    /// parameter falls into the inactive regime, each distinct recorded
    /// distribution is its own regime, a regime with fewer than two region
    /// trials is dropped, and the result covers every parameter any completed
    /// trial recorded, sorted most important first.
    #[must_use]
    pub const fn with_conditional(mut self, enabled: bool) -> Self {
        self.conditional = enabled;
        self
    }

    /// Whether conditional PED-ANOVA is enabled.
    #[must_use]
    pub const fn conditional(&self) -> bool {
        self.conditional
    }

    /// Raw importances for one objective, most important first, under these
    /// settings. With default settings this is [`param_importances`].
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if `objective` is not a valid objective index for
    /// the study.
    pub fn param_importances(
        &self,
        view: &StudyView,
        objective: usize,
    ) -> Result<Vec<(String, f64)>> {
        if self.conditional {
            evaluate_conditional(view, objective, true)
        } else {
            evaluate(view, objective, true)
        }
    }

    /// [`param_importances`](Self::param_importances) over a canonical,
    /// hydrated snapshot, as [`param_importances_snapshot`] does.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if `objective` is not a valid objective index.
    pub fn param_importances_snapshot(
        &self,
        snapshot: &StudySnapshot,
        objective: usize,
    ) -> Result<Vec<(String, f64)>> {
        self.param_importances(snapshot.view(), objective)
    }

    /// [`param_importances`](Self::param_importances) over one canonical
    /// snapshot taken from `study`, as [`param_importances_study`] does.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the snapshot cannot be read, or an
    /// [`Error::OutOfRange`] when `objective` is not present.
    pub fn param_importances_study(
        &self,
        study: &Study,
        objective: usize,
    ) -> Result<Vec<(String, f64)>> {
        let snapshot = study.snapshot()?;
        self.param_importances_snapshot(&snapshot, objective)
    }
}

/// Raw (un-normalized) PED-ANOVA importances for one objective, most important
/// first.
///
/// Returns one `(name, importance)` pair per parameter of the study's
/// **intersection search space** — the parameters present, with an identical
/// recorded distribution, in every completed trial. A parameter that is
/// single-valued, or absent from some trial, or whose distribution drifted
/// between trials, is handled cleanly: single-valued parameters appear with
/// importance `0.0`; the others are omitted. This mirrors Optuna 4.x's
/// `PedAnovaImportanceEvaluator().evaluate(study)`;
/// [`PedAnova::with_conditional`] assesses the omitted conditional parameters
/// instead.
///
/// `objective` selects the objective for a multi-objective study (`0` for the
/// usual single-objective case). The direction of *that* objective decides the
/// objective part of which trials are "good"; an attached constraint vector is
/// preferred before that objective.
/// Completed trials whose objective vector is missing, non-finite for the
/// selected objective, or not exactly as wide as the study's directions are
/// excluded from the population.
///
/// The values are un-normalized, as Optuna's `evaluate()` returns them; pass
/// the result through [`normalized`] for the sum-to-one form
/// `get_param_importances` returns.
///
/// # Errors
///
/// [`Error::OutOfRange`] if `objective` is not a valid objective index for the
/// study.
pub fn param_importances(view: &StudyView, objective: usize) -> Result<Vec<(String, f64)>> {
    evaluate(view, objective, true)
}

/// Computes importances from a canonical, hydrated study observation.
///
/// The raw [`param_importances`] function remains available for callers that
/// already own a [`StudyView`]. A snapshot is the study-owned entry point: its
/// view has persisted constraints and replicate state attached before the
/// target population is selected.
///
/// # Errors
///
/// [`Error::OutOfRange`] if `objective` is not a valid objective index.
pub fn param_importances_snapshot(
    snapshot: &StudySnapshot,
    objective: usize,
) -> Result<Vec<(String, f64)>> {
    param_importances(snapshot.view(), objective)
}

/// Computes importances by taking one canonical snapshot from `study`.
///
/// # Errors
///
/// Returns a storage error when the snapshot cannot be read, or an
/// [`Error::OutOfRange`] when `objective` is not present.
pub fn param_importances_study(study: &Study, objective: usize) -> Result<Vec<(String, f64)>> {
    let snapshot = study.snapshot()?;
    param_importances_snapshot(&snapshot, objective)
}

/// Normalize raw importances so they sum to one, as
/// `get_param_importances(..., normalize=True)` does.
///
/// Each value is divided by the total. When every importance is exactly zero
/// (nothing to distinguish — a tiny study, or a fully single-valued space) the
/// mass is spread uniformly, `1 / n` per parameter, rather than dividing by
/// zero. Order (most important first) is preserved.
#[must_use]
pub fn normalized(importances: &[(String, f64)]) -> Vec<(String, f64)> {
    let total: f64 = importances.iter().map(|(_, value)| value).sum();
    let count = importances.len();
    importances
        .iter()
        .map(|(name, value)| {
            let normalized = if total == 0.0 {
                if count == 0 {
                    0.0
                } else {
                    1.0 / usize_to_f64(count)
                }
            } else {
                value / total
            };
            (name.clone(), normalized)
        })
        .collect()
}

/// The evaluator proper. `evaluate_on_local` chooses the region density
/// (`true`, the product path) versus a uniform search-space reference
/// (`false`); [`param_importances`] fixes it to `true`.
fn evaluate(
    view: &StudyView,
    objective: usize,
    evaluate_on_local: bool,
) -> Result<Vec<(String, f64)>> {
    let (direction, trials) = population(view, objective)?;

    // The intersection search space: parameters common to every such trial with
    // an identical recorded distribution.
    let dists = intersection(&trials);
    if dists.is_empty() {
        return Ok(Vec::new());
    }

    // Single-valued parameters carry no information and score 0.0; they are
    // excluded from the per-parameter loop, as in Optuna.
    let mut importances: BTreeMap<String, f64> = BTreeMap::new();
    for (name, dist) in &dists {
        if dist.is_single_valued() {
            importances.insert(name.clone(), 0.0);
        }
    }
    let non_single: Vec<(&String, &Distribution)> = dists
        .iter()
        .filter(|(_, dist)| !dist.is_single_valued())
        .collect();

    // Early-out 1: a wholly single-valued space — every importance is 0.0.
    if non_single.is_empty() {
        return Ok(sort_descending(importances));
    }
    // Early-out 2: too few trials to carve out a top set — everything is 0.0.
    if trials.len() <= MIN_N_TOP_TRIALS {
        for name in dists.keys() {
            importances.insert(name.clone(), 0.0);
        }
        return Ok(sort_descending(importances));
    }

    // The top-target set; the region is every trial (region_quantile == 1.0).
    let top = top_quantile(&trials, direction);
    let quantile = usize_to_f64(top.len()) / usize_to_f64(trials.len());

    for (name, dist) in non_single {
        let region_values: Vec<ParamValue> = trials
            .iter()
            .filter_map(|(trial, _)| trial.params.get(name).copied())
            .collect();
        let top_values: Vec<ParamValue> = top
            .iter()
            .filter_map(|&index| trials[index].0.params.get(name).copied())
            .collect();
        let pearson = pearson_divergence(dist, &top_values, &region_values, evaluate_on_local);
        importances.insert(name.clone(), quantile * quantile * pearson);
    }

    Ok(sort_descending(importances))
}

/// The conditional evaluator behind [`PedAnova::with_conditional`]: Theorem
/// 4.2 and Algorithm 1 of conditional PED-ANOVA, as Optuna's
/// `PedAnovaImportanceEvaluator.evaluate` implements them. The top set and the
/// early-outs are the default evaluator's, so a fixed search space gives the
/// same bits as [`evaluate`].
fn evaluate_conditional(
    view: &StudyView,
    objective: usize,
    evaluate_on_local: bool,
) -> Result<Vec<(String, f64)>> {
    let (direction, trials) = population(view, objective)?;

    // Every parameter any trial recorded (Optuna's `_resolve_params`), each
    // starting at 0.0. The BTreeMap fixes the iteration order by name.
    let mut importances: BTreeMap<String, f64> = trials
        .iter()
        .flat_map(|(trial, _)| trial.distributions.keys())
        .map(|name| (name.clone(), 0.0))
        .collect();
    if importances.is_empty() || trials.len() <= MIN_N_TOP_TRIALS {
        return Ok(sort_descending(importances));
    }

    let top = top_quantile(&trials, direction);
    let mut in_top = vec![false; trials.len()];
    for &index in &top {
        in_top[index] = true;
    }
    let n_top = usize_to_f64(top.len());
    let n_region = usize_to_f64(trials.len());
    let quantile = n_top / n_region;

    for (name, importance) in &mut importances {
        let mut total = 0.0;
        for (dist, members) in regimes(&trials, name) {
            // The inactive regime and single-valued regimes carry no density.
            let Some(dist) = dist.filter(|dist| !dist.is_single_valued()) else {
                continue;
            };
            let value_of = |index: usize| trials[index].0.params.get(name).copied();
            let region_values: Vec<ParamValue> = members
                .iter()
                .filter_map(|&index| value_of(index))
                .collect();
            let top_values: Vec<ParamValue> = members
                .iter()
                .filter(|&&index| in_top[index])
                .filter_map(|&index| value_of(index))
                .collect();
            let n_top_regime = members.iter().filter(|&&index| in_top[index]).count();
            if n_top_regime == 0 {
                continue;
            }
            let alpha = usize_to_f64(n_top_regime) / n_top;
            let beta = usize_to_f64(members.len()) / n_region;
            let pearson = pearson_divergence(dist, &top_values, &region_values, evaluate_on_local);
            total += alpha * alpha / beta * pearson;
        }
        *importance = total * (quantile * quantile);
    }

    Ok(sort_descending(importances))
}

/// Partitions `trials` (by index) into the regimes of parameter `name`: one per
/// distinct recorded distribution, plus `None` for the trials that never
/// recorded it. Regimes appear in order of first occurrence in trial-number
/// order, as Optuna's insertion-ordered dict does, and those with fewer than
/// [`MIN_N_TRIALS_IN_REGIME`] trials are dropped.
fn regimes<'a>(
    trials: &[(&'a FrozenTrial, f64)],
    name: &str,
) -> Vec<(Option<&'a Distribution>, Vec<usize>)> {
    let mut regimes: Vec<(Option<&'a Distribution>, Vec<usize>)> = Vec::new();
    for (index, (trial, _)) in trials.iter().enumerate() {
        let dist = trial.distributions.get(name);
        match regimes.iter_mut().find(|(key, _)| *key == dist) {
            Some((_, members)) => members.push(index),
            None => regimes.push((dist, vec![index])),
        }
    }
    regimes.retain(|(_, members)| members.len() >= MIN_N_TRIALS_IN_REGIME);
    regimes
}

/// The objective's direction and the trials importance is computed over:
/// completed trials carrying a finite value for this objective and exactly the
/// study's objective arity, in trial-number order (the determinism key).
fn population(view: &StudyView, objective: usize) -> Result<(Direction, Vec<(&FrozenTrial, f64)>)> {
    let directions = view.directions();
    let direction = *directions.get(objective).ok_or_else(|| Error::OutOfRange {
        param: "objective".to_owned(),
        detail: format!(
            "study has {} objective(s); asked for index {objective}",
            directions.len()
        ),
    })?;
    let trials = view
        .completed()
        .filter_map(|trial| {
            objective_value(trial, objective, directions.len()).map(|value| (trial, value))
        })
        .collect();
    Ok((direction, trials))
}

/// The finite objective value at index `objective`, if this trial has one and
/// its vector has exactly the study's objective arity.
fn objective_value(
    trial: &FrozenTrial,
    objective: usize,
    expected_objectives: usize,
) -> Option<f64> {
    trial
        .objective_value()
        .filter(|values| values.len() == expected_objectives)
        .and_then(|values| values.get(objective))
        .copied()
        .filter(|value| value.is_finite())
}

/// The intersection search space over `trials`: a parameter survives only if it
/// appears in every trial with a bit-for-bit identical [`Distribution`].
///
/// This is Optuna's `intersection_search_space` restricted to completed trials
/// (the only ones importance is computed over), so a define-by-run parameter
/// that some trials never suggested — or whose bounds drifted — is dropped
/// rather than mis-encoded.
fn intersection(trials: &[(&FrozenTrial, f64)]) -> BTreeMap<String, Distribution> {
    let mut common: Option<BTreeMap<String, Distribution>> = None;
    for (trial, _) in trials {
        match common.as_mut() {
            None => common = Some(trial.distributions.clone()),
            Some(map) => map.retain(|name, dist| trial.distributions.get(name) == Some(dist)),
        }
    }
    common.unwrap_or_default()
}

/// The indices (into `trials`) of the top-target set.
///
/// The canonical constraint quality (declared, feasible, then least total
/// violation) is compared before the objective. Objective direction ranks
/// unconstrained or feasible ties; equal infeasible violation is a semantic
/// tie and is resolved only by trial number. The cutoff is the greater of the
/// two-trial floor and the target-quantile position. Objective ties at that
/// quality survive; an equal-infeasible-violation tie uses the trial-number
/// boundary instead.
fn top_quantile(trials: &[(&FrozenTrial, f64)], direction: Direction) -> Vec<usize> {
    let n = trials.len();
    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&left, &right| {
        canonical_quality(&trials[left], &trials[right], direction)
            .then_with(|| trials[left].0.number.cmp(&trials[right].0.number))
    });

    // `ceil(gamma' * n) - 1`, floored at 0 and clamped into the array.
    let cutoff_index = f64_ceil_to_usize(TARGET_QUANTILE * usize_to_f64(n))
        .saturating_sub(1)
        .min(n - 1);
    let floor_index = sorted[MIN_N_TOP_TRIALS - 1];
    let target_index = sorted[cutoff_index];
    let cutoff_index =
        if canonical_quality(&trials[floor_index], &trials[target_index], direction).is_lt() {
            target_index
        } else {
            floor_index
        };

    let cutoff_trial = trials[cutoff_index].0;
    (0..n)
        .filter(|&index| {
            let trial = trials[index].0;
            if equal_infeasible_violation(trial, cutoff_trial) {
                // Equal violation is a quality tie, but the canonical member
                // boundary is deterministic trial-number order.
                trial.number <= cutoff_trial.number
            } else {
                canonical_quality(&trials[index], &trials[cutoff_index], direction).is_le()
            }
        })
        .collect()
}

/// Canonical quality ordering for one-objective analysis.
///
/// `Ordering::Less` means that `left` belongs before `right` in the top set.
/// A missing constraint declaration is below every declaration; declared
/// feasible points are above declared infeasible points; two infeasible points
/// are ordered by total violation. Equal infeasible quality deliberately
/// remains equal so the deterministic trial-number fallback in
/// [`top_quantile`] is the only tie-break.
fn canonical_quality(
    left: &(&FrozenTrial, f64),
    right: &(&FrozenTrial, f64),
    direction: Direction,
) -> std::cmp::Ordering {
    let directions = [direction];
    let left_values = [left.1];
    let right_values = [right.1];
    let left_point = Point::new(&left_values, left.0.declared_constraints().unwrap_or(&[]));
    let right_point = Point::new(&right_values, right.0.declared_constraints().unwrap_or(&[]));
    if constrained_dominates(left_point, right_point, &directions) {
        std::cmp::Ordering::Less
    } else if constrained_dominates(right_point, left_point, &directions) {
        std::cmp::Ordering::Greater
    } else if equal_infeasible_violation(left.0, right.0) {
        // Deb's rule stops at total violation for two infeasible points. Equal
        // violation is a semantic tie: the objective must not select one
        // before the deterministic trial-number fallback in `top_quantile`.
        std::cmp::Ordering::Equal
    } else {
        objective_order(left.1, right.1, direction)
    }
}

/// Whether two trials are both infeasible and have exactly equal total
/// violation. This is the one quality tie whose cutoff membership is resolved
/// by trial number rather than by including every tied row.
fn equal_infeasible_violation(left: &FrozenTrial, right: &FrozenTrial) -> bool {
    let (Some(left_constraints), Some(right_constraints)) =
        (left.declared_constraints(), right.declared_constraints())
    else {
        return false;
    };
    !is_feasible(left_constraints)
        && !is_feasible(right_constraints)
        && total_violation(left_constraints)
            .total_cmp(&total_violation(right_constraints))
            .is_eq()
}

/// Orders finite objective values in the study's direction. A `NaN` is worse
/// than every ordinary value in either direction and two `NaN`s remain tied;
/// this keeps the fallback deterministic even when the private helper is used
/// directly by a test with hostile input.
fn objective_order(left: f64, right: f64, direction: Direction) -> std::cmp::Ordering {
    match (left.is_nan(), right.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => match direction {
            Direction::Minimize => left.total_cmp(&right),
            Direction::Maximize => right.total_cmp(&left),
        },
    }
}

/// The Pearson divergence between the top-set and region densities of one
/// parameter, `sum_x pdf_local[x] * (pdf_top[x] / pdf_local[x] - 1)^2`.
///
/// Both densities are floored by [`PDF_FLOOR`] before the ratio. With
/// `evaluate_on_local == false` the region density is replaced by the uniform
/// search-space reference `1 / n_steps` (and, matching Optuna, that uniform
/// reference is *not* floored).
fn pearson_divergence(
    dist: &Distribution,
    top_values: &[ParamValue],
    region_values: &[ParamValue],
    evaluate_on_local: bool,
) -> f64 {
    let pe_top = build_density(dist, top_values);
    let n_steps = pe_top.n_steps();
    let pdf_top: Vec<f64> = (0..n_steps).map(|x| pe_top.pdf(x) + PDF_FLOOR).collect();

    let pdf_local: Vec<f64> = if evaluate_on_local {
        let pe_region = build_density(dist, region_values);
        (0..n_steps).map(|x| pe_region.pdf(x) + PDF_FLOOR).collect()
    } else {
        vec![1.0 / usize_to_f64(n_steps); n_steps]
    };

    pdf_local
        .iter()
        .zip(&pdf_top)
        .map(|(&local, &top)| local * (top / local - 1.0).powi(2))
        .sum()
}

/// Order by importance descending, breaking ties by name ascending — a total,
/// deterministic order.
fn sort_descending(importances: BTreeMap<String, f64>) -> Vec<(String, f64)> {
    let mut ranked: Vec<(String, f64)> = importances.into_iter().collect();
    ranked.sort_by(|(a_name, a_value), (b_name, b_value)| {
        b_value.total_cmp(a_value).then_with(|| a_name.cmp(b_name))
    });
    ranked
}

#[expect(
    clippy::cast_precision_loss,
    reason = "small count to f64; values are far below 2^53"
)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "ceil of a small non-negative product; `as` saturates and maps NaN to 0"
)]
fn f64_ceil_to_usize(value: f64) -> usize {
    let ceil = value.ceil();
    if ceil <= 0.0 {
        0
    } else if ceil >= usize_to_f64(usize::MAX) {
        usize::MAX
    } else {
        ceil as usize
    }
}

#[cfg(test)]
mod tests;
