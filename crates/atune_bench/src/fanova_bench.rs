//! Forest-fANOVA importance, for cross-checking the in-house PED-ANOVA ranking.
//!
//! The oracle helper. It fits the [`fanova`] crate's random-forest fANOVA
//! to a study's completed trials and returns a per-parameter importance ranking
//! — an estimator **independent** of atune's own PED-ANOVA (a random-forest
//! variance decomposition versus a closed-form Parzen-density divergence), so
//! agreement on the *ranking* is real evidence rather than a tautology. The
//! absolute values differ by construction; only the ordering is meant to line
//! up.
//!
//! The encoding mirrors what PED-ANOVA folds onto its grid, so both estimators
//! see the same features: a numeric parameter contributes its value, a boolean
//! `0.0`/`1.0`, and a categorical its choice index as an `f64` (the same
//! `wasm_fanova_calculate` feature construction optuna-dashboard uses). The
//! forest is seeded ([`FOREST_SEED`]) so the ranking is deterministic run to
//! run.

use std::collections::BTreeMap;

use atune::importance::ParamImportance;
use atune_core::space::{Distribution, ParamValue};
use atune_core::study::StudyView;
use atune_core::trial::FrozenTrial;
use fanova::{FanovaOptions, FitError, RandomForestOptions};

/// The fixed random-forest seed, so a run's ranking is reproducible.
pub const FOREST_SEED: u64 = 0;

/// The forest-fANOVA importance ranking of a study's parameters, most important
/// first.
///
/// Reads the completed trials carrying a finite value for `objective`, builds
/// the **column-major** fANOVA input over the intersection search space (the
/// parameters present with an identical recorded distribution in every such
/// trial — the same space PED-ANOVA scores over), fits a seeded random forest,
/// and returns each parameter's `quantify_importance(&[i]).mean`. Ties break by
/// name, so the order is total and deterministic.
///
/// An empty ranking is returned when there is no shared search space (no common
/// parameter across the completed trials), rather than an error.
///
/// # Errors
///
/// [`FitError`] if the forest cannot be fitted — in practice only when there are
/// no rows to fit (every completed trial lacked a finite objective).
pub fn fanova_ranking(
    view: &StudyView,
    objective: usize,
) -> Result<Vec<ParamImportance>, FitError> {
    // Completed trials carrying a finite objective, in trial-number order.
    let trials: Vec<(&FrozenTrial, f64)> = view
        .completed()
        .filter_map(|trial| finite_objective(trial, objective).map(|value| (trial, value)))
        .collect();

    // The intersection search space: parameters common to every such trial with
    // a bit-for-bit identical distribution (PED-ANOVA's own space rule).
    let names = intersection_names(&trials);
    if names.is_empty() {
        return Ok(Vec::new());
    }

    // Column-major features (one column per parameter) + the row-aligned target.
    let columns: Vec<Vec<f64>> = names
        .iter()
        .map(|name| {
            trials
                .iter()
                .map(|(trial, _)| encode(trial.params.get(name)))
                .collect()
        })
        .collect();
    let target: Vec<f64> = trials.iter().map(|(_, value)| *value).collect();
    let features: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();

    let mut model = FanovaOptions::new()
        .random_forest(RandomForestOptions::new().seed(FOREST_SEED))
        .fit(features, &target)?;

    let mut ranking: Vec<ParamImportance> = names
        .iter()
        .enumerate()
        .map(|(index, name)| ParamImportance {
            name: name.clone(),
            importance: model.quantify_importance(&[index]).mean,
        })
        .collect();
    ranking.sort_by(|a, b| {
        b.importance
            .total_cmp(&a.importance)
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok(ranking)
}

/// The finite objective value at index `objective`, if this trial has one.
fn finite_objective(trial: &FrozenTrial, objective: usize) -> Option<f64> {
    trial
        .objective_value()
        .and_then(|values| values.get(objective))
        .copied()
        .filter(|value| value.is_finite())
}

/// The parameter names present in every trial with an identical distribution,
/// sorted (the `BTreeMap` key order).
fn intersection_names(trials: &[(&FrozenTrial, f64)]) -> Vec<String> {
    let mut common: Option<BTreeMap<String, Distribution>> = None;
    for (trial, _) in trials {
        match common.as_mut() {
            None => common = Some(trial.distributions.clone()),
            Some(map) => map.retain(|name, dist| trial.distributions.get(name) == Some(dist)),
        }
    }
    common
        .map(|map| map.into_keys().collect())
        .unwrap_or_default()
}

/// Encodes one parameter value as an `f64` feature: numerics by value, booleans
/// as `0.0`/`1.0`, categoricals by choice index.
#[expect(
    clippy::cast_precision_loss,
    reason = "a hyperparameter integer is tiny, far inside f64's exact range; this is an analysis feature, not a lossless round-trip"
)]
fn encode(value: Option<&ParamValue>) -> f64 {
    match value {
        Some(ParamValue::F64(v)) => *v,
        Some(ParamValue::I64(v)) => *v as f64,
        Some(ParamValue::Bool(b)) => f64::from(u8::from(*b)),
        Some(ParamValue::Cat(index)) => f64::from(*index),
        // Unreachable: the intersection guarantees every trial carries the name.
        None => f64::NAN,
    }
}
