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
//! ([`StudyView::completed`](atune_core::study::StudyView::completed)), and ties in the final ranking break by parameter
//! name, so two calls on the same view are byte-identical.
//!
//! # Example
//!
//! This example only compiles with the `importance` feature (the whole module
//! is gated on it):
//!
//! ```
//! use atune::space::Scale;
//! use atune::study::{Budget, Study, StudyConfig};
//!
//! let study = Study::builder()
//!     .budget(Budget::new_with_trials(64))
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
//! let [first, _] = raw.as_slice() else {
//!     panic!("expected exactly two importances");
//! };
//! assert_eq!(first.name, "x");
//! # Ok::<(), atune::Error>(())
//! ```

mod evaluator;
mod parzen;

pub use evaluator::{
    ParamImportance, PedAnova, normalized, param_importances, param_importances_snapshot,
    param_importances_study,
};

#[cfg(test)]
mod tests;
