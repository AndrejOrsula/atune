//! In-house **PED-ANOVA** hyperparameter importance.
//!
//! [`param_importances`] estimates which hyperparameters distinguish better
//! trials from the rest. It computes deterministic importances from completed
//! trials without a random sampler or surrogate model. The implementation
//! follows Optuna's `PedAnovaImportanceEvaluator` and matches it to floating-
//! point precision (Watanabe et al., [*PED-ANOVA: Efficiently Quantifying
//! Hyperparameter Importance in Arbitrary Subspaces*](https://arxiv.org/abs/2304.10255)).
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
//!   remain tied and use trial number as the member boundary. The top set
//!   includes at least two trials. Objective ties at the cutoff are kept;
//!   equal infeasible violations use the same trial-number boundary.
//!   When the input view has no attached constraints this degenerates to
//!   objective order. The **region** is every completed trial
//!   (`region_quantile = 1.0`), so `quantile = n_top / n_all`.
//! - Each parameter's values are folded onto an integer grid: numerics through
//!   the linear/log grid, categoricals by choice index — and a one-dimensional
//!   density is fitted to the top set and to the region (in the private
//!   `parzen` submodule). The Pearson divergence between them, weighted by
//!   `quantile^2`, is the importance. A parameter whose good-trial distribution
//!   resembles its overall distribution scores near zero.
//!
//! A single-valued parameter scores `0.0`. The same applies to studies with at
//! most two trials or spaces where every parameter is single-valued.
//!
//! # Conditional parameters (opt-in)
//!
//! By default, the evaluator considers only the intersection search space, so it
//! omits parameters that appear only on one branch of a define-by-run space.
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
//! Both modes select the top set using the same rules described above.
//!
//! # Determinism
//!
//! PED-ANOVA has no random component. Results depend only on the trials, their
//! recorded distributions, and the objective index. Trials are read in
//! trial-number order
//! ([`StudyView::completed`](atune_core::study::StudyView::completed)); ties in
//! the final ranking break by parameter name. Repeated calls on the same view
//! return identical results.
//!
//! # Example
//!
//! This example requires the `importance` feature, which enables the module:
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
