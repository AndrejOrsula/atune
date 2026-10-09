//! `AutoSampler`: a rule-based sampler pick from a study's shape and budget.
//!
//! [`auto_sampler`] answers "which built-in sampler should this study use?"
//! from three cheap, static inputs — the [`SpaceSchema`], the [`Budget`] and
//! the objective [`Direction`]s — with **no meta-learning, no ambient state and
//! no RNG**: the same inputs always yield the same pick (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! It is **opt-in by construction**:
//! the [`StudyBuilder`](crate::study::StudyBuilder) default stays
//! [`Random`], so a caller that ignores this helper
//! regresses nothing. Pass the returned `Arc<dyn Sampler>` to
//! [`StudyBuilder::sampler`](crate::study::StudyBuilder).
//!
//! # The rule ladder
//!
//! The first matching rule wins, top to bottom:
//!
//! 1. **Multi-objective** (`directions.len() > 1`) → [`Nsga2`]
//!    — the only built-in that ranks a Pareto front.
//! 2. **Empty space** (nothing to sample) → [`Random`].
//! 3. **Small finite space the budget can enumerate** — a finite
//!    [`cardinality`](crate::space::SpaceSchema) `c ≤ 256` with a trial budget
//!    of at least `c` — → [`Grid`]: exhaustive
//!    enumeration is optimal when it is affordable.
//! 4. **A budget too small to fit a model** (`max_trials < 8`) →
//!    [`Qmc`]: a low-discrepancy space-filling design beats
//!    both uniform random and a starved history model on a handful of points.
//! 5. **Categorical-heavy** (at least half the parameters are categorical or
//!    boolean) → [`Tpe`]: TPE models categorical and mixed
//!    spaces natively, where a continuous GP kernel does not.
//! 6. **All-continuous with an adequate budget**, by dimension:
//!    **low-dimensional** (`dim ≤ 8`) → `GpEi` (the `gp` feature), else [`Tpe`];
//!    **medium-dimensional** (`9 ≤ dim ≤ 40`) → `Cmaes` (the `cmaes` feature) with
//!    a budget that covers it, else [`Tpe`]. So a small continuous space never
//!    picks CMA-ES, whether or not `gp` is compiled in.
//! 7. **Anything else** (a mixed space that is not categorical-heavy) →
//!    [`Tpe`].
//!
//! [`Random`] is deliberately reserved for the
//! degenerate cases (rules 2); everywhere else a history-aware sampler
//! dominates uniform random as a default. `Dehb` and `Carbs` are **not**
//! auto-selected: DEHB needs a multi-fidelity objective (intermediate reports
//! against a resource budget) and CARBS needs a per-trial cost signal, neither
//! of which this static entry point can detect — selecting them blind would
//! misconfigure the study.
//!
//! # Introspection
//!
//! [`auto_sampler`] is [`auto_sampler_choice`] (the nameable
//! [`SamplerChoice`] discriminant, the pick without constructing the sampler)
//! followed by construction, so a caller can log or assert the decision without
//! building anything.

use std::sync::Arc;

use atune_core::error::{Error, Result};
use atune_core::sampler::{Grid, Nsga2, Qmc, Random, Sampler, Tpe};
use atune_core::space::{SpacePolicy, SpaceSchema, ValueKind};
use atune_core::study::{Budget, Direction};

/// A finite space with at most this many configurations is small enough that
/// exhaustive [`Grid`] enumeration is the right default when the budget allows.
const GRID_CARDINALITY_CAP: u64 = 256;

/// Below this many trials a study cannot usefully fit a history model, so a
/// space-filling [`Qmc`] design is preferred over a starved model or random.
/// `pub(crate)` so `diagnose`'s `BudgetStarved` reads the same floor rather
/// than mirroring it (every constant lives in one place).
pub(crate) const MIN_MODEL_TRIALS: u64 = 8;

/// The largest dimension at which a GP is the default continuous choice (its
/// Cholesky is cubic in the trial count; low-dimensional problems are where the
/// per-step cost pays off). Only referenced by the `gp` arm.
#[cfg(feature = "gp")]
const GP_MAX_DIM: usize = 8;

/// The smallest dimension at which CMA-ES is auto-selected: one above the low-
/// dimensional (`GP_MAX_DIM` = 8) range GP-EI / TPE own. Below this a continuous
/// space is "low-dimensional" and CMA-ES's covariance machinery is not worth it;
/// this floor also keeps the choice consistent whether or not the `gp` feature is
/// compiled in (a dim-3 space picks GP-EI with `gp`, TPE without — never CMA-ES).
/// Only referenced by the `cmaes` arm.
#[cfg(feature = "cmaes")]
const CMAES_MIN_DIM: usize = 9;
/// The largest dimension at which CMA-ES is auto-selected for a continuous
/// space with a large budget. Only referenced by the `cmaes` arm.
#[cfg(feature = "cmaes")]
const CMAES_MAX_DIM: usize = 40;

/// The sampler [`auto_sampler`] chose, as a nameable discriminant.
///
/// The decision without the construction, so a caller (or a test) can inspect
/// the pick. Variants for the feature-gated facade samplers exist only when
/// their feature is enabled, so a build never names a sampler it cannot
/// construct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerChoice {
    /// Uniform [`Random`] — the degenerate-case pick.
    Random,
    /// Exhaustive [`Grid`] enumeration.
    Grid,
    /// Low-discrepancy [`Qmc`] space-filling.
    Qmc,
    /// History-aware [`Tpe`] — the general default.
    Tpe,
    /// Multi-objective [`Nsga2`].
    Nsga2,
    /// The in-house GP-EI (logEI) sampler (the `gp` feature).
    #[cfg(feature = "gp")]
    GpEi,
    /// The in-house CMA-ES sampler (the `cmaes` feature).
    #[cfg(feature = "cmaes")]
    Cmaes,
}

/// Picks a sampler for a study of this shape and budget, as a [`SamplerChoice`].
///
/// A pure function of its inputs — the same `(space, budget, directions,
/// policy)` always yields the same pick — with no RNG or ambient state. See
/// the [module docs](self) for the full rule ladder.
///
/// `policy` is the study's growth policy. With an
/// empty one the ladder is exactly what it always was. With an open
/// parameter the two bound-coupled arms are skipped — rule 3's `Grid`
/// becomes rule 4's `Qmc` (or the model rules'), rule 6's `Cmaes` arm falls
/// to its own documented `Tpe` fallback — so this function can never hand
/// back a sampler `create` would refuse.
///
/// # Errors
///
/// [`Error::Unsupported`] for a multi-objective study with an open
/// parameter: `Nsga2` is the only front-ranking built-in and it persists a
/// bound-relative population, so no sampler choice would help — the honest
/// answer names the capability boundary, not a sampler (the policy
/// exception to rule 1).
pub fn auto_sampler_choice(
    space: &SpaceSchema,
    budget: &Budget,
    directions: &[Direction],
    policy: &SpacePolicy,
) -> Result<SamplerChoice> {
    let open = !policy.is_empty();
    // 1. Multi-objective: NSGA-II is the only built-in that ranks a front —
    //    and under a policy there is nothing to substitute for it.
    if directions.len() > 1 {
        if open {
            return Err(Error::Unsupported(
                "multi-objective growth is unsupported: NSGA-II is the only front-ranking \
                 built-in and it persists a bound-relative population no sampler can replace"
                    .into(),
            ));
        }
        return Ok(SamplerChoice::Nsga2);
    }

    // 2. A degenerate space has nothing to model.
    if space.is_empty() {
        return Ok(SamplerChoice::Random);
    }

    let dim = space.len();
    let categorical = space
        .iter()
        .filter(|spec| {
            matches!(
                spec.distribution().value_kind(),
                ValueKind::Cat | ValueKind::Bool
            )
        })
        .count();

    // 3. A small, fully finite space the budget can enumerate: Grid is
    //    optimal — unless the space can grow, in which case its cardinality
    //    changes underneath the enumeration and the arm is skipped.
    if !open
        && let Some(cardinality) = space.cardinality()
        && cardinality <= GRID_CARDINALITY_CAP
        && budget.max_trials.is_none_or(|max| max >= cardinality)
    {
        return Ok(SamplerChoice::Grid);
    }

    // 4. Too few trials to fit a history model: fill space with QMC.
    if budget.max_trials.is_some_and(|max| max < MIN_MODEL_TRIALS) {
        return Ok(SamplerChoice::Qmc);
    }

    // 5. Categorical-heavy: TPE handles categorical/mixed spaces natively.
    if categorical.saturating_mul(2) >= dim {
        return Ok(SamplerChoice::Tpe);
    }

    // 6. All-continuous with an adequate budget: a model-based continuous
    //    optimizer when one is compiled in, else TPE.
    if categorical == 0 {
        #[cfg(feature = "gp")]
        if dim <= GP_MAX_DIM && budget_at_least(budget, dim.saturating_mul(4)) {
            return Ok(SamplerChoice::GpEi);
        }
        // CMA-ES persists a mean and covariance in unit coordinates of a
        // fixed box, so the arm is skipped under a policy — falling to its
        // own documented `Tpe` fallback.
        #[cfg(feature = "cmaes")]
        if !open
            && (CMAES_MIN_DIM..=CMAES_MAX_DIM).contains(&dim)
            && budget_at_least(budget, cmaes_min_budget(dim))
        {
            return Ok(SamplerChoice::Cmaes);
        }
        return Ok(SamplerChoice::Tpe);
    }

    // 7. A mixed space that is not categorical-heavy: TPE, the robust default.
    Ok(SamplerChoice::Tpe)
}

/// Picks a sampler for a study of this shape and budget, ready to hand to
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder).
///
/// The construction counterpart of [`auto_sampler_choice`]: it makes the same
/// decision, then builds the chosen sampler with its default configuration. The
/// study loop reseeds whatever it is handed, so no seed is needed here.
///
/// ```
/// use atune::prelude::*;
/// use atune::auto_sampler;
/// use atune::space::{Distribution, ParamSpec, SpacePolicy, SpaceSchema};
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("x", Distribution::new_float(-5.0, 5.0, false, None)?)?,
///     ParamSpec::new("y", Distribution::new_float(-5.0, 5.0, false, None)?)?,
/// ])?;
/// let sampler = auto_sampler(
///     &space,
///     &Budget::trials(128),
///     &[Direction::Minimize],
///     &SpacePolicy::new(),
/// )?;
///
/// let study = Study::builder()
///     .sampler(sampler)
///     .create(StudyConfig::new("auto").with_space(space))?;
/// # let _ = study;
/// # Ok::<(), atune::Error>(())
/// ```
///
/// # Errors
///
/// As [`auto_sampler_choice`]: [`Error::Unsupported`] for a multi-objective
/// study with an open parameter.
pub fn auto_sampler(
    space: &SpaceSchema,
    budget: &Budget,
    directions: &[Direction],
    policy: &SpacePolicy,
) -> Result<Arc<dyn Sampler>> {
    Ok(
        match auto_sampler_choice(space, budget, directions, policy)? {
            SamplerChoice::Random => arc(Random::new()),
            // `Grid::new` can only fail on a space rule 3 already excluded (a
            // continuous parameter, or a cardinality above the grid ceiling); fall
            // back to QMC on the unreachable error rather than panic.
            SamplerChoice::Grid => Grid::new(space.clone()).map_or_else(|_| arc(Qmc::new()), arc),
            SamplerChoice::Qmc => arc(Qmc::new()),
            SamplerChoice::Tpe => arc(Tpe::new()),
            SamplerChoice::Nsga2 => arc(Nsga2::new()),
            #[cfg(feature = "gp")]
            SamplerChoice::GpEi => arc(crate::gp::GpEi::default()),
            #[cfg(feature = "cmaes")]
            SamplerChoice::Cmaes => arc(crate::cmaes::Cmaes::new()),
        },
    )
}

/// Erases a concrete sampler to the injected `Arc<dyn Sampler>` shape, so the
/// `match` arms above share one return type.
fn arc<S: Sampler + 'static>(sampler: S) -> Arc<dyn Sampler> {
    Arc::new(sampler)
}

/// `true` if the trial budget allows at least `need` trials (an unbounded
/// budget always does). Only the model-based continuous arms consult it.
#[cfg(any(feature = "gp", feature = "cmaes"))]
fn budget_at_least(budget: &Budget, need: usize) -> bool {
    match budget.max_trials {
        None => true,
        Some(max) => u64::try_from(need).is_ok_and(|need| max >= need),
    }
}

/// The minimum trial budget at which CMA-ES is worthwhile: it adapts a full
/// covariance and needs many evaluations, so ask for at least 50 and ~10 per
/// dimension. `pub(crate)` so `diagnose`'s `BudgetStarved` reads the same
/// floor rather than restating the formula.
#[cfg(feature = "cmaes")]
pub(crate) fn cmaes_min_budget(dim: usize) -> usize {
    dim.saturating_mul(10).max(50)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{SamplerChoice, auto_sampler, auto_sampler_choice};
    use atune_core::space::SpacePolicy;
    use atune_core::space::{Distribution, SpaceSchema};
    use atune_core::study::{Budget, Direction};

    fn floats(n: usize) -> SpaceSchema {
        let mut space = SpaceSchema::empty();
        for i in 0..n {
            space
                .declare(
                    format!("f{i}"),
                    Distribution::new_float(0.0, 1.0, false, None).unwrap(),
                )
                .unwrap();
        }
        space
    }

    fn categoricals(n: usize) -> SpaceSchema {
        let mut space = SpaceSchema::empty();
        for i in 0..n {
            space
                .declare(
                    format!("c{i}"),
                    Distribution::cat_labels(["a", "b", "c"]).unwrap(),
                )
                .unwrap();
        }
        space
    }

    const MIN: [Direction; 1] = [Direction::Minimize];

    #[test]
    fn multi_objective_picks_nsga2() {
        let choice = auto_sampler_choice(
            &floats(2),
            &Budget::trials(100),
            &[Direction::Minimize, Direction::Maximize],
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Nsga2);
    }

    #[test]
    fn empty_space_falls_back_to_random() {
        let choice = auto_sampler_choice(
            &SpaceSchema::empty(),
            &Budget::trials(100),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Random);
    }

    #[test]
    fn tiny_finite_space_picks_grid() {
        // Two ternary categoricals: cardinality 9, an unbounded budget covers
        // it, so exhaustive Grid is the pick.
        let choice = auto_sampler_choice(
            &categoricals(2),
            &Budget::unbounded(),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Grid);
    }

    #[test]
    fn tiny_budget_picks_qmc() {
        // Three continuous params, but only three trials: too few to model, so
        // a space-filling QMC design is chosen.
        let choice =
            auto_sampler_choice(&floats(3), &Budget::trials(3), &MIN, &SpacePolicy::new()).unwrap();
        assert_eq!(choice, SamplerChoice::Qmc);
    }

    #[test]
    fn categorical_heavy_picks_tpe() {
        // Three categoricals plus one float — half or more categorical, and a
        // continuous parameter makes the space non-enumerable — so TPE.
        let mut space = categoricals(3);
        space
            .declare("f", Distribution::new_float(0.0, 1.0, false, None).unwrap())
            .unwrap();
        let choice =
            auto_sampler_choice(&space, &Budget::trials(100), &MIN, &SpacePolicy::new()).unwrap();
        assert_eq!(choice, SamplerChoice::Tpe);
    }

    #[test]
    fn low_dim_continuous_with_healthy_budget_picks_the_model_based_sampler() {
        let choice =
            auto_sampler_choice(&floats(3), &Budget::trials(100), &MIN, &SpacePolicy::new())
                .unwrap();
        #[cfg(feature = "gp")]
        assert_eq!(
            choice,
            SamplerChoice::GpEi,
            "with `gp`, low-dim continuous is GP-EI"
        );
        #[cfg(not(feature = "gp"))]
        assert_eq!(
            choice,
            SamplerChoice::Tpe,
            "without `gp`, it falls back to TPE"
        );
    }

    #[cfg(feature = "cmaes")]
    #[test]
    fn medium_dim_continuous_with_large_budget_picks_cmaes() {
        // Twelve continuous params (above the GP cap) with a large budget: the
        // dimension/budget regime CMA-ES is auto-selected for.
        let choice = auto_sampler_choice(
            &floats(12),
            &Budget::trials(1000),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Cmaes);
    }

    #[test]
    fn the_pick_is_deterministic() {
        let space = floats(3);
        let budget = Budget::trials(100);
        let a = auto_sampler_choice(&space, &budget, &MIN, &SpacePolicy::new()).unwrap();
        let b = auto_sampler_choice(&space, &budget, &MIN, &SpacePolicy::new()).unwrap();
        assert_eq!(a, b, "same inputs, same pick");
    }

    #[test]
    fn auto_sampler_constructs_a_usable_sampler() {
        // The construction counterpart returns a live sampler for a range of
        // shapes without panicking; `infer_relative_space` proves it is wired.
        use atune_core::study::StudyView;
        for space in [SpaceSchema::empty(), floats(3), categoricals(2)] {
            let sampler =
                auto_sampler(&space, &Budget::trials(100), &MIN, &SpacePolicy::new()).unwrap();
            let view = StudyView::new(atune_core::id::StudyId::new(0), MIN.to_vec(), Some(space));
            assert!(sampler.infer_relative_space(&view).is_ok());
        }
    }
}
