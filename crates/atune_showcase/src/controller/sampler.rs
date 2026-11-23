//! Sampler choices exposed by the showcase and their constructors.

use std::sync::Arc;

use atune::sampler::{Carbs, Cmaes, Dehb, GpEi, Grid, HyperFit, Nsga2, Qmc};
use atune::space::SpaceSchema;
use atune::{Random, Sampler, Tpe};

use crate::training::STEPS;

/// NSGA-II's generation size: six generations fit the default budget.
pub const NSGA2_POPULATION: usize = 16;

/// A sampler the demo can run. Each choice is a separate, separately seeded
/// run; the demo never ranks them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerChoice {
    /// Independent uniform draws.
    Random,
    /// An exhaustive square lattice in a fixed order, as large as the budget
    /// holds.
    Grid,
    /// The Sobol low-discrepancy sequence.
    Qmc,
    /// Tree-structured Parzen estimator; its first ten trials are uniform
    /// startup draws before the model takes over.
    Tpe,
    /// Covariance matrix adaptation evolution strategy over the declared box.
    Cmaes,
    /// Gaussian-process expected improvement with closed-form
    /// hyperparameters.
    GpEi,
    /// NSGA-II, an elitist genetic algorithm with one objective.
    Nsga2,
    /// Differential-evolution Hyperband over the `1, 3, 9` step ladder.
    Dehb,
    /// Cost-aware Bayesian optimization over a declared second objective.
    Carbs,
}

impl SamplerChoice {
    /// Every choice, in display order.
    pub const ALL: [Self; 9] = [
        Self::Random,
        Self::Grid,
        Self::Qmc,
        Self::Tpe,
        Self::Cmaes,
        Self::GpEi,
        Self::Nsga2,
        Self::Dehb,
        Self::Carbs,
    ];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Grid => "grid",
            Self::Qmc => "qmc",
            Self::Tpe => "tpe",
            Self::Cmaes => "cmaes",
            Self::GpEi => "gp",
            Self::Nsga2 => "nsga2",
            Self::Dehb => "dehb",
            Self::Carbs => "carbs",
        }
    }

    /// The display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "Random",
            Self::Grid => "Grid",
            Self::Qmc => "QMC (Sobol)",
            Self::Tpe => "TPE",
            Self::Cmaes => "CMA-ES",
            Self::GpEi => "GP-EI",
            Self::Nsga2 => "NSGA-II",
            Self::Dehb => "DEHB",
            Self::Carbs => "CARBS",
        }
    }

    /// One factual sentence on how the sampler proposes trials.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Random => {
                "Random draws each trial uniformly from the box, independent of earlier results."
            }
            Self::Grid => {
                "Grid walks a square lattice over the box in a fixed order, one point per trial: the largest lattice the trial budget holds."
            }
            Self::Qmc => {
                "QMC draws the Sobol low-discrepancy sequence, which spreads points more evenly over the box than independent draws."
            }
            Self::Tpe => {
                "TPE draws its first 10 trials uniformly (startup), then proposes points from density models of the better and worse trials so far."
            }
            Self::Cmaes => {
                "CMA-ES samples generations from a multivariate normal distribution whose mean and covariance adapt to the ranked results."
            }
            Self::GpEi => {
                "GP-EI draws its first 5 trials uniformly, then fits a Gaussian process to the results and proposes the point of highest expected improvement. Here its kernel uses closed-form hyperparameters, so each trial fits in a frame, and it searches a seeded random candidate set (atune's earlier GP-EI search) rather than the default Optuna-style search."
            }
            Self::Nsga2 => {
                "NSGA-II breeds generations of 16 by tournament selection, simulated binary crossover and polynomial mutation; with one objective it is an elitist genetic algorithm."
            }
            Self::Dehb => {
                "DEHB breeds points by differential evolution inside Hyperband brackets. Each trial trains for the 1, 3 or 9 steps its bracket assigns, so a short trial's value is its loss at that step."
            }
            Self::Carbs => {
                "CARBS is cost-aware: this study has a second objective, a declared cost that rises from 1 at the left edge to 2 at the right, and CARBS searches along the frontier of value against cost. The chart shows that frontier."
            }
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| choice.slug() == slug)
    }

    /// Whether the study has CARBS's second, cost objective.
    #[must_use]
    pub const fn has_cost(self) -> bool {
        matches!(self, Self::Carbs)
    }

    /// Builds the sampler over `space`. DEHB and CMA-ES also come back typed,
    /// so the controller can read DEHB's per-trial fidelity and CMA-ES's
    /// search distribution.
    pub(super) fn build(self, space: &SpaceSchema) -> atune::Result<BuiltSampler> {
        match self {
            Self::Random => Ok(BuiltSampler {
                sampler: Arc::new(Random::new()),
                dehb: None,
                cmaes: None,
            }),
            Self::Grid => Ok(BuiltSampler {
                sampler: Arc::new(Grid::try_new(space.clone())?),
                dehb: None,
                cmaes: None,
            }),
            Self::Qmc => Ok(BuiltSampler {
                sampler: Arc::new(Qmc::new()),
                dehb: None,
                cmaes: None,
            }),
            Self::Tpe => Ok(BuiltSampler {
                sampler: Arc::new(Tpe::new()),
                dehb: None,
                cmaes: None,
            }),
            Self::Cmaes => Ok(Self::build_cmaes()),
            Self::GpEi => {
                // The earlier search, not the default Optuna-style one: its
                // continuous L-BFGS refinement turns last-bit differences between
                // the native and wasm builds' `exp`, `ln` and faer kernels into
                // fourth-decimal differences, so the page would not list the
                // host's trials to the displayed precision.
                Ok(BuiltSampler {
                    sampler: Arc::new(
                        GpEi::new()
                            .with_optuna_search(false)
                            .with_hyperparameter_fit(HyperFit::MedianHeuristic),
                    ),
                    dehb: None,
                    cmaes: None,
                })
            }
            Self::Nsga2 => Ok(BuiltSampler {
                sampler: Arc::new(Nsga2::try_new_with_population_size(NSGA2_POPULATION)?),
                dehb: None,
                cmaes: None,
            }),
            Self::Dehb => Self::build_dehb(),
            Self::Carbs => Ok(BuiltSampler {
                sampler: Arc::new(Carbs::new()),
                dehb: None,
                cmaes: None,
            }),
        }
    }

    fn build_cmaes() -> BuiltSampler {
        let typed = Arc::new(Cmaes::new());
        let cloned = Arc::clone(&typed);
        let sampler: Arc<dyn Sampler> = cloned;
        BuiltSampler {
            sampler,
            dehb: None,
            cmaes: Some(typed),
        }
    }

    fn build_dehb() -> atune::Result<BuiltSampler> {
        let typed = Arc::new(Dehb::try_new(1, STEPS)?);
        let cloned = Arc::clone(&typed);
        let sampler: Arc<dyn Sampler> = cloned;
        Ok(BuiltSampler {
            sampler,
            dehb: Some(typed),
            cmaes: None,
        })
    }
}

/// A built sampler, plus DEHB or CMA-ES typed when it is the sampler.
pub(super) struct BuiltSampler {
    pub(super) sampler: Arc<dyn Sampler>,
    pub(super) dehb: Option<Arc<Dehb>>,
    pub(super) cmaes: Option<Arc<Cmaes>>,
}
