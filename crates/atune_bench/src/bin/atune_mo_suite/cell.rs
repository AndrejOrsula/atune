//! One problem, arm, and seed measurement.

use super::cli::Config;
use atune_bench::nsga2_bench::{MoProblem, MoSearcher};
use serde_json::{Value, json};

/// One (problem, arm, seed) run's measurements.
#[derive(Debug, Clone)]
pub(super) struct Cell {
    /// Index into [`Config::problems`].
    pub(super) problem: usize,
    /// The arm.
    pub(super) arm: MoSearcher,
    /// The study seed.
    pub(super) seed: u64,
    /// Hypervolume under [`MoProblem::reference`].
    pub(super) hypervolume: f64,
    /// Hypervolume under [`MoProblem::wide_reference`].
    pub(super) hypervolume_wide: f64,
    /// Generational distance of the reported front to the true front.
    pub(super) convergence: f64,
    /// Inverted generational distance.
    pub(super) igd: f64,
    /// Reported front size.
    pub(super) front_size: usize,
    /// Completed trials.
    pub(super) evaluations: usize,
    /// Wall time of the run and its metrics, seconds.
    pub(super) seconds: f64,
}

impl Cell {
    /// The cell as a JSON object.
    pub(super) fn to_json(&self, config: &Config) -> Value {
        json!({
            "problem": config.problems.get(self.problem).map(MoProblem::name),
            "arm": self.arm.label(),
            "seed": self.seed,
            "hypervolume": self.hypervolume,
            "hypervolume_wide": self.hypervolume_wide,
            "convergence": self.convergence,
            "igd": self.igd,
            "front_size": self.front_size,
            "evaluations": self.evaluations,
            "seconds": self.seconds,
        })
    }
}
