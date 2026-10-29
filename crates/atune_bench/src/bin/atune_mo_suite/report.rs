//! Human-readable summaries and report JSON blocks.

use super::cell::Cell;
use super::cli::Config;
use super::stats;
use atune_bench::nsga2_bench::{MoProblem, MoSearcher};
use serde_json::{Value, json};

/// The per-seed values of `metric` for `arm` on problem `problem`, in seed
/// order.
fn series(cells: &[Cell], problem: usize, arm: MoSearcher, metric: fn(&Cell) -> f64) -> Vec<f64> {
    let mut picked: Vec<&Cell> = cells
        .iter()
        .filter(|cell| cell.problem == problem && cell.arm == arm)
        .collect();
    picked.sort_by_key(|cell| cell.seed);
    picked.into_iter().map(metric).collect()
}

/// Summarizes one problem: prints it and returns its JSON block.
pub(super) fn summarize(
    config: &Config,
    cells: &[Cell],
    index: usize,
    problem: &MoProblem,
) -> Value {
    println!(
        "\n{}  ({} objectives, tight ref {:?}, wide ref {:?})",
        problem.name(),
        problem.n_objectives(),
        problem.reference(),
        problem.wide_reference()
    );
    println!(
        "  {:<18} {:>12} {:>12} {:>12} {:>12}",
        "arm", "median hv", "median hv_w", "median gd", "median igd"
    );
    let mut arms = serde_json::Map::new();
    for &arm in &config.arms {
        let hv = stats::median(&series(cells, index, arm, |c| c.hypervolume));
        let hv_wide = stats::median(&series(cells, index, arm, |c| c.hypervolume_wide));
        let gd = stats::median(&series(cells, index, arm, |c| c.convergence));
        let igd = stats::median(&series(cells, index, arm, |c| c.igd));
        println!(
            "  {:<18} {hv:>12.6} {hv_wide:>12.6} {gd:>12.4e} {igd:>12.4e}",
            arm.label()
        );
        arms.insert(
            arm.label().to_owned(),
            json!({
                "median_hypervolume": hv,
                "median_hypervolume_wide": hv_wide,
                "median_convergence": gd,
                "median_igd": igd,
            }),
        );
    }

    let mut rows = Vec::new();
    for (arm, baseline) in stats::comparisons(&config.arms) {
        let tight = stats::paired(
            &series(cells, index, arm, |c| c.hypervolume),
            &series(cells, index, baseline, |c| c.hypervolume),
        );
        let wide = stats::paired(
            &series(cells, index, arm, |c| c.hypervolume_wide),
            &series(cells, index, baseline, |c| c.hypervolume_wide),
        );
        println!(
            "  {:<28} tight {}   wide {}",
            format!("{} vs {}", arm.label(), baseline.label()),
            tight.brief(),
            wide.brief()
        );
        rows.push(json!({
            "arm": arm.label(),
            "baseline": baseline.label(),
            "tight": tight.to_json(),
            "wide": wide.to_json(),
        }));
    }

    json!({
        "name": problem.name(),
        "n_objectives": problem.n_objectives(),
        "dim": problem.schema().len(),
        "reference": problem.reference(),
        "wide_reference": problem.wide_reference(),
        "arms": arms,
        "comparisons": rows,
    })
}
