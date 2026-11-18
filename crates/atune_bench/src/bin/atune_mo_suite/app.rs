//! Top-level suite workflow: parse, execute, summarize, and write.

use super::cell::Cell;
use super::cli::{self, Config, SCHEMA, USAGE};
use super::{report, run};
use atune_bench::nsga2_bench::MoProblem;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;
use std::{env, fs};

/// Parses, runs, prints, and writes the report.
pub(super) fn run() -> Result<(), String> {
    let Some(config) = cli::parse(env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    run_config(&config)
}

/// Runs the configured suite and formats its output.
fn run_config(config: &Config) -> Result<(), String> {
    let labels: Vec<&str> = config.arms.iter().map(|arm| arm.label()).collect();
    let names: Vec<&str> = config.problems.iter().map(MoProblem::name).collect();
    println!("{}", run_description(config, &names, &labels));

    let started = Instant::now();
    let cells = run::run_all(config)?;
    let elapsed = started.elapsed().as_secs_f64();
    report_run(config, &names, &labels, &cells, elapsed)
}

/// Summarizes completed cells and writes a requested report.
fn report_run(
    config: &Config,
    names: &[&str],
    labels: &[&str],
    cells: &[Cell],
    elapsed: f64,
) -> Result<(), String> {
    let summaries: Vec<Value> = config
        .problems
        .iter()
        .enumerate()
        .map(|(index, problem)| report::summarize(config, cells, index, problem))
        .collect();
    println!("\nwall time {elapsed:.1}s");

    let Some(path) = config.out.as_deref() else {
        return Ok(());
    };
    let report = report_json(config, names, labels, cells, &summaries, elapsed);
    write_report(path, &report)
}

/// Writes the JSON report to `path`, pretty-printed with a trailing newline.
fn write_report(path: &str, report: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(report).map_err(|err| err.to_string())?;
    fs::write(path, text + "\n").map_err(|err| format!("writing {path}: {err}"))?;
    println!("wrote {path}");
    Ok(())
}

/// Formats the run header from parsed configuration.
fn run_description(config: &Config, names: &[&str], labels: &[&str]) -> String {
    format!(
        "atune multi-objective suite: {} problems x {} arms x {} seeds ({}..{}), {} evaluations, population {}, {} jobs",
        names.len(),
        labels.len(),
        config.seed_count,
        config.seed_start,
        config.seed_start + config.seed_count - 1,
        config.evaluations,
        config.population,
        config.jobs
    )
}

/// Adds cell runtime by arm, preserving sorted arm labels in the output.
fn cell_seconds_by_arm(cells: &[Cell]) -> BTreeMap<&str, f64> {
    let mut totals = BTreeMap::new();
    for cell in cells {
        *totals.entry(cell.arm.label()).or_default() += cell.seconds;
    }
    totals
}

/// Builds the report document without performing I/O.
fn report_json(
    config: &Config,
    names: &[&str],
    labels: &[&str],
    cells: &[Cell],
    summaries: &[Value],
    elapsed: f64,
) -> Value {
    json!({
        "schema": SCHEMA,
        "config": {
            "problems": names,
            "arms": labels,
            "evaluations": config.evaluations,
            "seed_start": config.seed_start,
            "seed_count": config.seed_count,
            "population": config.population,
            "jobs": config.jobs,
        },
        "references": {
            "tight": "MoProblem::reference: true-front nadir + 10% (the oracle's headline reference)",
            "wide": "MoProblem::wide_reference: analytic per-objective upper bound over the box",
        },
        "wilcoxon": "two-sided signed-rank, zeros dropped; exact for n<=25 untied, else normal with continuity and tie correction",
        "wall_seconds": elapsed,
        "cell_seconds_by_arm": cell_seconds_by_arm(cells),
        "problems": summaries,
        "cells": cells.iter().map(|cell| cell.to_json(config)).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::{cell_seconds_by_arm, report_json, run_description, write_report};
    use crate::cell::Cell;
    use crate::cli::Config;
    use atune_bench::nsga2_bench::{MoProblem, MoSearcher};
    use serde_json::{Value, json};
    use std::fs;

    fn config() -> Config {
        Config {
            problems: vec![MoProblem::named("zdt1", 6).unwrap().unwrap()],
            arms: vec![MoSearcher::Random, MoSearcher::Nsga2],
            evaluations: 50,
            seed_start: 7,
            seed_count: 2,
            population: 8,
            jobs: 3,
            out: None,
        }
    }

    fn cell(arm: MoSearcher, seconds: f64) -> Cell {
        Cell {
            problem: 0,
            arm,
            seed: 7,
            hypervolume: 0.1,
            hypervolume_wide: 0.2,
            convergence: 0.3,
            igd: 0.4,
            front_size: 5,
            evaluations: 50,
            seconds,
        }
    }

    #[test]
    fn run_description_uses_configured_counts_and_seed_range() {
        let names = ["zdt1-6d"];
        let labels = ["random", "nsga2"];
        assert_eq!(
            run_description(&config(), &names, &labels),
            "atune multi-objective suite: 1 problems x 2 arms x 2 seeds (7..8), 50 evaluations, population 8, 3 jobs"
        );
    }

    #[test]
    fn report_json_preserves_totals_and_cell_payloads() {
        let config = config();
        let names = ["zdt1-6d"];
        let labels = ["random", "nsga2"];
        let cells = [
            cell(MoSearcher::Random, 1.25),
            cell(MoSearcher::Nsga2, 2.0),
            cell(MoSearcher::Random, 0.75),
        ];
        assert_eq!(
            cell_seconds_by_arm(&cells),
            [("nsga2", 2.0), ("random", 2.0)].into()
        );
        let summaries = [json!({"median": 0.1})];
        let report = report_json(&config, &names, &labels, &cells, &summaries, 4.5);
        assert_eq!(report["schema"], "atune-mo-suite-v1");
        assert_eq!(report["config"]["problems"], json!(names));
        assert_eq!(report["config"]["arms"], json!(labels));
        assert_eq!(report["cell_seconds_by_arm"]["random"], 2.0);
        assert_eq!(report["wall_seconds"], 4.5);
        assert_eq!(report["problems"], Value::Array(summaries.to_vec()));
        assert_eq!(report["cells"].as_array().unwrap().len(), 3);
        assert_eq!(report["cells"][0]["problem"], "zdt1-6d");
        assert_eq!(report["cells"][0]["arm"], "random");
    }

    #[test]
    fn report_writer_preserves_pretty_json_and_trailing_newline() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("report.json");
        let report = json!({"schema": "atune-mo-suite-v1", "wall_seconds": 4.5});

        write_report(path.to_str().unwrap(), &report).unwrap();

        let contents = fs::read_to_string(path).unwrap();
        assert_eq!(
            contents,
            "{\n  \"schema\": \"atune-mo-suite-v1\",\n  \"wall_seconds\": 4.5\n}\n"
        );
    }

    #[test]
    fn report_writer_reports_a_file_error() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().to_str().unwrap();
        let error = write_report(path, &json!({})).unwrap_err();

        assert!(error.contains("writing "));
    }
}
