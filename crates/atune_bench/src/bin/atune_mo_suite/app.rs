//! Top-level suite workflow: parse, execute, summarize, and write.

use super::cli::{self, SCHEMA, USAGE};
use super::report;
use super::run::run_all;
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
    let labels: Vec<&str> = config.arms.iter().map(|arm| arm.label()).collect();
    let names: Vec<&str> = config.problems.iter().map(MoProblem::name).collect();
    println!(
        "atune multi-objective suite: {} problems x {} arms x {} seeds ({}..{}), {} evaluations, population {}, {} jobs",
        names.len(),
        labels.len(),
        config.seed_count,
        config.seed_start,
        config.seed_start + config.seed_count - 1,
        config.evaluations,
        config.population,
        config.jobs
    );

    let started = Instant::now();
    let cells = run_all(&config)?;
    let elapsed = started.elapsed().as_secs_f64();

    let summaries: Vec<Value> = config
        .problems
        .iter()
        .enumerate()
        .map(|(index, problem)| report::summarize(&config, &cells, index, problem))
        .collect();
    println!("\nwall time {elapsed:.1}s");

    if let Some(path) = &config.out {
        let mut totals: BTreeMap<&str, f64> = BTreeMap::new();
        for cell in &cells {
            *totals.entry(cell.arm.label()).or_default() += cell.seconds;
        }
        let report = json!({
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
            "cell_seconds_by_arm": totals,
            "problems": summaries,
            "cells": cells.iter().map(|cell| cell.to_json(&config)).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?;
        fs::write(path, text + "\n").map_err(|err| format!("writing {path}: {err}"))?;
        println!("wrote {path}");
    }
    Ok(())
}
