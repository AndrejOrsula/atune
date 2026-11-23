//! The readable text the page shows for the run: the canvas's text
//! alternative, the model note, the trial table's cells, and the status,
//! summary, and best-trial sentences.

use std::fmt::Write as _;

use crate::app::Session;
use crate::belief::{self, ModelMap};
use crate::chart::ChartKind;
use crate::controller::{
    Controller, PauseReason, RunConfig, SamplerChoice, SchedulerChoice, Status, TrialRecord,
};
use crate::problem::Problem;
use crate::{cartpole, landscape};

/// The canvas's text alternative for what it currently shows.
pub(super) fn canvas_label(session: &Session) -> String {
    let config = session.controller.config();
    let problem = &config.problem;
    let function = canvas_function(problem);
    let model = canvas_model(session.view.map);
    let chart = canvas_chart(session);
    let policy = if problem.is_learner() {
        ", and an animation of the best completed trial's policy balancing the pole"
    } else {
        ""
    };
    let drawing = if problem.landscape().is_some() && session.brush.kind.is_some() {
        " With drawing on, a click or drag on the heatmap adds valleys or hills to the formula."
    } else {
        ""
    };
    format!(
        "Heatmap of {function} with the sampled points{model}, and {chart}{policy}. The same values are listed in the trial table below.{drawing}"
    )
}

fn canvas_function(problem: &Problem) -> String {
    if problem.landscape().is_some() {
        "your custom function".to_owned()
    } else if problem.is_learner() {
        format!(
            "the {} landscape, each cell the value of one full training run,",
            problem.label()
        )
    } else {
        format!("the {} function", problem.label())
    }
}

fn canvas_model(map: ModelMap) -> String {
    match map {
        ModelMap::Off => String::new(),
        ModelMap::Mean => {
            ", a map of the values a Gaussian process fitted to the trials predicts".to_owned()
        }
        ModelMap::Deviation => ", a map of that model's uncertainty".to_owned(),
        ModelMap::Improvement => ", a map of that model's expected improvement".to_owned(),
    }
}

fn canvas_chart(session: &Session) -> &'static str {
    let config = session.controller.config();
    let problem = &config.problem;
    match session.view.chart {
        ChartKind::Values if config.sampler.has_cost() => {
            "a chart of each trial's value against its cost with the Pareto front"
        }
        ChartKind::Values => "a chart of each trial's value with the best value so far",
        ChartKind::Gap => "a log-scale chart of each trial's gap to the minimum",
        ChartKind::Params if problem.is_learner() => {
            "a chart of each trial's log10 step size and log10 noise"
        }
        ChartKind::Params => "a chart of each trial's x and y",
    }
}

/// What the model map and the sampler overlays show for this run.
pub(super) fn model_note(config: &RunConfig, map: ModelMap) -> String {
    let sampler = config.sampler.label();
    let mut note = model_base(config, map, sampler);
    note.push_str(model_overlay(config, map));
    append_sampler_note(config, map, &mut note);
    note
}

fn model_base(config: &RunConfig, map: ModelMap, sampler: &str) -> String {
    match map {
        ModelMap::Off => "The model map is off.".to_owned(),
        _ if config.sampler == SamplerChoice::GpEi => format!(
            "The model map is the Gaussian process GP-EI fits to the completed trials: once {} have completed, GP-EI proposes each next point from it.",
            belief::GP_WARMUP
        ),
        _ => format!(
            "The model map fits atune's Gaussian process, the model behind GP-EI, to this run's completed trials. {sampler} does not use it; the map shows what that model infers from {sampler}'s points."
        ),
    }
}

fn model_overlay(config: &RunConfig, map: ModelMap) -> &'static str {
    match map {
        ModelMap::Off => "",
        ModelMap::Mean => {
            if config.problem.is_learner() {
                " It shows the predicted value in the heatmap's colors; the diamond marks the predicted lowest point."
            } else {
                " It shows the predicted value in the colors of f(x, y); the diamond marks the predicted lowest point."
            }
        }
        ModelMap::Deviation => {
            " It shows the model's standard deviation, which is largest far from every trial."
        }
        ModelMap::Improvement => {
            " It shows the expected improvement over the lowest completed value, on a log scale; the diamond marks its highest point."
        }
    }
}

fn append_sampler_note(config: &RunConfig, map: ModelMap, note: &mut String) {
    if map != ModelMap::Off && config.sampler.has_cost() {
        note.push_str(" For CARBS the model fits the value, not the cost.");
    }
    if config.sampler == SamplerChoice::Tpe {
        if config.scheduler == SchedulerChoice::None {
            let _ = write!(
                note,
                " Gold rings mark TPE's good set, the min(⌈n/{}⌉, {}) lowest values its density l(x) is fitted to, from trial {} on.",
                belief::TPE_SPLIT_DIVISOR,
                belief::TPE_SPLIT_CAP,
                belief::TPE_STARTUP + 1
            );
        } else {
            note.push_str(
                " TPE's good set is drawn only without a scheduler, when every trial completes.",
            );
        }
    }
    if config.sampler == SamplerChoice::Cmaes {
        note.push_str(
            " Pink ellipses trace CMA-ES's search distribution one (solid) and two (dashed) standard deviations around its mean (the pink dot).",
        );
    }
}

/// One trial table row, matching the native binary's `--trials` line.
pub(super) fn row_cells(record: &TrialRecord) -> Vec<String> {
    let mut cells = vec![record.number.to_string()];
    cells.extend(record.params.iter().map(|value| format!("{value:.4}")));
    cells.push(format!("{:.4}", record.value));
    cells.push(
        record
            .best_so_far
            .map_or_else(|| "—".to_owned(), |best| format!("{best:.4}")),
    );
    cells.push(record.outcome_text());
    cells.push(record.sampler_seed.to_string());
    cells
}

pub(super) fn status_sentence(controller: &Controller) -> String {
    let config = controller.config();
    let done = controller.trials_created();
    let sampler = format!(
        "{} on {} with {}",
        config.sampler.label(),
        config.problem.label(),
        match config.scheduler {
            SchedulerChoice::None => "no scheduler".to_owned(),
            scheduler => scheduler.label().to_owned(),
        }
    );
    match controller.status() {
        Status::Ready => format!(
            "Ready: {sampler}, seed {}, {} trials. Press Start or Step.",
            config.seed, config.budget
        ),
        Status::Running => format!("Running {sampler}."),
        Status::Paused(PauseReason::User) => {
            format!("Paused after {done} of {} trials.", config.budget)
        }
        Status::Paused(PauseReason::Hidden) => format!(
            "Paused after {done} of {} trials because the page was hidden. Press Resume to continue.",
            config.budget
        ),
        Status::Done => format!(
            "Done: {sampler} ran {done} trials. {}",
            best_sentence(controller)
        ),
        Status::Failed(message) => format!("Stopped after {done} trials: {message}"),
    }
}

pub(super) fn summary_sentence(controller: &Controller) -> String {
    let config = controller.config();
    format!(
        "Trials: {} of {}. {}",
        controller.trials_created(),
        config.budget,
        best_sentence(controller)
    )
}

fn best_sentence(controller: &Controller) -> String {
    let problem = &controller.config().problem;
    let minimum = match problem.minimizers() {
        [[x, y]] if problem.optimum_is_known() => format!("at ({x}, {y})"),
        [[x, y]] => format!(
            "at ({}, {}) (the white cross)",
            landscape::short(*x),
            landscape::short(*y)
        ),
        all => format!("at {} points (the white crosses)", all.len()),
    };
    let reference = if problem.is_learner() {
        format!(
            "{} is a lower bound: it would mean balancing the pole for all {} steps from the first epoch on.",
            problem.optimum(),
            cartpole::MAX_STEPS
        )
    } else if problem.optimum_is_known() {
        format!("The global minimum is {} {minimum}.", problem.optimum())
    } else {
        format!(
            "The lowest point of the {n} × {n} grid is {} {minimum}.",
            landscape::short(problem.optimum()),
            n = landscape::SCAN
        )
    };
    controller.best().map_or_else(
        || "No completed trials yet.".to_owned(),
        |best| {
            let at = problem
                .bounds()
                .iter()
                .zip(&best.params)
                .map(|(bound, value)| format!("{} = {value:.4}", bound.label))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Lowest completed value so far: {:.4} (trial {}, {at}). {reference}",
                best.value, best.number
            )
        },
    )
}
