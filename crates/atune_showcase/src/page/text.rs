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
pub(crate) fn canvas_label(session: &Session) -> String {
    let config = session.controller.config();
    let problem = &config.problem;
    let function = canvas_function(problem);
    let model = canvas_model(session.view.map);
    let chart = canvas_chart(session);
    let policy = if problem.is_learner() {
        " The animation shows the best completed trial's policy balancing the pole."
    } else {
        ""
    };
    let drawing = if problem.landscape().is_some() && session.brush.kind.is_some() {
        " With drawing on, click or drag on the heatmap to add a hill or valley to the formula."
    } else {
        ""
    };
    format!(
        "Heatmap of {function}. Sampled points are shown{model}. {chart}{policy} Trial values are listed below.{drawing}"
    )
}

fn canvas_function(problem: &Problem) -> String {
    if problem.landscape().is_some() {
        "your custom function".to_owned()
    } else if problem.is_learner() {
        format!(
            "the {} landscape, where each cell shows the value from a full training run",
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
            " alongside a Gaussian process map of values predicted from the trials".to_owned()
        }
        ModelMap::Deviation => " alongside a map of that model's uncertainty".to_owned(),
        ModelMap::Improvement => " alongside a map of that model's expected improvement".to_owned(),
    }
}

fn canvas_chart(session: &Session) -> &'static str {
    let config = session.controller.config();
    let problem = &config.problem;
    match session.view.chart {
        ChartKind::Values if config.sampler.has_cost() => {
            "The chart compares each trial's value and cost and shows the Pareto front."
        }
        ChartKind::Values => "The chart shows each trial's value and the best value so far.",
        ChartKind::Gap => "A log-scale chart shows each trial's gap to the minimum.",
        ChartKind::Params if problem.is_learner() => {
            "The chart shows each trial's log10 step size and log10 noise."
        }
        ChartKind::Params => "The chart shows each trial's x and y.",
    }
}

/// What the model map and the sampler overlays show for this run.
pub(crate) fn model_note(config: &RunConfig, map: ModelMap) -> String {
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
            "GP-EI fits a Gaussian process to completed trials. After {} trials have completed, it uses the fit to choose each next point.",
            belief::GP_WARMUP
        ),
        _ => format!(
            "The map shows GP-EI's Gaussian process predictions from this run's completed trials. {sampler} does not use that model."
        ),
    }
}

fn model_overlay(config: &RunConfig, map: ModelMap) -> &'static str {
    match map {
        ModelMap::Off => "",
        ModelMap::Mean => {
            if config.problem.is_learner() {
                " Colors show the predicted value; the diamond marks the lowest prediction."
            } else {
                " Colors show the predicted value of f(x, y); the diamond marks the lowest prediction."
            }
        }
        ModelMap::Deviation => {
            " Colors show the model's standard deviation, which is highest far from the sampled trials."
        }
        ModelMap::Improvement => {
            " Colors show expected improvement over the lowest completed value on a log scale; the diamond marks its highest point."
        }
    }
}

fn append_sampler_note(config: &RunConfig, map: ModelMap, note: &mut String) {
    if map != ModelMap::Off && config.sampler.has_cost() {
        note.push_str(" For CARBS, the model fits value; cost is a separate objective.");
    }
    if config.sampler == SamplerChoice::Tpe {
        if config.scheduler == SchedulerChoice::None {
            let _ = write!(
                note,
                " Gold rings mark TPE's good set: the min(⌈n/{}⌉, {}) lowest values used to fit its l(x) density, starting with trial {}.",
                belief::TPE_SPLIT_DIVISOR,
                belief::TPE_SPLIT_CAP,
                belief::TPE_STARTUP + 1
            );
        } else {
            note.push_str(
                " TPE's good set appears only without a scheduler, when every trial completes.",
            );
        }
    }
    if config.sampler == SamplerChoice::Cmaes {
        note.push_str(
            " Pink ellipses show CMA-ES's search distribution one (solid) and two (dashed) standard deviations from its mean (the pink dot).",
        );
    }
}

/// One trial table row, matching the native binary's `--trials` line.
pub(crate) fn row_cells(record: &TrialRecord) -> Vec<String> {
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

pub(crate) fn status_sentence(controller: &Controller) -> String {
    let config = controller.config();
    let done = controller.trials_created();
    let sampler = run_description(config);
    match controller.status() {
        Status::Ready => format!(
            "Ready to run {sampler}. Seed {}, {} trials. Press Start or Step.",
            config.seed, config.budget
        ),
        Status::Running => format!("Running: {sampler}."),
        Status::Paused(reason) => pause_sentence(*reason, done, config.budget),
        Status::Done => format!(
            "Finished {sampler} after {done} trials. {}",
            best_sentence(controller)
        ),
        Status::Failed(message) => format!("Stopped after {done} trials: {message}"),
    }
}

fn pause_sentence(reason: PauseReason, done: u64, budget: u64) -> String {
    match reason {
        PauseReason::User => format!("Paused after {done} of {budget} trials."),
        PauseReason::Hidden => format!(
            "The page was hidden, so the run paused after {done} of {budget} trials. Press Resume to continue."
        ),
    }
}

fn run_description(config: &RunConfig) -> String {
    format!(
        "{} on {} with {}",
        config.sampler.label(),
        config.problem.label(),
        match config.scheduler {
            SchedulerChoice::None => "no scheduler".to_owned(),
            scheduler => scheduler.label().to_owned(),
        }
    )
}

pub(crate) fn summary_sentence(controller: &Controller) -> String {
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
                "Best completed trial: value {:.4} (trial {}, {at}). {reference}",
                best.value, best.number
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{canvas_label, model_note, row_cells, status_sentence, summary_sentence};
    use crate::app::{Pace, Session};
    use crate::belief::{self, ModelMap};
    use crate::chart::ChartKind;
    use crate::controller::{
        Controller, MIN_BUDGET, PauseReason, RunConfig, SamplerChoice, SchedulerChoice,
        TrialOrigin, TrialOutcome, TrialRecord,
    };
    use crate::landscape::{BrushKind, Landscape};
    use crate::problem::Problem;
    use crate::{cartpole, landscape};

    fn config(problem: Problem, sampler: SamplerChoice, scheduler: SchedulerChoice) -> RunConfig {
        RunConfig::new_with_demo(problem, sampler, scheduler).with_budget(MIN_BUDGET)
    }

    fn session(
        problem: Problem,
        sampler: SamplerChoice,
        chart: ChartKind,
        map: ModelMap,
    ) -> Session {
        let config = config(problem, sampler, SchedulerChoice::None);
        let mut session = Session::new(Controller::try_new(config).unwrap(), Pace::Max, false);
        session.view.chart = chart;
        session.view.map = map;
        session
    }

    /// A random-search run on `problem` that has spent its budget.
    fn finished(problem: Problem) -> Controller {
        let mut controller = Controller::try_new(config(
            problem,
            SamplerChoice::Random,
            SchedulerChoice::None,
        ))
        .unwrap();
        assert!(controller.start());
        while controller.tick() {}
        controller
    }

    fn custom() -> Problem {
        Problem::new_with_custom(Landscape::parse("(x - 1) * (x - 1) + y * y").unwrap())
    }

    #[test]
    fn the_canvas_label_names_the_function_the_maps_and_the_chart() {
        let label = canvas_label(&session(
            Problem::Rastrigin,
            SamplerChoice::Tpe,
            ChartKind::Values,
            ModelMap::Off,
        ));
        assert_eq!(
            label,
            "Heatmap of the Rastrigin function. Sampled points are shown. The chart shows each trial's value and the best value so far. Trial values are listed below."
        );
        let label = canvas_label(&session(
            Problem::Cartpole,
            SamplerChoice::Tpe,
            ChartKind::Params,
            ModelMap::Mean,
        ));
        assert_eq!(
            label,
            "Heatmap of the CartPole landscape, where each cell shows the value from a full training run. Sampled points are shown alongside a Gaussian process map of values predicted from the trials. The chart shows each trial's log10 step size and log10 noise. The animation shows the best completed trial's policy balancing the pole. Trial values are listed below."
        );
    }

    #[test]
    fn the_canvas_label_follows_each_map_and_chart() {
        let cases = [
            (
                ModelMap::Deviation,
                ChartKind::Gap,
                SamplerChoice::Tpe,
                " alongside a map of that model's uncertainty. A log-scale chart shows each trial's gap to the minimum.",
            ),
            (
                ModelMap::Improvement,
                ChartKind::Params,
                SamplerChoice::Tpe,
                " alongside a map of that model's expected improvement. The chart shows each trial's x and y.",
            ),
            (
                ModelMap::Off,
                ChartKind::Values,
                SamplerChoice::Carbs,
                ". The chart compares each trial's value and cost and shows the Pareto front.",
            ),
        ];
        for (map, chart, sampler, expected) in cases {
            let label = canvas_label(&session(Problem::Ackley, sampler, chart, map));
            let shown = label
                .strip_prefix("Heatmap of the Ackley function. Sampled points are shown")
                .unwrap();
            assert_eq!(
                shown.strip_suffix(" Trial values are listed below."),
                Some(expected)
            );
        }
    }

    #[test]
    fn only_a_custom_function_with_drawing_on_mentions_the_brush() {
        const DRAWING: &str = " With drawing on, click or drag on the heatmap to add a hill or valley to the formula.";
        let mut drawing = session(
            custom(),
            SamplerChoice::Tpe,
            ChartKind::Values,
            ModelMap::Off,
        );
        assert!(canvas_label(&drawing).starts_with("Heatmap of your custom function."));
        assert!(!canvas_label(&drawing).ends_with(DRAWING));
        drawing.brush.kind = Some(BrushKind::Hill);
        assert!(canvas_label(&drawing).ends_with(DRAWING));

        let mut built_in = session(
            Problem::Ackley,
            SamplerChoice::Tpe,
            ChartKind::Values,
            ModelMap::Off,
        );
        built_in.brush.kind = Some(BrushKind::Valley);
        assert!(!canvas_label(&built_in).ends_with(DRAWING));
    }

    #[test]
    fn the_model_note_says_whether_the_sampler_uses_the_model() {
        let note = |sampler, scheduler, map, problem| {
            model_note(&config(problem, sampler, scheduler), map)
        };
        assert_eq!(
            note(
                SamplerChoice::Random,
                SchedulerChoice::None,
                ModelMap::Off,
                Problem::Ackley
            ),
            "The model map is off."
        );
        assert_eq!(
            note(
                SamplerChoice::GpEi,
                SchedulerChoice::None,
                ModelMap::Deviation,
                Problem::Ackley
            ),
            format!(
                "GP-EI fits a Gaussian process to completed trials. After {} trials have completed, it uses the fit to choose each next point. Colors show the model's standard deviation, which is highest far from the sampled trials.",
                belief::GP_WARMUP
            )
        );
        assert_eq!(
            note(
                SamplerChoice::Random,
                SchedulerChoice::None,
                ModelMap::Mean,
                Problem::Ackley
            ),
            "The map shows GP-EI's Gaussian process predictions from this run's completed trials. Random does not use that model. Colors show the predicted value of f(x, y); the diamond marks the lowest prediction."
        );
        assert!(
            note(
                SamplerChoice::Random,
                SchedulerChoice::None,
                ModelMap::Mean,
                Problem::Cartpole
            )
            .ends_with(
                " Colors show the predicted value; the diamond marks the lowest prediction."
            )
        );
        assert!(
            note(SamplerChoice::Random, SchedulerChoice::None, ModelMap::Improvement, Problem::Ackley)
                .ends_with(" Colors show expected improvement over the lowest completed value on a log scale; the diamond marks its highest point.")
        );
    }

    #[test]
    fn the_model_note_adds_each_samplers_overlay() {
        const CARBS: &str = " For CARBS, the model fits value; cost is a separate objective.";
        let note =
            |sampler, scheduler, map| model_note(&config(Problem::Ackley, sampler, scheduler), map);
        assert!(note(SamplerChoice::Carbs, SchedulerChoice::None, ModelMap::Mean).ends_with(CARBS));
        assert_eq!(
            note(SamplerChoice::Carbs, SchedulerChoice::None, ModelMap::Off),
            "The model map is off."
        );
        assert!(
            !note(SamplerChoice::Random, SchedulerChoice::None, ModelMap::Mean).contains(CARBS)
        );

        let rings = note(SamplerChoice::Tpe, SchedulerChoice::None, ModelMap::Off);
        let split = format!(
            "min(⌈n/{}⌉, {}) lowest values",
            belief::TPE_SPLIT_DIVISOR,
            belief::TPE_SPLIT_CAP
        );
        assert!(rings.starts_with("The model map is off. Gold rings mark TPE's good set"));
        assert!(rings.contains(&split));
        assert!(rings.contains("l(x) density"));
        assert!(rings.contains(&format!("trial {}", belief::TPE_STARTUP + 1)));
        assert_eq!(
            note(SamplerChoice::Tpe, SchedulerChoice::Median, ModelMap::Off),
            "The model map is off. TPE's good set appears only without a scheduler, when every trial completes."
        );
        assert_eq!(
            note(SamplerChoice::Cmaes, SchedulerChoice::None, ModelMap::Off),
            "The model map is off. Pink ellipses show CMA-ES's search distribution one (solid) and two (dashed) standard deviations from its mean (the pink dot)."
        );
    }

    #[test]
    fn a_table_row_lists_the_trial_and_a_dash_before_any_best() {
        let mut record = TrialRecord {
            number: 3,
            sampler_seed: 11,
            params: vec![0.5, -1.25],
            value: 2.0,
            cost: None,
            best_so_far: None,
            outcome: TrialOutcome::Complete,
            origin: TrialOrigin::Fresh,
            policy: None,
        };
        assert_eq!(
            row_cells(&record),
            ["3", "0.5000", "-1.2500", "2.0000", "—", "complete", "11"]
        );
        record.best_so_far = Some(1.5);
        assert_eq!(row_cells(&record)[4], "1.5000");
    }

    #[test]
    fn the_status_sentence_follows_the_run() {
        let mut controller = Controller::try_new(config(
            Problem::Ackley,
            SamplerChoice::Tpe,
            SchedulerChoice::Median,
        ))
        .unwrap();
        let seed = controller.config().seed;
        assert_eq!(
            status_sentence(&controller),
            format!(
                "Ready to run TPE on Ackley with Median. Seed {seed}, {MIN_BUDGET} trials. Press Start or Step."
            )
        );
        assert!(controller.start());
        assert_eq!(
            status_sentence(&controller),
            "Running: TPE on Ackley with Median."
        );
        assert!(controller.tick());
        assert!(controller.pause(PauseReason::User));
        assert_eq!(
            status_sentence(&controller),
            format!("Paused after 1 of {MIN_BUDGET} trials.")
        );
        assert!(controller.start());
        assert!(controller.pause(PauseReason::Hidden));
        assert_eq!(
            status_sentence(&controller),
            format!(
                "The page was hidden, so the run paused after 1 of {MIN_BUDGET} trials. Press Resume to continue."
            )
        );

        let done = finished(Problem::Ackley);
        let sentence = status_sentence(&done);
        assert!(
            sentence.starts_with(&format!("Finished Random on Ackley with no scheduler after {MIN_BUDGET} trials. Best completed trial: value ")),
            "{sentence}"
        );
    }

    #[test]
    fn the_summary_names_the_best_trial_and_the_known_minimum() {
        let ready = Controller::try_new(config(
            Problem::Ackley,
            SamplerChoice::Random,
            SchedulerChoice::None,
        ))
        .unwrap();
        assert_eq!(
            summary_sentence(&ready),
            format!("Trials: 0 of {MIN_BUDGET}. No completed trials yet.")
        );

        let done = finished(Problem::Ackley);
        let best = done.best().unwrap();
        assert_eq!(
            summary_sentence(&done),
            format!(
                "Trials: {MIN_BUDGET} of {MIN_BUDGET}. Best completed trial: value {:.4} (trial {}, x = {:.4}, y = {:.4}). The global minimum is 0 at (0, 0).",
                best.value, best.number, best.params[0], best.params[1]
            )
        );
    }

    #[test]
    fn the_summary_describes_each_kind_of_minimum() {
        let reference = |problem: Problem| {
            let done = finished(problem);
            let summary = summary_sentence(&done);
            let (_, reference) = summary
                .split_once(")). ")
                .or_else(|| summary.split_once("). "))
                .unwrap();
            reference.to_owned()
        };
        assert_eq!(
            reference(Problem::Himmelblau),
            "The global minimum is 0 at 4 points (the white crosses)."
        );

        let quadratic = Problem::ShiftedQuadratic;
        assert_eq!(
            reference(quadratic.clone()),
            format!(
                "The global minimum is {} at 0 points (the white crosses).",
                quadratic.optimum()
            )
        );

        let custom = custom();
        let [[x, y]] = custom.minimizers() else {
            panic!("one lowest grid point")
        };
        assert_eq!(
            reference(custom.clone()),
            format!(
                "The lowest point of the {n} × {n} grid is {} at ({}, {}) (the white cross).",
                landscape::short(custom.optimum()),
                landscape::short(*x),
                landscape::short(*y),
                n = landscape::SCAN
            )
        );
    }

    #[test]
    fn the_cartpole_summary_states_its_lower_bound() {
        let done = finished(Problem::Cartpole);
        let summary = summary_sentence(&done);
        assert!(
            summary.ends_with(&format!(
                "). {} is a lower bound: it would mean balancing the pole for all {} steps from the first epoch on.",
                Problem::Cartpole.optimum(),
                cartpole::MAX_STEPS
            )),
            "{summary}"
        );
    }
}
