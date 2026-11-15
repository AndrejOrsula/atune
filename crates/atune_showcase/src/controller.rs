//! The demo's run controller: one seeded study, advanced one trial at a time.
//!
//! The controller owns all mutable optimizer state. A frame calls
//! [`Controller::tick`], which runs at most one `ask`/evaluate/`tell`
//! transaction and returns; the page then refreshes its read-only views from
//! the controller's accessors and latest
//! [`atune_core::study::StudySnapshot`]. Pausing therefore always lands
//! between transactions, and nothing here needs a window, a clock, or a
//! browser, so host tests drive the exact sequence the browser build replays.
//!
//! Every sampler and scheduler the facade ships is offered. Without a
//! scheduler a trial is one exact evaluation of the problem; for cart-pole that
//! evaluation is itself a full training run of [`crate::cartpole`]. With a
//! scheduler, or with DEHB, a trial reports after every step: a test function
//! from the simulated training curve of [`crate::training`], cart-pole from
//! its real training epochs, with the policy's state as its checkpoint. The
//! scheduler's answer is executed through the public ask/tell API. A prune becomes `tell_pruned`, a pause becomes
//! `tell_paused`, a fork materializes at `tell`, and `ask` hands back paused
//! trials, so one transaction may also be a fork child or a resumed trial.

mod config;
mod sampler;
mod scheduler;
mod status;
mod trial_record;

pub use config::{
    DEFAULT_BUDGET, DEFAULT_SEED, MAX_GRID_SIDE, MIN_BUDGET, RunConfig, clamp_budget,
};
pub use sampler::{NSGA2_POPULATION, SamplerChoice};
pub use scheduler::{POPULATION_INTERVAL, REDUCTION_FACTOR, SchedulerChoice};
pub use status::{PauseReason, Status};
pub use trial_record::{TrialOrigin, TrialOutcome, TrialRecord};

mod engine;

pub use engine::{Controller, SearchDistribution, cost_at};
#[cfg(test)]
use engine::{fresh_loss, plan_segment};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use atune::trial::TrialState;

    use crate::landscape::Landscape;
    use crate::problem::Problem;

    use super::{
        Controller, DEFAULT_BUDGET, MAX_GRID_SIDE, MIN_BUDGET, PauseReason, RunConfig,
        SamplerChoice, SchedulerChoice, Status, TrialOrigin, TrialOutcome,
    };
    use crate::cartpole::{self, Hyper, Learner};
    use crate::landscape;
    use atune::trial::FrozenTrial;

    fn controller(config: RunConfig) -> Controller {
        Controller::try_new(config).expect("demo study is valid")
    }

    fn rastrigin(sampler: SamplerChoice) -> RunConfig {
        RunConfig::new_with_demo(Problem::Rastrigin, sampler, SchedulerChoice::None)
    }

    fn run_to_end(controller: &mut Controller) {
        assert!(controller.start());
        let mut guard = 0;
        while controller.tick() {
            guard += 1;
            assert!(guard <= 1_000, "run did not finish");
        }
    }

    /// Runs `config` to the end and checks every invariant the page relies on.
    fn check_run(config: &RunConfig) -> Controller {
        let key = config.key();
        let mut run = controller(config.clone());
        run_to_end(&mut run);
        assert_eq!(run.status(), &Status::Done, "{key}");
        if config.sampler == SamplerChoice::Grid {
            // Grid ends once its lattice is spent; forks may add trials.
            let lattice = config.grid_side() * config.grid_side();
            let created = run.trials_created();
            if config.scheduler == SchedulerChoice::None {
                assert_eq!(created, lattice.min(config.budget), "{key}");
            } else {
                assert!(
                    (lattice.min(config.budget)..=config.budget).contains(&created),
                    "{key}: {created} trials"
                );
            }
        } else {
            assert_eq!(run.trials_created(), config.budget, "{key}");
        }
        let mut observed_min: Option<f64> = None;
        let mut numbers = BTreeSet::new();
        for record in run.records() {
            assert_eq!(record.params.len(), config.problem.bounds().len());
            for (value, bound) in record.params.iter().zip(config.problem.bounds()) {
                // Grid's stepped lattice may land a rounding past a bound
                // (`-2.5 + 7 · (2.5 / 7)` is `5.6e-17`), which atune's
                // `Distribution::contains` allows.
                let slack = 1e-12 * (bound.high - bound.low);
                assert!(
                    (bound.low - slack..=bound.high + slack).contains(value),
                    "{key}: {value} outside {bound:?}"
                );
            }
            // Recompute independently of the controller's evaluation call.
            let f = reference(&config.problem, &record.params);
            let tolerance = 1e-9 * f.abs().max(1.0);
            assert_eq!(
                record.policy.is_some(),
                config.problem.is_learner(),
                "{key}"
            );
            if config.problem.is_learner() {
                // Real training reports any value in [0, 500]; a fresh,
                // full-length run is the same fixed-seed training as the
                // heatmap's, so it ends bit for bit at f.
                assert!((0.0..=500.0).contains(&record.value), "{key}: {record:?}");
                let full = record.outcome == TrialOutcome::Complete
                    && record.origin == TrialOrigin::Fresh
                    && config.sampler != SamplerChoice::Dehb;
                if full {
                    assert_eq!(record.value.to_bits(), f.to_bits(), "{key}: {record:?}");
                }
                if !config.trains() {
                    assert_eq!(record.outcome, TrialOutcome::Complete, "{key}");
                }
            } else if config.trains() {
                // Reports never fall below f, and a full run ends exactly at it.
                assert!(record.value >= f - tolerance, "{key}: {record:?}");
                let full =
                    config.sampler != SamplerChoice::Dehb || record.origin != TrialOrigin::Fresh;
                if record.outcome == TrialOutcome::Complete && full {
                    assert!((record.value - f).abs() <= tolerance, "{key}: {record:?}");
                }
            } else {
                assert_eq!(record.outcome, TrialOutcome::Complete, "{key}");
                assert!((record.value - f).abs() <= tolerance, "{key}: {record:?}");
            }
            if record.origin == TrialOrigin::Resume {
                assert!(
                    numbers.contains(&record.number),
                    "{key}: resumed an unseen trial"
                );
            } else {
                assert!(
                    numbers.insert(record.number),
                    "{key}: trial {} twice",
                    record.number
                );
            }
            assert_eq!(record.cost.is_some(), config.sampler.has_cost(), "{key}");
            if let Some(cost) = record.cost {
                assert_eq!(
                    cost.to_bits(),
                    super::cost_at(&config.problem, &record.params).to_bits()
                );
            }
            if record.outcome == TrialOutcome::Complete {
                observed_min = Some(observed_min.map_or(record.value, |m| m.min(record.value)));
            }
            assert_eq!(
                record.best_so_far.map(f64::to_bits),
                observed_min.map(f64::to_bits),
                "{key}"
            );
        }
        let best = run.best().map(|best| best.value);
        assert_eq!(
            best.map(f64::to_bits),
            observed_min.map(f64::to_bits),
            "{key}"
        );
        check_snapshot(config, &run, best);
        // The budget is spent; further ticks do nothing.
        assert!(!run.tick());
        assert!(!run.step());
        run
    }

    /// The finished run's study holds exactly its trials, none failed, with
    /// the same best value.
    fn check_snapshot(config: &RunConfig, run: &Controller, best: Option<f64>) {
        let key = config.key();
        let snapshot = run.snapshot().expect("a finished run has a snapshot");
        let view = snapshot.view();
        // A fork child takes a trial number, and Grid maps trial numbers to
        // lattice points, so a fork made by the last lattice trial waits in
        // the study: the ask that would run it finds the lattice spent.
        let waiting = view
            .all()
            .filter(|t| t.state == TrialState::Waiting)
            .count();
        if config.sampler == SamplerChoice::Grid
            && matches!(
                config.scheduler,
                SchedulerChoice::Pbt | SchedulerChoice::Pb2
            )
        {
            assert!(waiting <= 1, "{key}");
        } else {
            assert_eq!(waiting, 0, "{key}");
        }
        assert_eq!(
            view.len() as u64,
            run.trials_created() + waiting as u64,
            "{key}"
        );
        let complete = view
            .all()
            .filter(|t| t.state == TrialState::Complete)
            .count();
        let paused = view.all().filter(|t| t.state == TrialState::Paused).count();
        let pruned = view.all().filter(|t| t.state == TrialState::Pruned).count();
        assert_eq!(
            complete + paused + pruned + waiting,
            view.len(),
            "{key}: a failed trial"
        );
        if !config.sampler.has_cost() {
            assert_eq!(
                snapshot
                    .best_trial()
                    .and_then(FrozenTrial::single_objective_value)
                    .map(f64::to_bits),
                best.map(f64::to_bits),
                "{key}"
            );
        }
    }

    fn reference(problem: &Problem, params: &[f64]) -> f64 {
        use core::f64::consts::{E, PI};
        match (problem, params) {
            (Problem::Cartpole, [x, y]) => cartpole::objective(*x, *y),
            (Problem::Custom(landscape), [x, y])
                if landscape.source() == landscape::DEFAULT_FORMULA =>
            {
                0.1 * (x * x + y * y)
                    - 3.0 * (-((x - 2.0) * (x - 2.0) + (y + 1.0) * (y + 1.0)) / 2.0).exp()
            }
            (Problem::Custom(landscape), [x, y]) => landscape.evaluate(*x, *y),
            (Problem::Rastrigin, [x, y]) => {
                20.0 + x * x + y * y - 10.0 * (2.0 * PI * x).cos() - 10.0 * (2.0 * PI * y).cos()
            }
            (Problem::Ackley, [x, y]) => {
                20.0 + E
                    - 20.0 * (-0.2 * ((x * x + y * y) / 2.0).sqrt()).exp()
                    - (((2.0 * PI * x).cos() + (2.0 * PI * y).cos()) / 2.0).exp()
            }
            (Problem::Rosenbrock, [x, y]) => {
                (1.0 - x) * (1.0 - x) + 100.0 * (y - x * x) * (y - x * x)
            }
            (Problem::Himmelblau, [x, y]) => {
                (x * x + y - 11.0) * (x * x + y - 11.0) + (x + y * y - 7.0) * (x + y * y - 7.0)
            }
            (Problem::ShiftedQuadratic, [x]) => (x - 1.25) * (x - 1.25),
            _ => panic!("{problem:?} at {params:?}"),
        }
    }

    fn sequence(run: &Controller) -> Vec<(u64, u64, Vec<u64>, u64, TrialOutcome)> {
        run.records()
            .iter()
            .map(|record| {
                (
                    record.number,
                    record.sampler_seed,
                    record.params.iter().map(|value| value.to_bits()).collect(),
                    record.value.to_bits(),
                    record.outcome,
                )
            })
            .collect()
    }

    /// Every combination the page offers for `problem`, at a shortened budget
    /// that still passes the GP-EI and CARBS warmups, NSGA-II's first
    /// generation, and several population intervals, run twice. The native
    /// binary runs the full 100-trial matrix the browser check compares
    /// against.
    fn check_matrix(problem: &Problem) {
        for sampler in SamplerChoice::ALL {
            for scheduler in SchedulerChoice::ALL {
                let config = RunConfig {
                    budget: 24,
                    ..RunConfig::new_with_demo(problem.clone(), sampler, scheduler)
                };
                assert_eq!(
                    RunConfig::new_with_demo(problem.clone(), sampler, scheduler).budget,
                    DEFAULT_BUDGET
                );
                let first = check_run(&config);
                let second = check_run(&config);
                assert_eq!(sequence(&first), sequence(&second), "{}", config.key());
                assert_eq!(first.sequence_digest(), second.sequence_digest());
            }
        }
    }

    #[test]
    fn every_function_sampler_and_scheduler_completes_and_repeats() {
        let problems = Problem::SHOWN
            .into_iter()
            .chain([Problem::new_with_custom(Landscape::new())]);
        for problem in problems {
            check_matrix(&problem);
        }
    }

    /// Cart-pole's matrix trains real policies, so it runs beside the test
    /// functions' rather than after them.
    #[test]
    fn every_cartpole_sampler_and_scheduler_completes_and_repeats() {
        check_matrix(&Problem::Cartpole);
    }

    /// The runs (Rastrigin, no scheduler) keep their sequence: at the
    /// former 64-trial default, Random's digest still matches its former value.
    #[test]
    fn unscheduled_random_keeps_its_digest() {
        let run = check_run(&RunConfig {
            budget: 64,
            ..rastrigin(SamplerChoice::Random)
        });
        assert_eq!(
            format!("{:016x}", run.sequence_digest()),
            "8b9c6acdf20f80b1"
        );
    }

    #[test]
    fn quadratic_fixture_completes_32_trials_for_every_unscheduled_sampler() {
        for sampler in SamplerChoice::ALL {
            if sampler == SamplerChoice::Grid {
                // 64 lattice points do not fit a 32-trial budget's claim of
                // covering the space; the matrix test covers Grid.
                continue;
            }
            let config = RunConfig {
                problem: Problem::ShiftedQuadratic,
                sampler,
                scheduler: SchedulerChoice::None,
                seed: 42,
                budget: 32,
            };
            let first = check_run(&config);
            assert_eq!(sequence(&first), sequence(&check_run(&config)));
        }
    }

    #[test]
    fn samplers_produce_distinct_sequences() {
        let digests: BTreeSet<u64> = SamplerChoice::ALL
            .into_iter()
            .map(|sampler| check_run(&rastrigin(sampler)).sequence_digest())
            .collect();
        assert_eq!(digests.len(), SamplerChoice::ALL.len());
    }

    /// A budget has no upper limit; Grid's lattice stops at atune's
    /// grid bound, and every sampler still builds and runs its first trials.
    #[test]
    fn budgets_have_no_upper_limit_and_grid_stops_at_the_atune_bound() {
        assert_eq!(MAX_GRID_SIDE, 1024);
        assert_eq!(super::clamp_budget(0), MIN_BUDGET);
        assert_eq!(super::clamp_budget(3), MIN_BUDGET);
        assert_eq!(super::clamp_budget(257), 257);
        assert_eq!(super::clamp_budget(u64::MAX), u64::MAX);
        for (budget, side) in [
            (4, 2),
            (8, 2),
            (9, 3),
            (100, 10),
            (324, 18),
            (1024 * 1024, 1024),
            (1025 * 1025 - 1, 1024),
            (1025 * 1025, 1024),
            (u64::MAX, 1024),
        ] {
            let config = rastrigin(SamplerChoice::Grid).with_budget(budget);
            assert_eq!(config.grid_side(), side, "{budget}");
        }
        let capped = rastrigin(SamplerChoice::Grid).with_budget(u64::MAX);
        assert!(
            capped.sampler_note().contains("1024 × 1024")
                && capped
                    .sampler_note()
                    .contains("the most atune's Grid enumerates"),
            "{}",
            capped.sampler_note()
        );
        let full = rastrigin(SamplerChoice::Grid).with_budget(1024 * 1024);
        assert!(full.sampler_note().contains("the whole budget"));
        for sampler in SamplerChoice::ALL {
            for budget in [257, 1024 * 1024, u64::MAX] {
                let config = rastrigin(sampler).with_budget(budget);
                assert_eq!(config.budget, budget);
                let mut run = controller(config);
                assert!(run.start());
                for _ in 0..3 {
                    assert!(run.tick(), "{sampler:?} at {budget}: {:?}", run.status());
                }
                assert_eq!(run.status(), &Status::Running);
            }
        }
    }

    #[test]
    fn grid_visits_every_lattice_point_once() {
        let run = check_run(&rastrigin(SamplerChoice::Grid));
        let points: BTreeSet<(u64, u64)> = run
            .records()
            .iter()
            .map(|record| (record.params[0].to_bits(), record.params[1].to_bits()))
            .collect();
        assert_eq!(points.len(), 100);
    }

    #[test]
    fn dehb_trains_to_each_bracket_fidelity() {
        let run = check_run(&rastrigin(SamplerChoice::Dehb));
        // Short trials stop above f; a 9-step trial ends exactly at it.
        let short = run
            .records()
            .iter()
            .filter(|record| record.value > reference(&Problem::Rastrigin, &record.params) + 1e-9)
            .count();
        assert!(short > 0 && short < run.records().len(), "{short}");
    }

    #[test]
    fn each_scheduler_acts_on_a_tpe_run() {
        let outcomes = |scheduler| {
            let run = check_run(&RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Tpe,
                scheduler,
            ));
            let count = |keep: &dyn Fn(&super::TrialRecord) -> bool| {
                run.records().iter().filter(|record| keep(record)).count()
            };
            (
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
                count(&|r| r.origin == TrialOrigin::Resume),
            )
        };
        let median = outcomes(SchedulerChoice::Median).0;
        for pruner in [
            SchedulerChoice::Median,
            SchedulerChoice::Asha,
            SchedulerChoice::Hyperband,
            SchedulerChoice::Wilcoxon,
            SchedulerChoice::Patient,
        ] {
            let (pruned, paused, forks, _) = outcomes(pruner);
            assert!(pruned > 0, "{pruner:?} pruned nothing");
            assert_eq!((paused, forks), (0, 0), "{pruner:?}");
        }
        assert!(
            outcomes(SchedulerChoice::Patient).0 < median,
            "Patient is no gentler"
        );
        for population in [SchedulerChoice::Pbt, SchedulerChoice::Pb2] {
            let (pruned, paused, forks, _) = outcomes(population);
            assert!(forks > 0, "{population:?} forked nothing");
            assert_eq!((pruned, paused), (0, 0), "{population:?}");
        }
        let (_, paused, _, _) = outcomes(SchedulerChoice::FreezeThaw);
        assert!(paused > 0, "freeze-thaw paused nothing");
        // Some freeze-thaw run resumes a paused trial.
        let resumed = SamplerChoice::ALL.into_iter().any(|sampler| {
            check_run(&RunConfig::new_with_demo(
                Problem::Rastrigin,
                sampler,
                SchedulerChoice::FreezeThaw,
            ))
            .records()
            .iter()
            .any(|record| record.origin == TrialOrigin::Resume)
        });
        assert!(resumed, "no freeze-thaw run resumed a trial");
    }

    /// Backs [`RunConfig::trial_note`]'s claim that schedulers leave the
    /// two-objective CARBS study alone.
    #[test]
    fn schedulers_leave_the_two_objective_carbs_study_alone() {
        for scheduler in SchedulerChoice::ALL {
            let config =
                RunConfig::new_with_demo(Problem::Rastrigin, SamplerChoice::Carbs, scheduler);
            let run = check_run(&config);
            assert!(
                run.records()
                    .iter()
                    .all(|record| record.outcome == TrialOutcome::Complete
                        && record.origin == TrialOrigin::Fresh),
                "{}",
                config.key()
            );
            let note = config.trial_note();
            assert_eq!(
                note.contains("leaves this two-objective CARBS study alone"),
                scheduler != SchedulerChoice::None,
                "{note}"
            );
        }
        let exact = rastrigin(SamplerChoice::Random).trial_note();
        assert!(exact.contains("once"), "{exact}");
        let trained = RunConfig::new_with_demo(
            Problem::Rosenbrock,
            SamplerChoice::Tpe,
            SchedulerChoice::Asha,
        )
        .trial_note();
        assert!(trained.contains("starts near 2509"), "{trained}");
    }

    #[test]
    fn two_objective_carbs_with_asha_reports_every_training_step() {
        let config = RunConfig::new_with_demo(
            Problem::Rastrigin,
            SamplerChoice::Carbs,
            SchedulerChoice::Asha,
        )
        .with_seed(42)
        .with_budget(4);
        let run = check_run(&config);
        let trials: Vec<_> = run.study.view().unwrap().all().cloned().collect();
        assert_eq!(trials.len(), 4);
        for trial in trials {
            assert_eq!(trial.state, TrialState::Complete);
            assert_eq!(
                trial
                    .intermediates
                    .iter()
                    .map(|(step, _)| *step)
                    .collect::<Vec<_>>(),
                (1..=9).collect::<Vec<_>>()
            );
            assert!(
                trial
                    .intermediates
                    .iter()
                    .all(|(_, values)| values.len() == 2)
            );
        }
    }

    #[test]
    fn a_fork_continues_for_a_full_segment_and_names_its_parent() {
        let run = check_run(&RunConfig::new_with_demo(
            Problem::Rastrigin,
            SamplerChoice::Random,
            SchedulerChoice::Pbt,
        ));
        let forks: Vec<_> = run
            .records()
            .iter()
            .filter_map(|record| match record.origin {
                TrialOrigin::Fork { parent } => Some((record, parent)),
                _ => None,
            })
            .collect();
        assert_ne!(forks.len(), 0);
        for (record, parent) in forks {
            assert!(parent < record.number, "{record:?}");
            assert!(
                record
                    .outcome_text()
                    .starts_with(&format!("fork of {parent}, "))
            );
            assert_eq!(record.outcome, TrialOutcome::Complete);
        }
    }

    #[test]
    fn pause_holds_resume_completes_and_reset_reproduces() {
        for (sampler, scheduler) in [
            (SamplerChoice::Random, SchedulerChoice::None),
            (SamplerChoice::Tpe, SchedulerChoice::None),
            (SamplerChoice::Cmaes, SchedulerChoice::None),
            (SamplerChoice::GpEi, SchedulerChoice::Asha),
            (SamplerChoice::Tpe, SchedulerChoice::FreezeThaw),
            (SamplerChoice::Random, SchedulerChoice::Pb2),
        ] {
            let config = RunConfig::new_with_demo(Problem::Rastrigin, sampler, scheduler);
            let reference = check_run(&config);

            let mut run = controller(config.clone());
            assert!(!run.tick(), "a ready run does not advance on its own");
            assert!(run.start());
            for _ in 0..7 {
                assert!(run.tick());
            }
            assert!(run.pause(PauseReason::User));
            for _ in 0..20 {
                assert!(!run.tick());
            }
            assert_eq!(run.records().len(), 7);
            assert_eq!(run.status(), &Status::Paused(PauseReason::User));
            assert!(run.start());
            while run.tick() {}
            assert_eq!(
                sequence(&run),
                sequence(&reference),
                "{} resume",
                config.key()
            );

            let generation = run.generation();
            run.reset().expect("reset succeeds");
            assert_eq!(run.generation(), generation + 1);
            assert_eq!(run.status(), &Status::Ready);
            assert!(run.records().is_empty() && run.best().is_none() && run.snapshot().is_none());
            assert_eq!(run.trials_created(), 0);
            run_to_end(&mut run);
            assert_eq!(
                sequence(&run),
                sequence(&reference),
                "{} reset",
                config.key()
            );
        }
    }

    #[test]
    fn hidden_pause_and_manual_steps_preserve_the_sequence() {
        let config = rastrigin(SamplerChoice::Tpe);
        let reference = check_run(&config);
        let mut run = controller(config);
        assert!(run.step());
        assert_eq!(run.status(), &Status::Paused(PauseReason::User));
        assert!(run.start());
        for _ in 0..11 {
            assert!(run.tick());
        }
        assert!(run.pause(PauseReason::Hidden));
        assert!(!run.pause(PauseReason::User), "already paused");
        assert!(!run.tick());
        assert_eq!(run.status(), &Status::Paused(PauseReason::Hidden));
        for _ in 0..3 {
            assert!(run.step());
        }
        assert!(run.start());
        while run.tick() {}
        assert_eq!(sequence(&run), sequence(&reference));
    }

    #[test]
    fn reconfiguring_resets_the_run() {
        let mut run = controller(rastrigin(SamplerChoice::Random));
        assert!(run.start());
        assert!(run.tick());
        run.select_sampler(SamplerChoice::Cmaes)
            .expect("CMA-ES sampler selection succeeds");
        assert_eq!(run.config().sampler, SamplerChoice::Cmaes);
        assert_eq!(run.status(), &Status::Ready);
        assert_eq!(run.generation(), 1);
        run_to_end(&mut run);
        assert_eq!(
            sequence(&run),
            sequence(&check_run(&rastrigin(SamplerChoice::Cmaes)))
        );
        let target = RunConfig::new_with_demo(
            Problem::Himmelblau,
            SamplerChoice::Carbs,
            SchedulerChoice::Hyperband,
        );
        run.reconfigure(target.problem.clone(), target.sampler, target.scheduler)
            .expect("valid target reconfiguration");
        assert_eq!(run.config(), &target);
        assert_eq!(run.generation(), 2);
        run_to_end(&mut run);
        assert_eq!(sequence(&run), sequence(&check_run(&target)));
    }

    #[test]
    fn a_non_finite_value_stops_the_run_and_is_told_failed() {
        fn nan_far_right(problem: &Problem, params: &[f64]) -> f64 {
            // Fails on the first draw with x > 4, after some finite trials.
            if params[0] > 4.0 {
                f64::NAN
            } else {
                problem.evaluate(params)
            }
        }
        for scheduler in [SchedulerChoice::None, SchedulerChoice::Median] {
            let mut run = controller(RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Random,
                scheduler,
            ))
            .with_evaluate(nan_far_right);
            assert!(run.start());
            while run.tick() {}
            let Status::Failed(message) = run.status().clone() else {
                panic!("expected failure, got {:?}", run.status());
            };
            assert!(message.contains("non-finite"), "{message}");
            assert!(run.records().len() < 100);
            assert!(!run.start() && !run.tick() && !run.step());
            let failed = run
                .study
                .view()
                .expect("the failed run's study is readable")
                .all()
                .filter(|trial| trial.state == TrialState::Failed)
                .count();
            assert_eq!(failed, 1);
        }
    }

    #[test]
    fn slugs_round_trip() {
        for sampler in SamplerChoice::ALL {
            assert_eq!(SamplerChoice::from_slug(sampler.slug()), Some(sampler));
        }
        for scheduler in SchedulerChoice::ALL {
            assert_eq!(
                SchedulerChoice::from_slug(scheduler.slug()),
                Some(scheduler)
            );
        }
        assert_eq!(SamplerChoice::from_slug("bogus"), None);
        assert_eq!(SchedulerChoice::from_slug("bogus"), None);
        assert_eq!(
            RunConfig::new_with_demo(
                Problem::Ackley,
                SamplerChoice::GpEi,
                SchedulerChoice::FreezeThaw
            )
            .key(),
            "ackley/gp/freeze-thaw"
        );
    }

    /// The page states facts and never ranks; the browser check rejects
    /// these words anywhere on the page.
    #[test]
    fn page_text_makes_no_comparative_claims() {
        const CLAIM_WORDS: [&str; 6] = [
            "outperform",
            "better than",
            "beats",
            "superior",
            "worse than",
            "wins",
        ];
        let mut texts: Vec<String> = Vec::new();
        let problems = Problem::BUILT_IN
            .into_iter()
            .chain([Problem::new_with_custom(Landscape::new())]);
        for problem in problems {
            texts.push(problem.description().into_owned());
            for sampler in SamplerChoice::ALL {
                texts.push(sampler.description().to_owned());
                for scheduler in SchedulerChoice::ALL {
                    let config = RunConfig::new_with_demo(problem.clone(), sampler, scheduler);
                    texts.push(config.scheduler_note());
                    texts.push(config.sampler_note());
                    texts.push(config.trial_note());
                }
            }
        }
        for text in texts {
            let lower = text.to_lowercase();
            for word in CLAIM_WORDS {
                assert!(!lower.contains(word), "{word:?} in {text:?}");
            }
        }
    }

    #[test]
    fn a_custom_function_runs_and_trains_from_above_its_values() {
        let problem = Problem::new_with_custom(Landscape::parse("x^2 - y").unwrap());
        let config =
            RunConfig::new_with_demo(problem.clone(), SamplerChoice::Cmaes, SchedulerChoice::Pbt);
        assert_eq!(config.key(), "custom/cmaes/pbt");
        let run = check_run(&config);
        assert_eq!(run.records().len(), 100);
        let note = config.trial_note();
        // The grid spans −5 to 30, so the curve starts 8.75 above 30.
        assert!(note.contains("starts near 39"), "{note}");
        // A fresh trial never starts below its own value, even where a custom
        // function exceeds the scanned ceiling between grid points.
        assert_eq!(
            super::fresh_loss(&problem, 1e6).to_bits(),
            1e6_f64.to_bits()
        );
        let (step, segment) = super::plan_segment(None, None, 9);
        assert_eq!((step, segment.horizon, segment.end), (0, 9, 9));
        assert_eq!(
            super::fresh_loss(&problem, 0.0).to_bits(),
            problem.ceiling().to_bits()
        );
    }

    fn cartpole(sampler: SamplerChoice, scheduler: SchedulerChoice) -> RunConfig {
        RunConfig::new_with_demo(Problem::Cartpole, sampler, scheduler)
    }

    /// An unscheduled cart-pole trial is the heatmap's fixed-seed training run,
    /// and its record carries the trained policy.
    #[test]
    fn an_unscheduled_cartpole_trial_is_one_full_training_run() {
        let run = check_run(&cartpole(SamplerChoice::Random, SchedulerChoice::None));
        for record in run.records() {
            let (learner, value) = cartpole::train(record.params[0], record.params[1]);
            assert_eq!(record.value.to_bits(), value.to_bits());
            assert_eq!(record.policy, Some(learner.weights));
        }
        let best = run.best().expect("a finished run has a best trial");
        assert!(
            best.value < 100.0,
            "random search found no policy: {best:?}"
        );
        let note = cartpole(SamplerChoice::Random, SchedulerChoice::None).trial_note();
        assert!(note.contains("full training run"), "{note}");
        assert!(note.contains("area above its learning curve"), "{note}");
        assert!(note.contains("after the last epoch"), "{note}");
    }

    /// Schedulers act on real training: pruners stop cart-pole runs, PBT and
    /// PB2 fork them from their parents' weights, and Freeze-thaw resumes
    /// them from their own.
    #[test]
    fn schedulers_act_on_real_cartpole_training() {
        let outcomes = |scheduler| {
            let run = check_run(&cartpole(SamplerChoice::Tpe, scheduler));
            let count = |keep: &dyn Fn(&super::TrialRecord) -> bool| {
                run.records().iter().filter(|record| keep(record)).count()
            };
            (
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
                count(&|r| r.origin == TrialOrigin::Resume),
            )
        };
        for pruner in [
            SchedulerChoice::Median,
            SchedulerChoice::Asha,
            SchedulerChoice::Hyperband,
        ] {
            let (pruned, paused, forks, _) = outcomes(pruner);
            assert!(pruned > 0, "{pruner:?} pruned nothing");
            assert_eq!((paused, forks), (0, 0), "{pruner:?}");
        }
        for population in [SchedulerChoice::Pbt, SchedulerChoice::Pb2] {
            let (_, _, forks, _) = outcomes(population);
            assert!(forks > 0, "{population:?} forked nothing");
        }
        let (_, paused, _, _) = outcomes(SchedulerChoice::FreezeThaw);
        assert!(paused > 0, "freeze-thaw paused nothing");
        // Some freeze-thaw run resumes a paused policy from its own weights.
        let resumed = SamplerChoice::ALL.into_iter().any(|sampler| {
            check_run(&cartpole(sampler, SchedulerChoice::FreezeThaw))
                .records()
                .iter()
                .any(|record| record.origin == TrialOrigin::Resume)
        });
        assert!(resumed, "no freeze-thaw CartPole run resumed a trial");
        let note = cartpole(SamplerChoice::Tpe, SchedulerChoice::Pbt).trial_note();
        assert!(note.contains("parent's weights"), "{note}");
        let pbt = cartpole(SamplerChoice::Tpe, SchedulerChoice::Pbt).scheduler_note();
        assert!(pbt.contains("log10 step size and log10 noise"), "{pbt}");
        assert!(!pbt.contains("x and y"), "{pbt}");
    }

    /// A fork trains on from its parent's checkpointed weights and shortfall
    /// sum: replaying the parent's epochs, then the child's at its own
    /// hyperparameters, gives the child's reported running mean and policy
    /// bit for bit.
    #[test]
    fn a_cartpole_fork_continues_its_parents_weights() {
        let run = check_run(&cartpole(SamplerChoice::Random, SchedulerChoice::Pbt));
        let records = run.records();
        let mut checked = 0;
        for record in records {
            let TrialOrigin::Fork { parent } = record.origin else {
                continue;
            };
            let parent = records
                .iter()
                .find(|r| r.number == parent)
                .expect("the parent ran first");
            let snapshot = run.snapshot().expect("a finished run has a snapshot");
            let child = snapshot
                .view()
                .all()
                .find(|trial| trial.number.get() == record.number)
                .expect("the child is in the study");
            // The child reports from the step after the one it forked at.
            let (Some(&(first, _)), Some(&(last, _))) =
                (child.intermediates.first(), child.intermediates.last())
            else {
                continue;
            };
            if parent.origin != TrialOrigin::Fresh || record.outcome != TrialOutcome::Complete {
                continue;
            }
            let mut learner = Learner::new();
            let before = Hyper::new(parent.params[0], parent.params[1]);
            for _ in 1..first {
                let _ = learner.train_epoch(before);
            }
            let after = Hyper::new(record.params[0], record.params[1]);
            let mut value = f64::NAN;
            for _ in first..=last {
                value = learner.train_epoch(after);
            }
            assert_eq!(value.to_bits(), record.value.to_bits(), "{record:?}");
            assert_eq!(record.policy, Some(learner.weights));
            checked += 1;
        }
        assert!(checked > 0, "no fork of a fresh parent to check");
    }

    #[test]
    fn cost_rises_from_one_to_two_along_x() {
        for problem in Problem::SHOWN {
            let [bx, _] = problem.bounds() else {
                panic!("two-dimensional")
            };
            assert_eq!(
                super::cost_at(&problem, &[bx.low, 0.0]).to_bits(),
                1.0_f64.to_bits()
            );
            assert_eq!(
                super::cost_at(&problem, &[bx.high, 0.0]).to_bits(),
                2.0_f64.to_bits()
            );
        }
    }
}
