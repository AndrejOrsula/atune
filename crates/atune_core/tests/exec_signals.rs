#![allow(
    missing_docs,
    reason = "without the `system` feature or off Unix this whole file compiles away, and the \
              empty crate has nothing to document"
)]
#![cfg(all(feature = "system", unix))]
#![expect(
    clippy::expect_used,
    reason = "integration test helpers may panic on a broken fixture"
)]
//! Signals delivered while a subprocess trial runs.
//!
//! The executor's reader threads wait in `poll`, and its exit waits sit in
//! `waitid`. A signal whose handler runs interrupts either call with `EINTR`;
//! `poll` is never restarted after a handler, whatever `SA_RESTART` says
//! (signal(7)), and `waitid` is restarted only under `SA_RESTART`. An executor
//! that treated `EINTR` as a pipe or wait failure therefore failed a healthy
//! trial whenever its host process handled any signal mid-trial — a training
//! harness that traps `SIGUSR1` for checkpoints, a profiler, a `SIGCHLD`
//! handler.
//!
//! This file is its own test binary, so the signals it sends to its own
//! threads cannot disturb any other suite.

use atune_core::exec::{CommandTemplate, Subprocess};
use atune_core::space::dsl;
use atune_core::study::{Budget, Study, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState};
use rustix::process::{self, Pid, Signal};
use signal_hook::{consts, flag};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use std::{fs, thread};

/// A child that keeps both pipes busy for a few hundred milliseconds, so the
/// readers loop through `poll` many times, then prints its objective.
const CHILD_SCRIPT: &str = "for tick in 1 2 3 4 5 6; do echo \"tick $tick\"; echo \"tick $tick\" >&2; \
                            sleep 0.05; done; echo 0.5";

/// Every thread id of this process, or `None` where `/proc` is absent.
fn thread_ids() -> Option<Vec<Pid>> {
    let entries = fs::read_dir("/proc/self/task").ok()?;
    Some(
        entries
            .flatten()
            .filter_map(|entry| entry.file_name().to_str()?.parse::<i32>().ok())
            .filter_map(Pid::from_raw)
            .collect(),
    )
}

/// Sends `SIGUSR1` to every thread of this process until `stop` is set,
/// counting the signals the kernel accepted in `sent`.
///
/// A process-directed signal goes to the first thread able to take it, which
/// in a test binary is nearly always the idle harness thread, so the readers
/// blocked in `poll` would never see one. `kill` with a thread's id still
/// queues a process-directed signal, but Linux offers it to that thread first,
/// so naming each thread in turn reaches the readers too. Without
/// `/proc/self/task` the process id alone is signalled. A thread that exits
/// between the listing and the `kill` cannot hand its id to another process in
/// that window: Linux allocates ids cyclically up to `pid_max`, so an id is
/// reused only after the counter wraps.
fn signal_every_thread(stop: &AtomicBool, sent: &AtomicUsize) {
    let own = process::getpid();
    while !stop.load(Ordering::SeqCst) {
        let threads = thread_ids().unwrap_or_else(|| vec![own]);
        for thread in threads {
            // A thread that exited since the listing answers `ESRCH`.
            if process::kill_process(thread, Signal::USR1).is_ok() {
                sent.fetch_add(1, Ordering::SeqCst);
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// Runs one subprocess trial, with or without a deadline, and returns it.
///
/// Without a deadline the executor blocks in `waitid`; with one it polls
/// `waitid` between naps. Both wait while the readers sit in `poll`.
fn run_trial(name: &str, timeout: Option<Duration>) -> FrozenTrial {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).expect("a valid space");
    let template =
        CommandTemplate::try_new("/bin/sh", ["-c", CHILD_SCRIPT]).expect("a valid template");
    let mut executor = Subprocess::try_new(schema.clone(), template).expect("a valid executor");
    if let Some(timeout) = timeout {
        executor = executor.timeout(timeout);
    }
    let study = Study::builder()
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new(format!("exec-signals-{name}"))
                .with_seed(5)
                .with_space(schema),
        )
        .expect("an in-memory study");
    executor.run(&study).expect("the run itself succeeds");
    study
        .view()
        .expect("a study view")
        .all()
        .next()
        .expect("one trial ran")
        .clone()
}

#[test]
fn signals_handled_during_a_trial_do_not_fail_it() {
    let handled = Arc::new(AtomicBool::new(false));
    // Installed before the first signal: the default `SIGUSR1` action would
    // terminate the test process.
    flag::register(consts::SIGUSR1, Arc::clone(&handled)).expect("install a SIGUSR1 handler");

    let stop = Arc::new(AtomicBool::new(false));
    let sent = Arc::new(AtomicUsize::new(0));
    let signaller = thread::spawn({
        let stop = Arc::clone(&stop);
        let sent = Arc::clone(&sent);
        move || signal_every_thread(&stop, &sent)
    });

    // A deadline far beyond the child's few hundred milliseconds, so a loaded
    // host cannot turn this into a timeout test.
    let trials = [
        ("no-deadline", run_trial("no-deadline", None)),
        (
            "deadline",
            run_trial("deadline", Some(Duration::from_mins(10))),
        ),
    ];
    stop.store(true, Ordering::SeqCst);
    signaller.join().expect("the signaller does not panic");

    assert!(
        sent.load(Ordering::SeqCst) > 0 && handled.load(Ordering::SeqCst),
        "no SIGUSR1 reached the handler, so this test proved nothing"
    );
    for (name, trial) in &trials {
        assert_eq!(
            trial.state,
            TrialState::Complete,
            "{name}: a handled signal failed the trial: {:?}",
            trial.error
        );
        assert_eq!(trial.single_objective_value(), Some(0.5), "{name}");
    }
}
