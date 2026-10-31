//! The subprocess executor: run any program, in any language, as a trial.
//!
//! An [`InProcess` objective](crate::objective) is a Rust closure the study
//! loop calls on a thread. A [`Subprocess`] objective is a **child process**
//! the study loop launches, feeds a trial's sampled parameters, and reads a
//! result back from ([tune any
//! program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)). It is the any-language path
//! — the program can be a shell script, a Python trainer, a compiled binary —
//! and it is the path oniro drives today, because a process-global RNG cannot
//! share an address space with other trials.
//!
//! The executor sits *above* [ask/tell](crate::study::Study): for each trial it
//! asks the study for a context, suggests the declared parameters through it
//! (so trial *n* still gets the sampler's decision for *n*, and nothing else),
//! spawns the program with those values, reads the objective from the child's
//! output, and tells the result back. Because that is all it does, it is an
//! ordinary [`Objective`](crate::objective::Objective) and rides the existing loop — parallelism, retries,
//! budgets, panic isolation and resume are inherited unchanged, not
//! reimplemented (see *Determinism and resume* below).
//!
//! This whole module lives behind the `system` feature: spawning a child is
//! operating-system code, absent on `wasm32-unknown-unknown`. It is a reusable
//! `atune_core` piece rather than a CLI-private helper, because oniro drives
//! the same executor.
//!
//! [`SpacedeckExecutor`] is the placement variant: it invokes spacedeck's
//! machine-readable `run` command for one selected target, passes trial
//! parameters and identity through spacedeck's explicit `--env` passthrough,
//! and maps the single host result's payload exit code and stdout back to the
//! ordinary objective result protocol. It never treats spacedeck's aggregate
//! process exit code as the trainer's exit code. [`ENV_SPACEDECK_CLI`] may
//! name the spacedeck executable; the default is `spacedeck` on `PATH`.
//!
//! ```no_run
//! use atune_core::exec::{CommandTemplate, Subprocess};
//! use atune_core::space::dsl;
//! use atune_core::study::{Budget, Study, StudyConfig};
//! use std::time::Duration;
//!
//! // A search space, written in the string DSL.
//! let schema = dsl::parse_schema([
//!     ("lr", "loguniform(1e-4, 1e-1)"),
//!     ("opt", "choice(adam, sgd)"),
//! ])?;
//!
//! // `./train.sh --lr={lr} --opt {opt}` — argv-level substitution, no shell.
//! let template = CommandTemplate::try_new("./train.sh", ["--lr={lr}", "--opt", "{opt}"])?;
//! let executor = Subprocess::try_new(schema.clone(), template)?.timeout(Duration::from_secs(600));
//!
//! let study = Study::builder()
//!     .parallelism(8) // eight concurrent child processes
//!     .budget(Budget::new_with_trials(200))
//!     .create(StudyConfig::new("shell-tune").with_seed(1).with_space(schema))?;
//! executor.run(&study)?;
//! # Ok::<(), atune_core::Error>(())
//! ```
//!
//! # The command template and the environment handshake
//!
//! Both channels are supported and may be used together ([tune any
//! program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)).
//!
//! - **Template.** [`CommandTemplate`] holds a program and argument templates
//!   in which `{name}` is replaced by the rendered value of the parameter
//!   `name` — `--lr={lr}` or a bare `{lr}`. Substitution is **argv-level**: the
//!   value becomes one element of the child's argument vector, or part of one,
//!   and is never re-parsed. See the *trust model* below.
//! - **Environment handshake.** Every live-trial child is given [`ENV_TRIAL`]
//!   (the trial id), [`ENV_TRIAL_WORKER`] and [`ENV_TRIAL_EPOCH`] (the exact
//!   fenced owner operation), [`ENV_TRIAL_NUMBER`] (the per-study number), and
//!   [`ENV_SEED`] (a per-trial objective seed), plus [`ENV_STUDY`]. The complete
//!   identity is the handshake a scripted worker
//!   carries into a nested `atune ask`/`tell`; a numeric `ATUNE_TRIAL` alone is
//!   insufficient. Held-out reevaluation is deliberately read-only and omits
//!   the three mutation-authority variables while retaining number and seed.
//!   With
//!   [`export_params`](Subprocess::export_params) each sampled parameter is
//!   *also* exported as `<prefix><name>` (default prefix [`DEFAULT_PARAM_PREFIX`]),
//!   so a program that prefers to read its configuration from the environment
//!   can, without an `atune ask` round trip. A **forked or resumed** trial is
//!   additionally given [`ENV_CHECKPOINT`], the checkpoint *reference* to restore
//!   from (e.g. oniro's `run_training_resume` run-dir) — a reference hand-off,
//!   never bytes.
//!
//! # The result protocol
//!
//! The child reports its objective two ways at once, and both are total —
//! neither can make the executor panic:
//!
//! 1. **stdout** carries the value on its **last non-empty line**, as a bare
//!    number (`0.37`) or a JSON object with a `value` or `values` field
//!    (`{"values": [0.37, 12.0]}` for a multi-objective study).
//! 2. **exit status** decides the trial's fate:
//!
//!    | Exit code | Trial state |
//!    |---|---|
//!    | `0` | `Complete`, with the value parsed from stdout |
//!    | [`PRUNE_EXIT_CODE`] (`42` by default, [configurable](Subprocess::prune_exit_code)) | `Pruned` |
//!    | any other non-zero, or a fatal signal | `Failed`, with stderr kept in the record |
//!
//!    A `0` exit whose stdout does **not** carry a readable objective is a
//!    clean `Failed` — a program that succeeded but printed garbage is a bug in
//!    the program, recorded as a failed trial, never a crash in the tuner.
//!
//! A completed child may also carry a **checkpoint reference** on that same JSON
//! line — `{"value": 0.37, "checkpoint": "runs/ppo/3", "step": 30000}` — which
//! atune records (a reference, never bytes, `docs/extending/objective-and-executor.md`) so a later
//! [`Fork`](crate::scheduler::Decision::Fork) or resume can hand it back through
//! [`ENV_CHECKPOINT`].
//!
//! A [`timeout`](Subprocess::timeout) kills a child that overruns its deadline
//! and records the trial `Failed`. There is no default deadline, and a zero
//! timeout is none.
//!
//! # Trust and security model
//!
//! The executor spawns a user-chosen program and substitutes sampled values
//! into its argument vector and environment. It does this **without a shell**:
//! [`std::process::Command`] receives an explicit `argv`, so there is no
//! `/bin/sh -c`, no word-splitting, no glob expansion, and **no
//! shell-metacharacter injection surface**. A sampled value of `; rm -rf /`
//! is one literal argument string, not a command.
//!
//! The trust boundary is therefore the same one the user already accepted when
//! they wrote the search space and named the program: the values substituted
//! are draws from the user's *own* declared distributions — a float, an
//! integer, a categorical label, a boolean — not attacker-controlled input from
//! a network. The executor does **not** sandbox the child; a subprocess trial
//! runs with the same privileges, environment and filesystem access as the
//! process that launched it. Environment variables are set on top of the
//! inherited environment; parameter exports use a non-empty prefix by default
//! precisely so that a parameter named, say, `PATH` cannot clobber a meaningful
//! variable.
//!
//! # Determinism and resume
//!
//! The executor adds **no** randomness. The parameters a child receives for
//! trial number *n* are exactly what the sampler decided for *n*, obtained by
//! suggesting each declared parameter through the trial's context — the same
//! [priority chain](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)
//! every objective walks. The
//! child's own randomness comes from [`ENV_SEED`], which is the trial's
//! [`replicate_seed`](crate::objective::TrialCtx::replicate_seed) — outside a
//! multi-seed fan that is `seed_for(study_seed, number, Stream::Objective)`, a
//! pure function of the trial *number*, so a trial reproduces regardless of
//! which worker ran it; under a [`SeedProtocol`](crate::seed_protocol) fan it is
//! replicate *j*'s seed, so the child of replicate *j* gets the
//! common-random-numbers seed.
//!
//! Because a subprocess run is just [`Study::optimize_with`](crate::study::Study::optimize_with) over a
//! [`Subprocess`] objective, a study run this way is **resumable exactly like
//! any other**: point a fresh executor at a study
//! [loaded](crate::study::StudyBuilder::load) from a journal and it continues
//! the numbering, re-derives the same seeds, and re-runs only what is left to
//! run.

mod capped;
mod environment;
mod process;
mod result;
mod spacedeck;
mod subprocess;
mod template;

pub use capped::{CappedRun, run_capped, run_capped_in_parent_group};
pub use environment::{
    DEFAULT_PARAM_PREFIX, ENV_CHECKPOINT, ENV_EVALUATE, ENV_RECIPE, ENV_RESTART_MODE,
    ENV_RESTART_NOISE, ENV_RESTART_SEED, ENV_RESTART_SHRINK, ENV_SEED, ENV_SPACEDECK_CLI,
    ENV_STUDY, ENV_TRIAL, ENV_TRIAL_EPOCH, ENV_TRIAL_NUMBER, ENV_TRIAL_WORKER, PRUNE_EXIT_CODE,
};
pub use spacedeck::{SpacedeckExecutor, SpacedeckPick, SpacedeckPrefer};
pub use subprocess::{MAX_OUTPUT_CAPTURE_LIMIT, Subprocess, SubprocessError};
pub use template::CommandTemplate;
