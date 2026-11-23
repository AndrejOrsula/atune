//! The kurobako **solver** protocol, implemented against atune's samplers.
//!
//! [kurobako](https://github.com/optuna/kurobako) is Optuna's Rust benchmark
//! harness. It drives an external solver over a pair of pipes, one
//! newline-delimited JSON message per line (`kurobako_core`'s `epi` — external
//! program interface). This module is the **solver side** of that protocol:
//! kurobako `ask` becomes an atune sampler suggestion, kurobako `tell` becomes
//! an atune observation.
//!
//! # The message flow, exactly
//!
//! 1. On startup the solver emits one [`SolverMessage::SolverSpecCast`] telling
//!    kurobako its name and the search-space kinds it can handle.
//! 2. Then it serves a request loop, keyed by `solver_id` so one process can
//!    back several concurrent studies:
//!    - [`CreateSolverCast`](SolverMessage::CreateSolverCast) — a *cast* (no
//!      reply): translate the problem's parameter domain into an atune
//!      [`SpaceSchema`] and start a session
//!      seeded from kurobako's `random_seed`.
//!    - [`AskCall`](SolverMessage::AskCall) — reply
//!      [`AskReply`](SolverMessage::AskReply): sample the next point, encode it
//!      positionally as `Vec<f64>` in the domain's variable order.
//!    - [`TellCall`](SolverMessage::TellCall) — reply
//!      [`TellReply`](SolverMessage::TellReply): fold the evaluated objective
//!      back into the session's history **and run the sampler's
//!      [`after_trial`](atune_core::sampler::Sampler::after_trial) callback**
//!      (see *Learning* below).
//!    - [`DropSolverCast`](SolverMessage::DropSolverCast) — drop the session.
//!
//! # Learning: this adapter is a driver, not a seam oracle
//!
//! [`crate::harness`] drives the [`Sampler`] seam
//! and *deliberately* stops at `suggest`/`record`, because a seam oracle should
//! measure the seam. This module is not that: it is a **driver**, standing where
//! [`Study`](atune_core::study::Study) stands in a real run, so it owes the
//! sampler the same callbacks the real loop makes.
//!
//! The load-bearing one is
//! [`after_trial`](atune_core::sampler::Sampler::after_trial). It is the *only*
//! channel through which a stateful sampler learns: [`Cmaes`](atune::cmaes::Cmaes)
//! releases the trial's in-flight offspring there and folds its loss into the
//! weighted recombination, so a driver that skips it runs a CMA-ES whose
//! covariance never adapts — a sampler that looks alive (it answers every ask,
//! in range, deterministically) and scores at uniform-random level. The real
//! loop's ordering is mirrored exactly (`atune_core::study::handle`'s `finish`):
//! the trial is folded into the view **first**, so the snapshot the sampler sees
//! already contains the finished trial, and the callback then runs on that
//! view plus the finished trial itself. Every terminal state gets the call —
//! `Complete` *and* `Failed` — because the real loop calls it from
//! `tell_complete`, `tell_pruned` and `tell_failed` alike, and because a
//! stateful sampler needs the failure to release the pending entry it recorded
//! at ask time. A failure reported by the callback becomes an
//! [`ErrorReply`](SolverMessage::ErrorReply) rather than being swallowed.
//!
//! # Trial ids
//!
//! kurobako owns the trial-id counter and sends its next value as
//! `next_trial_id` on every [`AskCall`](SolverMessage::AskCall); the solver assigns that id to the new
//! trial and replies with the counter advanced by one (it consumes exactly one
//! id per ask). Internally the session numbers trials densely from zero — that
//! internal number is what seeds the sampler — and maps kurobako's id onto it so
//! a later `tell` finds the right trial.
//!
//! # Domain translation
//!
//! | kurobako range + distribution | atune [`Distribution`] |
//! |---|---|
//! | `CONTINUOUS` + `UNIFORM` | `Float { low, high, log: false }` |
//! | `CONTINUOUS` + `LOG_UNIFORM` | `Float { low, high, log: true }` |
//! | `DISCRETE [low, high)` + `UNIFORM` | `Int(low, high − 1)` |
//! | `DISCRETE [low, high)` + `LOG_UNIFORM` | `Int(low, high − 1, log)` |
//! | `CATEGORICAL` | `Cat(choices)` |
//!
//! kurobako's numeric ranges are half-open (`high` exclusive); atune's are
//! closed. For a discrete range the exclusive upper bound maps to the inclusive
//! `high − 1`. For a continuous range the single excluded endpoint has measure
//! zero, so it is mapped directly — the only faithful choice given closed atune
//! ranges, and documented here rather than hidden.
//!
//! Three of the five rows are pinned by captured kurobako wire traffic (see
//! *Verified against kurobako 0.2.10* below): `CONTINUOUS`+`UNIFORM`,
//! `CONTINUOUS`+`LOG_UNIFORM` and `DISCRETE`+`UNIFORM`. The other two have no
//! fixture, because no built-in problem reaches them; each passed one bounded
//! live check through a temporary external problem, and is otherwise held by
//! the in-tree tests:
//!
//! - `CATEGORICAL` — no kurobako **built-in** problem offers a categorical
//!   domain without a multi-gigabyte dataset (`nasbench`, `hpobench`).
//! - `DISCRETE` + `LOG_UNIFORM` — no built-in **emits** it. The obvious
//!   candidate is the `ln` wrapper, but it only converts *continuous* variables:
//!   `kurobako problem ln "$(kurobako problem sigopt --dim 3 --int=0 --int=1
//!   --int=2 sphere)"` still transmits `DISCRETE`+`UNIFORM` (checked against
//!   kurobako 0.2.10). The row exists because the wire format allows it —
//!   `Range::Discrete` and `LOG_UNIFORM` are independent fields, so a
//!   third-party problem can pair them and would otherwise hit an unreachable
//!   translation.
//!
//! # Fidelity is not modelled
//!
//! These samplers do not prune or do multi-fidelity, so every `ask` requests
//! evaluation to the problem's **last** step (`next_step = last`), exactly as
//! kurobako's own random solver does in its non-multi-fidelity mode. The
//! advertised [`Capability`] therefore omit `Concurrent`, `MultiObjective`
//! and `Conditional`; the internal history model already tracks in-flight
//! (`Running`) trials, so enabling `Concurrent` later is a one-line capability
//! change — but it stays off until a live concurrent run has actually been
//! driven through this adapter. That reticence is what protects the numbers:
//! kurobako refuses to *start* a study whose solver lacks a capability the
//! problem needs (`Error: Incapable … incapables=[MultiObjective]` on a ZDT
//! problem), so an un-implemented capability that we do not advertise costs a
//! benchmark run, while one we advertise falsely would produce plausible,
//! wrong numbers. What is advertised is therefore asserted by equality, not by
//! spot checks, in
//! `the_spec_message_advertises_exactly_the_verified_capabilities`.
//!
//! # Verified against kurobako 0.2.10 (2026-07-25)
//!
//! This adapter has been driven end to end by the real kurobako binary
//! (`kurobako 0.2.10`, `kurobako_problems=0.1.14`). What that run established,
//! and how each fact is now held in place without the binary:
//!
//! - **It optimizes.** `atune-tpe` reached best `2.941616 ± 0.155291` against
//!   kurobako's own `random` at `9.592990 ± 2.185300` on `sigopt` Ackley(dim=2),
//!   budget 40 × 3 repeats. Those are **seed-specific** numbers — every arm of a
//!   kurobako study is reseeded from `--seed`, so a different seed moves both
//!   columns — and they reproduce only from exactly this invocation:
//!
//!   ```console
//!   $ SOLVER=$(kurobako solver --name atune-tpe command -- \
//!       "$(cargo metadata --format-version 1 --no-deps \
//!          | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')/release/atune-solver" \
//!       --sampler tpe)
//!   $ ACKLEY=$(kurobako problem sigopt --dim 2 ackley)
//!   $ kurobako studies --solvers "$SOLVER" "$(kurobako solver random)" \
//!       --problems "$ACKLEY" --budget 40 --repeats 3 --seed 7 \
//!     | kurobako run --quiet | kurobako report
//!   ```
//!
//!   `--seed 7` is part of the claim, not decoration: seeds 3 and 20260725 give
//!   different (still TPE-favouring) numbers.
//! - **Continuous `UNIFORM`, `DISCRETE`, the message flow and the framing** are
//!   pinned by the captured sessions in
//!   `tests/fixtures/kurobako-0.2.10/*.jsonl` (the exact bytes kurobako sent),
//!   replayed through the real binary by `tests/kurobako_wire.rs`.
//! - **`LOG_UNIFORM` is the exact inverse of kurobako's own log transform.**
//!   kurobako's `problem ln` wrapper turns a `UNIFORM [a, b]` domain into
//!   `LOG_UNIFORM [eᵃ, eᵇ]` and evaluates `f(ln x)`. Running the same sampler
//!   and the same `random_seed` on both produced **byte-identical objective
//!   values** for every trial, with the suggested parameters differing by
//!   exactly `exp` (`3.974182045260828` ↔ `53.20657852888938`). Nothing but a
//!   correct log transform on both sides does that, and the invariant is
//!   asserted from the captured pair.
//! - **Multi-objective is refused by kurobako itself**, because this solver does
//!   not advertise the capability (see above).
//! - **The stateful arm really adapts.** `atune-cmaes` reached
//!   `0.001012 ± 0.000584` against `atune-random` at `0.155862 ± 0.208828` on
//!   `sigopt` Sphere(dim=2), budget 100 × 3 repeats, `--seed 7` — a 154× gap on a
//!   convex bowl. This is the live counterpart of the *Learning* section above:
//!   before `after_trial` was wired, the same comparison came out a tie
//!   (`0.132` vs `0.161` at budget 100 × 20 repeats), which is what a CMA-ES with
//!   a frozen covariance looks like from outside.
//! - **An exhausted search space no longer aborts the run.**
//!   `--sampler auto --budget 100` on `sigopt` `Sphere(dim=2, int=[0,1])` — a
//!   49-point domain — used to end the whole recipe with
//!   `Error: Other (cause; search space exhausted)` after 50 asks. It now
//!   completes, with one stderr line naming the switch at trial 49 (see *A
//!   search space that runs out*).
//!
//! - **`CATEGORICAL` and `DISCRETE`+`LOG_UNIFORM` translate live.** On
//!   2026-09-19 kurobako 0.2.10 drove the TPE solver through two temporary
//!   external problems (a three-choice categorical domain and a discrete
//!   `[1, 9)` log-uniform one), ten evaluations each: every parameter was in
//!   domain and no `ERROR_REPLY` was sent. That is protocol coverage, not a
//!   performance claim, and no fixture captures it (see *Domain translation*).
//!
//! Concurrency, conditionals and multi-step (pruning) problems remain
//! unexercised live.
//!
//! # A search space that runs out
//!
//! [`SamplerKind::Auto`] can resolve to
//! [`Grid`](atune_core::sampler::Grid) — its rule 3 picks exhaustive enumeration
//! for a finite space of at most 256 points when the declared budget covers it —
//! and `Grid` reports [`Error::SpaceExhausted`](atune_core::Error::SpaceExhausted)
//! once every point has been handed out. atune's own study loop treats that as a
//! *normal stop*. kurobako's protocol has no way to say it: a solver can only
//! answer an `ask` or send an [`ErrorReply`](SolverMessage::ErrorReply), and
//! kurobako treats an error as **fatal for the whole run** — it aborts, throwing
//! away every completed study of every *other* solver and problem in the same
//! recipe. A three-point grid could therefore delete an hour of someone else's
//! benchmark.
//!
//! So this adapter keeps answering. On the first `SpaceExhausted` the session
//! **permanently substitutes uniform [`Random`]**
//! for the rest of that study, writes exactly one explanatory line to stderr,
//! and carries on. What that means for reading a result:
//!
//! - **It is a harness accommodation, not a sampler.** The `atune-auto` arm's
//!   score past the exhaustion point measures uniform random search, not
//!   `auto`'s pick. A run whose stderr carries that line is reporting a
//!   *mixture*, and the trial at which it switched is the boundary.
//! - **The arm stays faithful to what `auto_sampler` actually picked.** The
//!   substitution happens at exhaustion, never at construction: swapping `Grid`
//!   out up front would benchmark a sampler `auto` did not choose and quietly
//!   hide the rule that produced it.
//! - **It cannot move the headline number.** Exhaustion means the grid has
//!   already handed out *every* point of a finite space, so the domain's optimum
//!   is in the history before the first substituted draw. The substitution can
//!   therefore only re-evaluate ground already covered: `Best` is settled, and
//!   only a rate metric like kurobako's `AUC` sees the tail at all.

use crate::harness;
use crate::sampler::{OptIn, SamplerConfig, SamplerKind};
use atune_core::id::{StudyId, TrialNumber};
use atune_core::sampler::{Random, Sampler};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Budget, Direction, StudyView};
use atune_core::trial::TrialState;
use core::fmt;
use core::fmt::{Debug, Formatter};
use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The synthetic study id every session's view uses.
const STUDY: StudyId = StudyId::new(0);

/// The objectives every session declares.
///
/// Always exactly one, minimized: kurobako's `values` are a vector, but the
/// solver does not advertise the `MULTI_OBJECTIVE` capability, so kurobako
/// refuses to start a multi-objective study against it and every session that
/// *does* start is single-objective by construction.
const DIRECTIONS: &[Direction] = &[Direction::Minimize];

/// The trial budget an [`Adapter`] assumes when the caller does not say.
///
/// **kurobako never transmits its budget to a solver** — the protocol has no
/// field for it, because kurobako simply stops calling `ask` when the study is
/// over. Only [`SamplerKind::Auto`] cares (its rule ladder is budget-dependent),
/// so the number is a *declaration* the benchmark recipe has to keep in step
/// with its own `--budget`, not something that can be discovered. 100 is a
/// middling benchmark budget: comfortably past the 8-trial floor below which
/// `auto` prefers a space-filling design.
pub const DEFAULT_BUDGET_TRIALS: u64 = 100;

// --------------------------------------------------------------- command line

/// The `atune-solver` usage line, also printed for `--help`.
///
/// Lists every label [`SamplerKind`]'s `FromStr` accepts, `qmc` included: a flag the
/// parser takes but the help hides is a flag nobody can discover.
pub const USAGE: &str = "usage: atune-solver \
    [--sampler random|sobol|qmc|tpe|gp|cmaes|auto] [--budget <trials>] \
    [--opt-in <setting>]... [--opt-out <setting>]... [--gp-cost-budget <units>]\n\
    sampler settings (one per flag, repeatable; --opt-in of an on-by-default \
    setting is a no-op, --opt-out takes only on-by-default ones):\n  \
    tpe: on by default log-scoring, multivariate, discrete-kernels, linear-split, \
    optuna-bandwidth, sharpening\n  \
    sobol: on by default schema-order; off by default scramble, halton\n  \
    gp: on by default optuna-search; off by default ard, mixed-space\n  \
    cmaes: on by default optuna-init; off by default active, separable, margin \
    (separable excludes margin)\n  \
    auto: off by default gp-cost-budget (DEFAULT_GP_COST_BUDGET unless \
    --gp-cost-budget is given)";

/// Everything the `atune-solver` command line can say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolverArgs {
    /// The sampler every session runs, with its opted-in and opted-out
    /// settings.
    pub config: SamplerConfig,
    /// The declared trial budget, read only by `--sampler auto`.
    pub budget: u64,
}

impl SolverArgs {
    /// Parses the flags (without the program name), defaulting to TPE, no
    /// opt-ins or opt-outs and [`DEFAULT_BUDGET_TRIALS`].
    ///
    /// Hand-rolled rather than `clap`: a handful of flags do not justify a
    /// dependency on the benchmark path, and the error strings are the whole
    /// user interface. Opt-ins and opt-outs are checked against the sampler
    /// after every flag is read, so flag order does not matter; a setting
    /// given to both is refused.
    ///
    /// # Errors
    ///
    /// A message naming the bad flag or value, or [`USAGE`] for `--help`.
    pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Self, String> {
        let flags = SolverFlags::parse(args)?;
        let budget = flags.budget;
        Ok(Self {
            config: flags.into_config()?,
            budget,
        })
    }

    /// The adapter these flags describe.
    #[must_use]
    pub fn adapter(&self) -> Adapter {
        Adapter::new_with_config(self.config.clone())
            .with_budget(Budget::new_with_trials(self.budget))
    }
}

/// The solver flags as given, before they are checked against each other.
struct SolverFlags {
    kind: SamplerKind,
    budget: u64,
    opt_ins: Vec<OptIn>,
    opt_outs: Vec<OptIn>,
    gp_cost_budget: Option<u64>,
}

impl SolverFlags {
    /// Reads every flag, failing on the first malformed one.
    fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Self, String> {
        let mut args = args.into_iter();
        let mut flags = Self {
            kind: SamplerKind::Tpe,
            budget: DEFAULT_BUDGET_TRIALS,
            opt_ins: Vec::new(),
            opt_outs: Vec::new(),
            gp_cost_budget: None,
        };
        while let Some(arg) = args.next() {
            flags.parse_flag(&arg, &mut args)?;
        }
        Ok(flags)
    }

    /// Reads one flag and its value, failing before the next flag is read.
    fn parse_flag(
        &mut self,
        arg: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<(), String> {
        match arg {
            "--sampler" | "-s" => self.parse_sampler_flag(args),
            "--budget" | "-b" => self.parse_budget_flag(args),
            "--opt-in" => self.parse_opt_in_flag(args),
            "--opt-out" => self.parse_opt_out_flag(args),
            "--gp-cost-budget" => self.parse_gp_cost_budget_flag(args),
            "--help" | "-h" => Err(USAGE.to_owned()),
            other => Err(format!("unexpected argument `{other}`")),
        }
    }

    fn parse_sampler_flag(
        &mut self,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<(), String> {
        self.kind = parse_sampler_kind(&flag_value(args, "--sampler")?)?;
        Ok(())
    }

    fn parse_budget_flag(&mut self, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
        self.budget = parse_trial_budget(&flag_value(args, "--budget")?)?;
        Ok(())
    }

    fn parse_opt_in_flag(&mut self, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
        self.opt_ins
            .push(flag_value(args, "--opt-in")?.parse::<OptIn>()?);
        Ok(())
    }

    fn parse_opt_out_flag(
        &mut self,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<(), String> {
        self.opt_outs
            .push(parse_opt_out(&flag_value(args, "--opt-out")?)?);
        Ok(())
    }

    fn parse_gp_cost_budget_flag(
        &mut self,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<(), String> {
        self.gp_cost_budget = Some(parse_gp_cost_budget(&flag_value(
            args,
            "--gp-cost-budget",
        )?)?);
        Ok(())
    }

    /// The sampler configuration the flags describe, refusing a setting both
    /// opted in and out, and settings the sampler does not take.
    fn into_config(self) -> Result<SamplerConfig, String> {
        if let Some(both) = self.opt_ins.iter().find(|opt| self.opt_outs.contains(opt)) {
            return Err(SamplerConfig::conflict(*both));
        }
        let mut config = SamplerConfig::new(self.kind);
        for opt_in in self.opt_ins {
            config = config.with_opt_in(opt_in)?;
        }
        for opt_out in self.opt_outs {
            config = config.with_opt_out(opt_out)?;
        }
        if let Some(units) = self.gp_cost_budget {
            config = config
                .with_gp_cost_budget(units)
                .map_err(|_| "--gp-cost-budget applies to --sampler auto only".to_owned())?;
        }
        Ok(config)
    }
}

/// The value after `flag`, which must be there.
fn flag_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next().ok_or_else(|| format!("{flag} needs a value"))
}

fn parse_sampler_kind(value: &str) -> Result<SamplerKind, String> {
    value
        .parse::<SamplerKind>()
        .map_err(|bad| format!("unknown sampler `{bad}` (want random|sobol|qmc|tpe|gp|cmaes|auto)"))
}

/// An opt-out names the same settings as an opt-in; its error says which.
fn parse_opt_out(value: &str) -> Result<OptIn, String> {
    value
        .parse::<OptIn>()
        .map_err(|error: String| error.replacen("opt-in", "opt-out", 1))
}

fn parse_gp_cost_budget(value: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("invalid GP cost budget `{value}` (want a non-negative integer)"))
}

fn parse_trial_budget(value: &str) -> Result<u64, String> {
    let trials: u64 = value
        .parse()
        .map_err(|_| format!("invalid budget `{value}` (want a trial count)"))?;
    // A zero budget describes a study that runs no trials,
    // which no recipe means; rejecting it keeps `auto`'s rule
    // ladder from being handed a shape that cannot occur.
    if trials == 0 {
        return Err("--budget must be at least 1".to_owned());
    }
    Ok(trials)
}

// ---------------------------------------------------------------- wire format

/// A message on the kurobako solver protocol.
///
/// A field-for-field mirror of `kurobako_core::epi::solver::SolverMessage`:
/// internally tagged on `"type"` in `SCREAMING_SNAKE_CASE`, every message on one
/// JSON line. The variants a solver *sends* and the ones it *receives* share one
/// enum because that is how the wire format is defined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
#[expect(
    missing_docs,
    reason = "a faithful mirror of an external wire format; the protocol is the specification"
)]
pub enum SolverMessage {
    /// Sent once at startup: the solver's specification.
    SolverSpecCast { spec: SolverSpec },
    /// Create a solver session for a problem, seeded by `random_seed`.
    CreateSolverCast {
        solver_id: u64,
        random_seed: u64,
        problem: ProblemSpec,
    },
    /// Drop a solver session.
    DropSolverCast { solver_id: u64 },
    /// Ask for the next trial; `next_trial_id` is kurobako's id counter.
    AskCall { solver_id: u64, next_trial_id: u64 },
    /// The asked trial, and the advanced id counter.
    AskReply {
        trial: NextTrial,
        next_trial_id: u64,
    },
    /// Report an evaluated trial.
    TellCall {
        solver_id: u64,
        trial: EvaluatedTrial,
    },
    /// Acknowledge a `tell`.
    TellReply,
    /// Any failure, reported in place of the expected reply.
    ErrorReply {
        kind: ErrorKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
}

/// The solver's specification (mirror of `kurobako_core::solver::SolverSpec`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct SolverSpec {
    pub name: String,
    #[serde(default)]
    pub attrs: BTreeMap<String, String>,
    #[serde(default)]
    pub capabilities: Vec<Capability>,
}

/// A solver capability (mirror of `kurobako_core::solver::Capability`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Capability {
    UniformContinuous,
    UniformDiscrete,
    LogUniformContinuous,
    LogUniformDiscrete,
    Categorical,
    Conditional,
    MultiObjective,
    Concurrent,
}

/// A kurobako error kind (mirror of `kurobako_core::ErrorKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum ErrorKind {
    InvalidInput,
    IoError,
    UnexpectedEos,
    Incapable,
    UnevaluableParams,
    Bug,
    Other,
}

/// A problem specification — only the fields the solver reads.
///
/// serde ignores the rest (`name`, `values_domain`, `attrs`, `reference_point`)
/// by default, so this stays minimal without rejecting a full `ProblemSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct ProblemSpec {
    pub params_domain: Domain,
    #[serde(default)]
    pub steps: Steps,
}

/// A parameter domain: an ordered list of variables (mirror of
/// `kurobako_core::domain::Domain`, a newtype over the vector).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Domain(pub Vec<Variable>);

/// One domain variable (mirror of `kurobako_core::domain::Variable`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct Variable {
    pub name: String,
    pub range: Range,
    #[serde(default = "uniform_distribution")]
    pub distribution: KurobakoDistribution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<serde_json::Value>,
}

/// The prior distribution of a variable (mirror of
/// `kurobako_core::domain::Distribution`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum KurobakoDistribution {
    Uniform,
    LogUniform,
}

/// The default distribution (`UNIFORM`) when a variable omits it.
fn uniform_distribution() -> KurobakoDistribution {
    KurobakoDistribution::Uniform
}

/// A variable's value range (mirror of `kurobako_core::domain::Range`).
///
/// Numeric ranges are half-open `[low, high)`. Continuous bounds are omitted
/// from the JSON when non-finite, so they default to `±∞` here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Range {
    Continuous {
        #[serde(default = "neg_infinity", skip_serializing_if = "not_finite")]
        low: f64,
        #[serde(default = "infinity", skip_serializing_if = "not_finite")]
        high: f64,
    },
    Discrete {
        low: i64,
        high: i64,
    },
    Categorical {
        choices: Vec<String>,
    },
}

/// `-∞`, the default lower bound of an unbounded continuous range.
fn neg_infinity() -> f64 {
    f64::NEG_INFINITY
}

/// `+∞`, the default upper bound of an unbounded continuous range.
fn infinity() -> f64 {
    f64::INFINITY
}

/// Whether a bound is non-finite (skipped on serialize, mirroring kurobako).
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if requires a &f64 predicate"
)]
fn not_finite(x: &f64) -> bool {
    !x.is_finite()
}

/// The evaluable steps of a problem (mirror of
/// `kurobako_core::problem::EvaluableSteps`, serialized untagged).
///
/// Either a bare maximum (`[1..=n]` collapses to the number `n`) or an explicit
/// ascending list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Steps {
    Max(u64),
    List(Vec<u64>),
}

impl Default for Steps {
    fn default() -> Self {
        Self::Max(1)
    }
}

impl Steps {
    /// The last (largest) evaluable step.
    #[must_use]
    pub fn last(&self) -> u64 {
        match self {
            Self::Max(n) => *n,
            Self::List(steps) => steps.last().copied().unwrap_or(1),
        }
    }
}

/// A trial to evaluate (mirror of `kurobako_core::trial::NextTrial`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct NextTrial {
    pub id: u64,
    pub params: NullableF64Vec,
    #[serde(default)]
    pub next_step: Option<u64>,
}

/// An evaluated trial (mirror of `kurobako_core::trial::EvaluatedTrial`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct EvaluatedTrial {
    pub id: u64,
    #[serde(default)]
    pub values: NullableF64Vec,
    #[serde(default)]
    pub current_step: u64,
}

impl EvaluatedTrial {
    /// The single objective value, if the trial was evaluable.
    ///
    /// kurobako sends an **empty** `values` for an unevaluable trial and encodes
    /// a non-finite objective as JSON `null` (which decodes to `NaN` here); both
    /// become `None`, i.e. a failed observation invisible to the sampler.
    #[must_use]
    pub fn single_value(&self) -> Option<f64> {
        self.values.0.first().copied().filter(|v| v.is_finite())
    }
}

/// A `Vec<f64>` that round-trips non-finite entries as JSON `null`.
///
/// Mirrors kurobako's `nullable_f64_vec`: kurobako's `Params` serialize this
/// way, and its `Values` serialize non-finite objectives as `null` too, so the
/// solver both emits and accepts the nullable encoding through this one type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NullableF64Vec(pub Vec<f64>);

impl Serialize for NullableF64Vec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let nullable: Vec<Option<f64>> =
            self.0.iter().map(|v| v.is_finite().then_some(*v)).collect();
        nullable.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NullableF64Vec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let nullable: Vec<Option<f64>> = Vec::deserialize(deserializer)?;
        Ok(Self(
            nullable
                .into_iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
        ))
    }
}

// ------------------------------------------------------------------- adapter

/// The solver process: one sampler kind, and a session per live `solver_id`.
///
/// Feed it decoded [`SolverMessage`]s with [`handle`](Adapter::handle); it
/// returns the reply to send back (or `None` for a cast that expects none). The
/// startup [`SolverSpecCast`](SolverMessage::SolverSpecCast) is produced by
/// [`spec_message`](Adapter::spec_message).
#[derive(Debug)]
pub struct Adapter {
    /// Which sampler every session runs, with its opted-in and opted-out
    /// settings.
    config: SamplerConfig,
    /// The budget every session assumes, for the one kind that needs it
    /// ([`SamplerKind::Auto`]); see [`DEFAULT_BUDGET_TRIALS`].
    budget: Budget,
    /// Live sessions, keyed by kurobako `solver_id`.
    sessions: BTreeMap<u64, Session>,
}

impl Adapter {
    /// A fresh adapter that will run `kind` for every session it is asked to
    /// create, assuming [`DEFAULT_BUDGET_TRIALS`].
    #[must_use]
    pub const fn new(kind: SamplerKind) -> Self {
        Self::new_with_config(SamplerConfig::new(kind))
    }

    /// A fresh adapter that will run `config` (a kind plus its opt-in and opt-out
    /// settings) for every session, assuming [`DEFAULT_BUDGET_TRIALS`].
    #[must_use]
    pub const fn new_with_config(config: SamplerConfig) -> Self {
        Self {
            config,
            budget: Budget::new_with_trials(DEFAULT_BUDGET_TRIALS),
            sessions: BTreeMap::new(),
        }
    }

    /// Declares the trial budget kurobako will actually run each study for.
    ///
    /// Only [`SamplerKind::Auto`] reads it, and only when a session is created;
    /// live sessions keep the budget they were created with, so this is
    /// meaningless after the first `CREATE_SOLVER_CAST` and is therefore a
    /// construction-time builder step rather than a setter.
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// The startup message announcing this solver to kurobako.
    #[must_use]
    pub fn spec_message(&self) -> SolverMessage {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "version".to_owned(),
            format!("atune_bench={}", env!("CARGO_PKG_VERSION")),
        );
        attrs.insert("sampler".to_owned(), self.config.kind().label().to_owned());
        // Only a configured arm carries the attribute, so the default spec
        // stays byte-identical to the one the captured fixtures pin.
        if let Some(opt_in) = self.config.opt_in_label() {
            attrs.insert("opt_in".to_owned(), opt_in);
        }
        if let Some(opt_out) = self.config.opt_out_label() {
            attrs.insert("opt_out".to_owned(), opt_out);
        }
        SolverMessage::SolverSpecCast {
            spec: SolverSpec {
                name: format!("atune-{}", self.config.kind().label()),
                attrs,
                // The kinds every atune sampler handles through the transform
                // layer. `Concurrent`/`MultiObjective`/`Conditional` are
                // deliberately omitted (see the module docs).
                capabilities: vec![
                    Capability::UniformContinuous,
                    Capability::UniformDiscrete,
                    Capability::LogUniformContinuous,
                    Capability::LogUniformDiscrete,
                    Capability::Categorical,
                ],
            },
        }
    }

    /// Handles one inbound message, returning the reply to send (if any).
    ///
    /// Casts (`CreateSolverCast`, `DropSolverCast`) return `None`; calls
    /// (`AskCall`, `TellCall`) return their reply or an
    /// [`ErrorReply`](SolverMessage::ErrorReply). A message a solver should
    /// never receive is logged to stderr and ignored, which is the safe choice
    /// against a desynchronized stream.
    pub fn handle(&mut self, message: SolverMessage) -> Option<SolverMessage> {
        match message {
            SolverMessage::CreateSolverCast {
                solver_id,
                random_seed,
                problem,
            } => {
                match Session::try_new(&self.config, &self.budget, random_seed, &problem) {
                    Ok(session) => {
                        self.sessions.insert(solver_id, session);
                    }
                    Err(err) => {
                        // A cast has no reply channel; the failure surfaces as an
                        // `ErrorReply` at the first `AskCall` for this id, which
                        // finds no session. Log so the reason is not lost.
                        eprintln!("atune-solver: cannot create solver {solver_id}: {err}");
                    }
                }
                None
            }
            SolverMessage::DropSolverCast { solver_id } => {
                self.sessions.remove(&solver_id);
                None
            }
            SolverMessage::AskCall {
                solver_id,
                next_trial_id,
            } => Some(self.ask(solver_id, next_trial_id)),
            SolverMessage::TellCall { solver_id, trial } => Some(self.tell(solver_id, &trial)),
            other => {
                eprintln!("atune-solver: ignoring unexpected message: {other:?}");
                None
            }
        }
    }

    /// Serves an `AskCall`.
    fn ask(&mut self, solver_id: u64, next_trial_id: u64) -> SolverMessage {
        let Some(session) = self.sessions.get_mut(&solver_id) else {
            return error(
                ErrorKind::InvalidInput,
                format!("no solver with id {solver_id}"),
            );
        };
        // Exactly one id is consumed per ask; refuse before the session records
        // a trial whose successor id cannot be represented.
        let Some(following) = next_trial_id.checked_add(1) else {
            return error(
                ErrorKind::InvalidInput,
                format!("trial id {next_trial_id} has no successor"),
            );
        };
        match session.ask(next_trial_id) {
            Ok(trial) => SolverMessage::AskReply {
                trial,
                next_trial_id: following,
            },
            Err(err) => error(ErrorKind::Other, err),
        }
    }

    /// Serves a `TellCall`.
    ///
    /// A sampler that fails its `after_trial` callback is reported, not
    /// swallowed: the callback is where a stateful sampler learns, so a silent
    /// failure there is the difference between benchmarking CMA-ES and
    /// benchmarking random search under CMA-ES's name.
    fn tell(&mut self, solver_id: u64, trial: &EvaluatedTrial) -> SolverMessage {
        let Some(session) = self.sessions.get_mut(&solver_id) else {
            return error(
                ErrorKind::InvalidInput,
                format!("no solver with id {solver_id}"),
            );
        };
        match session.tell(trial) {
            Ok(()) => SolverMessage::TellReply,
            Err(err) => error(ErrorKind::Other, err),
        }
    }
}

/// Builds an [`ErrorReply`](SolverMessage::ErrorReply).
fn error(kind: ErrorKind, message: String) -> SolverMessage {
    SolverMessage::ErrorReply {
        kind,
        message: Some(message),
    }
}

/// How one domain variable's atune value is turned back into a kurobako `f64`.
#[derive(Debug, Clone, Copy)]
enum Encoding {
    /// A float parameter: its value.
    Float,
    /// An integer parameter: its value as `f64`.
    Int,
    /// A categorical (or boolean) parameter: its choice index as `f64`.
    Cat,
}

/// One live solver session: a sampler bound to a translated problem, plus the
/// growing history and the kurobako-id map.
struct Session {
    /// The sampler this session runs.
    sampler: Arc<dyn Sampler>,
    /// The translated search space, in domain order.
    schema: SpaceSchema,
    /// How to encode each variable's value, parallel to the domain order.
    encodings: Vec<(String, Encoding)>,
    /// The study seed, taken from kurobako's `random_seed`.
    seed: u64,
    /// The accumulated history the sampler learns from.
    view: StudyView,
    /// The next dense internal trial number.
    next_number: u64,
    /// kurobako trial id -> internal trial number.
    id_to_number: BTreeMap<u64, u64>,
    /// The problem's last evaluable step (every ask requests evaluation to it).
    last_step: u64,
    /// Whether [`sampler`](Session::sampler) has already been replaced by
    /// uniform [`Random`] after reporting the search space exhausted (see the
    /// module docs).
    ///
    /// Replacing the sampler would be enough to make the substitution permanent
    /// — `Random` never exhausts — but the flag is what makes "exactly one
    /// stderr line, and at most one retry" true *structurally* rather than by an
    /// argument about which sampler is in the field.
    substituted: bool,
}

impl Debug for Session {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("schema", &self.schema)
            .field("seed", &self.seed)
            .field("next_number", &self.next_number)
            .field("last_step", &self.last_step)
            .field("substituted", &self.substituted)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// Creates a session by translating `problem`'s parameter domain.
    ///
    /// The sampler is built *here* rather than once per adapter because
    /// [`SamplerKind::Auto`]'s pick is a function of the translated space —
    /// which only exists once kurobako has sent the problem — together with the
    /// declared `budget` and the session's (always single-objective)
    /// directions, and because the `scramble` opt-in is seeded by the study
    /// seed, as Optuna's `QMCSampler(scramble=True, seed=seed)` is.
    ///
    /// # Errors
    ///
    /// A human-readable message if any variable's range/distribution cannot be
    /// represented (an unbounded continuous range, or a name collision), or if
    /// the sampler refuses its configuration.
    fn try_new(
        config: &SamplerConfig,
        budget: &Budget,
        seed: u64,
        problem: &ProblemSpec,
    ) -> Result<Self, String> {
        let (schema, encodings) = translate(&problem.params_domain)?;
        let view = StudyView::new(STUDY, DIRECTIONS.to_vec(), Some(schema.clone()));
        Ok(Self {
            sampler: config.build_for(&schema, budget, DIRECTIONS, seed)?,
            schema,
            encodings,
            seed,
            view,
            next_number: 0,
            id_to_number: BTreeMap::new(),
            last_step: problem.steps.last(),
            substituted: false,
        })
    }

    /// Samples the next trial, recording it as in-flight.
    fn ask(&mut self, kurobako_id: u64) -> Result<NextTrial, String> {
        let number = self.next_number;
        let assignment = self.suggest_or_substitute(number)?;
        let params = self.encode(&assignment);

        // A `Running` trial with its params is visible to the sampler's
        // pending-trial repulsion (TPE's constant liar) on the next ask.
        harness::record(
            &mut self.view,
            &self.schema,
            number,
            assignment,
            TrialState::Running,
            None,
        );
        self.id_to_number.insert(kurobako_id, number);
        self.next_number += 1;

        Ok(NextTrial {
            id: kurobako_id,
            params: NullableF64Vec(params),
            next_step: Some(self.last_step),
        })
    }

    /// Samples trial `number`, substituting uniform [`Random`] for the rest of
    /// the session if the sampler reports the search space exhausted.
    ///
    /// See the module docs for why exhaustion cannot be reported to kurobako:
    /// an [`ErrorReply`](SolverMessage::ErrorReply) aborts the whole run and
    /// discards every other arm's completed studies, so answering with a
    /// uniform draw is the lesser distortion. The substitution is announced once
    /// on stderr, because a result read without knowing it happened is a result
    /// read wrong.
    ///
    /// The retry can only run once (`substituted` gates it), so a sampler that
    /// exhausted *and* a `Random` that somehow failed produce an error, never a
    /// loop.
    fn suggest_or_substitute(&mut self, number: u64) -> Result<Assignment, String> {
        match harness::suggest(&*self.sampler, &self.view, self.seed, number) {
            Err(atune_core::Error::SpaceExhausted) if !self.substituted => {
                self.substituted = true;
                self.sampler = Arc::new(Random::new());
                eprintln!(
                    "atune-solver: the sampler exhausted the search space after {number} trials; \
                     the rest of this study is answered with uniform Random draws \
                     (kurobako's protocol cannot express `no points left`, and an ERROR_REPLY \
                     would abort the whole run)"
                );
                harness::suggest(&*self.sampler, &self.view, self.seed, number)
                    .map_err(|e| e.to_string())
            }
            other => other.map_err(|e| e.to_string()),
        }
    }

    /// Folds an evaluated trial into the history and runs the sampler's
    /// end-of-trial callback.
    ///
    /// An unknown id is ignored (kurobako never tells a trial it did not ask
    /// for); an empty/non-finite objective marks the trial `Failed`.
    ///
    /// The order mirrors the real study loop
    /// (`atune_core::study::handle`'s `finish`): the trial is folded into the
    /// view **first**, so the snapshot handed to
    /// [`after_trial`](atune_core::sampler::Sampler::after_trial) already
    /// contains it, and the callback then receives that view together with the
    /// finished trial as recorded. `Failed` gets the call too, exactly as
    /// `tell_failed` does — a stateful sampler registered this trial at ask time
    /// and must be told to release it.
    ///
    /// # Errors
    ///
    /// Whatever the sampler's callback reports, stringified. Skipping this call
    /// (or swallowing its error) is what turns a stateful sampler into an
    /// expensive random search, so it is propagated to an
    /// [`ErrorReply`](SolverMessage::ErrorReply).
    fn tell(&mut self, trial: &EvaluatedTrial) -> Result<(), String> {
        let Some(&number) = self.id_to_number.get(&trial.id) else {
            eprintln!("atune-solver: tell for unknown trial id {}", trial.id);
            return Ok(());
        };
        let key = TrialNumber::new(number);
        let Some(existing) = self.view.get(key) else {
            return Ok(());
        };
        let params = existing.params.clone();
        let value = trial.single_value();
        let state = if value.is_some() {
            TrialState::Complete
        } else {
            TrialState::Failed
        };
        harness::record(&mut self.view, &self.schema, number, params, state, value);

        // `record` upserted the finished trial, so this cannot miss — but a
        // `get` that returned `None` would silently drop the callback, which is
        // the failure mode this whole method exists to prevent, so say so.
        let finished = self
            .view
            .get(key)
            .ok_or_else(|| format!("trial {number} vanished from the history after recording"))?;
        self.sampler
            .after_trial(&self.view, finished)
            .map_err(|e| e.to_string())
    }

    /// Encodes an assignment into a kurobako parameter vector, in domain order.
    #[expect(
        clippy::cast_precision_loss,
        reason = "translate_variable refuses integer bounds beyond ±2^53, so every in-support integer converts to f64 exactly (kurobako's own domain uses the same f64 encoding)"
    )]
    fn encode(&self, assignment: &Assignment) -> Vec<f64> {
        self.encodings
            .iter()
            .map(|(name, encoding)| {
                let value = assignment.get(name);
                match encoding {
                    Encoding::Float => value.and_then(ParamValue::as_f64).unwrap_or(f64::NAN),
                    Encoding::Int => value
                        .and_then(ParamValue::as_i64)
                        .map_or(f64::NAN, |v| v as f64),
                    Encoding::Cat => value
                        .and_then(ParamValue::as_cat)
                        .map_or(f64::NAN, f64::from),
                }
            })
            .collect()
    }
}

/// Translates a kurobako parameter domain into an atune schema plus the
/// per-variable encoding used to turn sampled values back into kurobako's
/// positional `Vec<f64>`.
///
/// # Errors
///
/// A human-readable message if a range/distribution cannot be represented or a
/// name repeats.
fn translate(domain: &Domain) -> Result<(SpaceSchema, Vec<(String, Encoding)>), String> {
    let mut specs = Vec::with_capacity(domain.0.len());
    let mut encodings = Vec::with_capacity(domain.0.len());

    for variable in &domain.0 {
        if variable.constraint.is_some() {
            return Err(format!(
                "variable `{}` has a constraint, which this solver does not support (it does not advertise the CONDITIONAL capability)",
                variable.name
            ));
        }
        let (distribution, encoding) = translate_variable(variable)?;
        specs.push(
            ParamSpec::try_new(variable.name.clone(), distribution)
                .map_err(|e| format!("variable `{}`: {e}", variable.name))?,
        );
        encodings.push((variable.name.clone(), encoding));
    }

    let schema = SpaceSchema::try_new(specs).map_err(|e| e.to_string())?;
    Ok((schema, encodings))
}

/// The largest integer magnitude up to which every integer survives kurobako's
/// `f64` parameter vector exactly: `2^53`.
const MAX_EXACT_INT: u64 = 1 << 53;

/// The inclusive atune bounds of kurobako's half-open discrete range
/// `[low, high)`: `(low, high - 1)`, saturating so a pathological `i64::MIN`
/// cannot wrap.
///
/// # Errors
///
/// A human-readable message if either inclusive bound lies beyond `±2^53`,
/// where neighbouring integers share one `f64` and so would reach the wire as
/// the same parameter value.
fn exact_int_bounds(name: &str, low: i64, high: i64) -> Result<(i64, i64), String> {
    let upper = high.saturating_sub(1);
    if low.unsigned_abs() > MAX_EXACT_INT || upper.unsigned_abs() > MAX_EXACT_INT {
        return Err(format!(
            "variable `{name}`: the discrete range [{low}, {high}) reaches beyond ±2^53, where \
             kurobako's f64 parameter vector cannot tell neighbouring integers apart"
        ));
    }
    Ok((low, upper))
}

/// Translates one variable's range and distribution.
fn translate_variable(variable: &Variable) -> Result<(Distribution, Encoding), String> {
    use KurobakoDistribution::{LogUniform, Uniform};
    let name = &variable.name;
    let dist = match (&variable.range, variable.distribution) {
        (Range::Continuous { low, high }, Uniform) => {
            Distribution::try_new_with_float(*low, *high).map(|d| (d, Encoding::Float))
        }
        (Range::Continuous { low, high }, LogUniform) => {
            Distribution::try_new_with_log_float(*low, *high).map(|d| (d, Encoding::Float))
        }
        // kurobako's discrete range is half-open `[low, high)`; see
        // `exact_int_bounds` for the inclusive bounds and the ±2^53 limit.
        (Range::Discrete { low, high }, Uniform) => {
            let (low, high) = exact_int_bounds(name, *low, *high)?;
            Distribution::try_new_with_int(low, high).map(|d| (d, Encoding::Int))
        }
        (Range::Discrete { low, high }, LogUniform) => {
            let (low, high) = exact_int_bounds(name, *low, *high)?;
            Distribution::try_new_with_log_int(low, high).map(|d| (d, Encoding::Int))
        }
        (Range::Categorical { choices }, _) => {
            Distribution::try_new_with_categorical_labels(choices.clone())
                .map(|d| (d, Encoding::Cat))
        }
    };
    dist.map_err(|e| format!("variable `{name}`: {e}"))
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{
        Adapter, Capability, DEFAULT_BUDGET_TRIALS, Domain, EvaluatedTrial, KurobakoDistribution,
        NextTrial, NullableF64Vec, ProblemSpec, Range, Session, SolverArgs, SolverMessage, Steps,
        Variable,
    };
    use crate::sampler::{OptIn, SamplerConfig, SamplerKind};
    use atune::auto_sampler;
    use atune::auto_sampler::DEFAULT_GP_COST_BUDGET;
    use atune_core::sampler::{QmcSequence, Tpe};
    use atune_core::space::Distribution;
    use atune_core::study::Budget;

    fn var(name: &str, range: Range, dist: KurobakoDistribution) -> Variable {
        Variable {
            name: name.to_owned(),
            range,
            distribution: dist,
            constraint: None,
        }
    }

    fn continuous(low: f64, high: f64) -> Range {
        Range::Continuous { low, high }
    }

    // ------------------------------------------------------ wire round-trips

    /// The spec message serializes with the tag and screaming-snake names
    /// kurobako expects.
    ///
    /// *Which* capabilities are advertised is a separate question, asserted by
    /// equality in
    /// [`the_spec_message_advertises_exactly_the_verified_capabilities`]; what
    /// this test adds is the **encoding** — a capability reaches the wire as a
    /// `SCREAMING_SNAKE_CASE` string, which a typed comparison cannot see.
    #[test]
    fn the_spec_message_matches_the_wire_shape() {
        let adapter = Adapter::new(SamplerKind::Tpe);
        let json = serde_json::to_string(&adapter.spec_message()).unwrap();
        assert!(json.contains(r#""type":"SOLVER_SPEC_CAST""#), "{json}");
        assert!(json.contains(r#""name":"atune-tpe""#), "{json}");
        assert!(json.contains(r#""UNIFORM_CONTINUOUS""#), "{json}");
    }

    /// The advertised capability set is **exactly** the five that have been
    /// implemented and verified live — no more.
    ///
    /// An exact set, not a "does not contain" spot check: kurobako's own
    /// capability check is what stands between us and garbage numbers. It
    /// refuses to start a study whose problem needs something the solver did not
    /// claim (`Error: Incapable … incapables=[MultiObjective]`, observed against
    /// kurobako 0.2.10 on a ZDT problem), so advertising `MULTI_OBJECTIVE` or
    /// `CONCURRENT` before implementing them would not fail loudly — it would
    /// let the study run and report plausible, wrong results. Any new capability
    /// must therefore land together with the code that honours it and a test
    /// that proves it, which is what makes this assertion equality rather than
    /// containment.
    #[test]
    fn the_spec_message_advertises_exactly_the_verified_capabilities() {
        let adapter = Adapter::new(SamplerKind::Tpe);
        let SolverMessage::SolverSpecCast { spec } = adapter.spec_message() else {
            panic!("spec_message must be a SOLVER_SPEC_CAST");
        };
        assert_eq!(
            spec.capabilities,
            vec![
                Capability::UniformContinuous,
                Capability::UniformDiscrete,
                Capability::LogUniformContinuous,
                Capability::LogUniformDiscrete,
                Capability::Categorical,
            ],
            "the advertised capability set changed"
        );
    }

    /// A real kurobako `AskCall`/`CreateSolverCast`/`TellCall` line decodes into
    /// the mirror enum.
    #[test]
    fn kurobako_lines_decode_into_the_mirror_enum() {
        let create = r#"{"type":"CREATE_SOLVER_CAST","solver_id":0,"random_seed":42,"problem":{"name":"p","attrs":{},"params_domain":[{"name":"x","range":{"type":"CONTINUOUS","low":0.0,"high":1.0},"distribution":"UNIFORM"}],"values_domain":[{"name":"objective value","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}],"steps":1}}"#;
        let decoded: SolverMessage = serde_json::from_str(create).unwrap();
        assert!(matches!(
            decoded,
            SolverMessage::CreateSolverCast {
                solver_id: 0,
                random_seed: 42,
                ..
            }
        ));

        let ask = r#"{"type":"ASK_CALL","solver_id":0,"next_trial_id":7}"#;
        assert!(matches!(
            serde_json::from_str::<SolverMessage>(ask).unwrap(),
            SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 7
            }
        ));

        // A `null` objective (kurobako encodes non-finite this way) decodes.
        let tell = r#"{"type":"TELL_CALL","solver_id":0,"trial":{"id":3,"values":[null],"current_step":1}}"#;
        let SolverMessage::TellCall { trial, .. } = serde_json::from_str(tell).unwrap() else {
            panic!("expected TELL_CALL");
        };
        assert_eq!(trial.single_value(), None, "null objective is unevaluable");
    }

    /// An unbounded-continuous range (bounds omitted) decodes to ±∞ and is then
    /// rejected by translation rather than silently mis-sampled.
    #[test]
    fn an_unbounded_continuous_range_is_rejected() {
        let json = r#"[{"name":"x","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}]"#;
        let domain: Domain = serde_json::from_str(json).unwrap();
        super::translate(&domain).expect_err("±∞ bounds cannot be sampled");
    }

    // ----------------------------------------------------- domain translation

    #[test]
    fn every_range_and_distribution_translates() {
        let domain = Domain(vec![
            var("cont", continuous(-2.0, 6.0), KurobakoDistribution::Uniform),
            var(
                "logc",
                continuous(1e-5, 1e-1),
                KurobakoDistribution::LogUniform,
            ),
            var(
                "disc",
                Range::Discrete { low: 0, high: 8 },
                KurobakoDistribution::Uniform,
            ),
            var(
                "logd",
                Range::Discrete { low: 1, high: 257 },
                KurobakoDistribution::LogUniform,
            ),
            var(
                "cat",
                Range::Categorical {
                    choices: vec!["a".into(), "b".into(), "c".into()],
                },
                KurobakoDistribution::Uniform,
            ),
        ]);
        let (schema, encodings) = super::translate(&domain).unwrap();
        assert_eq!(schema.len(), 5);
        assert_eq!(encodings.len(), 5);
        // The half-open discrete range [0, 8) maps to the inclusive int(0, 7).
        assert_eq!(
            schema.distribution("disc"),
            Some(&Distribution::try_new_with_int(0, 7).unwrap())
        );
        // Order is preserved for the positional encoding.
        assert_eq!(
            encodings
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            ["cont", "logc", "disc", "logd", "cat"]
        );
    }

    /// kurobako exchanges parameters as `f64`, which holds every integer only
    /// up to `2^53` in magnitude. A discrete range reaching exactly `±2^53`
    /// translates, and its extreme integers encode to distinct, exact floats;
    /// a range one integer beyond is refused at translation instead of letting
    /// two neighbours collide on the wire.
    #[test]
    fn integer_bounds_beyond_two_to_the_53_are_refused() {
        use KurobakoDistribution::{LogUniform, Uniform};
        use atune_core::space::{Assignment, Distribution, ParamValue};
        const EDGE: i64 = 1 << 53;
        let discrete = |low: i64, high: i64, distribution| {
            Domain(vec![var("n", Range::Discrete { low, high }, distribution)])
        };

        // The half-open [-2^53, 2^53 + 1) is the inclusive int(-2^53, 2^53).
        let (schema, _) = super::translate(&discrete(-EDGE, EDGE + 1, Uniform)).unwrap();
        assert_eq!(
            schema.distribution("n"),
            Some(&Distribution::try_new_with_int(-EDGE, EDGE).unwrap())
        );
        super::translate(&discrete(1, EDGE + 1, LogUniform)).unwrap();

        for (low, high, distribution) in [
            (-EDGE - 1, 0, Uniform),
            (0, EDGE + 2, Uniform),
            (i64::MIN, i64::MAX, Uniform),
            (EDGE + 1, EDGE + 5, Uniform),
            (1, EDGE + 2, LogUniform),
        ] {
            let err = super::translate(&discrete(low, high, distribution))
                .expect_err("a bound beyond ±2^53 must be refused");
            assert!(err.contains("±2^53") && err.contains("`n`"), "{err}");
        }

        let problem = ProblemSpec {
            params_domain: discrete(-EDGE, EDGE + 1, Uniform),
            steps: Steps::Max(1),
        };
        let session = Session::try_new(
            &SamplerConfig::new(SamplerKind::Tpe),
            &Budget::new_with_trials(DEFAULT_BUDGET_TRIALS),
            0,
            &problem,
        )
        .unwrap();
        let encoded: Vec<f64> = [-EDGE, -EDGE + 1, EDGE - 1, EDGE]
            .into_iter()
            .flat_map(|n| {
                let mut assignment = Assignment::new();
                assignment.insert("n", ParamValue::I64(n));
                session.encode(&assignment)
            })
            .collect();
        assert_eq!(
            encoded,
            [
                -9_007_199_254_740_992.0,
                -9_007_199_254_740_991.0,
                9_007_199_254_740_991.0,
                9_007_199_254_740_992.0,
            ],
            "the extreme integers must encode exactly and distinctly"
        );
    }

    // --------------------------------------------------- end-to-end protocol

    /// A whole create -> ask -> tell -> ask cycle through the adapter, checking
    /// that ids advance, params land in range, and the objective is folded in.
    #[test]
    fn a_full_ask_tell_cycle_produces_in_range_params_and_advances_ids() {
        let mut adapter = Adapter::new(SamplerKind::Tpe);

        let problem = ProblemSpec {
            params_domain: Domain(vec![
                var("x", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
                var("y", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
            ]),
            steps: Steps::Max(1),
        };
        assert!(
            adapter
                .handle(SolverMessage::CreateSolverCast {
                    solver_id: 0,
                    random_seed: 1,
                    problem,
                })
                .is_none(),
            "a cast expects no reply"
        );

        // Drive 20 ask/tell rounds against the sphere.
        for round in 0..20u64 {
            let reply = adapter
                .handle(SolverMessage::AskCall {
                    solver_id: 0,
                    next_trial_id: round,
                })
                .expect("ask has a reply");
            let SolverMessage::AskReply {
                trial,
                next_trial_id,
            } = reply
            else {
                panic!("expected ASK_REPLY, got {reply:?}");
            };
            assert_eq!(next_trial_id, round + 1, "exactly one id per ask");
            assert_eq!(trial.id, round, "the trial takes the offered id");
            assert_eq!(trial.params.0.len(), 2);
            for p in &trial.params.0 {
                assert!((-5.0..=5.0).contains(p), "param {p} out of range");
            }
            assert_eq!(trial.next_step, Some(1));

            let objective: f64 = trial.params.0.iter().map(|v| v * v).sum();
            let tell = adapter
                .handle(SolverMessage::TellCall {
                    solver_id: 0,
                    trial: EvaluatedTrial {
                        id: trial.id,
                        values: NullableF64Vec(vec![objective]),
                        current_step: 1,
                    },
                })
                .expect("tell has a reply");
            assert!(matches!(tell, SolverMessage::TellReply));
        }

        // Dropping the session then asking it is an error, not a panic.
        assert!(
            adapter
                .handle(SolverMessage::DropSolverCast { solver_id: 0 })
                .is_none()
        );
        let missing = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 99,
            })
            .unwrap();
        assert!(matches!(missing, SolverMessage::ErrorReply { .. }));
    }

    /// An unevaluable trial takes the same `tell` path a completed one does,
    /// callback included.
    ///
    /// The real study loop reaches `after_trial` from `tell_complete`,
    /// `tell_pruned` **and** `tell_failed` alike, so a driver that ran the
    /// callback only for successes would leave a stateful sampler holding the
    /// in-flight entry it registered at ask time — the pending-map leak a review
    /// found in DEHB, reintroduced one layer up. This drives a CMA-ES
    /// session (the sampler that actually keeps that map) with every other trial
    /// reported unevaluable — kurobako's empty `values`, and its `null` encoding
    /// of a non-finite objective — and asserts every `tell` is acknowledged
    /// rather than turned into an `ErrorReply`.
    #[test]
    fn an_unevaluable_trial_takes_the_same_tell_path() {
        let mut adapter = Adapter::new(SamplerKind::Cmaes);
        adapter.handle(SolverMessage::CreateSolverCast {
            solver_id: 0,
            random_seed: 11,
            problem: ProblemSpec {
                params_domain: Domain(vec![
                    var("x", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
                    var("y", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
                ]),
                steps: Steps::Max(1),
            },
        });

        for round in 0..24u64 {
            let SolverMessage::AskReply { trial, .. } = adapter
                .handle(SolverMessage::AskCall {
                    solver_id: 0,
                    next_trial_id: round,
                })
                .expect("ask has a reply")
            else {
                panic!("expected ASK_REPLY at round {round}");
            };
            // Alternate the two shapes kurobako uses for "no usable objective":
            // an empty vector, and a `null` that decodes to NaN.
            let values = if round % 3 == 0 {
                NullableF64Vec(Vec::new())
            } else if round % 3 == 1 {
                NullableF64Vec(vec![f64::NAN])
            } else {
                NullableF64Vec(vec![trial.params.0.iter().map(|v| v * v).sum()])
            };
            let reply = adapter
                .handle(SolverMessage::TellCall {
                    solver_id: 0,
                    trial: EvaluatedTrial {
                        id: trial.id,
                        values,
                        current_step: 1,
                    },
                })
                .expect("tell has a reply");
            assert!(
                matches!(reply, SolverMessage::TellReply),
                "round {round}: an unevaluable trial must still be acknowledged, got {reply:?}"
            );
        }
    }

    /// An `ask` for an unknown solver id is a clean `ErrorReply`.
    #[test]
    fn an_unknown_solver_id_is_an_error_reply() {
        let mut adapter = Adapter::new(SamplerKind::Random);
        let reply = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 5,
                next_trial_id: 0,
            })
            .unwrap();
        assert!(matches!(reply, SolverMessage::ErrorReply { .. }));
    }

    /// The last representable trial id has no successor, so its `ask` is a
    /// clean `ErrorReply` instead of an overflow.
    #[test]
    fn the_last_trial_id_is_an_error_reply() {
        let mut adapter = Adapter::new(SamplerKind::Random);
        adapter.handle(SolverMessage::CreateSolverCast {
            solver_id: 0,
            random_seed: 0,
            problem: ProblemSpec {
                params_domain: Domain(vec![var(
                    "x",
                    continuous(0.0, 1.0),
                    KurobakoDistribution::Uniform,
                )]),
                steps: Steps::Max(1),
            },
        });
        let reply = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: u64::MAX,
            })
            .unwrap();
        assert!(
            matches!(reply, SolverMessage::ErrorReply { .. }),
            "expected ERROR_REPLY, got {reply:?}"
        );
    }

    /// `next_step` follows the problem's last step.
    #[test]
    fn next_step_is_the_last_evaluable_step() {
        let mut adapter = Adapter::new(SamplerKind::Random);
        adapter.handle(SolverMessage::CreateSolverCast {
            solver_id: 0,
            random_seed: 0,
            problem: ProblemSpec {
                params_domain: Domain(vec![var(
                    "x",
                    continuous(0.0, 1.0),
                    KurobakoDistribution::Uniform,
                )]),
                steps: Steps::List(vec![10, 20, 100]),
            },
        });
        let SolverMessage::AskReply { trial, .. } = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 0,
            })
            .unwrap()
        else {
            panic!("expected reply");
        };
        assert_eq!(trial.next_step, Some(100));
    }

    #[test]
    fn a_next_trial_serializes_ids_as_bare_numbers_and_params_nullable() {
        let trial = NextTrial {
            id: 4,
            params: NullableF64Vec(vec![1.5, f64::NAN]),
            next_step: Some(1),
        };
        let json = serde_json::to_string(&trial).unwrap();
        assert!(json.contains(r#""id":4"#), "{json}");
        // Non-finite params become null, exactly as kurobako expects.
        assert!(json.contains("null"), "{json}");
    }

    // ------------------------------------------------------ opt-in settings

    /// Parses an `atune-solver` command line given as words.
    fn args(words: &[&str]) -> Result<SolverArgs, String> {
        SolverArgs::parse(words.iter().map(|w| (*w).to_owned()))
    }

    /// No flags is TPE with no opt-in and the default budget, so the default
    /// recipe builds exactly `SamplerKind::build_for` (see
    /// `SamplerConfig::build_for`) and its spec carries no `opt_in` attribute.
    #[test]
    fn no_flags_is_the_default_sampler_without_opt_ins() {
        let parsed = args(&[]).unwrap();
        assert_eq!(parsed.config, SamplerConfig::new(SamplerKind::Tpe));
        assert_eq!(parsed.budget, DEFAULT_BUDGET_TRIALS);
        assert_eq!(parsed.config.opt_ins().count(), 0);
        let SolverMessage::SolverSpecCast { spec } = parsed.adapter().spec_message() else {
            panic!("spec_message must be a SOLVER_SPEC_CAST");
        };
        assert!(!spec.attrs.contains_key("opt_in"), "{:?}", spec.attrs);
    }

    /// Every opt-in parses for its own sampler, in either flag order, and is
    /// refused with a message naming both samplers for every other kind.
    #[test]
    fn each_opt_in_is_accepted_only_by_its_own_sampler() {
        for opt_in in OptIn::ALL {
            assert_eq!(opt_in.label().parse::<OptIn>().unwrap(), opt_in);
            for kind in SamplerKind::ALL_KINDS {
                let before = args(&["--sampler", kind.label(), "--opt-in", opt_in.label()]);
                let after = args(&["--opt-in", opt_in.label(), "--sampler", kind.label()]);
                if kind == opt_in.kind() {
                    let parsed = before.unwrap();
                    assert!(parsed.config.has(opt_in), "{opt_in:?} on {kind:?}");
                    if opt_in.is_default() {
                        // Already on: a no-op that leaves the default recipe.
                        assert_eq!(parsed.config, SamplerConfig::new(kind), "{opt_in:?}");
                    } else {
                        assert_eq!(parsed.config.opt_ins().collect::<Vec<_>>(), [opt_in]);
                    }
                    assert_eq!(after.unwrap(), parsed, "flag order must not matter");
                } else {
                    let expected = format!(
                        "opt-in `{}` applies to --sampler {}, not --sampler {}",
                        opt_in.label(),
                        opt_in.kind().label(),
                        kind.label()
                    );
                    assert_eq!(before.unwrap_err(), expected);
                    assert_eq!(after.unwrap_err(), expected);
                }
            }
        }
        // `qmc` is `sobol`, so it takes the QMC settings too.
        assert!(
            args(&["--sampler", "qmc", "--opt-in", "halton"])
                .unwrap()
                .config
                .has(OptIn::Halton)
        );
    }

    /// The command-line mistakes an opt-in recipe can make fail loudly.
    #[test]
    fn bad_opt_in_flags_are_clean_failures() {
        for (words, expected) in [
            (
                &["--opt-in", "nope"][..],
                "unknown opt-in `nope` (want log-scoring|",
            ),
            (&["--opt-in"][..], "--opt-in needs a value"),
            (
                &[
                    "--sampler",
                    "cmaes",
                    "--opt-in",
                    "separable",
                    "--opt-in",
                    "margin",
                ][..],
                "with_separable",
            ),
            (
                &["--sampler", "tpe", "--gp-cost-budget", "5"][..],
                "--gp-cost-budget applies to --sampler auto only",
            ),
            (
                &["--sampler", "auto", "--gp-cost-budget", "lots"][..],
                "invalid GP cost budget `lots`",
            ),
            (&["--gp-cost-budget"][..], "--gp-cost-budget needs a value"),
        ] {
            let err = args(words).unwrap_err();
            assert!(
                err.contains(expected),
                "{words:?}: `{err}` lacks `{expected}`"
            );
        }
        // A repeated setting is idempotent rather than an error.
        let twice = args(&["-s", "sobol", "--opt-in", "halton", "--opt-in", "halton"]).unwrap();
        assert_eq!(twice.config.opt_ins().count(), 1);
        let twice = args(&["--opt-out", "multivariate", "--opt-out", "multivariate"]).unwrap();
        assert_eq!(twice.config.opt_outs().count(), 1);
        // `--help` is the usage string, which lists every setting.
        let usage = args(&["--help"]).unwrap_err();
        assert!(usage.contains("--opt-out <setting>"), "{usage}");
        for opt_in in OptIn::ALL {
            assert!(usage.contains(opt_in.label()), "usage lacks {opt_in:?}");
        }
    }

    /// `--opt-out` takes exactly the on-by-default settings of the chosen
    /// sampler, in either flag order, records them in the solver spec, and
    /// refuses everything else with a message naming the problem.
    #[test]
    fn opt_out_takes_only_on_by_default_settings() {
        for opt in OptIn::ALL {
            for kind in SamplerKind::ALL_KINDS {
                let before = args(&["--sampler", kind.label(), "--opt-out", opt.label()]);
                let after = args(&["--opt-out", opt.label(), "--sampler", kind.label()]);
                if kind != opt.kind() {
                    let expected = format!(
                        "opt-out `{}` applies to --sampler {}, not --sampler {}",
                        opt.label(),
                        opt.kind().label(),
                        kind.label()
                    );
                    assert_eq!(before.unwrap_err(), expected);
                    assert_eq!(after.unwrap_err(), expected);
                } else if opt.is_default() {
                    let parsed = before.unwrap();
                    assert!(!parsed.config.has(opt), "{opt:?} opted out");
                    assert_eq!(parsed.config.opt_outs().collect::<Vec<_>>(), [opt]);
                    assert_eq!(after.unwrap(), parsed, "flag order must not matter");
                    let SolverMessage::SolverSpecCast { spec } = parsed.adapter().spec_message()
                    else {
                        panic!("spec_message must be a SOLVER_SPEC_CAST");
                    };
                    assert_eq!(
                        spec.attrs.get("opt_out").map(String::as_str),
                        Some(opt.label())
                    );
                    assert!(!spec.attrs.contains_key("opt_in"), "{:?}", spec.attrs);
                } else {
                    let err = before.unwrap_err();
                    assert!(err.contains("already off by default"), "{opt:?}: {err}");
                    assert_eq!(after.unwrap_err(), err);
                }
            }
        }
        for (words, expected) in [
            (
                &["--opt-out", "nope"][..],
                "unknown opt-out `nope` (want log-scoring|",
            ),
            (&["--opt-out"][..], "--opt-out needs a value"),
            (
                &["--opt-in", "multivariate", "--opt-out", "multivariate"][..],
                "`multivariate` is given to both --opt-in and --opt-out",
            ),
            (
                &["--opt-out", "sharpening", "--opt-in", "sharpening"][..],
                "`sharpening` is given to both --opt-in and --opt-out",
            ),
            (
                &["--sampler", "auto", "--opt-out", "gp-cost-budget"][..],
                "(--sampler auto has none)",
            ),
            (
                &["--sampler", "gp", "--opt-out", "ard"][..],
                "(want optuna-search)",
            ),
        ] {
            let err = args(words).unwrap_err();
            assert!(
                err.contains(expected),
                "{words:?}: `{err}` lacks `{expected}`"
            );
        }
    }

    /// Each parsed opt-in reaches the configuration of the sampler the session
    /// builds, and nothing else does.
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one end-to-end configuration test covers every CLI opt-in mapping"
    )]
    fn each_opt_in_reaches_the_sampler_configuration() {
        let config = |words: &[&str]| args(words).unwrap().config;

        // TPE's six settings are on by default; `--opt-in` of one changes
        // nothing and `--opt-out` turns exactly that one off.
        let plain = config(&[]).tpe();
        assert_eq!(plain, Tpe::new());
        assert!(
            plain.log_scoring()
                && plain.multivariate()
                && plain.discrete_kernels()
                && plain.linear_split()
                && plain.optuna_bandwidth()
                && plain.sharpening()
                && !plain.hssp()
        );
        assert_eq!(config(&["--opt-in", "multivariate"]).tpe(), plain);
        let flags = |tpe: &Tpe| {
            [
                tpe.log_scoring(),
                tpe.multivariate(),
                tpe.discrete_kernels(),
                tpe.linear_split(),
                tpe.optuna_bandwidth(),
                tpe.sharpening(),
            ]
        };
        let labels = [
            "log-scoring",
            "multivariate",
            "discrete-kernels",
            "linear-split",
            "optuna-bandwidth",
            "sharpening",
        ];
        for (index, label) in labels.into_iter().enumerate() {
            let mut want = [true; 6];
            want[index] = false;
            assert_eq!(flags(&config(&["--opt-out", label]).tpe()), want, "{label}");
        }
        let mut all_out = Vec::new();
        for label in labels {
            all_out.extend(["--opt-out", label]);
        }
        assert_eq!(flags(&config(&all_out).tpe()), [false; 6]);

        let sobol = |words: &[&str]| {
            let mut all = vec!["--sampler", "sobol"];
            all.extend_from_slice(words);
            config(&all).qmc(9)
        };
        assert_eq!(sobol(&[]).sequence(), QmcSequence::Sobol);
        assert_eq!(sobol(&[]).scramble_seed(), None);
        assert_eq!(sobol(&["--opt-in", "scramble"]).scramble_seed(), Some(9));
        assert_eq!(
            sobol(&["--opt-in", "halton"]).sequence(),
            QmcSequence::Halton
        );
        assert!(sobol(&[]).schema_order());
        assert_eq!(sobol(&["--opt-in", "schema-order"]), sobol(&[]));
        assert!(!sobol(&["--opt-out", "schema-order"]).schema_order());
        assert!(!sobol(&["--opt-in", "halton", "--opt-out", "schema-order"]).schema_order());
        let both = sobol(&["--opt-in", "halton", "--opt-in", "scramble"]);
        assert_eq!(
            (both.sequence(), both.scramble_seed()),
            (QmcSequence::Halton, Some(9))
        );

        let gp = config(&[
            "--sampler",
            "gp",
            "--opt-in",
            "ard",
            "--opt-in",
            "optuna-search",
        ])
        .gp();
        assert!(gp.ard() && gp.optuna_search());
        let cmaes = config(&[
            "--sampler",
            "cmaes",
            "--opt-in",
            "separable",
            "--opt-in",
            "optuna-init",
        ])
        .cmaes()
        .unwrap();
        assert!(cmaes.separable() && cmaes.optuna_init());

        let gp = config(&[
            "--sampler",
            "gp",
            "--opt-in",
            "ard",
            "--opt-in",
            "mixed-space",
        ])
        .gp();
        assert!(gp.ard() && gp.mixed_space() && gp.optuna_search());
        assert!(!config(&["--sampler", "gp"]).gp().ard());
        assert!(config(&["--sampler", "gp"]).gp().optuna_search());
        assert!(
            !config(&["--sampler", "gp", "--opt-out", "optuna-search"])
                .gp()
                .optuna_search()
        );
        assert!(
            !config(&["--sampler", "gp", "--opt-in", "ard"])
                .gp()
                .mixed_space()
        );

        let cmaes = |words: &[&str]| {
            let mut all = vec!["--sampler", "cmaes"];
            all.extend_from_slice(words);
            config(&all).cmaes().unwrap()
        };
        let plain = cmaes(&[]);
        assert!(!plain.active() && !plain.separable() && !plain.margin());
        assert!(plain.optuna_init());
        assert!(!cmaes(&["--opt-out", "optuna-init"]).optuna_init());
        let active = cmaes(&["--opt-in", "active", "--opt-out", "optuna-init"]);
        assert!(active.active() && !active.optuna_init());
        assert!(cmaes(&["--opt-in", "active"]).active());
        assert!(cmaes(&["--opt-in", "separable"]).separable());
        let margin = cmaes(&["--opt-in", "margin", "--opt-in", "active"]);
        assert!(margin.margin() && margin.active() && !margin.separable());

        let auto = |words: &[&str]| {
            let mut all = vec!["--sampler", "auto"];
            all.extend_from_slice(words);
            config(&all).auto_settings().gp_cost_budget()
        };
        assert_eq!(auto(&[]), None);
        assert_eq!(
            auto(&["--opt-in", "gp-cost-budget"]),
            Some(DEFAULT_GP_COST_BUDGET)
        );
        assert_eq!(auto(&["--gp-cost-budget", "704"]), Some(704));
        let explicit = config(&["--sampler", "auto", "--gp-cost-budget", "704"]);
        assert_eq!(
            explicit.opt_in_label().as_deref(),
            Some("gp-cost-budget=704")
        );
    }

    /// The asked points of a `trials`-long single-objective session through
    /// `adapter`, each evaluated by an off-centre sphere over its encoding.
    fn solve(mut adapter: Adapter, domain: &[Variable], seed: u64, trials: u64) -> Vec<Vec<f64>> {
        adapter.handle(SolverMessage::CreateSolverCast {
            solver_id: 0,
            random_seed: seed,
            problem: ProblemSpec {
                params_domain: Domain(domain.to_vec()),
                steps: Steps::Max(1),
            },
        });
        let mut points = Vec::new();
        for id in 0..trials {
            let reply = adapter
                .handle(SolverMessage::AskCall {
                    solver_id: 0,
                    next_trial_id: id,
                })
                .unwrap();
            let SolverMessage::AskReply { trial, .. } = reply else {
                panic!("trial {id}: expected ASK_REPLY, got {reply:?}");
            };
            let objective: f64 = trial.params.0.iter().map(|v| (v - 0.7).powi(2)).sum();
            let tell = adapter
                .handle(SolverMessage::TellCall {
                    solver_id: 0,
                    trial: EvaluatedTrial {
                        id,
                        values: NullableF64Vec(vec![objective]),
                        current_step: 1,
                    },
                })
                .unwrap();
            assert!(matches!(tell, SolverMessage::TellReply), "{tell:?}");
            points.push(trial.params.0);
        }
        points
    }

    /// Every opt-in arm the suite runs changes a seeded session against the
    /// same kind's default — the setting is live in the sampler the adapter
    /// actually drives, not only in its configuration — while the default
    /// configuration replays itself exactly.
    ///
    /// `log-scoring` is the one setting absent here: where no mixture
    /// component underflows it agrees with the linear sum to rounding (see
    /// `Tpe::with_log_scoring`), so a short session cannot be expected to
    /// differ; its wiring is asserted by configuration in
    /// `each_opt_in_reaches_the_sampler_configuration`.
    /// Two integers, a categorical, and a float, for the mixed-space arms.
    fn mixed_domain() -> Vec<Variable> {
        let int = |name: &str| {
            var(
                name,
                Range::Discrete { low: -3, high: 4 },
                KurobakoDistribution::Uniform,
            )
        };
        let cat = Range::Categorical {
            choices: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        };
        vec![
            var("x", continuous(-2.0, 2.0), KurobakoDistribution::Uniform),
            int("n"),
            int("m"),
            var("c", cat, KurobakoDistribution::Uniform),
        ]
    }

    #[test]
    fn each_opt_in_changes_a_seeded_session() {
        let float = |name: &str| var(name, continuous(-2.0, 2.0), KurobakoDistribution::Uniform);
        let continuous3 = [float("x"), float("y"), float("z")];
        let mixed = mixed_domain();

        let run = |words: &[&str], domain: &[Variable], trials: u64| {
            solve(args(words).unwrap().adapter(), domain, 3, trials)
        };
        for (kind, opt_in_words, domain, trials) in [
            // TPE's settings are on by default, so each is shown by its
            // opt-out.
            (
                "tpe",
                &["--opt-out", "multivariate"][..],
                &continuous3[..],
                30,
            ),
            ("tpe", &["--opt-out", "discrete-kernels"][..], &*mixed, 30),
            (
                "tpe",
                &["--opt-out", "linear-split"][..],
                &continuous3[..],
                30,
            ),
            (
                "tpe",
                &["--opt-out", "optuna-bandwidth"][..],
                &continuous3[..],
                30,
            ),
            (
                "tpe",
                &["--opt-out", "sharpening"][..],
                &continuous3[..],
                40,
            ),
            ("sobol", &["--opt-in", "scramble"][..], &continuous3[..], 4),
            ("sobol", &["--opt-in", "halton"][..], &continuous3[..], 4),
            (
                "sobol",
                &["--opt-out", "schema-order"][..],
                &[
                    continuous3[2].clone(),
                    continuous3[0].clone(),
                    continuous3[1].clone(),
                ][..],
                4,
            ),
            ("gp", &["--opt-in", "ard"][..], &continuous3[..], 12),
            ("gp", &["--opt-out", "optuna-search"][..], &*mixed, 12),
            ("cmaes", &["--opt-in", "active"][..], &continuous3[..], 40),
            (
                "cmaes",
                &["--opt-in", "separable"][..],
                &continuous3[..],
                40,
            ),
            ("cmaes", &["--opt-in", "margin"][..], &*mixed, 40),
        ] {
            let default = run(&["--sampler", kind], domain, trials);
            assert_eq!(
                default,
                run(&["--sampler", kind], domain, trials),
                "{kind}: the default session must replay exactly"
            );
            let mut words = vec!["--sampler", kind];
            words.extend_from_slice(opt_in_words);
            assert_ne!(
                run(&words, domain, trials),
                default,
                "{kind} {opt_in_words:?} drew the default session"
            );
        }
    }

    /// Twelve trials leave the default GP search two model-guided asks, so
    /// `mixed-space` is shown against the earlier search, which models from
    /// trial 8 on this four-parameter space.
    #[test]
    fn mixed_space_changes_the_earlier_gp_search() {
        let mixed = mixed_domain();
        let run = |words: &[&str]| solve(args(words).unwrap().adapter(), &mixed, 3, 12);
        let earlier = ["--sampler", "gp", "--opt-out", "optuna-search"];
        let mixed_earlier = [
            "--sampler",
            "gp",
            "--opt-out",
            "optuna-search",
            "--opt-in",
            "mixed-space",
        ];
        assert_ne!(
            run(&mixed_earlier),
            run(&earlier),
            "gp --opt-in mixed-space drew the earlier search's session"
        );
    }

    /// Auto's routing: on a declared budget where `auto` picks GP-EI, a
    /// budget that caps GP-EI at 8 completed trials hands the tail to TPE,
    /// while the calibrated default does not bind at this length.
    #[test]
    fn a_gp_cost_budget_routes_only_autos_tail() {
        let continuous3: Vec<_> = ["x", "y", "z"]
            .iter()
            .map(|name| var(name, continuous(-2.0, 2.0), KurobakoDistribution::Uniform))
            .collect();
        let auto = |words: &[&str]| {
            let parsed = args(words).unwrap();
            let adapter =
                Adapter::new_with_config(parsed.config).with_budget(Budget::new_with_trials(24));
            solve(adapter, &continuous3, 3, 20)
        };
        let default = auto(&["--sampler", "auto"]);
        let cap = auto_sampler::gp_ask_cost(8, 3).to_string();
        let routed = auto(&["--sampler", "auto", "--gp-cost-budget", &cap]);
        assert_eq!(routed[..9], default[..9], "GP-EI serves trials 0..=8");
        assert_ne!(routed, default, "TPE must serve the tail");
        assert_eq!(
            auto(&["--sampler", "auto", "--opt-in", "gp-cost-budget"]),
            default,
            "DEFAULT_GP_COST_BUDGET binds only past 256 trials"
        );
    }

    #[test]
    fn optuna_search_and_init_change_and_replay_seeded_sessions() {
        let domain: Vec<_> = ["x", "y", "z"]
            .iter()
            .map(|name| var(name, continuous(-2.0, 2.0), KurobakoDistribution::Uniform))
            .collect();
        for (kind, settings, trials) in [
            ("gp", ["ard", "optuna-search"], 12),
            ("cmaes", ["separable", "optuna-init"], 40),
        ] {
            let words = [
                "--sampler",
                kind,
                "--opt-in",
                settings[0],
                "--opt-in",
                settings[1],
            ];
            let actual = solve(args(&words).unwrap().adapter(), &domain, 3, trials);
            assert_eq!(
                actual,
                solve(args(&words).unwrap().adapter(), &domain, 3, trials)
            );
            // The second setting is on by default: naming it is a no-op, and
            // opting out of it restores the earlier default's session.
            let implied = ["--sampler", kind, "--opt-in", settings[0]];
            assert_eq!(
                actual,
                solve(args(&implied).unwrap().adapter(), &domain, 3, trials)
            );
            let legacy = [
                "--sampler",
                kind,
                "--opt-in",
                settings[0],
                "--opt-out",
                settings[1],
            ];
            assert_ne!(
                actual,
                solve(args(&legacy).unwrap().adapter(), &domain, 3, trials)
            );
        }
    }

    /// A configured arm reports its settings in the spec's attributes and keeps
    /// the kind's name, so a result records what ran.
    #[test]
    fn a_configured_spec_names_its_opt_ins() {
        let parsed = args(&[
            "--sampler",
            "cmaes",
            "--opt-in",
            "margin",
            "--opt-in",
            "active",
        ])
        .unwrap();
        let SolverMessage::SolverSpecCast { spec } = parsed.adapter().spec_message() else {
            panic!("spec_message must be a SOLVER_SPEC_CAST");
        };
        assert_eq!(spec.name, "atune-cmaes");
        assert_eq!(
            spec.attrs.get("opt_in").map(String::as_str),
            Some("active,margin")
        );
    }

    /// The adapter preserves kurobako's parameter vector order into
    /// `SpaceSchema`; the default schema order uses it for dimension
    /// assignment, and `--opt-out schema-order` restores sorted names.
    #[test]
    fn schema_order_qmc_adapter_maps_dimensions_to_domain_order() {
        let domain: Vec<_> = (0..11)
            .map(|index| {
                var(
                    &format!("p{index}"),
                    continuous(0.0, 1.0),
                    KurobakoDistribution::Uniform,
                )
            })
            .collect();
        let plain = solve(
            args(&[
                "--sampler",
                "sobol",
                "--opt-in",
                "halton",
                "--opt-out",
                "schema-order",
            ])
            .unwrap()
            .adapter(),
            &domain,
            0,
            2,
        );
        let schema_order = solve(
            args(&["--sampler", "sobol", "--opt-in", "halton"])
                .unwrap()
                .adapter(),
            &domain,
            0,
            2,
        );
        let named = solve(
            args(&[
                "--sampler",
                "sobol",
                "--opt-in",
                "halton",
                "--opt-in",
                "schema-order",
            ])
            .unwrap()
            .adapter(),
            &domain,
            0,
            2,
        );
        assert_eq!(named, schema_order);
        assert_eq!(plain[1][2], 1.0 / 7.0);
        assert_eq!(plain[1][10], 0.2);
        assert_eq!(schema_order[1][2], 0.2);
        assert_eq!(schema_order[1][10], 1.0 / 31.0);
    }
}
