#![forbid(unsafe_code)]
//! Benchmark surface for `atune`: the sampler-quality gate.
//!
//! This crate is the standing oracle that guards sampler quality from the moment
//! a non-trivial sampler exists (TPE). It has two faces over one shared
//! engine ([`harness`]):
//!
//! - **The self-contained oracle** (this library + its tests). A set of standard
//!   problems ([`problem`]) run against each built-in sampler ([`sampler`]) for
//!   a fixed budget and seed, producing best-value curves. The regression test
//!   asserts the quality **ordering** that must always hold — TPE and Sobol beat
//!   Random at a matched budget on smooth problems, by a margin — and pins a
//!   TPE baseline curve with a documented tolerance so a quality regression
//!   fails the build. It is a normal `cargo test`, so it runs in the release
//!   gate as well as the nightly benchmark job. The `atune-bench` binary prints
//!   the same curves for a human to read.
//!
//! - **The kurobako solver adapter** ([`kurobako`]). A program (`atune-solver`)
//!   that speaks kurobako's JSON solver protocol on stdin/stdout, so Optuna's
//!   `kurobako` benchmark harness can drive atune as a solver on a machine that
//!   has kurobako installed. It has been verified end to end against **kurobako
//!   0.2.10** (2026-07-25; see the [`kurobako`] module docs for what that run
//!   proved). CI has no kurobako binary, so the evidence is kept as data: the
//!   captured wire traffic in `tests/fixtures/kurobako-0.2.10/` is replayed
//!   through the real binary by `tests/kurobako_wire.rs`, alongside the
//!   protocol-shape and message-cycle tests.
//!
//! Both faces drive the real `atune_core` samplers at the sampler seam
//! (`docs/extending/sampler.md`); nothing here re-implements a sampler, and
//! everything is deterministic given `(sampler, problem, seed, budget)`
//! ([`harness`]).
//!
//! # The scheduler oracle
//!
//! A third surface guards the *schedulers* rather than the samplers. Where the
//! sampler gate asks "does the sampler find good points", the scheduler oracle
//! asks "does the pruner stop the **right** trials" — a pruner that stops a
//! would-have-won trial still "runs", so merely observing that pruning happened
//! proves nothing. [`synthetic`] fabricates reproducible learning curves
//! (noisy, saturating, deceptive, slow-starting) and [`scheduler_bench`] runs
//! the real [`Study`](atune_core::study::Study) loop over them under a given
//! scheduler, recording *which* trials were pruned, at what step, and with what
//! value. The `scheduler_oracle` integration test turns those records into the
//! gate's assertions.
//!
//! # The PBT oracle
//!
//! A fourth surface guards [`Pbt`](atune_core::scheduler::Pbt), the first
//! fork-capable scheduler. Where the scheduler oracle asks "does the pruner
//! stop the right trials", the PBT oracle asks "does population-based training
//! **discover a hyperparameter schedule** a fixed hyperparameter cannot reach".
//! [`pbt_bench`] builds a deliberately nonstationary problem — the best
//! learning rate changes over training — and drives the real
//! [`Study`](atune_core::study::Study) loop with the real `Pbt` scheduler, so
//! the [`Fork`](atune_core::scheduler::Decision::Fork) path, the
//! checkpoint-reference hand-off and the recorded lineage are exercised
//! end-to-end. The `pbt_oracle` integration test asserts that PBT beats the
//! best fixed hyperparameter and random search at a matched budget, and that
//! the winning lineage carries the discovered schedule.
//!
//! # The DEHB oracle
//!
//! A fifth surface guards [`Dehb`](atune_core::sampler::Dehb), the first
//! **multi-fidelity** sampler. Its claim is different in kind from every
//! earlier one: not "a better point per trial" but "a better point per
//! *resource unit*", earned by evaluating most configurations cheaply and
//! paying the full budget only for survivors. So [`dehb_bench`] builds a
//! problem with a genuinely correlated-but-imperfect cheap proxy
//! ([`MultiFidelity`]) and matches every comparison on **total fidelity units**
//! ([`Budget::with_fidelity_units`](atune_core::study::Budget::with_fidelity_units)),
//! never on trial count. The `dehb_oracle` integration test asserts that DEHB
//! beats random search at a matched unit budget, that it reaches a
//! full-fidelity-only searcher's quality for materially fewer units, and that a
//! DE-crippled DEHB loses the margin.
//!
//! Every quality claim there is a **win-rate or an aggregate over a 32-seed set**
//! with thresholds taken from a measured 64-seed sweep, never a per-seed
//! universal: a stochastic searcher does not beat another on every seed, and an
//! oracle that says it does is pinned to the seeds it was written against.
//!
//! # The CMA-ES oracle
//!
//! A sixth surface guards [`Cmaes`](atune::cmaes::Cmaes), the continuous
//! specialist. Beating random search on a smooth bowl is table stakes — TPE
//! already does that — so [`cmaes_bench`] asks the question CMA-ES exists to
//! answer: does the adapted **covariance** solve a problem that is
//! ill-conditioned *and rotated off the coordinate frame*, where an axis-aligned
//! searcher (uniform random, Sobol, or a TPE whose densities are per-dimension)
//! has no representation for the valley? [`Landscape`] builds that fixture and
//! its two controls (a sphere; the same ellipsoid **unrotated**), and
//! [`IsotropicEs`] — CMA-ES with the covariance update deleted, `C ≡ I`,
//! everything else identical down to the RNG stream — is the regression sentinel
//! that proves the margin is the covariance's doing. The `cmaes_oracle`
//! integration test states the same way: win-rates over 32 seeds, thresholds from
//! a measured 64-seed sweep, and the honest comparison against TPE recorded
//! whichever way it falls.
//!
//! # The NSGA-II oracle
//!
//! A seventh surface guards [`Nsga2`](atune_core::sampler::Nsga2), the
//! **multi-objective** sampler — and it is the one whose *quality* is a different
//! shape from every other oracle here. A multi-objective study has no best value
//! ([`StudyView::best`](atune_core::study::StudyView::best) answers `None` on
//! purpose), so there is no best-so-far [`Curve`] to compare: quality is
//! **front** quality, and a front is good along three separable axes —
//! *coverage* (hypervolume), *convergence* (distance to the analytically known
//! true front) and *diversity* (is it spread, or one point cloned). [`nsga2_bench`]
//! builds four problems with knowable answers (ZDT1, the concave ZDT2, the
//! three-objective DTLZ2 and Deb's constrained CONSTR) and measures all three
//! axes; [`CrowdlessNsga2`] — NSGA-II with **crowding distance deleted**, the same
//! operators and the same RNG stream otherwise — is the regression sentinel that
//! proves the diversity axis bites, since a hypervolume-only gate cannot see the
//! difference. The `nsga2_oracle` integration test states every claim as a
//! win-rate over 32 seeds with thresholds from a measured 64-seed sweep, and
//! records the honest comparisons (including the ones NSGA-II loses). The same
//! module also carries the rest of the continuous ZDT/DTLZ family (ZDT3, ZDT4,
//! ZDT6, DTLZ1 and DTLZ3–DTLZ7; [`MoProblem::suite`] lists all twelve) as
//! benchmark problems with analytic fronts, not gate fixtures.
//!
//! [`Curve`]: crate::problem::Curve
//!
//! # The fANOVA ranking-agreement cross-check
//!
//! An eighth surface guards the in-house **PED-ANOVA** importance evaluator
//!: its correctness gate is not a quality curve but an **independent
//! estimator**: forest-fANOVA (the `fanova` crate) and PED-ANOVA are different
//! algorithms — a random-forest variance decomposition versus a closed-form
//! Parzen-density divergence — so their importance *values* differ by
//! construction, but on a study with a knowable answer they must **agree on the
//! ranking**. [`fanova_bench`] builds the column-major fANOVA input from a
//! study's completed trials and returns the forest ranking; the `fanova_oracle`
//! integration test runs both estimators on the same analytic studies
//! (`y = a·x1 + b·x2 + …`, `a ≫ b ≫ …`) and asserts the *robust* agreement —
//! both put the dominant parameter first — while printing both importance
//! vectors so the divergence in the values is visible (assert the top-k
//! agreement that survives, not the noisy tail). The `fanova` crate is
//! bench-only and appears nowhere on the shipped path.
//!
//! # The `FreezeThaw` oracle
//!
//! A ninth surface guards [`FreezeThaw`](atune_core::scheduler::FreezeThaw),
//! the first scheduler that emits
//! [`Decision::Pause`](atune_core::scheduler::Decision::Pause) and
//! [`Command::ResumeTrial`](atune_core::scheduler::Command::ResumeTrial). Where
//! the scheduler oracle asks "does the pruner stop the right trials", this asks
//! "does the freeze-thaw scheduler **freeze the right trials and thaw the right
//! ones**" — a mechanism that is only real if the study loop's Pause/Resume
//! seam actually executes end to end. [`freeze_thaw_bench`] drives the real
//! [`Study`](atune_core::study::Study) loop over deceptive and slow-blooming
//! learning curves, wrapping the scheduler so it records the **exact set** of
//! trials paused and the **exact set** resumed, and honours a resume by
//! continuing the trial from its checkpoint step. The `freeze_thaw_oracle`
//! integration test asserts those exact sets (the "exact set, not just 'it
//! paused'" discipline), that a paused trial ends `Paused` keeping its
//! checkpoint and a resumed trial continues past its pause step, and — over a
//! **seed sweep** — the honest claim that freeze-thaw spends fewer
//! resource-units than running every trial to completion, printing the quality
//! margin.
//!
//! # The online-tuner ablation
//!
//! A tenth surface guards the in-loop
//! [`OnlineTuner`](atune_core::online::OnlineTuner), the real-time tuner that
//! adapts hyperparameters *inside* one training run. Its claim is a
//! different shape again: not "a better point per trial" but "**tracks a moving
//! optimum a fixed choice cannot**". So [`online_bench`] builds a deliberately
//! *non-stationary* in-loop problem — the best knob value drifts across three
//! regimes — and drives three strategies over the same reward realizations: the
//! clustered-UCB online tuner, the best fixed arm **in hindsight** (the
//! strongest static baseline), and a PBT-lite continuous-knob tuner. The
//! `online_oracle` integration test leads with the **mechanical, seed-free**
//! claim (on the noise-free instance the online tuner tracks each regime's
//! optimum and so beats the best fixed arm), then over a **64-seed sweep**
//! asserts the robust win-rate of online over static — with headroom below the
//! measured value — and prints the full ablation table (online vs static vs
//! pbt-lite), the in-repo artifact.

pub mod cmaes_bench;
pub mod crowdless_nsga2;
pub mod dehb_bench;
pub mod fanova_bench;
pub mod freeze_thaw_bench;
pub mod harness;
pub mod isotropic_es;
pub mod kurobako;
pub mod nsga2_bench;
pub mod online_bench;
pub mod pb2_bench;
pub mod pbt_bench;
pub mod problem;
pub mod sampler;
pub mod scheduler_bench;
pub mod synthetic;

mod kernel;

pub use cmaes_bench::{
    CONDITION, Landscape, RunReport, Searcher, rayleigh, run as run_landscape, run_cmaes,
};
pub use crowdless_nsga2::CrowdlessNsga2;
pub use dehb_bench::{
    DeKnobs, MultiFidelity, MultiFidelityReport, run_dehb, run_full_fidelity, run_on_ladder,
};
pub use fanova_bench::{FOREST_SEED, fanova_ranking};
pub use harness::optimize;
pub use isotropic_es::IsotropicEs;
pub use nsga2_bench::{
    MoProblem, MoReport, MoSearcher, POPULATION, run as run_multi_objective,
    run_with_population as run_multi_objective_with_population,
};
pub use online_bench::{
    ARMS, AblationRow, N_ROUNDS, OnlineReport, REGIME_LEN, ablation_row, optimal_arm, reward,
    run_online, run_pbt_lite, run_static_best,
};
pub use pbt_bench::{Member, PbtReport, ScheduleProblem, random_search_best, run_pbt, tuned_pbt};
pub use problem::{CostProblem, Curve, Problem};
pub use sampler::{OptIn, SamplerConfig, SamplerKind};
pub use scheduler_bench::{BenchReport, TrialOutcome, run as run_scheduler};
pub use synthetic::{LabeledCurve, LearningCurve};
