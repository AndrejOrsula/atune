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
//!   has kurobako installed. kurobako is *not* installed here, so this half is
//!   guarded by protocol-shape and end-to-end message-cycle unit tests rather
//!   than a live run.
//!
//! Both faces drive the real `atune_core` samplers at the sampler seam
//! nothing here re-implements a sampler, and
//! everything is deterministic given `(sampler, problem, seed, budget)`
//! ([`harness`]).
//!
//! # The scheduler oracle
//!
//! A third surface guards the *schedulers* rather than the samplers. Where the
//! sampler gate asks "does the sampler find good points", the scheduler oracle
//! asks "does the pruner stop the **right** trials" — a pruner that stops a
//! would-have-won trial still "runs", so merely observing that pruning happened
//! proves nothing. [`synthetic`] fabricates reproducible learning curves (noisy,
//! saturating, deceptive, slow-starting) and [`scheduler_bench`] runs the real
//! [`Study`](atune_core::study::Study) loop over them under a given scheduler,
//! recording *which* trials were pruned, at what step, and with what value. The
//! `scheduler_oracle` integration test turns those records into the assertions
//! that define the scheduler oracle's acceptance criteria.
//!
//! # The PBT oracle
//!
//! A fourth surface guards [`Pbt`](atune_core::scheduler::Pbt), the first
//! fork-capable scheduler. Where the scheduler oracle asks "does the pruner stop
//! the right trials", the PBT oracle asks "does population-based training
//! **discover a hyperparameter schedule** a fixed hyperparameter cannot reach".
//! [`pbt_bench`] builds a deliberately
//! nonstationary problem — the best learning rate changes over training — and
//! drives the real [`Study`](atune_core::study::Study) loop with the real `Pbt`
//! scheduler, so the [`Fork`](atune_core::scheduler::Decision::Fork) path, the
//! checkpoint-reference hand-off and the recorded lineage are exercised
//! end-to-end. The `pbt_oracle` integration test asserts that PBT beats the best
//! fixed hyperparameter and random search at a matched budget, and that the
//! winning lineage carries the discovered schedule.
//!
//! # The DEHB oracle
//!
//! A fifth surface guards [`Dehb`](atune_core::sampler::Dehb), the first
//! **multi-fidelity** sampler. Its claim is different in kind from every earlier
//! one: not "a better point per trial" but "a better point per *resource unit*",
//! earned by evaluating most configurations cheaply and paying the full budget
//! only for survivors. So [`dehb_bench`]
//! builds a problem with a genuinely correlated-but-imperfect cheap proxy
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
//! specialist. Beating random search on a smooth bowl is table stakes — TPE has
//! done that since — so [`cmaes_bench`] asks the question CMA-ES exists to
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
//! records the honest comparisons (including the ones NSGA-II loses).
//!
//! [`Curve`]: crate::problem::Curve

pub mod cmaes_bench;
pub mod crowdless_nsga2;
pub mod dehb_bench;
pub mod harness;
pub mod isotropic_es;
pub mod kurobako;
pub mod nsga2_bench;
pub mod pbt_bench;
pub mod problem;
pub mod sampler;
pub mod scheduler_bench;
pub mod synthetic;

pub use cmaes_bench::{
    CONDITION, Landscape, RunReport, Searcher, rayleigh, run as run_landscape, run_cmaes,
};
pub use crowdless_nsga2::CrowdlessNsga2;
pub use dehb_bench::{
    DeKnobs, MfReport, MultiFidelity, run_dehb, run_full_fidelity, run_on_ladder,
};
pub use harness::optimize;
pub use isotropic_es::IsotropicEs;
pub use nsga2_bench::{
    MoProblem, MoReport, MoSearcher, POPULATION, run as run_multi_objective,
    run_with_population as run_multi_objective_with_population,
};
pub use pbt_bench::{Member, PbtReport, ScheduleProblem, random_search_best, run_pbt, tuned_pbt};
pub use problem::{Curve, Problem};
pub use sampler::SamplerKind;
pub use scheduler_bench::{BenchReport, TrialOutcome, run as run_scheduler};
pub use synthetic::{LabeledCurve, LearningCurve};
