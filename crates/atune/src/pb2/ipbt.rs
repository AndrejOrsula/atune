//! Iterated population-based training (IPBT), a storage-free synchronous
//! controller following Chebykin et al., arXiv 2511.09190 and
//! `AwesomeLemon/IPBT` revision `827b7c7`.
//!
//! # Algorithm and host protocol
//!
//! [`Ipbt::round`] lists fixed slots to evaluate (before training when
//! `evaluate_start`), then train for `step` with [`Ipbt::params`]. Submit each
//! start through [`Ipbt::report_start`] and each final through [`Ipbt::report`].
//! [`Ipbt::decide`] requires all reports and returns ordered host actions:
//! archive checkpoints, copy learner state, reinitialize weights, retire slots.
//! Apply every action in order, then install the controller's parameters.
//! The host supplies fresh weights for `Reinit`: `w = shrink*w + perturb*w_fresh`.
//! Initial slots already need fresh weights; construction returns no actions.
//! Snapshots contain controller state, never weights or archived checkpoints.
//! `decide` advances that state before returning its actions, so snapshot
//! before `decide` or after applying every returned action, never between.
//!
//! Initially and after a restart, N*M members train; only the best N survive.
//! The campaign clock charges M*step for these rounds, otherwise step. Quarter
//! quantiles copy top members into bottom members, then explore with a noisy
//! time-varying GP over parameters and starting reward. Consecutive failed
//! smoothed-improvement tests (or the slow test) restart: archive the best,
//! copy top weights into other slots, double the interval, replace all
//! parameters (half random, half restart-level BO), and reinitialize half the
//! oversampled weights from scratch, the rest with (0.2, 0.1). Restart BO learns
//! each initial survivor's best descendant improvement per restart duration.
//! [`Ipbt::best`] compares latest live fitness with archived restart winners.
//!
//! Pinned reference (`AwesomeLemon/IPBT` at `827b7c7`):
//! `algo/base.py:78-102`; `algo/ipbt.py:162-186` (interval), `189-260` (restart BO),
//! `400-410` (end rows), `556-611` (survivors and clock), `632-701` (stagnation
//! and end guard), `735-772` (exploit), `797-896` (data), `897-942` (trust
//! region), `941-1036` (restart), `1038-1072` (best), `1073-1245`
//! (normalization and fantasies); `algo/bgpbt_utils.py:37-43` (copula),
//! `118-198,288-433` (search), `1113-1124` (trust defaults);
//! `algo/ipbt_utils.py:89-150` (improvement GP); `config/algo/ipbt.yaml:1-14`
//! (defaults). Paths in these citations are relative to that reference root.
//!
//! # Paper versus pinned code
//!
//! - Paper section 3.2 describes smoothed patience; code counts consecutive
//!   failed GP rounds, resetting on success, and forces patience on slow progress.
//! - The paper omits trust regions and end-budget restart suppression. End rows
//!   are always labelled `bo`, so every round with data succeeds: trust length
//!   grows 0.4, 0.6, 0.9, 1.0 every three successful rounds. Preserve this rule.
//!   Exclude the unreachable minimum-length restart: it calls `_restart`
//!   without `if_restarting`, permanently appending N members (`ipbt.py:1025-1036`).
//! - The paper omits lambda; the code uses 0.25 for both quantiles.
//! - Algorithm 3 randomizes half of N; code randomizes half of N*M (8 of 16).
//! - Appendix H's replay matched classification but lost Humanoid IQM
//!   (9272 to 6939). Deliver checkpoints; measure schedule replay independently.
//!
//! # Port differences
//!
//! The improvement GP is exact Matérn-5/2 with a generalized-least-squares
//! constant mean. Maximum marginal likelihood selects lengthscale from
//! [0.05, 0.1, 0.2, 0.4, 0.8], signal from [0.5, 1, 2], noise from
//! [1e-6, 0.01, 0.1], instead of the variational GP's 50 cosine Adam steps
//! at lr 0.2. A flat series fails explicitly (the reference divides by zero).
//!
//! Proposals reuse [`TvGp::try_new_with_noise`](crate::pb2::TvGp::try_new_with_noise): isotropic median Matérn lengthscale,
//! unit signal, epsilon grid [0, 0.1, 0.2, 0.3, 0.4, 0.5] and noise grid
//! [1e-6, 1e-3, 1e-2, 0.1, 0.3, 1], rather than
//! 200 Adam steps with ARD lengthscales [0.01, 0.5], signal [0.5, 5], noise
//! [1e-6, 0.1], epsilon [0, 1). Kriging-believer posterior means are appended
//! in the fitted standardized frame and refit with the same hyperparameters.
//! LCB uses observation noise: maximize `-mean + 3*sqrt(latent_var + noise)`.
//! Three multiplicative U(0.8,1.2) starts are clipped to the isotropic trust
//! box and compared directly; omit 40 Adam steps at lr 3e-4 (about 0.012
//! maximum movement per axis). Starting reward stays fixed during search.
//!
//! Numeric axes use atune's unit mapping and decoding (log axes and stepped
//! grids included). Linear integer inputs use upper+1 and half-cell encoding;
//! decoding undoes it before atune's integer rounding. Log integers retain
//! atune's log mapping. Stable ascending ties use slot index, whereas numpy's
//! argsort is unstable. Python's ties-to-even counts and zero-count top-slice
//! behaviour (all members) are retained. Randomness
//! is only `ChaCha8` from `seed_for(seed, round, Stream::Scheduler)`, drawn in
//! fixed slot order, instead of numpy; no bitwise numpy agreement is claimed.
//! Invalid/infeasible reports rank below every valid one, never donate or
//! archive, and add no GP row. Numerically unfit models fall back to uniform
//! proposals. Budget guards cap oversampled cost and consume a fractional
//! terminal remainder when floor-halving would yield zero; the default
//! integer-budget schedule is unchanged. Fixed slot identities replace the
//! reference's compacted survivor indices. Archive IDs name the completed
//! restart (initial generation 0). Trial-level adaptation waits for fixed slots.
//!
//! ```
//! use atune::pb2::{Feasibility, Ipbt};
//! use atune::{Distribution, ParamSpec, SpaceSchema};
//! let space = SpaceSchema::try_new([ParamSpec::try_new("lr", Distribution::try_new_with_log_float(1e-5, 1e-2)?)?])?;
//! let mut controller = Ipbt::builder(space, 8, 10.0, 1.0).seed(7).build()?;
//! while let Some(round) = controller.round() {
//!     for slot in round.slots {
//!         if round.evaluate_start { controller.report_start(slot, 0.0)?; }
//!         // Host trains its learner for round.step using controller.params(slot).
//!         controller.report(slot, controller.clock() + round.step, Feasibility::Feasible)?;
//!     }
//!     for action in controller.decide()? { let _ = action; /* apply to learners */ }
//! }
//! assert!(controller.best().is_some());
//! # Ok::<(), atune::Error>(())
//! ```

mod controller;
mod proposal;

pub use controller::{Action, Best, Ipbt, IpbtBuilder, Round};
