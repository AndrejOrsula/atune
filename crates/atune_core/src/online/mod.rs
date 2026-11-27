//! Online tuning adapts hyperparameters during a training run.
//!
//! The ask/tell [`Study`](crate::study::Study) loop tunes across runs. An
//! [`OnlineTuner`] updates choices within one run from the reward observed each
//! round. Its [`suggest`](OnlineTuner::suggest) and
//! [`observe`](OnlineTuner::observe) methods run in `O(clusters)` time and do
//! not allocate, so callers can use them in time-sensitive loops.
//!
//! ```
//! use atune_core::online::{Mabc, OnlineTuner};
//!
//! let mut tuner = OnlineTuner::builder()
//!     .cluster("lr", &[1e-4, 3e-4, 1e-3])
//!     .cluster("ent_coef", &[0.0, 0.01, 0.02])
//!     .policy(Mabc::new_with_ucb(32)) // ULTHO-style clustered UCB, window = 32
//!     .build()?;
//!
//! for _round in 0..3 {
//!     let (lr, ent) = {
//!         let hp = tuner.suggest(); // zero-alloc, O(clusters)
//!         (hp.get("lr").unwrap(), hp.get("ent_coef").unwrap())
//!     };
//!     // ...train one round with `lr` / `ent`, producing a return...
//!     let round_return = 1.0 - (lr - 3e-4).abs() - ent; // stand-in
//!     tuner.observe(round_return); // sliding-window credit
//! }
//! # Ok::<(), atune_core::Error>(())
//! ```
//!
//! <a id="the-two-policies"></a>
//!
//! # Policies
//!
//! - [`Mabc`] is a clustered sliding-window UCB bandit over discrete candidate
//!   values. Its UCB rule is checked against calculated expected values.
//! - [`PbtLite`] perturbs continuous knobs periodically by multiplying them by
//!   `×up` or `×down`. It uses neither forking nor an RNG.
//!
//! # Determinism and portability
//!
//! The built-in policies are deterministic. The callback seam receives a
//! pinned per-round [`rand_chacha::ChaCha8Rng`] derived from the configured
//! seed, so callback randomness replays from the seed and round ordinal (the
//! [determinism contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! This module is in `atune_core`, which supports the crate's WebAssembly
//! target. The hot path does not use `faer`, `std::time`, threads, or dynamic
//! allocation.
//!
//! # Still a replayable study
//!
//! Call [`snapshot`](OnlineTuner::snapshot) at interval boundaries, as reported
//! by [`is_flush_boundary`](OnlineTuner::is_flush_boundary), and persist the
//! resulting [`crate::storage::StateBlob`]. A later call to
//! [`restore`](OnlineTuner::restore) resumes the online run.
//!
//! # The callback seam
//!
//! [`drive_round`](OnlineTuner::drive_round) supplies the suggested [`Choice`]
//! and a deterministic round-specific [`rand_chacha::ChaCha8Rng`] to a
//! callback, then observes the callback's return value. Callers provide the
//! round-level work. The ablation is in `atune_bench` (`online_oracle`).
// The in-loop policy is evaluated independently of the study objective;
// numerical validation is described in
// `docs/project/contributing.md#numerical-validation`.

mod bandit;
mod pbt;
mod policy;
mod tuner;

use policy::ROUND_CALLBACK_STREAM;
pub(crate) use policy::direction_sign;
pub use policy::{
    DEFAULT_EXPLORATION, DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, DEFAULT_WINDOW, MAX_WINDOW,
    Mabc, ONLINE_BLOB_KIND, ONLINE_BLOB_VERSION, PbtLite, Policy,
};
pub use tuner::{Choice, OnlineTuner, OnlineTunerBuilder};

#[cfg(test)]
mod tests;
