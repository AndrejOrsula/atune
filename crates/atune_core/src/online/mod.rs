//! In-loop online tuning — a real-time hyperparameter tuner that lives
//! *inside* one training run.
//!
//! This is the headline RL feature only a native tuner can offer: the ask/tell
//! [`Study`](crate::study::Study) loop tunes *across* runs, but an
//! [`OnlineTuner`] adapts hyperparameters *during* a single run, from the reward
//! signal it is fed each round. Its decision cost is bounded and tiny — the
//! [`suggest`](OnlineTuner::suggest)/[`observe`](OnlineTuner::observe) hot path is
//! `O(clusters)`, **allocation-free** and CPU-pure (no linalg, no GPU) — so
//! it is safe to call on oniro's real-time side (async SAC at 500 Hz with hard
//! deadlines).
//!
//! ```
//! use atune_core::online::{Mabc, OnlineTuner};
//!
//! let mut tuner = OnlineTuner::builder()
//!     .cluster("lr", &[1e-4, 3e-4, 1e-3])
//!     .cluster("ent_coef", &[0.0, 0.01, 0.02])
//!     .policy(Mabc::ucb(32)) // ULTHO-style clustered UCB, window = 32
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
//! # The two policies
//!
//! - [`Mabc`] — the ULTHO-style clustered sliding-window UCB bandit over discrete
//!   candidate values per cluster. The primary policy; the exact UCB rule is
//!   pinned and golden-tested.
//! - [`PbtLite`] — a deterministic scalar-perturbation policy for *continuous*
//!   knobs: periodic `×up`/`×down` explore steps, no forking, no RNG.
//!
//! # Determinism and portability
//!
//! The built-in policies are deterministic by construction. The callback seam
//! also receives a pinned per-round [`ChaCha8Rng`] derived from the configured
//! seed, so callback randomness replays from the seed and round ordinal (the
//! [determinism contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! The module is `atune_core`, so it inherits the wasm floor and the ground
//! rules: no `faer`, no `std::time`, no threads, and no allocation on the hot
//! path.
//!
//! # Still a replayable study
//!
//! The hot path touches no storage, but the tuner can be snapshotted into a
//! [`StateBlob`] at interval boundaries — never on the
//! hot path — so an online run remains a replayable, resumable study
//! ([`snapshot`](OnlineTuner::snapshot)/[`restore`](OnlineTuner::restore),
//! [`is_flush_boundary`](OnlineTuner::is_flush_boundary)).
//!
//! # The callback seam
//!
//! [`drive_round`](OnlineTuner::drive_round) provides a consumer-agnostic
//! per-round callback shape: it supplies the suggested [`Choice`], passes a
//! deterministic round-specific [`ChaCha8Rng`], and observes the return value
//! produced by the callback. Callers can use it to run any round-level work;
//! it does not define a consumer integration. The honest ablation lives in
//! `atune_bench` (`online_oracle`).
// Design provenance:
// the golden discipline — `docs/project/contributing.md#numerical-validation`.

mod bandit;
mod pbt;

use crate::error::{Error, Result};
use crate::seed::{Stream, rng_from_seed, seed_for};
use crate::storage::StateBlob;
use crate::study::Direction;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// The default sliding window for [`Mabc::ucb`], in rounds.
pub const DEFAULT_WINDOW: u32 = 32;

/// The default UCB exploration constant `c` (the classic UCB1 value `√2`).
pub const DEFAULT_EXPLORATION: f64 = std::f64::consts::SQRT_2;

/// The largest [`Mabc`] window accepted — bounds the ring-buffer allocation so
/// a user-supplied window can never size an unbounded allocation.
pub const MAX_WINDOW: u32 = 1 << 20;

/// The default PBT-lite *explore up* factor.
pub const DEFAULT_PERTURB_UP: f64 = 1.2;

/// The default PBT-lite *explore down* factor.
pub const DEFAULT_PERTURB_DOWN: f64 = 0.8;

/// The `kind` tag of the persisted [`OnlineTuner`] snapshot ([`StateBlob`]).
pub const ONLINE_BLOB_KIND: &str = "atune.online";

/// The schema version of the [`ONLINE_BLOB_KIND`] payload.
pub const ONLINE_BLOB_VERSION: u32 = 1;

/// Stable namespace for randomness supplied to an online round callback.
///
/// This `Stream::Custom` tag belongs to the Oniro online-RNG contract; do not reuse it for a
/// different consumer.
const ROUND_CALLBACK_STREAM: u32 = 0x5843_0801;

/// The direction sign applied to a raw return before it enters the bandit: `+1`
/// to maximize, `−1` to minimize (so the bandit is a pure `argmax`).
pub(crate) const fn direction_sign(direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => 1.0,
        Direction::Minimize => -1.0,
    }
}

/// The ULTHO-style clustered UCB policy: a sliding-window UCB1 bandit over
/// each cluster's discrete candidate values.
///
/// Build one with [`Mabc::ucb`] and hand it to
/// [`OnlineTunerBuilder::policy`]. The exact selection rule is pinned by the
/// module's exact golden.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mabc {
    window: u32,
    exploration: f64,
}

impl Mabc {
    /// A clustered UCB policy with the given sliding-window length (rounds) and
    /// the default exploration constant ([`DEFAULT_EXPLORATION`]).
    #[must_use]
    pub const fn ucb(window: u32) -> Self {
        Self {
            window,
            exploration: DEFAULT_EXPLORATION,
        }
    }

    /// A clustered UCB policy with the default window ([`DEFAULT_WINDOW`]).
    #[must_use]
    pub const fn ucb_default() -> Self {
        Self::ucb(DEFAULT_WINDOW)
    }

    /// Overrides the UCB exploration constant `c` (default [`DEFAULT_EXPLORATION`]).
    ///
    /// Larger explores more; `0` is pure exploitation of the windowed means.
    #[must_use]
    pub const fn exploration(mut self, c: f64) -> Self {
        self.exploration = c;
        self
    }
}

/// The deterministic PBT-lite scalar-perturbation policy for continuous
/// knobs.
///
/// Build one with [`PbtLite::new`] and hand it to
/// [`OnlineTunerBuilder::policy`]. Each cluster's declared values define the
/// knob's feasible range and starting point; the perturbation is deterministic
/// (no RNG).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbtLite {
    period: u32,
    up: f64,
    down: f64,
}

impl PbtLite {
    /// A PBT-lite policy that perturbs every `period` rounds, with the default
    /// `×up`/`×down` factors ([`DEFAULT_PERTURB_UP`]/[`DEFAULT_PERTURB_DOWN`]).
    #[must_use]
    pub const fn new(period: u32) -> Self {
        Self {
            period,
            up: DEFAULT_PERTURB_UP,
            down: DEFAULT_PERTURB_DOWN,
        }
    }

    /// Overrides the multiplicative perturbation factors (`down < 1 < up` is the
    /// usual shape, but any positive factors are accepted).
    #[must_use]
    pub const fn factors(mut self, down: f64, up: f64) -> Self {
        self.down = down;
        self.up = up;
        self
    }
}

/// Which in-loop policy an [`OnlineTuner`] runs. Constructed from a [`Mabc`] or a
/// [`PbtLite`] via [`OnlineTunerBuilder::policy`] (both `impl Into<Policy>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Policy {
    /// The clustered sliding-window UCB bandit.
    Mabc(Mabc),
    /// The deterministic scalar-perturbation policy.
    PbtLite(PbtLite),
}

impl From<Mabc> for Policy {
    fn from(value: Mabc) -> Self {
        Self::Mabc(value)
    }
}

impl From<PbtLite> for Policy {
    fn from(value: PbtLite) -> Self {
        Self::PbtLite(value)
    }
}

/// The engine behind an [`OnlineTuner`]: the concrete per-cluster state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Engine {
    Mabc(bandit::MabcEngine),
    PbtLite(pbt::PbtEngine),
}

impl Engine {
    fn select(&mut self, out: &mut [f64]) {
        match self {
            Self::Mabc(engine) => engine.select(out),
            Self::PbtLite(engine) => engine.select(out),
        }
    }

    fn observe(&mut self, direction: Direction, reward: f64) {
        match self {
            Self::Mabc(engine) => engine.observe(direction, reward),
            Self::PbtLite(engine) => engine.observe(direction, reward),
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Mabc(a), Self::Mabc(b)) => a.same_shape(b),
            (Self::PbtLite(a), Self::PbtLite(b)) => a.same_shape(b),
            _ => false,
        }
    }

    #[cfg(test)]
    fn buffer_fingerprint(&self, out: &mut Vec<(usize, usize)>) {
        match self {
            Self::Mabc(engine) => engine.buffer_fingerprint(out),
            Self::PbtLite(engine) => engine.buffer_fingerprint(out),
        }
    }
}

/// The set of hyperparameter choices [`OnlineTuner::suggest`] produced this
/// round — one value per cluster, borrowed from the tuner (no allocation).
///
/// Read a value by cluster name with [`get`](Choice::get) or by declaration
/// index with [`value_at`](Choice::value_at). The borrow is released as soon as
/// the choices are copied out, which is why the loop pattern extracts the `f64`s
/// it needs before calling [`observe`](OnlineTuner::observe).
#[derive(Debug, Clone, Copy)]
pub struct Choice<'a> {
    names: &'a [String],
    values: &'a [f64],
}

impl<'a> Choice<'a> {
    /// The chosen value of the cluster at declaration `index`, if it exists.
    #[must_use]
    pub fn value_at(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }

    /// The chosen value of the cluster named `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f64> {
        let index = self.names.iter().position(|declared| declared == name)?;
        self.values.get(index).copied()
    }

    /// The number of clusters (choices).
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` if there are no clusters (never, for a built tuner).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Iterates `(cluster name, chosen value)` in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, f64)> + '_ {
        self.into_iter()
    }
}

impl<'a> IntoIterator for &Choice<'a> {
    type Item = (&'a str, f64);
    type IntoIter = core::iter::Zip<
        core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>,
        core::iter::Copied<core::slice::Iter<'a, f64>>,
    >;

    /// Iterates `(cluster name, chosen value)` in declaration order, as
    /// [`Choice::iter`].
    fn into_iter(self) -> Self::IntoIter {
        let names: fn(&'a String) -> &'a str = String::as_str;
        self.names
            .iter()
            .map(names)
            .zip(self.values.iter().copied())
    }
}

/// A real-time, in-loop hyperparameter tuner.
///
/// Construct one with [`OnlineTuner::builder`]; drive it with
/// [`suggest`](OnlineTuner::suggest)/[`observe`](OnlineTuner::observe) once per
/// training round (or the combined [`drive_round`](OnlineTuner::drive_round)).
/// See the [module documentation](self) for the full contract.
#[derive(Debug)]
pub struct OnlineTuner {
    names: Vec<String>,
    engine: Engine,
    direction: Direction,
    /// Preallocated at [`build`](OnlineTunerBuilder::build); rewritten in place by
    /// every [`suggest`](OnlineTuner::suggest), so the hot path never allocates.
    choice_values: Vec<f64>,
    rounds: u64,
    seed: u64,
    flush_interval: Option<u64>,
}

impl OnlineTuner {
    /// Starts building a tuner. The default direction is
    /// [`Direction::Maximize`] and the default policy is the clustered UCB bandit
    /// with the default window ([`Mabc::ucb_default`]).
    #[must_use]
    pub fn builder() -> OnlineTunerBuilder {
        OnlineTunerBuilder {
            names: Vec::new(),
            values: Vec::new(),
            policy: None,
            direction: Direction::Maximize,
            seed: 0,
            flush_interval: None,
        }
    }

    /// The hyperparameter choices for the coming round, one per cluster.
    ///
    /// `O(clusters × arms)` (arms is a small constant) and **allocation-free**:
    /// it rewrites the preallocated choice buffer in place and returns a borrowed
    /// [`Choice`]. Call it once per round, before [`observe`](OnlineTuner::observe).
    pub fn suggest(&mut self) -> Choice<'_> {
        self.engine.select(&mut self.choice_values);
        Choice {
            names: &self.names,
            values: &self.choice_values,
        }
    }

    /// Credits `round_return` to the arms/knobs the last
    /// [`suggest`](OnlineTuner::suggest) chose, sliding the policy forward one
    /// round. `O(clusters)` and **allocation-free** (a cluster whose reward sum
    /// stops being finite is rebuilt from its window instead).
    ///
    /// Direction is honoured here: under [`Direction::Minimize`] a smaller return
    /// is better. Call once per round, after `suggest`.
    pub fn observe(&mut self, round_return: f64) {
        self.engine.observe(self.direction, round_return);
        self.rounds = self.rounds.saturating_add(1);
    }

    /// The deterministic RNG of the round about to run — the stream
    /// [`drive_round`](OnlineTuner::drive_round) hands its callback — for a
    /// caller that pairs [`suggest`](OnlineTuner::suggest) and
    /// [`observe`](OnlineTuner::observe) by hand. A pure function of the seed
    /// and the number of rounds observed so far; allocation-free.
    #[must_use]
    pub fn round_rng(&self) -> ChaCha8Rng {
        rng_from_seed(seed_for(
            self.seed,
            self.rounds,
            Stream::Custom(ROUND_CALLBACK_STREAM),
        ))
    }

    /// Runs one round through the tuner: suggest, evaluate, observe.
    ///
    /// The oniro-free shape of the per-round callback seam: `run` receives the
    /// round's [`Choice`] and a deterministic, round-specific [`ChaCha8Rng`],
    /// then returns the round's return, which is observed. The RNG is derived
    /// from this tuner's seed and current round ordinal. It is recreated for
    /// each round, so snapshot/restore reproduces callback draws exactly.
    pub fn drive_round<F>(&mut self, run: F)
    where
        F: FnOnce(&Choice<'_>, &mut ChaCha8Rng) -> f64,
    {
        let round_return = {
            let mut rng = self.round_rng();
            let choice = self.suggest();
            run(&choice, &mut rng)
        };
        self.observe(round_return);
    }

    /// The number of rounds observed so far.
    #[must_use]
    pub const fn rounds(&self) -> u64 {
        self.rounds
    }

    /// The number of clusters this tuner manages.
    #[must_use]
    pub fn clusters(&self) -> usize {
        self.names.len()
    }

    /// The optimization direction.
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.direction
    }

    /// `true` when the round just observed lands on a flush interval boundary —
    /// the caller's cue to [`snapshot`](OnlineTuner::snapshot) the tuner into a
    /// journal (off the hot path). Always `false` if no interval was configured
    /// with [`OnlineTunerBuilder::flush_every`].
    #[must_use]
    pub fn is_flush_boundary(&self) -> bool {
        self.flush_interval.is_some_and(|interval| {
            interval != 0 && self.rounds != 0 && self.rounds.is_multiple_of(interval)
        })
    }

    /// Serializes the full tuner state into a versioned [`StateBlob`].
    ///
    /// This allocates (it builds JSON) and is meant to be called at interval
    /// boundaries — [`is_flush_boundary`](OnlineTuner::is_flush_boundary) — never
    /// on the hot path. A caller persists the blob through any
    /// [`Storage::put_state`](crate::storage::Storage::put_state) to make the
    /// online run a replayable, resumable study.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the state holds a non-finite float, naming its
    /// location as a JSON Pointer. That is the case while a non-finite return,
    /// or a reward sum that overflowed, is still part of the state: in a
    /// [`Mabc`] arm's windowed sum (`/engine/Mabc/clusters/…/win_sum`) until its
    /// round leaves the window, or in a [`PbtLite`] period's sum or mean
    /// (`/engine/PbtLite/period_sum`, `/engine/PbtLite/prev_mean`) until the
    /// next period closes. Once it has aged out, a snapshot succeeds again.
    pub fn snapshot(&self) -> Result<StateBlob> {
        let state = OnlineState {
            direction: self.direction,
            rounds: self.rounds,
            seed: self.seed,
            flush_interval: self.flush_interval,
            names: self.names.clone(),
            engine: self.engine.clone(),
        };
        StateBlob::encode(ONLINE_BLOB_KIND, ONLINE_BLOB_VERSION, &state)
    }

    /// Restores tuner state from a [`snapshot`](OnlineTuner::snapshot) blob.
    ///
    /// The snapshot must describe the *same shape* — same cluster names, same
    /// policy, same window or period and, for [`Mabc`], the same candidate
    /// values — as this tuner, or the restore is refused rather than silently
    /// loading mismatched state. A refused restore leaves the tuner unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the blob is not an [`ONLINE_BLOB_KIND`]
    /// payload of [`ONLINE_BLOB_VERSION`]. [`Error::Storage`] if it cannot be
    /// decoded or does not match this tuner's shape.
    pub fn restore(&mut self, blob: &StateBlob) -> Result<()> {
        blob.ensure_schema(ONLINE_BLOB_KIND, ONLINE_BLOB_VERSION, "online snapshot")?;
        let state: OnlineState = blob.decode()?;
        if state.names != self.names {
            return Err(Error::Storage(
                "online snapshot: cluster names do not match this tuner".into(),
            ));
        }
        if !self.engine.same_shape(&state.engine) {
            return Err(Error::Storage(
                "online snapshot: policy, window or candidate values do not match this tuner"
                    .into(),
            ));
        }
        self.direction = state.direction;
        self.rounds = state.rounds;
        self.seed = state.seed;
        self.flush_interval = state.flush_interval;
        self.engine = state.engine;
        Ok(())
    }

    /// The address+capacity of every internal heap buffer — a test uses it to
    /// prove the hot path reallocated nothing.
    #[cfg(test)]
    fn buffer_fingerprint(&self) -> Vec<(usize, usize)> {
        let mut out = vec![(
            self.choice_values.as_ptr().addr(),
            self.choice_values.capacity(),
        )];
        self.engine.buffer_fingerprint(&mut out);
        out
    }
}

/// The serialized form of an [`OnlineTuner`] (the [`StateBlob`] payload).
#[derive(Debug, Serialize, Deserialize)]
struct OnlineState {
    direction: Direction,
    rounds: u64,
    #[serde(default)]
    seed: u64,
    flush_interval: Option<u64>,
    names: Vec<String>,
    engine: Engine,
}

/// A builder for an [`OnlineTuner`].
#[derive(Debug, Clone)]
pub struct OnlineTunerBuilder {
    names: Vec<String>,
    values: Vec<Vec<f64>>,
    policy: Option<Policy>,
    direction: Direction,
    seed: u64,
    flush_interval: Option<u64>,
}

impl OnlineTunerBuilder {
    /// Declares a cluster: a named hyperparameter with its candidate `values`.
    ///
    /// For the [`Mabc`] policy the values are the discrete UCB arms; for
    /// [`PbtLite`] they define the knob's feasible range (min/max) and its
    /// starting point (the first value).
    #[must_use]
    pub fn cluster(mut self, name: impl Into<String>, values: &[f64]) -> Self {
        self.names.push(name.into());
        self.values.push(values.to_vec());
        self
    }

    /// Sets the in-loop policy ([`Mabc`] or [`PbtLite`]).
    #[must_use]
    pub fn policy(mut self, policy: impl Into<Policy>) -> Self {
        self.policy = Some(policy.into());
        self
    }

    /// Sets the optimization direction (default [`Direction::Maximize`]).
    #[must_use]
    pub const fn direction(mut self, direction: Direction) -> Self {
        self.direction = direction;
        self
    }

    /// Sets the base seed used to derive the callback RNG for each round.
    /// Defaults to `0`. The same seed and round ordinal always produce the same
    /// [`ChaCha8Rng`], independently of earlier callback draw counts.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Records a flush interval, in rounds, surfaced through
    /// [`OnlineTuner::is_flush_boundary`] — the cue to snapshot the tuner to a
    /// journal off the hot path. Optional; the hot path is identical either way.
    #[must_use]
    pub const fn flush_every(mut self, interval: u64) -> Self {
        self.flush_interval = Some(interval);
        self
    }

    /// Validates and builds the [`OnlineTuner`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there are no
    /// clusters, a cluster name is duplicated, a cluster has no values or a
    /// non-finite one, the [`Mabc`] window is `0` or above [`MAX_WINDOW`], the
    /// [`PbtLite`] period is `0`, or a perturbation factor is not finite and
    /// positive.
    pub fn build(self) -> Result<OnlineTuner> {
        if self.names.is_empty() {
            return Err(Error::InvalidSpace(
                "online tuner needs at least one cluster".into(),
            ));
        }
        for (index, name) in self.names.iter().enumerate() {
            if self.names[..index].contains(name) {
                return Err(Error::InvalidSpace(format!(
                    "online tuner: duplicate cluster name `{name}`"
                )));
            }
        }
        for (name, values) in self.names.iter().zip(&self.values) {
            if values.is_empty() {
                return Err(Error::InvalidSpace(format!(
                    "online tuner: cluster `{name}` needs at least one value"
                )));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidSpace(format!(
                    "online tuner: cluster `{name}` has a non-finite value"
                )));
            }
        }

        let policy = self
            .policy
            .unwrap_or_else(|| Policy::Mabc(Mabc::ucb_default()));
        let engine = match policy {
            Policy::Mabc(mabc) => {
                if mabc.window == 0 || mabc.window > MAX_WINDOW {
                    return Err(Error::InvalidSpace(format!(
                        "online tuner: Mabc window must be in 1..={MAX_WINDOW}, got {}",
                        mabc.window
                    )));
                }
                if !mabc.exploration.is_finite() || mabc.exploration < 0.0 {
                    return Err(Error::InvalidSpace(
                        "online tuner: Mabc exploration constant must be finite and non-negative"
                            .into(),
                    ));
                }
                Engine::Mabc(bandit::MabcEngine::new(
                    &self.values,
                    mabc.window,
                    mabc.exploration,
                ))
            }
            Policy::PbtLite(pbt) => {
                if pbt.period == 0 {
                    return Err(Error::InvalidSpace(
                        "online tuner: PbtLite period must be at least 1".into(),
                    ));
                }
                if !pbt.up.is_finite() || pbt.up <= 0.0 || !pbt.down.is_finite() || pbt.down <= 0.0
                {
                    return Err(Error::InvalidSpace(
                        "online tuner: PbtLite factors must be finite and positive".into(),
                    ));
                }
                // Multiplicative perturbation (`knob *= factor`) is a no-op at
                // zero: a knob seeded at exactly 0.0 (the first value) stays 0.0
                // forever and tunes nothing. The natural ascending ordering of
                // an entropy/weight-decay/noise knob (`[0.0, …]`) hits this, so
                // reject it loudly rather than shipping a silently dead knob. A
                // non-zero start on a range that *includes* 0 is fine (it drifts
                // within one sign); a range that must START at 0 belongs to the
                // `Mabc` policy (discrete arms).
                for (name, values) in self.names.iter().zip(&self.values) {
                    if values.first().copied() == Some(0.0) {
                        return Err(Error::InvalidSpace(format!(
                            "online tuner: PbtLite cluster `{name}` starts at exactly 0.0; \
                             multiplicative perturbation cannot move a zero knob, so it would be \
                             frozen — start at a non-zero value (order the values so a non-zero \
                             one is first), or use the `Mabc` policy for a range that includes 0"
                        )));
                    }
                }
                Engine::PbtLite(pbt::PbtEngine::new(
                    &self.values,
                    pbt.period,
                    pbt.up,
                    pbt.down,
                ))
            }
        };

        let choice_values = vec![0.0; self.names.len()];
        Ok(OnlineTuner {
            names: self.names,
            engine,
            direction: self.direction,
            choice_values,
            rounds: 0,
            seed: self.seed,
            flush_interval: self.flush_interval,
        })
    }
}

#[cfg(test)]
mod tests;
