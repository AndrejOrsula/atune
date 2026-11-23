use super::bandit::MabcEngine;
use super::pbt::PbtEngine;
use super::{
    MAX_WINDOW, Mabc, ONLINE_BLOB_KIND, ONLINE_BLOB_VERSION, Policy, ROUND_CALLBACK_STREAM,
};
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::seed;
use crate::seed::Stream;
use crate::storage::StateBlob;
use core::iter::{Copied, Zip};
use core::{iter, slice};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// The engine behind an [`OnlineTuner`]: the concrete per-cluster state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) enum Engine {
    Mabc(MabcEngine),
    PbtLite(PbtEngine),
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

    fn validate_restored_state(&self) -> Result<()> {
        match self {
            Self::Mabc(engine) => engine.validate_restored_state(),
            Self::PbtLite(engine) => engine.validate_restored_state(),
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
pub struct Choice<'choices> {
    pub(super) names: &'choices [String],
    values: &'choices [f64],
}

impl<'choices> Choice<'choices> {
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
    pub fn iter(&self) -> impl Iterator<Item = (&'choices str, f64)> + '_ {
        self.into_iter()
    }
}

impl<'choices> IntoIterator for &Choice<'choices> {
    type Item = (&'choices str, f64);
    type IntoIter = Zip<
        iter::Map<slice::Iter<'choices, String>, fn(&'choices String) -> &'choices str>,
        Copied<slice::Iter<'choices, f64>>,
    >;

    /// Iterates `(cluster name, chosen value)` in declaration order, as
    /// [`Choice::iter`].
    fn into_iter(self) -> Self::IntoIter {
        let names: fn(&'choices String) -> &'choices str = String::as_str;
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
/// See the [module documentation](crate::online) for the full contract.
#[derive(Debug)]
pub struct OnlineTuner {
    pub(super) names: Vec<String>,
    pub(super) engine: Engine,
    pub(super) direction: Direction,
    /// Preallocated at [`build`](OnlineTunerBuilder::build); rewritten in place by
    /// every [`suggest`](OnlineTuner::suggest), so the hot path never allocates.
    pub(super) choice_values: Vec<f64>,
    pub(super) rounds: u64,
    pub(super) seed: u64,
    pub(super) flush_interval: Option<u64>,
}

impl OnlineTuner {
    /// Starts building a tuner. The default direction is
    /// [`Direction::Maximize`] and the default policy is the clustered UCB bandit
    /// with the default window ([`Mabc::new`]).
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
        seed::rng_from_seed(seed::seed_for(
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
    /// round leaves the window, or in a [`crate::online::PbtLite`] period's sum or mean
    /// (`/engine/PbtLite/period_sum`, `/engine/PbtLite/prev_mean`) until the
    /// next period closes. Once it has aged out, a snapshot succeeds again.
    pub fn snapshot(&self) -> Result<StateBlob> {
        let state = OnlineStateView {
            direction: self.direction,
            rounds: self.rounds,
            seed: self.seed,
            flush_interval: self.flush_interval,
            names: &self.names,
            engine: &self.engine,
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
    /// decoded, does not match this tuner's shape, or contains invalid policy
    /// state.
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
        state.engine.validate_restored_state()?;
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
    pub(super) fn buffer_fingerprint(&self) -> Vec<(usize, usize)> {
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
pub(super) struct OnlineState {
    pub(super) direction: Direction,
    pub(super) rounds: u64,
    #[serde(default)]
    pub(super) seed: u64,
    pub(super) flush_interval: Option<u64>,
    pub(super) names: Vec<String>,
    pub(super) engine: Engine,
}

/// [`OnlineState`] as [`OnlineTuner::snapshot`] encodes it: the same fields in
/// the same order, borrowed so a snapshot does not deep-copy the engine. Both
/// serialize to the same bytes.
#[derive(Debug, Serialize)]
struct OnlineStateView<'state> {
    direction: Direction,
    rounds: u64,
    seed: u64,
    flush_interval: Option<u64>,
    names: &'state [String],
    engine: &'state Engine,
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
    /// [`crate::online::PbtLite`] they define the knob's feasible range (min/max) and its
    /// starting point (the first value).
    #[must_use]
    pub fn cluster(mut self, name: impl Into<String>, values: &[f64]) -> Self {
        self.names.push(name.into());
        self.values.push(values.to_vec());
        self
    }

    /// Sets the in-loop policy ([`Mabc`] or [`crate::online::PbtLite`]).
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
    /// [`crate::online::PbtLite`] period is `0`, or a perturbation factor is not finite and
    /// positive.
    pub fn build(self) -> Result<OnlineTuner> {
        validate_builder_clusters(&self.names, &self.values)?;
        let policy = self.policy.unwrap_or_else(|| Policy::Mabc(Mabc::new()));
        let engine = build_engine(policy, &self.names, &self.values)?;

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

fn validate_builder_clusters(names: &[String], values: &[Vec<f64>]) -> Result<()> {
    if names.is_empty() {
        return Err(Error::InvalidSpace(
            "online tuner needs at least one cluster".into(),
        ));
    }
    validate_unique_cluster_names(names)?;
    validate_cluster_values(names, values)
}

fn validate_unique_cluster_names(names: &[String]) -> Result<()> {
    for (index, name) in names.iter().enumerate() {
        if names[..index].contains(name) {
            return Err(Error::InvalidSpace(format!(
                "online tuner: duplicate cluster name `{name}`"
            )));
        }
    }
    Ok(())
}

fn validate_cluster_values(names: &[String], values: &[Vec<f64>]) -> Result<()> {
    for (name, values) in names.iter().zip(values) {
        if values.is_empty() {
            return Err(Error::InvalidSpace(format!(
                "online tuner: cluster `{name}` needs at least one value"
            )));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidSpace(format!(
                "online tuner: cluster `{name}` has a non-finite value"
            )));
        }
    }
    Ok(())
}

fn build_engine(policy: Policy, names: &[String], values: &[Vec<f64>]) -> Result<Engine> {
    match policy {
        Policy::Mabc(mabc) => build_mabc_engine(mabc, values),
        Policy::PbtLite(pbt) => build_pbt_engine(pbt, names, values),
    }
}

fn build_mabc_engine(mabc: Mabc, values: &[Vec<f64>]) -> Result<Engine> {
    if mabc.window == 0 || mabc.window > MAX_WINDOW {
        return Err(Error::InvalidSpace(format!(
            "online tuner: Mabc window must be in 1..={MAX_WINDOW}, got {}",
            mabc.window
        )));
    }
    if !mabc.exploration.is_finite() || mabc.exploration < 0.0 {
        return Err(Error::InvalidSpace(
            "online tuner: Mabc exploration constant must be finite and non-negative".into(),
        ));
    }
    Ok(Engine::Mabc(MabcEngine::new(
        values,
        mabc.window,
        mabc.exploration,
    )))
}

fn build_pbt_engine(pbt: super::PbtLite, names: &[String], values: &[Vec<f64>]) -> Result<Engine> {
    validate_pbt_policy(pbt)?;
    validate_pbt_starts(names, values)?;
    Ok(Engine::PbtLite(PbtEngine::new(
        values, pbt.period, pbt.up, pbt.down,
    )))
}

fn validate_pbt_policy(pbt: super::PbtLite) -> Result<()> {
    if pbt.period == 0 {
        return Err(Error::InvalidSpace(
            "online tuner: PbtLite period must be at least 1".into(),
        ));
    }
    if !pbt.up.is_finite() || pbt.up <= 0.0 || !pbt.down.is_finite() || pbt.down <= 0.0 {
        return Err(Error::InvalidSpace(
            "online tuner: PbtLite factors must be finite and positive".into(),
        ));
    }
    Ok(())
}

fn validate_pbt_starts(names: &[String], values: &[Vec<f64>]) -> Result<()> {
    // Multiplicative perturbation (`knob *= factor`) is a no-op at
    // zero: a knob seeded at exactly 0.0 (the first value) stays 0.0
    // forever and tunes nothing. The natural ascending ordering of
    // an entropy/weight-decay/noise knob (`[0.0, …]`) hits this, so
    // reject it loudly rather than shipping a silently dead knob. A
    // non-zero start on a range that *includes* 0 is fine (it drifts
    // within one sign); a range that must START at 0 belongs to the
    // `Mabc` policy (discrete arms).
    for (name, values) in names.iter().zip(values) {
        if values.first().copied() == Some(0.0) {
            return Err(Error::InvalidSpace(format!(
                "online tuner: PbtLite cluster `{name}` starts at exactly 0.0; \
                 multiplicative perturbation cannot move a zero knob, so it would be \
                 frozen — start at a non-zero value (order the values so a non-zero \
                 one is first), or use the `Mabc` policy for a range that includes 0"
            )));
        }
    }
    Ok(())
}
