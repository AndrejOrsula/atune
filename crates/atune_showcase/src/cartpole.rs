//! CartPole-v1 and the Augmented Random Search learner behind the `cartpole`
//! problem.
//!
//! The environment follows Gymnasium's `CartPole-v1`: gravity 9.8, a cart of
//! mass 1.0, a pole of mass 0.1 and half-length 0.5, a push of 10 newtons to
//! either side, and Euler integration at `tau = 0.02` seconds. An episode
//! terminates when the cart leaves `|x| ≤ 2.4` or the pole leaves `|θ| ≤ 12°`,
//! and is truncated at 500 steps; its return is its length.
//!
//! The learner is basic Augmented Random Search (Mania, Guy and Recht 2018,
//! V1) on a linear deterministic policy `w ∈ R⁵`: it pushes right iff
//! `w · (x, ẋ, θ, θ̇, 1) > 0`. Each iteration draws [`DIRECTIONS`] Rademacher
//! directions `δ ∈ {−1, +1}⁵`, runs one episode at `w + νδ` and one at
//! `w − νδ` from a shared start state, and moves
//! `w ← w + α / (N σ_R) · Σ (r₊ − r₋) δ`, with `σ_R` the standard deviation of
//! the `2N` returns (no update when it is 0). An epoch is [`ITERATIONS`]
//! iterations followed by [`EVAL_EPISODES`] evaluation episodes from fixed
//! start states; the epoch's shortfall is 500 minus their mean length.
//!
//! A run reports, after epoch `k`, the mean shortfall over its epochs `1..=k`:
//! the area above its learning curve so far, which rewards learning fast as
//! well as learning well. After [`STEPS`] epochs that mean is the objective,
//! so a scheduler's rung at epoch `k` compares runs over the same epochs. 0 is
//! a lower bound: it would mean balancing the pole for all 500 steps of every
//! evaluation episode from the first epoch on. A checkpoint carries the
//! shortfall sum with the weights, so a paused run resumes its own mean, and a
//! PBT or PB2 fork inherits its parent's: the child's report at epoch `k`
//! averages the parent's epochs up to the fork and its own after it.
//!
//! A linear policy only reads the sign of `w · s`, so plain ARS from `w = 0`
//! is scale-equivariant: scaling `α` and `ν` together scales every iterate,
//! and the landscape would depend on `ν / α` alone. Training therefore starts
//! from the fixed weights [`INITIAL_WEIGHTS`], which sets a scale: a step size
//! far below it barely moves the policy in [`STEPS`] epochs, and a noise far
//! below it rarely changes an action.
//!
//! Everything is integer hashing (the `SplitMix64` finalizer of
//! [`crate::training::unit_noise`]) and basic float arithmetic: sine and
//! cosine are fixed polynomials ([`sin`], [`cos`]), `10^x` is [`pow10`], and
//! the only other operations are `+ − × ÷`, `sqrt` and `floor`, which IEEE 754
//! rounds exactly. The host and the browser therefore train bit for bit the
//! same policies.

use core::fmt::Write as _;

use crate::training::{STEPS, unit_noise};

/// Gravitational acceleration, m/s².
pub const GRAVITY: f64 = 9.8;
/// The cart's mass, kg.
pub const MASS_CART: f64 = 1.0;
/// The pole's mass, kg.
pub const MASS_POLE: f64 = 0.1;
/// Half the pole's length, m.
pub const HALF_LENGTH: f64 = 0.5;
/// The push to either side, N.
pub const FORCE: f64 = 10.0;
/// The integration step, s: 50 steps per second of simulated time.
pub const TAU: f64 = 0.02;
/// The cart position beyond which an episode terminates, m.
pub const X_LIMIT: f64 = 2.4;
/// The pole angle beyond which an episode terminates: 12°, in radians.
pub const THETA_LIMIT: f64 = 12.0 * 2.0 * core::f64::consts::PI / 360.0;
/// The step at which an episode is truncated, and the best return.
pub const MAX_STEPS: u32 = 500;

/// The policy's weights: one per observation, then the bias.
pub const WEIGHTS: usize = 5;
/// ARS directions per iteration (`N`).
pub const DIRECTIONS: usize = 4;
/// ARS iterations per training epoch.
pub const ITERATIONS: u32 = 2;

/// Training draws per epoch: per iteration and direction, one sign per weight
/// and one start-state component per state variable.
#[allow(clippy::cast_possible_truncation, reason = "the product is 72")]
const DRAWS_PER_EPOCH: u64 =
    ((WEIGHTS + size_of::<State>() / size_of::<f64>()) * DIRECTIONS) as u64 * ITERATIONS as u64;

/// The most epochs a checkpoint may claim, so the counters never overflow. A
/// fork trains nine epochs past its parent's, so only a fork chain of about
/// 477 million trials could reach it.
const MAX_EPOCH: u64 = 1 << 32;
/// Evaluation episodes after each epoch.
pub const EVAL_EPISODES: u32 = 3;
/// The weights every training run starts from (see the module docs): a
/// policy that drops the pole within a few dozen steps.
pub const INITIAL_WEIGHTS: [f64; WEIGHTS] = [0.1; WEIGHTS];
/// The seed of the training draws (directions and start states). Every trial
/// trains from it, so a trial's value is a pure function of its point.
pub const TRAIN_SEED: u64 = 0xa7c4_7f01_e000_d113;
/// The seed of the fixed evaluation start states.
pub const EVAL_SEED: u64 = 0x5eed_0000_e7a1_d113;
/// The half-width of the uniform start-state distribution.
pub const START_SPREAD: f64 = 0.05;

/// `(x, ẋ, θ, θ̇)`: cart position and velocity, pole angle (0 is upright,
/// positive leans right) and angular velocity.
pub type State = [f64; 4];

/// A training run's hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hyper {
    /// The ARS step size `α`.
    pub step_size: f64,
    /// The ARS exploration noise `ν`.
    pub noise: f64,
}

impl Hyper {
    /// The hyperparameters at a point of the problem's box: `x = log10 α`,
    /// `y = log10 ν`.
    #[must_use]
    pub fn at(x: f64, y: f64) -> Self {
        Self {
            step_size: pow10(x),
            noise: pow10(y),
        }
    }
}

/// `sin x` for `|x| ≤ 0.25` by its Taylor polynomial through `x⁹`.
///
/// The pole is evaluated only while `|θ| ≤` [`THETA_LIMIT`] (≈ 0.2094); on
/// `|x| ≤ 0.25` the truncation error is below `0.25¹¹ / 11! < 6.1e-15`, and the
/// Horner evaluation adds a few units in the last place, so the polynomial is
/// within `1e-12` of `f64::sin` there (`tests::the_polynomials_match_the_library`).
/// It uses only multiplication and addition, so every platform rounds it
/// identically.
#[must_use]
pub fn sin(x: f64) -> f64 {
    let x2 = x * x;
    let tail = 1.0 / 362_880.0;
    let tail = tail * x2 - 1.0 / 5_040.0;
    let tail = tail * x2 + 1.0 / 120.0;
    let tail = tail * x2 - 1.0 / 6.0;
    x + x * x2 * tail
}

/// `cos x` for `|x| ≤ 0.25` by its Taylor polynomial through `x¹⁰`: the
/// truncation error is below `0.25¹² / 12! < 1.3e-16` (see [`sin`]).
#[must_use]
pub fn cos(x: f64) -> f64 {
    let x2 = x * x;
    let tail = -1.0 / 3_628_800.0;
    let tail = tail * x2 + 1.0 / 40_320.0;
    let tail = tail * x2 - 1.0 / 720.0;
    let tail = tail * x2 + 1.0 / 24.0;
    let tail = tail * x2 - 0.5;
    1.0 + x2 * tail
}

/// `10^x` from basic arithmetic: `x = n + f` with `n = ⌊x⌋`, `10^f` as
/// `exp(f ln 10 / 16)¹⁶` by a degree-11 Taylor polynomial, and `10^|n|` by
/// exact multiplication (for `|n| ≤ 22`). Within `1e-14` relative of
/// `f64::powf` on `[−22, 22]`; outside, the result is clamped to `1e±22`
/// times `10^f`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the integer part is clamped to ±22 first"
)]
pub fn pow10(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let whole = x.floor();
    let frac = x - whole;
    let t = frac * core::f64::consts::LN_10 / 16.0;
    let mut e = 1.0 / 39_916_800.0;
    for divisor in [
        3_628_800.0,
        362_880.0,
        40_320.0,
        5_040.0,
        720.0,
        120.0,
        24.0,
        6.0,
        2.0,
        1.0,
        1.0,
    ] {
        e = e * t + 1.0 / divisor;
    }
    for _ in 0..4 {
        e *= e;
    }
    let n = whole.clamp(-22.0, 22.0) as i32;
    let mut scale = 1.0;
    for _ in 0..n.unsigned_abs() {
        scale *= 10.0;
    }
    if n < 0 { e / scale } else { e * scale }
}

/// One Euler step of the dynamics under a push to the right (`true`) or
/// left.
#[must_use]
pub fn advance(state: State, push_right: bool) -> State {
    let [x, x_dot, theta, theta_dot] = state;
    let force = if push_right { FORCE } else { -FORCE };
    let total_mass = MASS_POLE + MASS_CART;
    let pole_mass_length = MASS_POLE * HALF_LENGTH;
    let (sin_theta, cos_theta) = (sin(theta), cos(theta));
    let temp = (force + pole_mass_length * theta_dot * theta_dot * sin_theta) / total_mass;
    let theta_acc = (GRAVITY * sin_theta - cos_theta * temp)
        / (HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos_theta * cos_theta / total_mass));
    let x_acc = temp - pole_mass_length * theta_acc * cos_theta / total_mass;
    [
        x + TAU * x_dot,
        x_dot + TAU * x_acc,
        theta + TAU * theta_dot,
        theta_dot + TAU * theta_acc,
    ]
}

/// Whether `state` ends the episode: the cart or the pole is out of bounds.
#[must_use]
pub fn terminated(state: &State) -> bool {
    state[0] < -X_LIMIT || state[0] > X_LIMIT || state[2] < -THETA_LIMIT || state[2] > THETA_LIMIT
}

/// The policy's action in `state`: push right iff `w · (s, 1) > 0`.
#[must_use]
pub fn act(weights: &[f64; WEIGHTS], state: &State) -> bool {
    let score = weights[0] * state[0]
        + weights[1] * state[1]
        + weights[2] * state[2]
        + weights[3] * state[3]
        + weights[4];
    score > 0.0
}

/// The length of one episode of `weights` from `start`: the steps until
/// termination (the terminating step included), at most [`MAX_STEPS`].
#[must_use]
pub fn episode(weights: &[f64; WEIGHTS], start: State) -> u32 {
    let mut state = start;
    for step in 1..=MAX_STEPS {
        state = advance(state, act(weights, &state));
        if terminated(&state) {
            return step;
        }
    }
    MAX_STEPS
}

/// Every state of one episode of `weights` from the first evaluation start,
/// the start included: what the policy panel replays.
#[must_use]
pub fn replay(weights: &[f64; WEIGHTS]) -> Vec<State> {
    let mut state = eval_start(0);
    let mut states = Vec::with_capacity(MAX_STEPS as usize + 1);
    states.push(state);
    for _ in 0..MAX_STEPS {
        state = advance(state, act(weights, &state));
        states.push(state);
        if terminated(&state) {
            break;
        }
    }
    states
}

/// The `index`th fixed evaluation start state.
#[must_use]
pub fn eval_start(index: u32) -> State {
    let base = 4 * u64::from(index);
    core::array::from_fn(|k| START_SPREAD * unit_noise(EVAL_SEED, base + k as u64))
}

/// The shortfall of `weights`: 500 minus the mean length of the
/// [`EVAL_EPISODES`] evaluation episodes.
#[must_use]
pub fn evaluate(weights: &[f64; WEIGHTS]) -> f64 {
    let total: u32 = (0..EVAL_EPISODES)
        .map(|index| episode(weights, eval_start(index)))
        .sum();
    f64::from(MAX_STEPS) - f64::from(total) / f64::from(EVAL_EPISODES)
}

/// A training run's state: what a checkpoint holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Learner {
    /// The policy's weights.
    pub weights: [f64; WEIGHTS],
    /// Completed epochs.
    pub epoch: u64,
    /// How many training draws have been taken from [`TRAIN_SEED`]: the
    /// generator's position.
    pub draws: u64,
    /// The sum of the completed epochs' shortfalls ([`evaluate`]).
    pub shortfall: f64,
}

impl Default for Learner {
    fn default() -> Self {
        Self::new()
    }
}

impl Learner {
    /// A fresh run at [`INITIAL_WEIGHTS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            weights: INITIAL_WEIGHTS,
            epoch: 0,
            draws: 0,
            shortfall: 0.0,
        }
    }

    /// The value to report: the mean shortfall over the completed epochs, or
    /// the current policy's shortfall before the first.
    #[must_use]
    #[allow(clippy::cast_precision_loss, reason = "epoch counts are a few dozen")]
    pub fn value(&self) -> f64 {
        if self.epoch == 0 {
            evaluate(&self.weights)
        } else {
            self.shortfall / self.epoch as f64
        }
    }

    /// The next training draw, in `[−1, 1)`.
    fn draw(&mut self) -> f64 {
        let value = unit_noise(TRAIN_SEED, self.draws);
        self.draws += 1;
        value
    }

    /// One ARS iteration at `hyper`.
    #[allow(clippy::cast_precision_loss, reason = "direction counts are a handful")]
    pub fn iterate(&mut self, hyper: Hyper) {
        let mut deltas = [[0.0; WEIGHTS]; DIRECTIONS];
        let mut returns = [[0.0; 2]; DIRECTIONS];
        for (delta, pair) in deltas.iter_mut().zip(&mut returns) {
            for component in delta.iter_mut() {
                *component = if self.draw() < 0.0 { -1.0 } else { 1.0 };
            }
            let start: State = core::array::from_fn(|_| START_SPREAD * self.draw());
            let plus = core::array::from_fn(|w| self.weights[w] + hyper.noise * delta[w]);
            let minus = core::array::from_fn(|w| self.weights[w] - hyper.noise * delta[w]);
            *pair = [
                f64::from(episode(&plus, start)),
                f64::from(episode(&minus, start)),
            ];
        }
        let count = (2 * DIRECTIONS) as f64;
        let mean = returns.iter().flatten().sum::<f64>() / count;
        let variance = returns
            .iter()
            .flatten()
            .map(|r| (r - mean) * (r - mean))
            .sum::<f64>()
            / count;
        let sigma = variance.sqrt();
        if sigma <= 0.0 {
            return;
        }
        let scale = hyper.step_size / (DIRECTIONS as f64 * sigma);
        for w in 0..WEIGHTS {
            let sum: f64 = deltas
                .iter()
                .zip(&returns)
                .map(|(delta, [plus, minus])| (plus - minus) * delta[w])
                .sum();
            self.weights[w] += scale * sum;
        }
    }

    /// One epoch: [`ITERATIONS`] ARS iterations at `hyper`, then the
    /// evaluation. Returns the run's value so far ([`Self::value`]).
    pub fn train_epoch(&mut self, hyper: Hyper) -> f64 {
        for _ in 0..ITERATIONS {
            self.iterate(hyper);
        }
        self.epoch += 1;
        self.shortfall += evaluate(&self.weights);
        self.value()
    }

    /// The checkpoint text: `ars2`, the epoch, the draw position, the
    /// shortfall sum's bits and each weight's bits, in hexadecimal and
    /// separated by `:`, so a restored run continues bit for bit.
    #[must_use]
    pub fn checkpoint(&self) -> String {
        let mut text = format!(
            "ars2:{:x}:{:x}:{:x}",
            self.epoch,
            self.draws,
            self.shortfall.to_bits()
        );
        for weight in self.weights {
            let _ = write!(text, ":{:x}", weight.to_bits());
        }
        text
    }

    /// Parses [`Self::checkpoint`]; `None` for any other text, a non-finite
    /// weight, a shortfall sum outside `[0, 500 × epoch]` (each epoch's
    /// shortfall is in `[0, 500]`), an epoch beyond 2³², or a draw position
    /// that is not the epoch's.
    #[must_use]
    pub fn from_checkpoint(text: &str) -> Option<Self> {
        let mut parts = text.split(':');
        if parts.next()? != "ars2" {
            return None;
        }
        let mut number = || u64::from_str_radix(parts.next()?, 16).ok();
        let epoch = number()?;
        let draws = number()?;
        if epoch > MAX_EPOCH || draws != epoch * DRAWS_PER_EPOCH {
            return None;
        }
        let shortfall = f64::from_bits(number()?);
        #[allow(
            clippy::cast_precision_loss,
            reason = "the epoch is at most 2³², exact in f64"
        )]
        let most = f64::from(MAX_STEPS) * epoch as f64;
        if !(0.0..=most).contains(&shortfall) {
            return None;
        }
        let mut weights = [0.0; WEIGHTS];
        for weight in &mut weights {
            *weight = f64::from_bits(number()?);
            if !weight.is_finite() {
                return None;
            }
        }
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            weights,
            epoch,
            draws,
            shortfall,
        })
    }
}

/// The objective at `(x, y) = (log10 α, log10 ν)`: a fresh run's mean
/// shortfall over its [`STEPS`] epochs. The heatmap shows it; an unscheduled
/// trial reports it.
#[must_use]
pub fn objective(x: f64, y: f64) -> f64 {
    train(x, y).1
}

/// A fresh run's [`STEPS`] epochs at `(log10 α, log10 ν)`: the final learner
/// and its value.
#[must_use]
pub fn train(x: f64, y: f64) -> (Learner, f64) {
    let hyper = Hyper::at(x, y);
    let mut learner = Learner::new();
    for _ in 0..STEPS {
        let _ = learner.train_epoch(hyper);
    }
    let value = learner.value();
    (learner, value)
}

#[cfg(test)]
mod tests {
    use super::{
        DRAWS_PER_EPOCH, INITIAL_WEIGHTS, Learner, MAX_EPOCH, MAX_STEPS, STEPS, THETA_LIMIT,
        advance, cos, episode, eval_start, evaluate, objective, pow10, replay, sin, terminated,
        train,
    };

    #[test]
    fn the_polynomials_match_the_library() {
        const N: i32 = 4000;
        const { assert!(THETA_LIMIT < 0.25) };
        for i in -N..=N {
            let x = 0.25 * f64::from(i) / f64::from(N);
            assert!((sin(x) - x.sin()).abs() < 1e-12, "sin {x}");
            assert!((cos(x) - x.cos()).abs() < 1e-12, "cos {x}");
        }
        assert_eq!(sin(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos(0.0).to_bits(), 1.0_f64.to_bits());
        for i in -440..=220 {
            let x = f64::from(i) / 20.0;
            let want = 10_f64.powf(x);
            assert!(((pow10(x) - want) / want).abs() < 1e-14, "10^{x}");
        }
        assert_eq!(pow10(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(pow10(-3.0).to_bits(), 0.001_f64.to_bits());
        assert!(pow10(f64::NAN).is_nan());
    }

    #[test]
    fn the_dynamics_match_gymnasium() {
        // Gymnasium 1.3.0 `CartPole-v1` after `reset(seed=0)`: its internal
        // float64 state, then after the actions below (`env.unwrapped.state`).
        let mut state = [
            0.013_696_168_732_145_436,
            -0.023_021_328_623_612_97,
            -0.045_902_647_606_380_534,
            -0.048_347_236_447_147_09,
        ];
        for action in [1, 0, 0, 1, 1, 1, 0, 1, 0, 0] {
            state = advance(state, action == 1);
        }
        let want = [
            0.037_084_847_589_416_78,
            -0.013_960_643_916_825_277,
            -0.111_605_399_248_976_71,
            -0.249_638_399_368_715_46,
        ];
        for (got, want) in state.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{state:?}");
        }
        // Pushing left from rest tips the pole right.
        let left = advance([0.0; 4], false);
        assert!(left[1] < 0.0 && left[3] > 0.0, "{left:?}");
        assert!(!terminated(&[2.4, 0.0, THETA_LIMIT, 0.0]));
        assert!(terminated(&[2.41, 0.0, 0.0, 0.0]));
        assert!(terminated(&[0.0, 0.0, -0.21, 0.0]));
    }

    #[test]
    fn episodes_end_at_termination_or_truncation() {
        let start = eval_start(0);
        assert!(start.iter().all(|v| v.abs() <= 0.05), "{start:?}");
        // Always pushing one way falls within a few steps (Gymnasium: 8 from
        // its seed-0 start).
        let right = episode(&[0.0, 0.0, 0.0, 0.0, 1.0], start);
        assert!((5..20).contains(&right), "{right}");
        // A hand-tuned linear controller balances to the limit.
        let balanced = [0.0, 0.5, 10.0, 2.0, 0.0];
        assert_eq!(episode(&balanced, start), MAX_STEPS);
        assert_eq!(replay(&balanced).len(), MAX_STEPS as usize + 1);
        let fallen = replay(&[0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(fallen.len(), right as usize + 1);
        assert!(terminated(fallen.last().unwrap()));
    }

    #[test]
    fn a_checkpoint_round_trips_and_resumes_bit_for_bit() {
        let hyper = super::Hyper::at(-0.5, -1.0);
        let mut whole = Learner::new();
        let mut paused = Learner::new();
        for _ in 0..3 {
            let _ = whole.train_epoch(hyper);
            let _ = paused.train_epoch(hyper);
        }
        let text = paused.checkpoint();
        let mut resumed = Learner::from_checkpoint(&text).expect("a checkpoint parses");
        assert_eq!(resumed, paused);
        for _ in 0..2 {
            assert_eq!(
                whole.train_epoch(hyper).to_bits(),
                resumed.train_epoch(hyper).to_bits()
            );
        }
        assert_eq!(whole, resumed);
        for bad in [
            "",
            "ars2",
            "ars1:0:0:0:0:0:0:0",
            "ars3:0:0:0:0:0:0:0:0",
            "ars2:0:0:0:0:0:0:0",
            "ars2:0:0:7ff0000000000000:0:0:0:0:0",
            "1.5",
        ] {
            assert_eq!(Learner::from_checkpoint(bad), None, "{bad:?}");
        }
        for suffix in [":0", ":junk", ":"] {
            let extra = format!("{text}{suffix}");
            assert_eq!(Learner::from_checkpoint(&extra), None, "{extra:?}");
        }
        let fresh = Learner::new().checkpoint();
        assert_eq!(Learner::from_checkpoint(&fresh), Some(Learner::new()));
        for (epoch, draws) in [(1, 0), (0, 1), (u64::MAX, u64::MAX), (MAX_EPOCH + 1, 0)] {
            let forged = fresh.replacen("ars2:0:0:", &format!("ars2:{epoch:x}:{draws:x}:"), 1);
            assert_eq!(Learner::from_checkpoint(&forged), None, "{forged:?}");
        }
        // Each epoch's shortfall is in [0, 500], so the sum is in [0, 500 × epoch].
        let with_sum = |epoch: u64, sum: f64| {
            let draws = epoch * DRAWS_PER_EPOCH;
            fresh.replacen(
                "ars2:0:0:0:",
                &format!("ars2:{epoch:x}:{draws:x}:{:x}:", sum.to_bits()),
                1,
            )
        };
        for (epoch, sum, ok) in [
            (0, 0.0, true),
            (0, 1.0, false),
            (1, 500.0, true),
            (1, 500.000_000_000_1, false),
            (2, -1.0, false),
            (2, 999.5, true),
        ] {
            let text = with_sum(epoch, sum);
            assert_eq!(Learner::from_checkpoint(&text).is_some(), ok, "{text:?}");
        }
    }

    #[test]
    fn training_is_deterministic_and_learns_somewhere() {
        let (learner, value) = train(-0.5, -1.0);
        let (again, repeat) = train(-0.5, -1.0);
        assert_eq!(learner, again);
        assert_eq!(value.to_bits(), repeat.to_bits());
        assert_eq!(objective(-0.5, -1.0).to_bits(), value.to_bits());
        assert!((0.0..=f64::from(MAX_STEPS)).contains(&value));
    }

    /// A run reports the mean shortfall over its epochs so far, so the final
    /// report is the objective and a run that learns earlier scores lower.
    #[test]
    fn a_run_reports_the_running_mean_shortfall() {
        let hyper = super::Hyper::at(-1.5, -1.0);
        let mut learner = Learner::new();
        assert_eq!(
            learner.value().to_bits(),
            evaluate(&INITIAL_WEIGHTS).to_bits()
        );
        let (mut sum, mut count) = (0.0, 0.0);
        for epoch in 1..=STEPS {
            let report = learner.train_epoch(hyper);
            sum += evaluate(&learner.weights);
            count += 1.0;
            assert_eq!(learner.epoch, epoch);
            assert_eq!(report.to_bits(), (sum / count).to_bits(), "epoch {epoch}");
            assert_eq!(report.to_bits(), learner.value().to_bits());
        }
        assert_eq!(learner.value().to_bits(), objective(-1.5, -1.0).to_bits());
    }

    /// The fixed-seed landscape the page shows is graded, not a plateau: the
    /// fastest learners near `(−1, −0.9)` solve the task after one epoch,
    /// slower step sizes take several, and a tiny step size or noise barely
    /// learns at all.
    #[test]
    fn the_landscape_is_graded_from_fast_learners_to_failing_edges() {
        assert!(evaluate(&INITIAL_WEIGHTS) > 400.0, "training starts poor");
        let fast = objective(-1.0, -0.9);
        assert!(fast > 0.0 && fast < 30.0, "{fast}");
        let slower = objective(-1.8, -1.0);
        assert!(slower > 100.0 && slower < 300.0, "{slower}");
        for (x, y) in [(-2.4, -0.2), (-1.5, -2.45)] {
            assert!(objective(x, y) > 400.0, "({x}, {y})");
        }
    }
}
