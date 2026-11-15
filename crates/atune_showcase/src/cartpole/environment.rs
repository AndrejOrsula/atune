//! CartPole-v1 environment dynamics and deterministic policy evaluation.
use crate::training;
use core::array;
use core::f64::consts;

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
pub const THETA_LIMIT: f64 = 12.0 * 2.0 * consts::PI / 360.0;
/// The step at which an episode is truncated, and the best return.
pub const MAX_STEPS: u32 = 500;

/// The policy's weights: one per observation, then the bias.
pub const WEIGHTS: usize = 5;
/// ARS directions per iteration (`N`).
pub const DIRECTIONS: usize = 4;
/// ARS iterations per training epoch.
pub const ITERATIONS: u32 = 2;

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
    pub fn new(x: f64, y: f64) -> Self {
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
/// within `1e-12` of `f64::sin` there, as checked by the polynomial test.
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
/// exact multiplication (for `|n| ≤ 22`).
///
/// Within `1e-14` relative of `f64::powf` on `[−22, 22]`; outside, the result
/// is clamped to `1e±22` times `10^f`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the integer part is clamped to ±22 first"
)]
pub fn pow10(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let whole = x.floor();
    let frac = x - whole;
    let t = frac * consts::LN_10 / 16.0;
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
    array::from_fn(|k| START_SPREAD * training::unit_noise(EVAL_SEED, base + k as u64))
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
