use crate::direction::Direction;
use std::f64::consts;

/// The default sliding window for [`Mabc::new_with_ucb`], in rounds.
pub const DEFAULT_WINDOW: u32 = 32;

/// The default UCB exploration constant `c` (the classic UCB1 value `√2`).
pub const DEFAULT_EXPLORATION: f64 = consts::SQRT_2;

/// The largest [`Mabc`] window accepted — bounds the ring-buffer allocation so
/// a user-supplied window can never size an unbounded allocation.
pub const MAX_WINDOW: u32 = 1 << 20;

/// The default PBT-lite *explore up* factor.
pub const DEFAULT_PERTURB_UP: f64 = 1.2;

/// The default PBT-lite *explore down* factor.
pub const DEFAULT_PERTURB_DOWN: f64 = 0.8;

/// The `kind` tag of the persisted [`crate::online::OnlineTuner`] snapshot
/// ([`crate::storage::StateBlob`]).
pub const ONLINE_BLOB_KIND: &str = "atune.online";

/// The schema version of the [`ONLINE_BLOB_KIND`] payload.
pub const ONLINE_BLOB_VERSION: u32 = 1;

/// Stable namespace for randomness supplied to an online round callback.
///
/// This `Stream::Custom` tag belongs to the Oniro online-RNG contract; do not reuse it for a
/// different consumer.
pub(super) const ROUND_CALLBACK_STREAM: u32 = 0x5843_0801;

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
/// Build one with [`Mabc::new_with_ucb`] and hand it to
/// [`crate::online::OnlineTunerBuilder::policy`]. The exact selection rule is
/// checked against the module's exact expected output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mabc {
    pub(super) window: u32,
    pub(super) exploration: f64,
}

impl Mabc {
    /// A clustered UCB policy with the given sliding-window length (rounds) and
    /// the default exploration constant ([`DEFAULT_EXPLORATION`]).
    #[must_use]
    pub const fn new_with_ucb(window: u32) -> Self {
        Self {
            window,
            exploration: DEFAULT_EXPLORATION,
        }
    }

    /// A clustered UCB policy with the default window ([`DEFAULT_WINDOW`]).
    #[must_use]
    pub const fn new() -> Self {
        Self::new_with_ucb(DEFAULT_WINDOW)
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

impl Default for Mabc {
    fn default() -> Self {
        Self::new()
    }
}

/// The deterministic PBT-lite scalar-perturbation policy for continuous
/// knobs.
///
/// Build one with [`PbtLite::new`] and hand it to
/// [`crate::online::OnlineTunerBuilder::policy`]. Each cluster's declared
/// values define the knob's feasible range and starting point; the
/// perturbation is deterministic (no RNG).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbtLite {
    pub(super) period: u32,
    pub(super) up: f64,
    pub(super) down: f64,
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

/// Which in-loop policy an [`crate::online::OnlineTuner`] runs. Constructed from
/// a [`Mabc`] or a [`PbtLite`] via [`crate::online::OnlineTunerBuilder::policy`]
/// (both `impl Into<Policy>`).
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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
