//! The public bounds and defaults a caller tunes, and the configuration types
//! the builders fill in before the search starts.

#[cfg(doc)]
use super::Cmaes;
use super::warm_start;
#[cfg(doc)]
use atune_core::error::Error;
use serde::{Deserialize, Serialize};

/// The initial step size `σ₀` without Optuna initialization, in
/// unit-hypercube coordinates ([`Cmaes::new`] defaults to Optuna's `1/6`;
/// this applies with [`Cmaes::with_optuna_init(false)`](Cmaes::with_optuna_init)).
///
/// Hansen's rule of thumb is "about a quarter of the search interval"; the
/// interval here is `[0, 1]` in every driven coordinate by construction, so
/// `0.2` is that rule with a little room to spare. The whole box lies within
/// `±2.5σ₀` of the initial mean, so the first generation covers it without
/// wasting most of its draws on the clamp.
pub const DEFAULT_INITIAL_SIGMA: f64 = 0.2;
/// Optuna's default step size in unit-hypercube coordinates.
pub(super) const OPTUNA_INITIAL_SIGMA: f64 = 1.0 / 6.0;

/// The largest number of CMA-ES-driven dimensions a space may declare.
///
/// CMA-ES is `O(d²)` in state and `O(d³)` per eigendecomposition, and the study
/// loop rewrites the whole state blob after **every** trial — the exact shape of
/// defect a review caught in DEHB, where a realistic ladder built a
/// 679 KiB blob per trial. At the cap the blob holds `2·d² + d` floats
/// (≈ 8.3 k numbers, well under a megabyte of JSON); above it, full CMA-ES is
/// the wrong algorithm and the answer is a diagonal variant (sep-CMA-ES,
/// VD-CMA), not a bigger blob. A space with more driven dimensions is refused
/// with [`Error::Sampler`] rather than quietly accepted. The opt-in
/// [`Cmaes::with_separable`] keeps the full matrix layout in its state blob, so
/// the cap applies to it as well.
pub const MAX_DIMENSION: usize = 64;

/// The largest population size [`Cmaes::with_population_size`] accepts.
///
/// The current generation's scored offspring live in the state blob, so `λ`
/// bounds `λ·d` persisted floats. `1024` is orders of magnitude above the
/// `4 + ⌊3 ln d⌋` default (17 at `d = 100`) and above any IPOP-style doubling
/// anyone would run by hand.
pub const MAX_POPULATION: usize = 1024;

/// The smallest population size: two offspring, one parent.
pub const MIN_POPULATION: usize = 2;

/// The fraction `γ` of the best source trials a warm start estimates its
/// distribution from ([`Cmaes::with_warm_start`]).
///
/// This is the default of the `cmaes` package's `get_warm_start_mgd`, which
/// Optuna's `source_trials` uses.
pub const WARM_START_GAMMA: f64 = 0.1;

/// The isotropic prior `α` a warm start adds to the estimated covariance as
/// `α²·I` ([`Cmaes::with_warm_start`]): the reference's default.
pub const WARM_START_ALPHA: f64 = 0.1;

/// The standard CMA-ES population size for `d` dimensions: `4 + ⌊3 ln d⌋`.
///
/// ```
/// use atune::cmaes::default_population_size;
///
/// assert_eq!(default_population_size(1), 4); // ln 1 = 0
/// assert_eq!(default_population_size(2), 6); // 3 ln 2 ≈ 2.08
/// assert_eq!(default_population_size(10), 10); // 3 ln 10 ≈ 6.9
/// ```
#[must_use]
pub fn default_population_size(dim: usize) -> usize {
    let dim_f = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
    let target = 3.0 * dim_f.ln();
    // `⌊3 ln d⌋` by an exhaustive integer scan rather than a lossy `f64 as
    // usize`: `3 ln 65535 < 34`, so 35 comparisons cover every `d` the `u16`
    // bound admits, and `k = 0` always passes (`ln d ≥ 0` for `d ≥ 1`).
    let extra = (0_u32..=34)
        .take_while(|k| f64::from(*k) <= target)
        .count()
        .saturating_sub(1);
    (4 + extra).clamp(MIN_POPULATION, MAX_POPULATION)
}

/// The knobs a caller may set before the search starts.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Config {
    /// The initial step size `σ₀`.
    pub(super) sigma0: f64,
    /// An explicit value from [`Cmaes::with_initial_sigma`], which takes
    /// precedence over the Optuna-compatible default.
    pub(super) sigma0_override: bool,
    /// An explicit population size, or `None` for
    /// [`default_population_size`].
    pub(super) lambda: Option<usize>,
    /// The algorithm variants that change the search (all off here;
    /// [`Cmaes::new`] turns on Optuna initialization).
    pub(super) settings: Settings,
    /// The usable source trials of [`Cmaes::with_warm_start`], or `None`.
    pub(super) warm_start: Option<Vec<warm_start::Source>>,
}

impl Default for Config {
    /// The standard step size and population with every setting off — the
    /// earlier default; [`Cmaes::new`] adds Optuna initialization.
    fn default() -> Self {
        Self {
            sigma0: DEFAULT_INITIAL_SIGMA,
            sigma0_override: false,
            lambda: None,
            settings: Settings::default(),
            warm_start: None,
        }
    }
}

/// The opt-in variants that change what the search *is*, persisted in the
/// state blob so a restore under different settings is refused.
///
/// Every field defaults to `false` and the whole struct is omitted from the
/// blob when it is the default, so a default sampler's blob is byte-for-byte
/// the one it wrote before these settings existed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these persisted opt-in flags are independent compatibility settings"
)]
pub(super) struct Settings {
    /// Active covariance update with negative weights.
    #[serde(default)]
    pub(super) active: bool,
    /// sep-CMA-ES: a diagonal covariance.
    #[serde(default)]
    pub(super) separable: bool,
    /// CMA-ES with margin on integer and stepped axes.
    #[serde(default)]
    pub(super) margin: bool,
    /// Optuna-compatible initialization and bounded offspring resampling.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) optuna_init: bool,
}

/// Keeps the pre-Optuna default state representation byte-identical.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if passes the field by reference"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

impl Settings {
    /// Whether every setting is off.
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde's skip_serializing_if passes the field by reference"
    )]
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
