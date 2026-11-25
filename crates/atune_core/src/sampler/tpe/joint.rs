//! The mixture of product kernels behind multivariate TPE (the default) and
//! the discrete kernels.
//!
//! The per-parameter estimators in [`parzen`](super::parzen) model one parameter at a
//! time. [`JointParzen`] is Optuna's `_MixtureOfProductDistribution`
//! (`optuna/samplers/_tpe/probability_distributions.py`, built by
//! `_ParzenEstimator` in `parzen_estimator.py`), reimplemented in-house:
//! one mixture component per weighted observation plus the prior component,
//! where each component is a **product** of per-dimension kernels,
//!
//! `p(x) = Σₖ wₖ · Πᵈ Kₖ,ᵈ(xᵈ)`.
//!
//! Over several dimensions this is multivariate TPE (Falkner et al., 2018;
//! Optuna `multivariate=True`): a candidate scores well only if one good
//! observation sits near it in *every* coordinate at once, which is what lets
//! the acquisition follow a correlated valley that a product of marginals
//! smears into a box. Over one dimension it is the univariate estimator with a
//! different kernel, which is how the discrete kernels are used on their own.
//!
//! The per-dimension kernels:
//!
//! | Dimension | Kernel |
//! |---|---|
//! | continuous | truncated Gaussian on the unit interval, as [`NumericParzen`](super::parzen::NumericParzen) |
//! | integer or stepped, discrete kernels off | the same continuous kernel; the value is snapped afterwards, as by default |
//! | integer or stepped, discrete kernels on | the Gaussian's mass on each grid cell (Optuna's `_BatchedDiscreteTruncNormDistributions` and its log variant) |
//! | categorical, discrete kernels off | an indicator at the observed choice; the prior is uniform |
//! | categorical, discrete kernels on | Aitchison–Aitken: `(ε + [c = cᵢ]) / (1 + kε)`, `ε = prior_weight / n_kernels` (Optuna's categorical kernel) |
//!
//! Bandwidths follow the in-house adaptive rule the default estimator uses (the
//! larger neighbour gap, the prior's mean included, clamped into
//! `[sigma_min, width]`), or with [`Bandwidth::Optuna`] Optuna's per-estimator
//! rule over the cell-extended support, or with [`Bandwidth::Sharpened`] the
//! same gaps under a dimension-aware lower floor; the prior component sits at the centre of the
//! support with the support's full width as its sigma, which on the unit
//! interval is exactly the default prior.

use crate::sampler::tpe::math;
use crate::sampler::tpe::model::Draw;
use crate::sampler::tpe::parzen::{self, Bandwidth, DENSITY_FLOOR};
use crate::space::{Distribution, ParamValue};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

/// What one dimension of a [`JointParzen`] models.
#[derive(Debug, Clone)]
pub(crate) enum DimSpec {
    /// A numeric parameter modelled continuously on the unit interval.
    Continuous,
    /// An integer or stepped parameter modelled by its grid-cell masses.
    Discrete(Distribution),
    /// A categorical or boolean parameter with `count` choices.
    Categorical {
        /// The number of choices.
        count: u32,
        /// Aitchison–Aitken smoothing instead of an indicator kernel.
        aitchison_aitken: bool,
    },
}

/// A discrete parameter's grid, in unit coordinates.
///
/// A grid point's cell is the stretch of the parameter's own axis that rounds
/// to it, `[v − step/2, v + step/2]` (for a log integer
/// `[ln(v − 1/2), ln(v + 1/2)]`), mapped into unit space; the kernel's support
/// is the union of the cells, slightly wider than `[0, 1]`. This is Optuna's
/// `adapted_low`/`adapted_high` construction.
#[derive(Debug, Clone)]
struct Grid {
    /// The distribution, which snaps a unit coordinate onto the grid.
    dist: Distribution,
    /// How a grid point's cell is found.
    shape: GridShape,
    /// The support's lower edge: the first cell's lower bound.
    lo: f64,
    /// The support's upper edge: the last cell's upper bound.
    hi: f64,
}

/// The cell geometry of a [`Grid`].
#[derive(Debug, Clone, Copy)]
enum GridShape {
    /// One grid point: every coordinate is it, with probability one.
    Single,
    /// Equally spaced points `1/(n − 1)` apart; each cell is `half` either way.
    Linear {
        /// Half the spacing between neighbouring points.
        half: f64,
    },
    /// A log-scaled integer: the cell of `v` is `[ln(v − 1/2), ln(v + 1/2)]`
    /// over the axis span `span = ln high − ln low`.
    Log {
        /// `ln high − ln low`, strictly positive.
        span: f64,
    },
}

impl Grid {
    /// The grid of `dist`, or `None` if it is continuous or malformed.
    fn new(dist: &Distribution) -> Option<Self> {
        let single = |dist: &Distribution| Self {
            dist: dist.clone(),
            shape: GridShape::Single,
            lo: 0.0,
            hi: 1.0,
        };
        match dist {
            Distribution::Float { step: None, .. }
            | Distribution::Cat { .. }
            | Distribution::Bool => None,
            Distribution::Int {
                low,
                high,
                log: true,
                ..
            } => {
                // `low >= 1` for any valid log integer, so `low − 1/2 > 0`.
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "an approximate log span past 2^53 only blurs cell edges, as `to_unit` does"
                )]
                let (low, high) = (*low as f64, *high as f64);
                let span = high.ln() - low.ln();
                if !(span.is_finite() && span > 0.0 && low > 0.0) {
                    return Some(single(dist));
                }
                Some(Self {
                    dist: dist.clone(),
                    shape: GridShape::Log { span },
                    lo: (-0.5 / low).ln_1p() / span,
                    hi: 1.0 + (0.5 / high).ln_1p() / span,
                })
            }
            Distribution::Float { .. } | Distribution::Int { .. } => {
                let count = dist.cardinality()?;
                if count <= 1 {
                    return Some(single(dist));
                }
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "a grid of more than 2^53 points is spaced finer than any unit coordinate resolves"
                )]
                let half = 0.5 / (count - 1) as f64;
                Some(Self {
                    dist: dist.clone(),
                    shape: GridShape::Linear { half },
                    lo: -half,
                    hi: 1.0 + half,
                })
            }
        }
    }

    /// Snaps `u` onto the grid: the grid point's unit coordinate and its cell
    /// `[a, b]`, or `None` for a single-point grid (whose kernel is constant).
    fn cell(&self, u: f64) -> Option<(f64, f64, f64)> {
        if matches!(self.shape, GridShape::Single) || u.is_nan() {
            return None;
        }
        let value = self.dist.from_unit(u.clamp(0.0, 1.0)).ok()?;
        let point = self.dist.to_unit(&value).ok()?;
        match (self.shape, value) {
            (GridShape::Linear { half }, _) => Some((point, point - half, point + half)),
            (GridShape::Log { span }, ParamValue::I64(v)) => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "cell edges of integers past 2^53 are approximate, as the unit map is"
                )]
                let v = v as f64;
                Some((
                    point,
                    point + (-0.5 / v).ln_1p() / span,
                    point + (0.5 / v).ln_1p() / span,
                ))
            }
            _ => None,
        }
    }
}

/// One dimension's kernels, one per mixture component (the prior last).
#[derive(Debug, Clone)]
enum Dim {
    /// Truncated Gaussians, continuous or on a grid.
    Numeric {
        /// The grid, or `None` for the continuous unit interval.
        grid: Option<Grid>,
        /// Component means in unit space.
        mus: Vec<f64>,
        /// Component sigmas, strictly positive.
        sigmas: Vec<f64>,
        /// Each component's log mass on the support, its truncation
        /// normalizer.
        log_mass: Vec<f64>,
        /// `ln σ` per component, computed once rather than per evaluation.
        ln_sigmas: Vec<f64>,
    },
    /// Categorical kernels.
    Categorical {
        /// The number of choices.
        count: u32,
        /// The Aitchison–Aitken `ε`, or `None` for indicator kernels.
        smoothing: Option<f64>,
        /// Each component's observed choice; `None` is the uniform prior.
        choices: Vec<Option<u32>>,
    },
}

/// One dimension's coordinate, prepared once per density evaluation so the
/// grid snap is not repeated for every component.
#[derive(Debug, Clone, Copy)]
enum Query {
    /// A continuous coordinate, clamped into the unit interval.
    Unit(f64),
    /// A grid point's cell `[a, b]`, with `ln(b − a)`.
    Cell {
        /// The cell's lower edge.
        a: f64,
        /// The cell's upper edge.
        b: f64,
        /// `ln(b − a)`.
        ln_width: f64,
    },
    /// A single-point grid: every kernel is certain.
    Certain,
    /// A choice index.
    Choice(u32),
    /// A draw this dimension cannot score (a kind mismatch, an out-of-range
    /// choice), which no draw of this estimator's own produces.
    Impossible,
}

impl Dim {
    /// Prepares `draw` for [`log_kernel`](Self::log_kernel).
    fn query(&self, draw: Draw) -> Query {
        match (self, draw) {
            (Self::Numeric { grid: None, .. }, Draw::Unit(u)) => Query::Unit(u.clamp(0.0, 1.0)),
            (
                Self::Numeric {
                    grid: Some(grid), ..
                },
                Draw::Unit(u),
            ) => match grid.cell(u) {
                Some((_, a, b)) => Query::Cell {
                    a,
                    b,
                    ln_width: (b - a).ln(),
                },
                None if matches!(grid.shape, GridShape::Single) => Query::Certain,
                None => Query::Impossible,
            },
            (Self::Categorical { count, .. }, Draw::Cat(c)) if c < *count => Query::Choice(c),
            _ => Query::Impossible,
        }
    }

    /// Component `k`'s log kernel at a prepared coordinate.
    fn log_kernel(&self, k: usize, query: Query) -> f64 {
        match (self, query) {
            (
                Self::Numeric {
                    mus,
                    sigmas,
                    log_mass,
                    ln_sigmas,
                    ..
                },
                Query::Unit(_) | Query::Cell { .. },
            ) => Self::numeric_log_kernel(mus, sigmas, log_mass, ln_sigmas, k, query),
            (Self::Numeric { .. }, Query::Certain) => 0.0,
            (
                Self::Categorical {
                    count,
                    smoothing,
                    choices,
                },
                Query::Choice(choice),
            ) => Self::categorical_log_kernel(*count, smoothing.as_ref(), choices, k, choice),
            _ => f64::NEG_INFINITY,
        }
    }

    fn numeric_log_kernel(
        mus: &[f64],
        sigmas: &[f64],
        log_mass: &[f64],
        ln_sigmas: &[f64],
        k: usize,
        query: Query,
    ) -> f64 {
        let (Some(&mu), Some(&sigma), Some(&mass), Some(&ln_sigma)) =
            (mus.get(k), sigmas.get(k), log_mass.get(k), ln_sigmas.get(k))
        else {
            return f64::NEG_INFINITY;
        };
        match query {
            Query::Unit(x) => math::ln_norm_pdf((x - mu) / sigma) - ln_sigma - mass,
            // The cell mass over the cell width: the mean density
            // across the cell. The width is shared by `l` and `g` at
            // a point, so `log l − log g` is Optuna's mass ratio
            // exactly, while the value stays on the scale of a
            // continuous density for the linear floor.
            Query::Cell { a, b, ln_width } => {
                math::log_gauss_mass((a - mu) / sigma, (b - mu) / sigma) - mass - ln_width
            }
            _ => f64::NEG_INFINITY,
        }
    }

    fn categorical_log_kernel(
        count: u32,
        smoothing: Option<&f64>,
        choices: &[Option<u32>],
        k: usize,
        c: u32,
    ) -> f64 {
        match (choices.get(k).copied().flatten(), smoothing) {
            (None, _) => -f64::from(count).ln(),
            (Some(observed), None) => {
                if observed == c {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            (Some(observed), Some(eps)) => {
                let hit = if observed == c { 1.0 } else { 0.0 };
                (eps + hit).ln() - f64::from(count).mul_add(*eps, 1.0).ln()
            }
        }
    }

    /// Draws this dimension's coordinate from component `k`, consuming exactly
    /// one uniform from `rng` whatever the kernel.
    fn sample(&self, k: usize, rng: &mut ChaCha8Rng) -> Draw {
        let draw = rng.random::<f64>();
        match self {
            Self::Numeric {
                grid, mus, sigmas, ..
            } => Self::sample_numeric(grid.as_ref(), mus, sigmas, k, draw),
            Self::Categorical {
                count,
                smoothing,
                choices,
            } => Self::sample_categorical(*count, smoothing.as_ref(), choices, k, draw),
        }
    }

    fn sample_numeric(
        grid: Option<&Grid>,
        mus: &[f64],
        sigmas: &[f64],
        k: usize,
        draw: f64,
    ) -> Draw {
        let mu = mus.get(k).copied().unwrap_or(0.5);
        let sigma = sigmas.get(k).copied().unwrap_or(1.0);
        let (lo, hi) = grid.map_or((0.0, 1.0), |g| (g.lo, g.hi));
        // Inverse-transform sampling of the truncated normal; the
        // support contains `mu`, so the CDF window contains `1/2`.
        let a = math::norm_cdf((lo - mu) / sigma);
        let b = math::norm_cdf((hi - mu) / sigma);
        let x = math::norm_ppf(draw.mul_add(b - a, a))
            .mul_add(sigma, mu)
            .clamp(lo, hi);
        match grid {
            // Rounding a continuous draw to the nearest grid point
            // samples each point with its cell's mass.
            Some(grid) => Draw::Unit(grid.cell(x).map_or(0.0, |(point, _, _)| point)),
            None => Draw::Unit(x),
        }
    }

    fn sample_categorical(
        count: u32,
        smoothing: Option<&f64>,
        choices: &[Option<u32>],
        k: usize,
        draw: f64,
    ) -> Draw {
        let count = count.max(1);
        let observed = choices.get(k).copied().flatten();
        let uniform = || cell_of(draw, count);
        let choice = match (observed, smoothing) {
            (None, _) => uniform(),
            (Some(observed), None) => observed,
            (Some(observed), Some(eps)) => {
                // Inverse CDF over `(ε + [c = cᵢ]) / (1 + kε)`.
                let total = f64::from(count).mul_add(*eps, 1.0);
                let target = draw * total;
                let mut cumulative = 0.0;
                let mut chosen = count - 1;
                for c in 0..count {
                    cumulative += eps + if c == observed { 1.0 } else { 0.0 };
                    if target < cumulative {
                        chosen = c;
                        break;
                    }
                }
                chosen
            }
        };
        Draw::Cat(choice)
    }
}

/// `floor(u · count)`, clamped to the last choice.
fn cell_of(u: f64, count: u32) -> u32 {
    let raw = (u * f64::from(count)).floor();
    if raw <= 0.0 {
        0
    } else if raw >= f64::from(count - 1) {
        count - 1
    } else {
        // `0 < raw < count − 1 <= u32::MAX`, an exact integer.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "bounded to (0, count − 1) above"
        )]
        let index = raw as u32;
        index
    }
}

/// A mixture of product kernels over one or more dimensions.
///
/// See the module documentation for the construction.
#[derive(Debug, Clone)]
pub(crate) struct JointParzen {
    /// Normalized component weights, observations first, the prior last.
    weights: Vec<f64>,
    /// Their logarithms.
    log_weights: Vec<f64>,
    /// The per-dimension kernels.
    dims: Vec<Dim>,
}

impl JointParzen {
    /// Builds the mixture over `specs` from weighted observations.
    ///
    /// Each observation is one draw per dimension (in `specs` order) and an
    /// unnormalized weight; `prior_weight` is the prior component's. A draw of
    /// the wrong kind for its dimension falls back to the prior's mean (or
    /// the uniform prior, for a categorical), which keeps the function total.
    pub(crate) fn new(
        specs: &[DimSpec],
        observations: &[(Vec<Draw>, f64)],
        prior_weight: f64,
        bandwidth: impl Into<Bandwidth>,
    ) -> Self {
        let bandwidth: Bandwidth = bandwidth.into();
        let (weights, log_weights) = normalized_weights(observations, prior_weight);
        let dims = build_dims(specs, observations, prior_weight, bandwidth);

        Self {
            weights,
            log_weights,
            dims,
        }
    }

    /// Draws one point: a component by weight, then each dimension from that
    /// component's kernel.
    ///
    /// Consumes `1 + dims` uniforms, so the stream position never depends on
    /// which component was picked.
    pub(crate) fn sample(&self, rng: &mut ChaCha8Rng) -> Vec<Draw> {
        let k = self.pick(rng);
        self.dims.iter().map(|dim| dim.sample(k, rng)).collect()
    }

    /// The natural logarithm of the mixture density at `draws`.
    ///
    /// With `log_space` off, the components are exponentiated, summed, floored
    /// at the default estimators' density floor, and logged, as the default
    /// estimators do; with it on, the sum is a `logsumexp` with no floor (the
    /// log-space scoring). A point outside every kernel's support in
    /// log space scores `f64::MIN`, finite and below every real point.
    pub(crate) fn log_density(&self, draws: &[Draw], log_space: bool) -> f64 {
        let queries: Vec<Query> = self
            .dims
            .iter()
            .zip(draws)
            .map(|(dim, &draw)| dim.query(draw))
            .collect();
        let terms = self.log_weights.iter().enumerate().map(|(k, &log_weight)| {
            self.dims
                .iter()
                .zip(&queries)
                .fold(log_weight, |acc, (dim, &query)| {
                    acc + dim.log_kernel(k, query)
                })
        });
        if log_space {
            math::log_sum_exp(terms).max(f64::MIN)
        } else {
            terms.map(f64::exp).sum::<f64>().max(DENSITY_FLOOR).ln()
        }
    }

    /// Selects a component index by weight; the last (the prior) on a
    /// rounding shortfall.
    fn pick(&self, rng: &mut ChaCha8Rng) -> usize {
        let target = rng.random::<f64>();
        let mut cumulative = 0.0;
        for (k, &weight) in self.weights.iter().enumerate() {
            cumulative += weight;
            if target < cumulative {
                return k;
            }
        }
        self.weights.len().saturating_sub(1)
    }
}

/// Normalizes observation weights and appends the prior component.
fn normalized_weights(
    observations: &[(Vec<Draw>, f64)],
    prior_weight: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut weights: Vec<f64> = observations.iter().map(|(_, w)| w.max(0.0)).collect();
    weights.push(prior_weight.max(0.0));
    let total: f64 = weights.iter().sum();
    if total > 0.0 {
        for weight in &mut weights {
            *weight /= total;
        }
    } else if let Some((prior, rest)) = weights.split_last_mut() {
        // Unreachable for a validated (positive) prior weight; the prior
        // alone keeps the mixture a distribution regardless.
        rest.fill(0.0);
        *prior = 1.0;
    }
    let log_weights: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
    (weights, log_weights)
}

/// Builds one kernel for each dimension, preserving specification order.
fn build_dims(
    specs: &[DimSpec],
    observations: &[(Vec<Draw>, f64)],
    prior_weight: f64,
    bandwidth: Bandwidth,
) -> Vec<Dim> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "observation counts are far below 2^53"
    )]
    let n_kernels = (observations.len() + 1) as f64;
    specs
        .iter()
        .enumerate()
        .map(|(d, spec)| match spec {
            DimSpec::Categorical {
                count,
                aitchison_aitken,
            } => {
                let smoothing = aitchison_aitken.then(|| prior_weight.max(0.0) / n_kernels);
                categorical_dim(observations, d, *count, smoothing)
            }
            DimSpec::Continuous | DimSpec::Discrete(_) => {
                numeric_dim(observations, d, spec, bandwidth)
            }
        })
        .collect()
}

/// The categorical kernel of dimension `d`: each observation's in-range
/// choice, then the prior's `None`.
fn categorical_dim(
    observations: &[(Vec<Draw>, f64)],
    d: usize,
    count: u32,
    smoothing: Option<f64>,
) -> Dim {
    let mut choices: Vec<Option<u32>> = observations
        .iter()
        .map(|row| match row.0.get(d).copied() {
            Some(Draw::Cat(c)) if c < count => Some(c),
            _ => None,
        })
        .collect();
    choices.push(None);
    Dim::Categorical {
        count: count.max(1),
        smoothing,
        choices,
    }
}

/// The numeric kernel of dimension `d`: one Gaussian per observation, then
/// the prior's full-width Gaussian at the centre of the range.
fn numeric_dim(
    observations: &[(Vec<Draw>, f64)],
    d: usize,
    spec: &DimSpec,
    bandwidth: Bandwidth,
) -> Dim {
    let grid = match spec {
        DimSpec::Discrete(dist) => Grid::new(dist),
        _ => None,
    };
    let (lo, hi) = grid.as_ref().map_or((0.0, 1.0), |g| (g.lo, g.hi));
    let prior_mu = 0.5 * (lo + hi);
    let width = hi - lo;
    let mut mus: Vec<f64> = observations
        .iter()
        .map(|row| match row.0.get(d).copied() {
            Some(Draw::Unit(u)) => u.clamp(0.0, 1.0),
            _ => prior_mu,
        })
        .collect();
    let mut sigmas = match bandwidth {
        Bandwidth::Floor(floor) => adaptive_sigmas(&mus, prior_mu, floor, width),
        Bandwidth::Optuna => parzen::optuna_sigmas(&mus, lo, hi),
        Bandwidth::Sharpened(dims) => parzen::sharpened_sigmas(&mus, lo, hi, dims),
    };
    mus.push(prior_mu);
    sigmas.push(width);
    let log_mass: Vec<f64> = mus
        .iter()
        .zip(&sigmas)
        .map(|(&mu, &sigma)| math::log_gauss_mass((lo - mu) / sigma, (hi - mu) / sigma))
        .collect();
    let ln_sigmas: Vec<f64> = sigmas.iter().map(|sigma| sigma.ln()).collect();
    Dim::Numeric {
        grid,
        mus,
        sigmas,
        log_mass,
        ln_sigmas,
    }
}

/// The adaptive bandwidth of each observation, in observation order.
///
/// The rule of [`NumericParzen::new`](super::parzen::NumericParzen::new):
/// the means and the prior's mean sorted together, each observation's sigma
/// the larger gap to its neighbours (an endpoint's its single gap), clamped
/// into `[sigma_min, sigma_max]`.
fn adaptive_sigmas(mus: &[f64], prior_mu: f64, sigma_min: f64, sigma_max: f64) -> Vec<f64> {
    let sigma_min = if sigma_min.is_finite() && sigma_min > 0.0 {
        sigma_min.min(sigma_max)
    } else {
        sigma_max
    };
    let mut means: Vec<(f64, Option<usize>)> = mus
        .iter()
        .enumerate()
        .map(|(i, &mu)| (mu, Some(i)))
        .collect();
    means.push((prior_mu, None));
    means.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count = means.len();
    let mut sigmas = vec![sigma_max; mus.len()];
    for i in 0..count {
        let (mu, Some(index)) = means[i] else {
            continue;
        };
        let left = if i == 0 {
            means.get(1).map_or(sigma_max, |next| next.0 - mu)
        } else {
            mu - means[i - 1].0
        };
        let right = if i + 1 >= count {
            left
        } else {
            means[i + 1].0 - mu
        };
        if let Some(slot) = sigmas.get_mut(index) {
            *slot = left.max(right).clamp(sigma_min, sigma_max);
        }
    }
    sigmas
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{DimSpec, Draw, JointParzen};
    use crate::sampler::tpe::math;
    use crate::sampler::tpe::parzen::NumericParzen;
    use crate::space::Distribution;
    use rand_chacha::ChaCha8Rng;

    fn rng(seed: u64) -> ChaCha8Rng {
        use rand::SeedableRng;
        ChaCha8Rng::seed_from_u64(seed)
    }

    fn unit(u: f64) -> Draw {
        Draw::Unit(u)
    }

    /// One continuous dimension is the default estimator: same components,
    /// so the same log density up to the truncation normalizer's accuracy.
    #[test]
    fn a_one_dimensional_continuous_mixture_is_the_default_estimator() {
        let obs = [(0.1, 1.0), (0.35, 2.0), (0.8, 1.0)];
        let default = NumericParzen::new(&obs, 1.0, 0.05);
        let rows: Vec<(Vec<Draw>, f64)> = obs.iter().map(|&(u, w)| (vec![unit(u)], w)).collect();
        let joint = JointParzen::new(&[DimSpec::Continuous], &rows, 1.0, 0.05);
        for k in 0..=20 {
            let x = f64::from(k) / 20.0;
            let a = default.log_density(x);
            let b = joint.log_density(&[unit(x)], false);
            let c = joint.log_density(&[unit(x)], true);
            assert!((a - b).abs() < 1e-5, "x = {x}: {a} vs {b}");
            assert!((b - c).abs() < 1e-12, "x = {x}: linear {b} vs log {c}");
        }
    }

    /// A joint density is the mixture of per-component products, computed
    /// directly here from the kernels' definitions.
    #[test]
    fn a_joint_density_is_the_mixture_of_products() {
        let rows = vec![
            (vec![unit(0.2), unit(0.2)], 1.0),
            (vec![unit(0.8), unit(0.8)], 1.0),
        ];
        let joint = JointParzen::new(&[DimSpec::Continuous, DimSpec::Continuous], &rows, 1.0, 0.1);
        // Sorted means per dimension: 0.2, 0.5 (prior), 0.8 — every gap 0.3.
        let mass = |mu: f64, sigma: f64| math::log_gauss_mass(-mu / sigma, (1.0 - mu) / sigma);
        let kernel = |x: f64, mu: f64, sigma: f64| {
            math::ln_norm_pdf((x - mu) / sigma) - sigma.ln() - mass(mu, sigma)
        };
        let (x, y) = (0.25, 0.7);
        let third = (1.0_f64 / 3.0).ln();
        let terms = [
            third + kernel(x, 0.2, 0.3) + kernel(y, 0.2, 0.3),
            third + kernel(x, 0.8, 0.3) + kernel(y, 0.8, 0.3),
            third + kernel(x, 0.5, 1.0) + kernel(y, 0.5, 1.0),
        ];
        let want = terms.iter().map(|t| t.exp()).sum::<f64>().ln();
        let got = joint.log_density(&[unit(x), unit(y)], true);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        // The joint prefers the diagonal the observations lie on over the
        // off-diagonal corners a product of marginals would rate equally.
        let on = joint.log_density(&[unit(0.2), unit(0.2)], true);
        let off = joint.log_density(&[unit(0.2), unit(0.8)], true);
        assert!(on > off, "on {on}, off {off}");
    }

    #[test]
    fn zero_weights_fall_back_to_the_prior_component() {
        let rows = vec![(vec![unit(0.25)], 0.0), (vec![unit(0.75)], -1.0)];
        let joint = JointParzen::new(&[DimSpec::Continuous], &rows, 0.0, 0.05);

        assert_eq!(joint.weights, [0.0, 0.0, 1.0]);
        assert_eq!(joint.log_weights[0], f64::NEG_INFINITY);
        assert_eq!(joint.log_weights[1], f64::NEG_INFINITY);
        assert_eq!(joint.log_weights[2], 0.0);
        assert_eq!(
            joint.log_density(&[unit(0.5)], true),
            joint.dims[0].log_kernel(2, joint.dims[0].query(unit(0.5)))
        );
    }

    /// A discrete kernel puts probability mass on grid points: the masses
    /// of all points sum to one, and samples are grid points.
    #[test]
    fn discrete_kernels_are_probability_masses_on_the_grid() {
        for dist in [
            Distribution::try_new_with_int(-3, 4).unwrap(),
            Distribution::try_new_with_log_int(1, 20).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
        ] {
            let points: Vec<f64> = dist
                .grid_values()
                .unwrap()
                .iter()
                .map(|v| dist.to_unit(v).unwrap())
                .collect();
            let rows = vec![(vec![unit(points[1])], 1.0), (vec![unit(points[2])], 1.0)];
            let joint = JointParzen::new(&[DimSpec::Discrete(dist.clone())], &rows, 1.0, 0.05);
            // Reconstruct each point's mass from the mean density times its
            // cell width; together they exhaust the distribution.
            let grid = super::Grid::new(&dist).unwrap();
            let total: f64 = points
                .iter()
                .map(|&u| {
                    let (_, a, b) = grid.cell(u).unwrap();
                    joint.log_density(&[unit(u)], true).exp() * (b - a)
                })
                .sum();
            assert!((total - 1.0).abs() < 1e-6, "{dist:?}: total mass {total}");
            let mut rng = rng(5);
            for _ in 0..500 {
                let Draw::Unit(u) = joint.sample(&mut rng)[0] else {
                    panic!("a numeric dimension draws a unit coordinate");
                };
                assert!(points.contains(&u), "{dist:?}: {u} is not a grid point");
            }
        }
    }

    /// The Aitchison–Aitken kernel smooths every observation over all
    /// choices; the indicator kernel does not, and both keep the prior.
    #[test]
    fn categorical_kernels_follow_optuna() {
        let rows = vec![(vec![Draw::Cat(0)], 1.0), (vec![Draw::Cat(0)], 1.0)];
        let aa = JointParzen::new(
            &[DimSpec::Categorical {
                count: 3,
                aitchison_aitken: true,
            }],
            &rows,
            1.0,
            0.05,
        );
        // Optuna: rows `(ε + [c = cᵢ]) / (1 + 3ε)` with `ε = 1/3`, the prior
        // row uniform, mixed with weights 1/3 each.
        let eps = 1.0 / 3.0;
        let hit = (eps + 1.0) / 3.0f64.mul_add(eps, 1.0);
        let miss = eps / 3.0f64.mul_add(eps, 1.0);
        let want0 = (2.0 * hit + 1.0 / 3.0) / 3.0;
        let want1 = (2.0 * miss + 1.0 / 3.0) / 3.0;
        assert!((aa.log_density(&[Draw::Cat(0)], true) - want0.ln()).abs() < 1e-12);
        assert!((aa.log_density(&[Draw::Cat(1)], true) - want1.ln()).abs() < 1e-12);

        let indicator = JointParzen::new(
            &[DimSpec::Categorical {
                count: 3,
                aitchison_aitken: false,
            }],
            &rows,
            1.0,
            0.05,
        );
        let want0: f64 = (2.0 + 1.0 / 3.0) / 3.0;
        let want1: f64 = (1.0 / 3.0) / 3.0;
        assert!((indicator.log_density(&[Draw::Cat(0)], true) - want0.ln()).abs() < 1e-12);
        assert!((indicator.log_density(&[Draw::Cat(1)], true) - want1.ln()).abs() < 1e-12);
        assert_eq!(
            indicator.log_density(&[Draw::Cat(9)], true),
            f64::MIN,
            "an out-of-range choice is finite and below every real one"
        );
    }

    /// Where every component underflows, the linear sum hits the floor while
    /// the log-space sum stays finite, ordered, and deterministic.
    #[test]
    fn log_space_survives_where_the_linear_mixture_underflows() {
        // 800 dimensions, every observation at the origin corner, a tiny
        // prior weight: at the far corner even the broad prior's term is
        // below `ln(f64::MIN_POSITIVE)`, so every exponential is zero.
        const DIMS: usize = 800;
        let specs = vec![DimSpec::Continuous; DIMS];
        let rows = vec![(vec![unit(0.0); DIMS], 1.0), (vec![unit(0.0); DIMS], 1.0)];
        let joint = JointParzen::new(&specs, &rows, 1e-300, 0.005);
        let far = vec![unit(1.0); DIMS];
        let nearer: Vec<Draw> = (0..DIMS)
            .map(|d| unit(if d == 0 { 0.5 } else { 1.0 }))
            .collect();
        let a = joint.log_density(&far, true);
        let b = joint.log_density(&nearer, true);
        // `logsumexp ≤ max term + ln 3`, so a value this low means every one
        // of the three terms underflows `exp`.
        assert!(a.is_finite() && a < -746.0 - 3.0_f64.ln(), "a = {a}");
        assert!(b.is_finite() && b < -746.0 - 3.0_f64.ln(), "b = {b}");
        assert!(b > a, "nearer the prior's centre scores higher: {b} vs {a}");
        assert_eq!(a, joint.log_density(&far, true), "deterministic");
        let floor = super::DENSITY_FLOOR.ln();
        assert_eq!(joint.log_density(&far, false), floor, "linear is floored");
        assert_eq!(
            joint.log_density(&nearer, false),
            floor,
            "and cannot tell the two points apart"
        );
    }

    /// An out-of-range categorical choice, the count itself included, is no
    /// evidence: the estimator matches one whose row lacks the dimension.
    #[test]
    fn an_out_of_range_choice_counts_as_missing() {
        let spec = [DimSpec::Categorical {
            count: 3,
            aitchison_aitken: false,
        }];
        let missing = JointParzen::new(&spec, &[(vec![], 1.0)], 1.0, 0.05);
        for c in [3, 4] {
            let joint = JointParzen::new(&spec, &[(vec![Draw::Cat(c)], 1.0)], 1.0, 0.05);
            for query in 0..3 {
                let draw = [Draw::Cat(query)];
                assert_eq!(
                    joint.log_density(&draw, true).to_bits(),
                    missing.log_density(&draw, true).to_bits(),
                    "observed {c}, queried {query}"
                );
            }
        }
    }

    /// A categorical dimension with no choices still has the one choice its
    /// sampler draws, and that choice carries all the mass.
    #[test]
    fn a_choiceless_categorical_dimension_scores_its_samples() {
        let spec = [DimSpec::Categorical {
            count: 0,
            aitchison_aitken: false,
        }];
        let joint = JointParzen::new(&spec, &[(vec![Draw::Cat(0)], 1.0)], 1.0, 0.05);
        let mut rng = rng(5);
        for _ in 0..20 {
            let draw = joint.sample(&mut rng);
            assert!(matches!(draw[..], [Draw::Cat(0)]), "{draw:?}");
            for log_space in [true, false] {
                assert_eq!(joint.log_density(&draw, log_space), 0.0, "{draw:?}");
            }
        }
    }

    /// The prior is a Gaussian centred on the support with the support's
    /// full width as its sigma, for every grid shape.
    #[test]
    fn the_prior_spans_the_grid_support() {
        for dist in [
            Distribution::try_new_with_int(-3, 4).unwrap(),
            Distribution::try_new_with_log_int(1, 20).unwrap(),
        ] {
            let grid = super::Grid::new(&dist).unwrap();
            let joint = JointParzen::new(&[DimSpec::Discrete(dist.clone())], &[], 1.0, 0.05);
            let super::Dim::Numeric { mus, sigmas, .. } = &joint.dims[0] else {
                panic!("a numeric dimension");
            };
            assert_eq!(mus.len(), 1, "{dist:?}");
            assert_eq!(
                mus[0].to_bits(),
                (0.5 * (grid.lo + grid.hi)).to_bits(),
                "{dist:?}"
            );
            assert_eq!(
                sigmas[0].to_bits(),
                (grid.hi - grid.lo).to_bits(),
                "{dist:?}"
            );
        }
    }

    #[test]
    fn a_smoothed_categorical_sampler_keeps_one_choice_for_an_empty_domain() {
        let smoothing = 0.5;
        let draw = super::Dim::sample_categorical(0, Some(&smoothing), &[Some(0)], 0, 0.25);

        assert!(matches!(draw, Draw::Cat(0)), "{draw:?}");
    }

    #[test]
    fn smoothed_categorical_sampling_follows_the_weighted_intervals() {
        let smoothing = 1.0 / 3.0;
        let hit_first = super::Dim::sample_categorical(3, Some(&smoothing), &[Some(0)], 0, 0.3);
        let hit_last = super::Dim::sample_categorical(3, Some(&smoothing), &[Some(2)], 0, 0.3);

        // With ε=1/3, the first observed category owns [0, 4/3); an
        // observation at 2 gives intervals [0, 1/3), [1/3, 2/3), [2/3, 2).
        assert!(matches!(hit_first, Draw::Cat(0)), "{hit_first:?}");
        assert!(matches!(hit_last, Draw::Cat(1)), "{hit_last:?}");
    }

    #[test]
    fn smoothed_categorical_sampling_uses_the_next_interval_at_a_boundary() {
        let smoothing = 1.0 / 3.0;
        let draw = super::Dim::sample_categorical(3, Some(&smoothing), &[Some(0)], 0, 2.0 / 3.0);

        // The target is exactly 4/3, the first interval's exclusive end.
        assert!(matches!(draw, Draw::Cat(1)), "{draw:?}");
    }

    #[test]
    fn smoothed_categorical_sampling_falls_back_to_the_last_valid_choice() {
        let smoothing = 0.15;
        let draw = f64::from_bits(1.0_f64.to_bits() - 1);
        let sample = super::Dim::sample_categorical(2, Some(&smoothing), &[Some(1)], 0, draw);

        // Rounded target and accumulated total both end at 1.2999999999999998;
        // strict interval checks therefore take the final valid choice fallback.
        assert!(matches!(sample, Draw::Cat(1)), "{sample:?}");
    }
}
