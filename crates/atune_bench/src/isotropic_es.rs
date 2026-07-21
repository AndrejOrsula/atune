//! The regression sentinel for [`Cmaes`](atune::cmaes::Cmaes): the *same*
//! evolution strategy with the **covariance update deleted**.
//!
//! CMA-ES's headline claim is that it learns the *shape* of the landscape into
//! its covariance `C`, which is what lets it solve an ill-conditioned, rotated
//! problem that an axis-aligned searcher cannot. A claim like that is only worth
//! asserting if something would notice when it stopped being true — so this
//! module ships the ablation the oracle measures against:
//! `(μ/μ_w, λ)`-ES with **cumulative step-size adaptation** and `C ≡ I`.
//!
//! # It is an ablation, not a second algorithm
//!
//! Everything except the covariance is the same as the real sampler's
//! (`crates/atune/src/cmaes/mod.rs`), on purpose:
//!
//! | Piece | Here | `Cmaes` |
//! |---|---|---|
//! | population `λ`, parents `μ = ⌊λ/2⌋` | `4 + ⌊3 ln d⌋` | same |
//! | recombination weights, `μ_eff` | `ln((λ+1)/2) − ln i`, normalized | same |
//! | mean update | `m ← m + σ·y_w` | same |
//! | step-size path `p_σ`, damping `d_σ`, `χ_d` | same formulae | same |
//! | step size | `σ ← σ·exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1))` | same |
//! | offspring | `x = clamp(m + σ·z)` | `x = clamp(m + σ·B·D·z)` |
//! | `C`, `p_c`, rank-one, rank-μ, eigendecomposition | **absent** | present |
//! | RNG | `ChaCha8Rng` seeded `seed_for_name(sampler_seed, "cmaes")` | same |
//! | normals | [`box_muller`], pairwise | same |
//! | mixed spaces | continuous floats driven, the rest [`Random`] | same |
//!
//! The RNG tag is deliberately the *same* string, so for a given
//! `(study seed, trial number)` both samplers consume the identical `z` stream:
//! the sentinel is a **paired** comparison in which the covariance is the only
//! moving part. That is what makes "the isotropic variant loses the
//! ill-conditioned margin" a statement about covariance adaptation rather than
//! about two unrelated searchers.
//!
//! # Why it is here and not in the facade
//!
//! It is a *benchmark fixture*. `atune` ships one CMA-ES; shipping a second,
//! deliberately weakened one as public API would be a maintenance liability and
//! an invitation to use it. `atune_bench` is `publish = false`, which is exactly
//! where an ablation belongs (the same reasoning that put
//! [`DeKnobs::degenerate`](crate::dehb_bench::DeKnobs::degenerate)'s crippled
//! DEHB behind a bench-only knob).
//!
//! # Determinism
//!
//! Identical to the real sampler's: every draw comes from a `ChaCha8Rng` keyed on
//! the trial's `sampler_seed`, never ambient entropy, so a single-worker run with
//! a fixed study seed is fully reproducible
//! under the determinism contract. Like every stateful sampler it is
//! history-dependent, so it gets no trial-number determinism under parallelism — and,
//! being a bench fixture, it never persists state at all
//! ([`state`](Sampler::state) returns `None`).

use atune::cmaes::box_muller;
use atune_core::error::{Error, Result};
use atune_core::sampler::{Random, Sampler};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The RNG tag — the real sampler's, so the two consume the same `z` stream.
const RNG_TAG: &str = "cmaes";

/// The initial step size, matching
/// [`DEFAULT_INITIAL_SIGMA`](atune::cmaes::DEFAULT_INITIAL_SIGMA).
const SIGMA0: f64 = 0.2;

/// The step-size guard band, matching the real sampler's.
const SIGMA_MIN: f64 = 1e-12;
/// See [`SIGMA_MIN`].
const SIGMA_MAX: f64 = 1e3;

/// Whether the covariance-free ES drives this distribution.
///
/// The real sampler's rule verbatim: an unstepped float range with `high > low`
/// is a genuinely continuous handle on the support, and nothing else is.
fn is_continuous(dist: &Distribution) -> bool {
    match dist {
        Distribution::Float {
            low,
            high,
            step: None,
            ..
        } => low.is_finite() && high.is_finite() && high > low,
        Distribution::Float { .. }
        | Distribution::Int { .. }
        | Distribution::Cat { .. }
        | Distribution::Bool => false,
    }
}

/// A dimension or population count as an exact `f64`.
///
/// Both are bounded by the caps the real sampler documents, so the `u16` hop is
/// lossless and no `as` cast is needed.
fn exact(n: usize) -> f64 {
    f64::from(u16::try_from(n.max(1)).unwrap_or(u16::MAX))
}

/// The Euclidean length of a vector.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `(μ/μ_w, λ)`-ES with cumulative step-size adaptation and **no covariance
/// adaptation** — the CMA-ES ablation the oracle's sentinel runs.
///
/// See the [module documentation](self) for exactly which pieces are shared with
/// the real sampler and which one is missing.
#[derive(Debug)]
pub struct IsotropicEs {
    /// The initial step size `σ₀`.
    sigma0: f64,
    /// The evolving state (the seam is `&self`, shared across workers).
    state: Mutex<EsState>,
}

impl Default for IsotropicEs {
    /// [`IsotropicEs::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl IsotropicEs {
    /// The ablation with the real sampler's defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sigma0: SIGMA0,
            state: Mutex::new(EsState::default()),
        }
    }

    /// The number of completed generations — the ablation's counterpart to
    /// [`Cmaes::generation`](atune::cmaes::Cmaes::generation), so a test can
    /// check the two ran comparable searches.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.generation)
    }

    /// The current step size, or `None` before the first sample.
    #[must_use]
    pub fn sigma(&self) -> Option<f64> {
        let state = self.state.lock().ok()?;
        state.initialised.then_some(state.sigma)
    }

    /// Locks the state, mapping a poisoned lock to an error rather than
    /// panicking (also for bench fixtures.
    fn lock_state(&self) -> Result<MutexGuard<'_, EsState>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("isotropic-es state lock was poisoned".into()))
    }

    /// The continuous parameter names of `space`, in schema order.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space declares no continuous dimension — the
    /// real sampler refuses the same space, and an ablation that silently
    /// degenerated into random search would make the sentinel meaningless.
    fn driven_names(space: &SpaceSchema) -> Result<Vec<String>> {
        let names: Vec<String> = space
            .iter()
            .filter(|spec| is_continuous(spec.distribution()))
            .map(|spec| spec.name().to_owned())
            .collect();
        if names.is_empty() {
            return Err(Error::Sampler(
                "isotropic-es has no continuous dimension to search".into(),
            ));
        }
        Ok(names)
    }
}

impl Sampler for IsotropicEs {
    /// The study's declared space, verbatim.
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
    }

    /// Draws one offspring `x = clamp(m + σ·z)` — the CMA-ES draw with `B·D`
    /// deleted — and turns it into an assignment.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no continuous dimension or the lock
    /// is poisoned; [`Error::InvalidSpace`] if a declared distribution is
    /// malformed.
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }
        let driven = Self::driven_names(space)?;

        let point = {
            let mut state = self.lock_state()?;
            state.ensure_initialised(self.sigma0, &driven);
            let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, RNG_TAG));
            let x = state.draw_offspring(&mut rng);
            let generation = state.generation;
            state.pending.insert(
                trial.number.get(),
                Offspring {
                    generation,
                    x: x.clone(),
                },
            );
            x
        };

        let mut next = 0usize;
        for spec in space {
            let value = if is_continuous(spec.distribution()) {
                let coord = point.get(next).copied().unwrap_or(0.5);
                next += 1;
                spec.distribution().from_unit(coord)?
            } else {
                Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?
            };
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }

    /// The uniform fallback for a parameter the relative space did not cover.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// Admits the finished trial's offspring and advances the generation when it
    /// is full — the real sampler's rules (current generation, single objective,
    /// finite loss), minus the bred-coordinate check the oracle never exercises
    /// (no benchmark run enqueues or forks a trial).
    ///
    /// # Errors
    ///
    /// Never: a failure here must not fail the trial.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let Ok(mut state) = self.lock_state() else {
            return Ok(());
        };
        let Some(offspring) = state.pending.remove(&trial.number.get()) else {
            return Ok(());
        };
        if offspring.generation != state.generation {
            return Ok(());
        }
        let Some(value) = trial.single_objective_value() else {
            return Ok(());
        };
        let [direction] = study.directions() else {
            return Ok(());
        };
        let loss = match direction {
            Direction::Minimize => value,
            Direction::Maximize => -value,
        };
        if !loss.is_finite() {
            return Ok(());
        }
        state.admit(loss, offspring.x);
        Ok(())
    }

    /// A no-op: the draws are keyed on the trial's `sampler_seed`.
    fn reseed(&self, _seed: u64) {}
}

/// One in-flight offspring.
#[derive(Debug, Clone)]
struct Offspring {
    /// The generation whose distribution produced it.
    generation: u64,
    /// The unit-space coordinates.
    x: Vec<f64>,
}

/// The ablation's state: everything CMA-ES carries **except** `C` and `p_c`.
#[derive(Debug, Default)]
struct EsState {
    /// Whether the first sample has fixed the dimension.
    initialised: bool,
    /// The number of driven dimensions.
    dim: usize,
    /// The population size `λ`.
    lambda: usize,
    /// The recombination weights (`μ` of them, summing to 1).
    weights: Vec<f64>,
    /// The variance-effective selection mass `μ_eff`.
    mu_eff: f64,
    /// Step-size path cumulation `c_σ`.
    c_sigma: f64,
    /// Step-size damping `d_σ`.
    d_sigma: f64,
    /// `E‖N(0, I)‖`.
    chi_n: f64,
    /// The distribution mean, in unit space.
    mean: Vec<f64>,
    /// The step size `σ`.
    sigma: f64,
    /// The step-size evolution path `p_σ`.
    p_sigma: Vec<f64>,
    /// Completed generations.
    generation: u64,
    /// The current generation's scored offspring, in arrival order.
    population: Vec<(f64, Vec<f64>)>,
    /// Still-in-flight offspring, `trial number → offspring`.
    pending: BTreeMap<u64, Offspring>,
}

impl EsState {
    /// Fixes the dimension, population and starting distribution on first use.
    fn ensure_initialised(&mut self, sigma0: f64, driven: &[String]) {
        if self.initialised {
            return;
        }
        let dim = driven.len();
        let n = exact(dim);
        // λ = 4 + ⌊3 ln d⌋, the real sampler's `default_population_size`.
        let lambda = atune::cmaes::default_population_size(dim);
        let mu = (lambda / 2).max(1);

        let raw: Vec<f64> = (1..=mu)
            .map(|i| f64::midpoint(exact(lambda), 1.0).ln() - exact(i).ln())
            .collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = if sum > 0.0 && sum.is_finite() {
            raw.iter().map(|w| w / sum).collect()
        } else {
            vec![1.0 / exact(mu); mu]
        };
        let sum_squares: f64 = weights.iter().map(|w| w * w).sum();
        let mu_eff = if sum_squares > 0.0 {
            1.0 / sum_squares
        } else {
            1.0
        };

        self.c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        self.d_sigma =
            1.0 + self.c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
        self.chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

        self.dim = dim;
        self.lambda = lambda;
        self.weights = weights;
        self.mu_eff = mu_eff;
        self.mean = vec![0.5; dim];
        self.sigma = sigma0.clamp(SIGMA_MIN, SIGMA_MAX);
        self.p_sigma = vec![0.0; dim];
        self.generation = 0;
        self.population.clear();
        self.pending.clear();
        self.initialised = true;
    }

    /// Draws `dim` standard normals from `rng`, exactly as the real sampler does
    /// (two uniforms per pair, `(1 − u, u)` order, odd `dim` discards the second
    /// deviate of the last pair).
    fn standard_normals(&self, rng: &mut ChaCha8Rng) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.dim);
        while out.len() < self.dim {
            let u1 = 1.0 - rng.random::<f64>();
            let u2 = rng.random::<f64>();
            let (z0, z1) = box_muller(u1, u2);
            out.push(z0);
            if out.len() < self.dim {
                out.push(z1);
            }
        }
        out
    }

    /// `x = clamp(m + σ·z)` — the isotropic draw.
    fn draw_offspring(&self, rng: &mut ChaCha8Rng) -> Vec<f64> {
        let z = self.standard_normals(rng);
        (0..self.dim)
            .map(|i| {
                let mean = self.mean.get(i).copied().unwrap_or(0.5);
                let value = self.sigma.mul_add(z.get(i).copied().unwrap_or(0.0), mean);
                if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            })
            .collect()
    }

    /// Admits a scored offspring and advances when the generation is full.
    fn admit(&mut self, loss: f64, x: Vec<f64>) {
        self.population.push((loss, x));
        if self.population.len() >= self.lambda {
            self.advance_generation();
        }
    }

    /// Rank, recombine, cumulate, adapt `σ` — and nothing else.
    fn advance_generation(&mut self) {
        let dim = self.dim;
        let mut ranked = std::mem::take(&mut self.population);
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        let sigma = self.sigma;
        let steps: Vec<Vec<f64>> = ranked
            .iter()
            .map(|(_, x)| {
                (0..dim)
                    .map(|i| {
                        let xi = x.get(i).copied().unwrap_or(0.5);
                        let m = self.mean.get(i).copied().unwrap_or(0.5);
                        (xi - m) / sigma
                    })
                    .collect()
            })
            .collect();
        let mut y_w = vec![0.0; dim];
        for (k, weight) in self.weights.iter().enumerate() {
            let Some(step) = steps.get(k) else { continue };
            for i in 0..dim {
                if let Some(slot) = y_w.get_mut(i) {
                    *slot += weight * step.get(i).copied().unwrap_or(0.0);
                }
            }
        }

        for i in 0..dim {
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = sigma.mul_add(y_w.get(i).copied().unwrap_or(0.0), *slot);
            }
        }

        // p_σ ← (1−c_σ)p_σ + √(c_σ(2−c_σ)μ_eff)·y_w. With C ≡ I the whitening
        // matrix C^(−1/2) the real sampler applies here is the identity, which is
        // the entire difference between the two step-size controls.
        let gain = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for i in 0..dim {
            if let Some(slot) = self.p_sigma.get_mut(i) {
                *slot =
                    (1.0 - self.c_sigma).mul_add(*slot, gain * y_w.get(i).copied().unwrap_or(0.0));
            }
        }

        self.sigma *=
            ((self.c_sigma / self.d_sigma) * ((norm(&self.p_sigma) / self.chi_n) - 1.0)).exp();
        self.generation = self.generation.saturating_add(1);
        self.sanitize();
    }

    /// Keeps every number finite and in range — the ablation gets the same
    /// no-`NaN` discipline as the real sampler.
    fn sanitize(&mut self) {
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            self.sigma = SIGMA0;
        }
        self.sigma = self.sigma.clamp(SIGMA_MIN, SIGMA_MAX);
        for value in &mut self.mean {
            *value = if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        if self.p_sigma.iter().any(|v| !v.is_finite()) {
            self.p_sigma = vec![0.0; self.dim];
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::IsotropicEs;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::sampler::Sampler;
    use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::TrialMeta;

    fn space() -> SpaceSchema {
        SpaceSchema::new([
            ParamSpec::new("x0", Distribution::float(-1.0, 1.0).unwrap()).unwrap(),
            ParamSpec::new("x1", Distribution::float(-1.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap()
    }

    #[test]
    fn every_draw_is_inside_the_declared_support() {
        let es = IsotropicEs::new();
        let schema = space();
        let view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize],
            Some(schema.clone()),
        );
        for n in 0..32u64 {
            let meta = TrialMeta::derive(TrialId::new(n + 1), TrialNumber::new(n), 7);
            let point = es.sample_relative(&view, &meta, &schema).unwrap();
            for spec in &schema {
                let value = point.get(spec.name()).unwrap();
                assert!(spec.distribution().contains(value), "{value:?} escaped");
            }
        }
    }

    #[test]
    fn the_same_seed_draws_the_same_point() {
        let schema = space();
        let view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize],
            Some(schema.clone()),
        );
        let meta = TrialMeta::derive(TrialId::new(1), TrialNumber::new(0), 11);
        let a = IsotropicEs::new()
            .sample_relative(&view, &meta, &schema)
            .unwrap();
        let b = IsotropicEs::new()
            .sample_relative(&view, &meta, &schema)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn a_space_with_no_continuous_dimension_is_refused() {
        let schema =
            SpaceSchema::new([ParamSpec::new("k", Distribution::int(0, 4).unwrap()).unwrap()])
                .unwrap();
        let view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize],
            Some(schema.clone()),
        );
        let meta = TrialMeta::derive(TrialId::new(1), TrialNumber::new(0), 3);
        assert!(
            IsotropicEs::new()
                .sample_relative(&view, &meta, &schema)
                .is_err()
        );
    }
}
