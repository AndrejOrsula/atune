//! Synthetic learning curves — the raw material of the scheduler oracle.
//!
//! A scheduler (a pruner is the degenerate case,
//! `docs/extending/scheduler.md`) decides a running trial's fate from the
//! intermediate values it streams. To test that decision *without* an actual
//! training run, this module fabricates those streams: a [`LearningCurve`] is a
//! deterministic function of `(kind, seed, step)`, so a whole benchmark is
//! reproducible from one study seed (`docs/concepts/determinism.md`).
//!
//! The families mirror the shapes RL curves actually take:
//!
//! - **monotone-saturating** — `floor + (asymptote − floor)·(1 − e^(−rate·t))`,
//!   the archetypal `a − b·e^(−c·t)` learning curve;
//! - **noisy around a trend** — the same trend plus a bounded deterministic
//!   wobble, so a set of curves can differ *only* by their noise;
//! - **deceptive** — rises fast to a low plateau (best early, mediocre late);
//! - **slow starter** — rises slowly to a high asymptote (worst early, best
//!   late).
//!
//! Everything is a **maximization**-friendly return curve by construction (values
//! climb toward the asymptote), but the numbers carry no direction of their own —
//! the [`Direction`](atune_core::study::Direction) lives on the study the
//! [`scheduler_bench`](crate::scheduler_bench) driver builds, and the same curves
//! serve a minimizing study unchanged.

/// A synthetic learning curve: a deterministic value at each resource step.
///
/// Build one with a named constructor and read it with
/// [`value_at`](LearningCurve::value_at). Every constructor is `const`-friendly
/// data, and the value is a pure function of the step (and, for the noisy
/// family, a seed), so a curve is trivially reproducible and cheap to evaluate
/// inside the objective's inner loop.
#[derive(Debug, Clone, PartialEq)]
pub enum LearningCurve {
    /// The monotone-saturating trend `floor + (asymptote − floor)·(1 − e^(−rate·t))`,
    /// plus deterministic noise of amplitude `noise` (zero for a smooth curve).
    ///
    /// `rate` controls how fast the curve approaches `asymptote`: large `rate`
    /// saturates almost immediately (a fast learner), small `rate` climbs slowly
    /// (a slow starter). With `asymptote == floor` the trend is flat at that
    /// level, which — with a non-zero `noise` — is a pure-noise curve.
    Saturating {
        /// The value the trend approaches as the step grows.
        asymptote: f64,
        /// The saturation rate; larger climbs faster.
        rate: f64,
        /// The value at step zero (the trend's floor).
        floor: f64,
        /// The amplitude of the deterministic wobble added to the trend.
        noise: f64,
    },
    /// An explicit `(step, value)` table — the most knowable curve of all, for
    /// hand-verified oracle scenarios.
    ///
    /// The points must be in ascending step order. A query lands on the value of
    /// the largest listed step that is `<= step` (a right-continuous step
    /// function); a query below the first listed step returns the first value;
    /// an empty table is `NaN` everywhere.
    Table {
        /// The `(step, value)` knots, ascending by step.
        points: Vec<(u64, f64)>,
    },
}

impl LearningCurve {
    /// A smooth monotone-saturating curve rising from `0` toward `asymptote`.
    #[must_use]
    pub const fn new_with_saturating(asymptote: f64, rate: f64) -> Self {
        Self::Saturating {
            asymptote,
            rate,
            floor: 0.0,
            noise: 0.0,
        }
    }

    /// A saturating trend with a bounded deterministic wobble of amplitude
    /// `noise` (in the same units as the value).
    #[must_use]
    pub const fn new_with_noisy(asymptote: f64, rate: f64, noise: f64) -> Self {
        Self::Saturating {
            asymptote,
            rate,
            floor: 0.0,
            noise,
        }
    }

    /// A flat trend at `level` plus deterministic noise of amplitude `noise`.
    ///
    /// A set of these with distinct per-trial seeds differs **only** by its
    /// noise — the fixture the variance-aware pruner must not prune.
    #[must_use]
    pub const fn new_with_noisy_flat(level: f64, noise: f64) -> Self {
        Self::Saturating {
            asymptote: level,
            rate: 1.0,
            floor: level,
            noise,
        }
    }

    /// The **deceptive** family: rises fast (high `rate`) to a **low** plateau.
    ///
    /// Best early, mediocre late — the shape a myopic pruner is tempted to
    /// promote and a good one eventually catches once the late bloomers overtake
    /// it. A convenience wrapper over [`saturating`](LearningCurve::new_with_saturating).
    #[must_use]
    pub const fn new_with_deceptive(plateau: f64) -> Self {
        Self::new_with_saturating(plateau, 2.0)
    }

    /// The **slow-starter** family: rises slowly (low `rate`) to a **high**
    /// asymptote.
    ///
    /// Worst early, best late — the trial a pruner must not cut so long as it is
    /// above the pruning bar at the rungs it passes.
    #[must_use]
    pub const fn new_with_slow_starter(asymptote: f64) -> Self {
        Self::new_with_saturating(asymptote, 0.35)
    }

    /// An explicit `(step, value)` table (see [`Table`](LearningCurve::Table)).
    pub fn new_with_table<I>(points: I) -> Self
    where
        I: IntoIterator<Item = (u64, f64)>,
    {
        Self::Table {
            points: points.into_iter().collect(),
        }
    }

    /// The curve's value at `step`, under the noise realization keyed by `seed`.
    ///
    /// `seed` is consulted only by the noisy family; a smooth curve or a table
    /// ignores it, so its value depends on the step alone.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark steps are tiny, far inside f64's exact-integer range"
    )]
    pub fn value_at(&self, step: u64, seed: u64) -> f64 {
        match self {
            Self::Saturating {
                asymptote,
                rate,
                floor,
                noise,
            } => {
                let t = step as f64;
                let trend = (asymptote - floor).mul_add(1.0 - (-rate * t).exp(), *floor);
                if *noise == 0.0 {
                    trend
                } else {
                    noise.mul_add(unit_noise(seed, step), trend)
                }
            }
            Self::Table { points } => table_value(points, step),
        }
    }
}

/// A curve tagged with the role it plays in a scenario, for readable assertions.
///
/// The label is carried through onto every [`TrialOutcome`](crate::scheduler_bench::TrialOutcome)
/// so a test can assert against `"winner"` or `"dominated"` rather than a bare
/// trial number.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledCurve {
    /// The role this curve plays (`"winner"`, `"deceptive"`, `"dominated"`, …).
    pub label: String,
    /// The curve itself.
    pub curve: LearningCurve,
}

impl LabeledCurve {
    /// Tags `curve` with `label`.
    #[must_use]
    pub fn new(label: impl Into<String>, curve: LearningCurve) -> Self {
        Self {
            label: label.into(),
            curve,
        }
    }

    /// `count` copies of `curve`, all tagged `label` — an easy way to build a
    /// baseline population or a bank of identically-distributed noisy curves.
    #[must_use]
    pub fn repeated(label: &str, curve: &LearningCurve, count: usize) -> Vec<Self> {
        (0..count)
            .map(|_| Self::new(label, curve.clone()))
            .collect()
    }
}

/// The value of an ascending `(step, value)` table at `step`.
///
/// Right-continuous: the value of the largest listed step `<= step`, the first
/// value below the table, `NaN` for an empty table. Total — never panics.
fn table_value(points: &[(u64, f64)], step: u64) -> f64 {
    let Some(&(_, first)) = points.first() else {
        return f64::NAN;
    };
    let mut value = first;
    for &(s, v) in points {
        if s <= step {
            value = v;
        } else {
            break;
        }
    }
    value
}

/// A per-trial noise seed, so replicated curves get **independent** noise from
/// one study seed.
///
/// The driver derives `noise_seed(study_seed, trial_number)` for each trial and
/// hands it to [`LearningCurve::value_at`]; two trials of the same noisy curve
/// therefore share a *trend* but not a *realization*, which is exactly "differ
/// only by noise".
#[must_use]
pub fn noise_seed(seed: u64, number: u64) -> u64 {
    splitmix64(seed ^ splitmix64(number.wrapping_add(1)))
}

/// A bounded deterministic wobble in `[-1, 1)`, keyed by `(seed, step)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "only the top 53 bits are taken, which form an exact f64 mantissa"
)]
fn unit_noise(seed: u64, step: u64) -> f64 {
    let hashed = splitmix64(seed ^ splitmix64(step.wrapping_add(0x9E37_79B9)));
    // The high 53 bits map exactly onto an f64 in [0, 1); rescale to [-1, 1).
    let unit = (hashed >> 11) as f64 / ((1_u64 << 53) as f64);
    2.0_f64.mul_add(unit, -1.0)
}

/// The `SplitMix64` finalizer — a fast, well-distributed integer mix.
///
/// Used only to fabricate reproducible benchmark noise, never as a study seed
/// (that is [`seed_for`](atune_core::seed::seed_for)'s job) and never as a
/// cryptographic hash. The PBT, online and DEHB benches draw their noise
/// through this same function.
pub(crate) const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "unit tests compare exact constants")]
mod tests {
    use super::{LabeledCurve, LearningCurve, noise_seed, splitmix64, unit_noise};

    #[test]
    fn saturating_is_monotone_and_approaches_its_asymptote() {
        let curve = LearningCurve::new_with_saturating(100.0, 0.5);
        assert_eq!(curve.value_at(0, 0), 0.0, "starts at the floor");
        let mut previous = f64::NEG_INFINITY;
        for step in 0..50 {
            let value = curve.value_at(step, 0);
            assert!(value >= previous, "monotone non-decreasing at {step}");
            assert!(value <= 100.0, "never exceeds the asymptote");
            previous = value;
        }
        assert!(
            curve.value_at(50, 0) > 99.0,
            "close to the asymptote by step 50"
        );
    }

    #[test]
    fn deceptive_beats_slow_starter_early_and_loses_late() {
        let deceptive = LearningCurve::new_with_deceptive(50.0);
        let slow = LearningCurve::new_with_slow_starter(100.0);
        assert!(
            deceptive.value_at(1, 0) > slow.value_at(1, 0),
            "deceptive leads at step 1"
        );
        assert!(
            slow.value_at(9, 0) > deceptive.value_at(9, 0),
            "the slow starter is ahead by step 9"
        );
    }

    #[test]
    fn noise_is_bounded_deterministic_and_per_trial_independent() {
        let curve = LearningCurve::new_with_noisy_flat(50.0, 8.0);
        // Deterministic: same seed and step, same value.
        assert_eq!(curve.value_at(3, 42), curve.value_at(3, 42));
        // Bounded: the trend is 50, noise amplitude 8 -> within [42, 58].
        for step in 0..10 {
            for number in 0..20 {
                let value = curve.value_at(step, noise_seed(7, number));
                assert!(
                    (42.0..58.0).contains(&value),
                    "noise stays in band: {value}"
                );
            }
        }
        // Per-trial independence: two trials of the SAME curve differ.
        let a = curve.value_at(3, noise_seed(7, 0));
        let b = curve.value_at(3, noise_seed(7, 1));
        assert_ne!(a, b, "distinct trials get distinct noise");
    }

    #[test]
    fn a_table_is_right_continuous_and_total() {
        let curve = LearningCurve::new_with_table([(1, 10.0), (3, 20.0), (9, 30.0)]);
        assert_eq!(
            curve.value_at(0, 0),
            10.0,
            "below the first knot -> first value"
        );
        assert_eq!(curve.value_at(1, 0), 10.0);
        assert_eq!(curve.value_at(2, 0), 10.0, "carried forward from step 1");
        assert_eq!(curve.value_at(3, 0), 20.0);
        assert_eq!(
            curve.value_at(100, 0),
            30.0,
            "carried forward from the last knot"
        );
        // An empty table is NaN everywhere, not a panic.
        assert!(LearningCurve::new_with_table([]).value_at(5, 0).is_nan());
    }

    #[test]
    fn unit_noise_stays_in_range_and_splitmix_is_stable() {
        for seed in 0..1000 {
            let noise = unit_noise(seed, seed % 7);
            assert!((-1.0..1.0).contains(&noise));
        }
        // A fixed check value pins the mixer so the noise is reproducible.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn labeled_curves_repeat_cleanly() {
        let bank =
            LabeledCurve::repeated("noise", &LearningCurve::new_with_noisy_flat(50.0, 5.0), 4);
        assert_eq!(bank.len(), 4);
        assert!(bank.iter().all(|c| c.label == "noise"));
    }
}
