//! Deterministic seed derivation.
//!
//! One study seed fans out into every random decision the framework makes.
//! The fan-out is a **pure function** of three inputs — the study seed, the
//! [`TrialNumber`](crate::id::TrialNumber), and a [`Stream`] tag — so a trial
//! draws the same randomness no matter which worker runs it, in which order,
//! or at what time. The [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
//! states the promise this keeps, and how a seed becomes a draw.
//!
//! ```
//! use atune_core::seed::{Stream, seed_for};
//!
//! // Same inputs, same seed — always, everywhere.
//! assert_eq!(seed_for(42, 7, Stream::Sampler), seed_for(42, 7, Stream::Sampler));
//! // Different streams of the same trial never collide.
//! assert_ne!(seed_for(42, 7, Stream::Sampler), seed_for(42, 7, Stream::Objective));
//! ```
//!
//! # Stability
//!
//! The exact bits produced by [`seed_for`] and [`seed_for_name`] are a
//! **public commitment**. They are golden-tested by value; changing either
//! algorithm changes every study's results and is therefore a breaking
//! change.
//!
//! The same applies to the RNG: [`rng_for`] returns a
//! [`ChaCha8Rng`] and nothing else. `StdRng` and
//! `SmallRng` are forbidden in this crate — their algorithms are explicitly
//! *not* stability-guaranteed across `rand` releases, and that exact drift has
//! already broken golden tests elsewhere in this workspace.

use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Which independent stream of randomness a seed is derived for.
///
/// Streams keep concurrent consumers from drawing correlated numbers: a
/// sampler and an objective in the same trial must not share an RNG, or adding
/// one sampler draw would silently change the environment's random seed.
///
/// Each variant maps to a stable `u64` [`tag`](Stream::tag) that feeds the
/// mixing function. Tags are part of the stability commitment described in the
/// [module documentation](self).
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Stream {
    /// Parameter sampling for the trial.
    Sampler,
    /// The objective function's own randomness (environment seeds, network
    /// initialization, …).
    Objective,
    /// Scheduler decisions that need randomness (bracket assignment,
    /// tie-breaking, PBT exploration).
    Scheduler,
    /// The seed a [`Restart`](crate::scheduler::Decision::Restart) child hands
    /// its objective for re-initialization or perturbation noise.
    Restart,
    /// One repetition of a trial evaluated under several seeds — the [RL
    /// multi-seed protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/).
    /// The payload is the replicate index.
    Replicate(u32),
    /// A caller-defined stream. The payload namespaces it; `atune` never
    /// derives from `Custom` itself.
    Custom(u32),
}

impl Stream {
    /// The stable numeric tag of this stream.
    ///
    /// Parameterized variants occupy disjoint 32-bit blocks so that
    /// `Replicate(k)` can never collide with `Custom(k)` or with a plain
    /// variant.
    ///
    /// | Variant | Tag |
    /// |---|---|
    /// | `Sampler` | `1` |
    /// | `Objective` | `2` |
    /// | `Scheduler` | `3` |
    /// | `Restart` | `4` |
    /// | `Replicate(k)` | `2^32 + k` |
    /// | `Custom(k)` | `2^33 + k` |
    #[must_use]
    pub const fn tag(self) -> u64 {
        const REPLICATE_BLOCK: u64 = 1 << 32;
        const CUSTOM_BLOCK: u64 = 2 << 32;
        match self {
            Self::Sampler => 1,
            Self::Objective => 2,
            Self::Scheduler => 3,
            Self::Restart => 4,
            Self::Replicate(k) => REPLICATE_BLOCK + k as u64, // const fn: `u64::from` is not const-stable for u32 here
            Self::Custom(k) => CUSTOM_BLOCK + k as u64,
        }
    }
}

/// The odd 64-bit fractional part of the golden ratio, `2^64 / φ`.
///
/// Used as an additive constant so that "all-zero" inputs still produce
/// well-distributed output.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The `SplitMix64` finalizer (Steele, Lea & Flood 2014).
///
/// A bijection on `u64` with good avalanche behaviour: flipping one input bit
/// flips roughly half the output bits.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derives the seed of one random stream of one trial.
///
/// The algorithm absorbs the three inputs through the `SplitMix64` finalizer in
/// a fixed order:
///
/// ```text
/// h = mix(study_seed ^ GOLDEN_GAMMA)
/// h = mix(h ^ (trial_number + GOLDEN_GAMMA))
/// h = mix(h ^ (stream.tag() + GOLDEN_GAMMA))
/// ```
///
/// (additions wrap). Every step is a bijection, so distinct inputs at any one
/// position stay distinct; the golden-ratio constant keeps the common
/// `study_seed = 0`, `trial_number = 0` case from degenerating.
///
/// `trial_number` is the **per-study** ordinal
/// ([`TrialNumber`](crate::id::TrialNumber)), never the storage-global
/// [`TrialId`](crate::id::TrialId).
///
/// # Stability
///
/// The output values are frozen; see the [module documentation](self).
#[must_use]
pub const fn seed_for(study_seed: u64, trial_number: u64, stream: Stream) -> u64 {
    let mut h = mix(study_seed ^ GOLDEN_GAMMA);
    h = mix(h ^ trial_number.wrapping_add(GOLDEN_GAMMA));
    mix(h ^ stream.tag().wrapping_add(GOLDEN_GAMMA))
}

/// The 64-bit FNV-1a offset basis (Fowler–Noll–Vo, 1991).
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// The 64-bit FNV-1a prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over raw bytes.
///
/// Chosen for being tiny, dependency-free and — the only property that matters
/// here — *exactly specified*, so the same name hashes to the same number on
/// every platform and every compiler version. It is not a cryptographic hash
/// and is not used as one.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Derives the seed of one **named parameter** from a base seed.
///
/// The algorithm hashes the name with FNV-1a and absorbs it through
/// the same `SplitMix64` finalizer [`seed_for`] uses:
///
/// ```text
/// h = mix(base ^ GOLDEN_GAMMA)
/// h = mix(h ^ (fnv1a(name.as_bytes()) + GOLDEN_GAMMA))
/// ```
///
/// (the addition wraps).
///
/// # Why this exists
///
/// This is what makes a sampled value depend on **(sampler seed, parameter
/// name)** and on nothing else — in particular not on the *order* parameters
/// are drawn in, nor on which other parameters the search space happens to
/// contain. Drawing sequentially from one per-trial RNG would key every value
/// on its position instead, with three consequences this function avoids:
///
/// - adding, removing or reordering a parameter would resample **every** other
///   parameter of every trial, silently invalidating a study's history;
/// - [`Sampler::sample_relative`](crate::sampler::Sampler::sample_relative) and
///   [`sample_independent`](crate::sampler::Sampler::sample_independent) could
///   not agree on a value, because one knows the joint space and the other does
///   not;
/// - the value of a parameter would depend on how much of the space the
///   sampler happened to be asked for.
///
/// `base` is normally
/// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), which is
/// itself `seed_for(study_seed, trial_number, Stream::Sampler)`. The two
/// functions therefore compose into "a parameter's randomness is a pure
/// function of `(study seed, trial number, parameter name)`".
///
/// ```
/// use atune_core::seed::seed_for_name;
///
/// // Pure in both arguments…
/// assert_eq!(seed_for_name(7, "lr"), seed_for_name(7, "lr"));
/// // …and separating in both.
/// assert_ne!(seed_for_name(7, "lr"), seed_for_name(7, "batch"));
/// assert_ne!(seed_for_name(7, "lr"), seed_for_name(8, "lr"));
/// ```
///
/// # Stability
///
/// The output values are frozen exactly as [`seed_for`]'s are: they are
/// golden-tested by value, and changing them is a breaking change. See the
/// [module documentation](self).
#[must_use]
pub fn seed_for_name(base: u64, name: &str) -> u64 {
    let h = mix(base ^ GOLDEN_GAMMA);
    mix(h ^ fnv1a(name.as_bytes()).wrapping_add(GOLDEN_GAMMA))
}

/// Builds the pinned RNG for one random stream of one trial.
///
/// Equivalent to `rng_from_seed(seed_for(study_seed, trial_number, stream))`.
///
/// ```
/// use atune_core::seed::{Stream, rng_for};
/// use rand::RngExt;
///
/// let mut a = rng_for(1, 0, Stream::Sampler);
/// let mut b = rng_for(1, 0, Stream::Sampler);
/// assert_eq!(a.random::<u64>(), b.random::<u64>());
/// ```
#[must_use]
pub fn rng_for(study_seed: u64, trial_number: u64, stream: Stream) -> ChaCha8Rng {
    rng_from_seed(seed_for(study_seed, trial_number, stream))
}

/// Builds the pinned RNG from an already-derived seed.
///
/// Use this when the seed came from somewhere else — for example the
/// precomputed [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed)
/// that the study loop hands to samplers.
#[must_use]
pub fn rng_from_seed(seed: u64) -> ChaCha8Rng {
    use rand::SeedableRng;

    ChaCha8Rng::seed_from_u64(seed)
}

#[cfg(test)]
mod tests {
    use super::Stream;
    use rand::RngExt;
    use rand_chacha::ChaCha8Rng;
    use std::collections::HashSet;

    /// GOLDEN VALUES — DO NOT EDIT TO MAKE A CHANGED IMPLEMENTATION PASS.
    ///
    /// These bits are a public stability commitment
    /// If a change to
    /// [`seed_for`] makes this test fail, the change is a **breaking change**:
    /// every existing study would resample differently. It must be released as
    /// a breaking change before the constants below may be updated.
    #[test]
    fn seed_for_golden_values() {
        // (study_seed, trial_number, stream, expected)
        let cases: &[(u64, u64, Stream, u64)] = &[
            (0, 0, Stream::Sampler, 0x7848_2dbe_776f_39d9),
            (0, 0, Stream::Objective, 0x8bef_0ccc_4301_2459),
            (0, 0, Stream::Scheduler, 0x350c_6bb0_e776_9a5a),
            (0, 0, Stream::Replicate(0), 0x67bd_7102_0c27_8212),
            (0, 0, Stream::Replicate(7), 0x79ab_8123_2097_c4ab),
            (0, 0, Stream::Custom(0), 0x1d45_f2d3_5ed5_46bb),
            (0, 0, Stream::Custom(42), 0xcf97_a3f7_2686_600a),
            (0, 1, Stream::Sampler, 0x18b5_8535_b742_4b72),
            (1, 0, Stream::Sampler, 0x96fb_94c2_130b_109a),
            (12345, 7, Stream::Sampler, 0x2a5c_ed5d_840b_dcfd),
            (12345, 7, Stream::Objective, 0x859e_a996_d3b3_524b),
            (12345, 7, Stream::Scheduler, 0x3480_ae7e_a62c_ce31),
        ];
        for &(study_seed, number, stream, expected) in cases {
            assert_eq!(
                super::seed_for(study_seed, number, stream),
                expected,
                "seed_for({study_seed}, {number}, {stream:?}) drifted"
            );
        }
    }

    /// GOLDEN VALUES — DO NOT EDIT TO MAKE A CHANGED IMPLEMENTATION PASS.
    ///
    /// Same commitment as [`seed_for_golden_values`]: these bits decide what
    /// every named parameter of every study is sampled to, so changing them
    /// resamples the world and needs a decisions-log entry first.
    #[test]
    fn seed_for_name_golden_values() {
        // (base, name, expected)
        let cases: &[(u64, &str, u64)] = &[
            (0, "", 0x6fd5_7f14_dcfd_8249),
            (0, "lr", 0x7661_a325_a1e5_9fdc),
            (0, "batch", 0x418f_e87c_cbe8_651c),
            (1, "lr", 0xe45d_8548_0774_3045),
            (12345, "learning_rate", 0xadc0_c58e_3cab_1f5c),
            (u64::MAX, "x", 0xe193_2692_708a_1f9e),
            // Non-ASCII names hash over UTF-8 bytes, not chars.
            (0, "λ", 0xe109_fee8_ba37_70c0),
        ];
        for &(base, name, expected) in cases {
            assert_eq!(
                super::seed_for_name(base, name),
                expected,
                "seed_for_name({base}, {name:?}) drifted"
            );
        }
    }

    /// The design point of the whole per-name scheme: a name's seed depends on
    /// the name and the base seed, and on nothing else — not on how many other
    /// names exist, nor on the order they are asked for in.
    #[test]
    fn seed_for_name_is_order_and_context_free() {
        let base = super::seed_for(42, 3, Stream::Sampler);
        let names = ["lr", "batch", "momentum", "amp", "layers"];

        let forward: Vec<u64> = names
            .iter()
            .map(|n| super::seed_for_name(base, n))
            .collect();
        let backward: Vec<u64> = names
            .iter()
            .rev()
            .map(|n| super::seed_for_name(base, n))
            .rev()
            .collect();
        assert_eq!(forward, backward, "draw order must not matter");

        // Asking for one name in isolation gives the same answer as asking for
        // it as part of a wide space.
        assert_eq!(super::seed_for_name(base, "momentum"), forward[2]);
    }

    #[test]
    fn distinct_names_give_distinct_seeds() {
        let mut seen = HashSet::new();
        for base in 0..4_u64 {
            for index in 0..256_u32 {
                let name = format!("param_{index}");
                assert!(
                    seen.insert(super::seed_for_name(base, &name)),
                    "collision at ({base}, {name})"
                );
            }
        }
        // Names that differ only in one byte, and prefixes of one another.
        let distinct: HashSet<u64> = ["a", "b", "ab", "ba", "aa", "", " "]
            .into_iter()
            .map(|name| super::seed_for_name(7, name))
            .collect();
        assert_eq!(distinct.len(), 7);
    }

    /// The tags are part of the same commitment as the seeds above.
    #[test]
    fn stream_tags_are_stable_and_disjoint() {
        assert_eq!(Stream::Sampler.tag(), 1);
        assert_eq!(Stream::Objective.tag(), 2);
        assert_eq!(Stream::Scheduler.tag(), 3);
        assert_eq!(Stream::Restart.tag(), 4);
        assert_eq!(Stream::Replicate(0).tag(), 1 << 32);
        assert_eq!(Stream::Custom(0).tag(), 2 << 32);
        assert_ne!(Stream::Replicate(1).tag(), Stream::Custom(1).tag());
        assert_ne!(Stream::Replicate(u32::MAX).tag(), Stream::Custom(0).tag());
    }

    #[test]
    fn distinct_inputs_give_distinct_seeds() {
        let mut seen = HashSet::new();
        for study_seed in 0..4_u64 {
            for number in 0..64_u64 {
                for stream in [
                    Stream::Sampler,
                    Stream::Objective,
                    Stream::Scheduler,
                    Stream::Replicate(0),
                    Stream::Replicate(1),
                    Stream::Custom(0),
                ] {
                    assert!(
                        seen.insert(super::seed_for(study_seed, number, stream)),
                        "collision at ({study_seed}, {number}, {stream:?})"
                    );
                }
            }
        }
    }

    #[test]
    fn seed_derivation_is_pure() {
        assert_eq!(
            super::seed_for(9, 3, Stream::Sampler),
            super::seed_for(9, 3, Stream::Sampler)
        );
        assert_ne!(
            super::seed_for(9, 3, Stream::Sampler),
            super::seed_for(3, 9, Stream::Sampler)
        );
    }

    /// The RNG stream must be reproducible and must depend on the seed.
    #[test]
    fn rng_is_pinned_and_reproducible() {
        let draw = |rng: &mut ChaCha8Rng| -> [u64; 4] {
            [rng.random(), rng.random(), rng.random(), rng.random()]
        };
        let a = draw(&mut super::rng_for(7, 2, Stream::Sampler));
        let b = draw(&mut super::rng_for(7, 2, Stream::Sampler));
        let c = draw(&mut super::rng_for(7, 3, Stream::Sampler));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(
            a,
            draw(&mut super::rng_from_seed(super::seed_for(
                7,
                2,
                Stream::Sampler
            )))
        );
    }

    /// A golden for the RNG wiring itself: catches a silent `rand`/`rand_chacha`
    /// algorithm change, which is exactly the drift this test guards against.
    #[test]
    fn rng_first_draw_golden() {
        let mut rng = super::rng_from_seed(0);
        assert_eq!(rng.random::<u64>(), 0xb585_f767_a79a_3b6c);
    }
}
