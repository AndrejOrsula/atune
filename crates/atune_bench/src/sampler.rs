//! The samplers the benchmark surface exposes behind a flag.
//!
//! Exactly the three the gate must guard: the uniform [`Random`] baseline,
//! the quasi-random Sobol [`Qmc`], and the learning [`Tpe`]. Each is built from
//! `atune_core` with its default configuration; the point of the gate is to
//! guard *those* defaults, so the harness deliberately does not expose knobs.

use atune_core::sampler::{Qmc, Random, Sampler, Tpe};
use std::sync::Arc;

/// Which built-in sampler to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// Uniform independent sampling — the baseline every other sampler must beat.
    Random,
    /// The Sobol low-discrepancy (quasi-Monte-Carlo) sequence.
    Sobol,
    /// The Tree-structured Parzen Estimator, the learning sampler.
    Tpe,
}

impl SamplerKind {
    /// Every kind, in a fixed order — for iterating the whole matrix.
    pub const ALL: [Self; 3] = [Self::Random, Self::Sobol, Self::Tpe];

    /// The lowercase flag label (`random`, `sobol`, `tpe`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Sobol => "sobol",
            Self::Tpe => "tpe",
        }
    }

    /// Parses a flag label, accepting `qmc` as an alias of `sobol`.
    ///
    /// # Errors
    ///
    /// Returns the unrecognized label so a caller can report it.
    pub fn parse(label: &str) -> Result<Self, String> {
        match label {
            "random" => Ok(Self::Random),
            "sobol" | "qmc" => Ok(Self::Sobol),
            "tpe" => Ok(Self::Tpe),
            other => Err(other.to_owned()),
        }
    }

    /// Builds a fresh boxed sampler of this kind.
    #[must_use]
    pub fn build(self) -> Arc<dyn Sampler> {
        match self {
            Self::Random => Arc::new(Random::new()),
            Self::Sobol => Arc::new(Qmc::new()),
            Self::Tpe => Arc::new(Tpe::new()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::SamplerKind;

    #[test]
    fn labels_round_trip_and_qmc_is_an_alias() {
        for kind in SamplerKind::ALL {
            assert_eq!(SamplerKind::parse(kind.label()).unwrap(), kind);
        }
        assert_eq!(SamplerKind::parse("qmc").unwrap(), SamplerKind::Sobol);
        assert!(SamplerKind::parse("nope").is_err());
    }

    #[test]
    fn every_kind_builds_a_usable_sampler() {
        for kind in SamplerKind::ALL {
            // Object-safe construction is all we assert here; behaviour is the
            // harness's job.
            let _sampler = kind.build();
        }
    }
}
