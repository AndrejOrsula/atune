use crate::crowdless_nsga2::CrowdlessNsga2;
use crate::sampler::SamplerKind;
use atune_core::Result;
use atune_core::sampler::Nsga2;
use atune_core::sampler::Nsga3;
use atune_core::sampler::Sampler;
use atune_core::sampler::Tpe;
use std::sync::Arc;

// =================================================================== the searchers

/// Which searcher a [`run`](super::run) drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoSearcher {
    /// Uniform independent sampling — the baseline every claim is measured
    /// against.
    Random,
    /// The Tree-structured Parzen Estimator at its **defaults**. Recorded
    /// honestly rather than omitted: default [`Tpe`] is *not*
    /// multi-objective-aware — with more than one direction it falls back to
    /// the uniform [`Random`](atune_core::sampler::Random) draw (the legacy
    /// behavior [`Tpe::with_hssp`] documents), so on these problems it samples
    /// exactly what [`Random`](MoSearcher::Random) samples. The MOTPE split is
    /// the opt-in [`TpeHssp`](MoSearcher::TpeHssp).
    Tpe,
    /// The real [`Nsga2`].
    Nsga2,
    /// The regression sentinel: NSGA-II with **crowding distance deleted**
    /// ([`CrowdlessNsga2`]).
    CrowdBlind,
    /// [`Tpe`] with the opt-in Optuna 5-style multi-objective split
    /// ([`Tpe::with_hssp`]): nondomination-rank fronts, HSSP (exact
    /// hypervolume subset selection) on the partial front — MOTPE. Measured by
    /// the `atune-mo-suite` harness, not gated by the oracle.
    TpeHssp,
    /// The opt-in reference-point [`Nsga3`], at the same population as
    /// [`Nsga2`](MoSearcher::Nsga2). Measured by the `atune-mo-suite` harness,
    /// not gated by the oracle.
    Nsga3,
}

impl MoSearcher {
    /// Every searcher, in a fixed order.
    pub const ALL: [Self; 4] = [Self::Random, Self::Tpe, Self::Nsga2, Self::CrowdBlind];

    /// The arms the `atune-mo-suite` measurement harness runs by default, in a
    /// fixed order: the baseline, both TPE configurations, and both genetic
    /// algorithms. Separate from [`ALL`](MoSearcher::ALL), which is the
    /// oracle's gated set and stays unchanged.
    pub const MEASURED: [Self; 5] = [
        Self::Random,
        Self::Tpe,
        Self::TpeHssp,
        Self::Nsga2,
        Self::Nsga3,
    ];

    /// Every searcher this module can build, in a fixed order.
    pub const EVERY: [Self; 6] = [
        Self::Random,
        Self::Tpe,
        Self::TpeHssp,
        Self::Nsga2,
        Self::Nsga3,
        Self::CrowdBlind,
    ];

    /// The searcher whose [`label`](MoSearcher::label) is `label`, if any.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::EVERY
            .into_iter()
            .find(|searcher| searcher.label() == label)
    }

    /// The lowercase label used in reports and assertion messages.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Nsga2 => "nsga2",
            Self::CrowdBlind => "nsga2-no-crowding",
            Self::TpeHssp => "tpe-hssp",
            Self::Nsga3 => "nsga3",
        }
    }

    /// Builds a fresh sampler of this kind.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if `population`
    /// is outside the legal range (the population-based kinds only).
    pub fn build(self, population: usize) -> Result<Arc<dyn Sampler>> {
        Ok(match self {
            Self::Random => SamplerKind::Random.build(),
            Self::Tpe => SamplerKind::Tpe.build(),
            Self::Nsga2 => Arc::new(Nsga2::try_new_with_population_size(population)?),
            Self::CrowdBlind => Arc::new(CrowdlessNsga2::try_new_with_population_size(population)?),
            Self::TpeHssp => Arc::new(Tpe::new().with_hssp(true)),
            Self::Nsga3 => Arc::new(Nsga3::try_new_with_population_size(population)?),
        })
    }
}
