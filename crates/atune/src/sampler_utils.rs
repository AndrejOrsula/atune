use atune_core::error::Result;
use atune_core::sampler::{Qmc, Random, Sampler};
use atune_core::space::{Assignment, Distribution, ParamValue};
#[cfg(any(feature = "carbs", feature = "pb2"))]
use atune_core::study::Direction;
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;

/// Clamp a positive candidate count to the configured maximum.
pub(crate) const fn clamp_candidate_count(candidates: usize, max: usize) -> usize {
    if candidates < 1 {
        1
    } else if candidates > max {
        max
    } else {
        candidates
    }
}

/// The space-filling fallback GP-EI and CARBS use below their warmup floor,
/// for a study they do not model, and whenever a fit is degenerate: the
/// deterministic [`Qmc`] draw in sorted-name dimension order. That order is both
/// samplers' established fallback, kept when `Qmc`'s default became
/// declaration order.
pub(crate) fn warmup_draw(
    study: &StudyView,
    trial: &TrialMeta,
    space: &atune_core::space::SpaceSchema,
) -> Result<Assignment> {
    Qmc::new()
        .with_schema_order(false)
        .sample_relative(study, trial, space)
}

/// Draw an uncovered parameter independently from its named seeded stream.
pub(crate) fn sample_independent(
    trial: &TrialMeta,
    name: &str,
    dist: &Distribution,
) -> Result<ParamValue> {
    Random::new().draw(trial.sampler_seed, name, dist)
}

/// A value oriented so **higher is better** for either direction — the frame
/// CARBS's performance model and PB2's improvement rate are computed in.
#[cfg(any(feature = "carbs", feature = "pb2"))]
pub(crate) fn orient(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => value,
        Direction::Minimize => -value,
    }
}

#[cfg(test)]
mod tests {
    use super::clamp_candidate_count;

    #[test]
    fn candidate_count_clamps_both_bounds() {
        assert_eq!(clamp_candidate_count(0, 512), 1);
        assert_eq!(clamp_candidate_count(1, 512), 1);
        assert_eq!(clamp_candidate_count(512, 512), 512);
        assert_eq!(clamp_candidate_count(513, 512), 512);
    }
}
