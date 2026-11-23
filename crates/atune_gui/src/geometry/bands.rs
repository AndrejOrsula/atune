//! View 2 — per-seed band curves (the unique multi-seed view).
//!
//! A multi-seed trial evaluates one configuration under several seeds; each seed
//! reports its own learning curve. This view draws every seed's curve plus the
//! **min/max band** across seeds — the spread the trial-level aggregate hides.
//! Data is the trial's replicate fan
//! ([`FrozenTrial::replicates`](atune_core::trial::FrozenTrial::replicates), each
//! a [`ReplicateResult`](atune_core::seed_protocol::ReplicateResult) with its own
//! `intermediates`), which the app fills from
//! [`Study::trial_with_fan`](atune_core::study::Study::trial_with_fan) for a
//! loaded study and the demo sets directly.

use super::shared::P;
use atune_core::trial::FrozenTrial;

/// One seed's learning curve for objective `obj`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SeedCurve {
    /// The seed this replicate ran under.
    pub seed: u64,
    /// `(step, value)` reports in step order. Falls back to a single point at
    /// the replicate's final value when it reported no intermediates.
    pub points: Vec<(f64, f64)>,
}

/// The per-seed curves of a trial's replicate fan, for objective `obj`.
///
/// Empty when the trial carries no fan (a single-seed trial) or reports nothing
/// for `obj`.
pub(crate) fn seed_curves(trial: &FrozenTrial, obj: usize) -> Vec<SeedCurve> {
    if obj != 0 {
        return Vec::new();
    }
    trial
        .replicates
        .iter()
        .filter_map(|rep| {
            // The painter is the scalar band view. Reject a partially written
            // or multi-objective replicate rather than plotting one component
            // of an objective vector whose declared width is unknown here.
            if rep.values.len() != 1
                || rep
                    .intermediates
                    .iter()
                    .any(|report| report.values.len() != 1)
            {
                return None;
            }
            let mut points: Vec<(f64, f64)> = rep
                .intermediates
                .iter()
                .filter_map(|report| report.values.get(obj).map(|v| (as_f64(report.step), *v)))
                .filter(|(_, v)| v.is_finite())
                .collect();
            if points.is_empty() {
                let final_value = rep.value(obj).filter(|v| v.is_finite())?;
                points.push((0.0, final_value));
            }
            Some(SeedCurve {
                seed: rep.seed,
                points,
            })
        })
        .collect()
}

/// The min / max / mean band across seeds at one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BandStat {
    /// The step this statistic is taken at.
    pub step: f64,
    /// The lowest current value across the seeds that have started by `step`.
    pub lo: f64,
    /// The highest current value across the seeds that have started by `step`.
    pub hi: f64,
    /// The mean current value across the seeds that have started by `step`.
    pub mean: f64,
}

/// The min/max/mean envelope of a set of seed curves, one [`BandStat`] per step at
/// which any seed reported, in ascending step order.
///
/// The seeds are overlaid on the **union** of their step grids, and at each step
/// every seed that has started (reported at or before that step) contributes its
/// most-recent value, **carried forward**. So a seed that reported on a coarser
/// grid still contributes at the finer steps in between, and a step where only one
/// seed happens to report no longer collapses the band to a false zero-width line.
/// On an aligned grid — every seed reporting at every step, the common case and
/// what the demo's fans use — carry-forward is exactly the per-step min/max/mean.
pub(crate) fn band_envelope(curves: &[SeedCurve]) -> Vec<BandStat> {
    // Collect every reported step (sorted, deduplicated by bit pattern).
    let mut steps: Vec<f64> = curves
        .iter()
        .flat_map(|c| c.points.iter().map(|(s, _)| *s))
        .collect();
    steps.sort_by(f64::total_cmp);
    steps.dedup();

    // One cursor per seed over its points in ascending step order, advanced as
    // the union grid ascends, so each seed is walked once rather than rescanned
    // per step. The stable sort keeps equal steps in report order, so the point
    // just before the cursor is the carry-forward value: the latest report at
    // the greatest step at or before the current one. A NaN step is never at or
    // before any step, so it is dropped here and never queried below.
    let sorted: Vec<Vec<(f64, f64)>> = curves
        .iter()
        .map(|curve| {
            let mut points: Vec<(f64, f64)> = curve
                .points
                .iter()
                .copied()
                .filter(|(s, _)| !s.is_nan())
                .collect();
            points.sort_by(|(a, _), (b, _)| a.total_cmp(b));
            points
        })
        .collect();
    let mut cursors = vec![0_usize; sorted.len()];
    let mut values: Vec<f64> = Vec::with_capacity(sorted.len());

    let mut envelope = Vec::with_capacity(steps.len());
    for step in steps {
        if step.is_nan() {
            continue;
        }
        // The seeds' current values in curve order: the same values, summed
        // in the same order, as a per-step rescan, so every float is too.
        values.clear();
        for (points, cursor) in sorted.iter().zip(&mut cursors) {
            while points.get(*cursor).is_some_and(|(s, _)| *s <= step) {
                *cursor += 1;
            }
            if let Some((_, value)) = cursor.checked_sub(1).and_then(|last| points.get(last)) {
                values.push(*value);
            }
        }
        if values.is_empty() {
            continue;
        }
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = values.iter().sum::<f64>() / as_f64_len(values.len());
        envelope.push(BandStat { step, lo, hi, mean });
    }
    envelope
}

/// The screen-independent geometry of the band view.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BandsGeometry {
    /// One polyline per seed curve.
    pub curves: Vec<Vec<P>>,
    /// The mean polyline across seeds.
    pub mean: Vec<P>,
    /// The lower edge of the min/max band, one point per step, left→right.
    pub lo: Vec<P>,
    /// The upper edge of the min/max band, one point per step, left→right
    /// (aligned with [`Self::lo`], so consecutive `(lo, hi)` pairs form the
    /// quads the app fills the band with).
    pub hi: Vec<P>,
    /// The min/max band as a closed polygon (lo left→right, then hi right→left).
    pub band: Vec<P>,
    /// The step range spanned, `(lo, hi)`.
    pub x_range: (f64, f64),
    /// The value range spanned, `(lo, hi)`.
    pub y_range: (f64, f64),
}

/// Maps seed curves and their envelope into the normalized plot box.
pub(crate) fn bands_geometry(curves: &[SeedCurve]) -> BandsGeometry {
    let envelope = band_envelope(curves);
    let (x_lo, x_hi) =
        super::shared::bounds(curves.iter().flat_map(|c| c.points.iter().map(|(s, _)| *s)));
    let (y_lo, y_hi) =
        super::shared::bounds(curves.iter().flat_map(|c| c.points.iter().map(|(_, v)| *v)));
    let map = |step: f64, value: f64| {
        P::new(
            super::shared::norm(step, x_lo, x_hi),
            super::shared::norm(value, y_lo, y_hi),
        )
    };

    let curve_lines: Vec<Vec<P>> = curves
        .iter()
        .map(|c| c.points.iter().map(|(s, v)| map(*s, *v)).collect())
        .collect();
    let mean: Vec<P> = envelope.iter().map(|b| map(b.step, b.mean)).collect();
    let lo: Vec<P> = envelope.iter().map(|b| map(b.step, b.lo)).collect();
    let hi: Vec<P> = envelope.iter().map(|b| map(b.step, b.hi)).collect();

    let mut band: Vec<P> = lo.clone();
    band.extend(hi.iter().rev().copied());

    BandsGeometry {
        curves: curve_lines,
        mean,
        lo,
        hi,
        band,
        x_range: (x_lo, x_hi),
        y_range: (y_lo, y_hi),
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "resource steps and small replicate counts are exactly representable in f64"
)]
fn as_f64(step: u64) -> f64 {
    step as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the number of replicates in a fan is tiny"
)]
fn as_f64_len(len: usize) -> f64 {
    len as f64
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use super::{BandStat, SeedCurve};
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::seed_protocol::ReplicateResult;
    use atune_core::trial::{FrozenTrial, Intermediate, TrialState};

    fn fan_trial() -> FrozenTrial {
        let mut t = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        t.state = TrialState::Complete;
        // Two seeds, three aligned steps.
        let mut a = ReplicateResult::new(0, 100, vec![0.2]);
        a.intermediates = vec![
            Intermediate {
                step: 1,
                values: vec![1.0],
            },
            Intermediate {
                step: 2,
                values: vec![0.6],
            },
            Intermediate {
                step: 3,
                values: vec![0.2],
            },
        ];
        let mut b = ReplicateResult::new(1, 200, vec![0.4]);
        b.intermediates = vec![
            Intermediate {
                step: 1,
                values: vec![1.4],
            },
            Intermediate {
                step: 2,
                values: vec![0.8],
            },
            Intermediate {
                step: 3,
                values: vec![0.4],
            },
        ];
        t.replicates = vec![a, b];
        t
    }

    #[test]
    fn envelope_is_the_min_max_mean_across_seeds_per_step() {
        let curves = super::seed_curves(&fan_trial(), 0);
        assert_eq!(curves.len(), 2);
        let env = super::band_envelope(&curves);
        let [first_step, _, third_step] = env.as_slice() else {
            panic!("three aligned steps");
        };
        // Step 1: seeds 1.0 and 1.4.
        assert_eq!(first_step.lo, 1.0);
        assert_eq!(first_step.hi, 1.4);
        assert_eq!(first_step.mean, 1.2);
        // Step 3: seeds 0.2 and 0.4.
        assert_eq!(third_step.lo, 0.2);
        assert_eq!(third_step.hi, 0.4);
    }

    #[test]
    fn geometry_closes_the_band_polygon() {
        let curves = super::seed_curves(&fan_trial(), 0);
        let geo = super::bands_geometry(&curves);
        // One polyline per seed, and the band polygon has 2 points per step.
        assert_eq!(geo.curves.len(), 2);
        assert_eq!(geo.band.len(), 6);
        assert_eq!(geo.y_range, (0.2, 1.4));
        assert_eq!(geo.x_range, (1.0, 3.0));
    }

    #[test]
    fn a_replicate_without_intermediates_falls_back_to_its_final_value() {
        let mut t = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        t.state = TrialState::Complete;
        t.replicates = vec![ReplicateResult::new(0, 7, vec![0.9])];
        let curves = super::seed_curves(&t, 0);
        let [curve] = curves.as_slice() else {
            panic!("expected one seed curve");
        };
        assert_eq!(curve.points, vec![(0.0, 0.9)]);
    }

    /// RAGGED per-seed step grids do not pinch the band to a false zero-width line.
    /// Seed A reports at 1,2,3; seed B only at 1,3. At step 2 the old
    /// exact-step envelope collapsed to A alone (zero spread, implying agreement);
    /// carry-forward keeps B's step-1 value, so the band still spans both seeds.
    #[test]
    fn ragged_grids_do_not_pinch_the_band() {
        let mut t = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        t.state = TrialState::Complete;
        let mut a = ReplicateResult::new(0, 100, vec![0.5]);
        a.intermediates = vec![
            Intermediate {
                step: 1,
                values: vec![0.5],
            },
            Intermediate {
                step: 2,
                values: vec![0.5],
            },
            Intermediate {
                step: 3,
                values: vec![0.5],
            },
        ];
        let mut b = ReplicateResult::new(1, 200, vec![0.9]);
        // No step 2.
        b.intermediates = vec![
            Intermediate {
                step: 1,
                values: vec![0.9],
            },
            Intermediate {
                step: 3,
                values: vec![0.9],
            },
        ];
        t.replicates = vec![a, b];

        let env = super::band_envelope(&super::seed_curves(&t, 0));
        assert_eq!(env.len(), 3, "union grid {{1,2,3}}");
        let step2 = env.iter().find(|s| s.step == 2.0).expect("step 2 present");
        // Carry-forward: A=0.5 (reported), B=0.9 (carried from step 1) → real spread.
        assert_eq!(step2.lo, 0.5);
        assert_eq!(
            step2.hi, 0.9,
            "the band must not pinch to a false zero width"
        );
    }

    #[test]
    fn the_demo_has_a_trial_with_a_multi_seed_fan() {
        let data = &demo::demo_studies()[0];
        let with_fan = data
            .view
            .all()
            .find(|t| t.replicates.len() >= 2)
            .expect("the demo bundles a multi-seed fan for the band view");
        let curves = super::seed_curves(with_fan, 0);
        assert!(curves.len() >= 2, "several seeds to draw a band across");
        assert_ne!(super::band_envelope(&curves), [] as [BandStat; 0]);
    }

    #[test]
    fn a_replicate_with_wrong_objective_arity_is_omitted_from_scalar_curves() {
        let mut t = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        t.state = TrialState::Complete;
        let mut replicate = ReplicateResult::new(0, 7, vec![0.9, 1.1]);
        replicate.intermediates = vec![Intermediate {
            step: 1,
            values: vec![0.8, 1.2],
        }];
        t.replicates = vec![replicate];

        assert!(
            super::seed_curves(&t, 0).is_empty(),
            "a scalar band must not accept a multi-objective replicate"
        );
    }

    /// The per-step rescan the cursor walk replaced, kept as the reference.
    fn rescanned_envelope(curves: &[SeedCurve]) -> Vec<BandStat> {
        fn value_at_or_before(curve: &SeedCurve, step: f64) -> Option<f64> {
            curve
                .points
                .iter()
                .filter(|(s, _)| *s <= step)
                .max_by(|(a, _), (b, _)| a.total_cmp(b))
                .map(|(_, v)| *v)
        }
        let mut steps: Vec<f64> = curves
            .iter()
            .flat_map(|c| c.points.iter().map(|(s, _)| *s))
            .collect();
        steps.sort_by(f64::total_cmp);
        steps.dedup();
        steps
            .into_iter()
            .filter_map(|step| {
                let values: Vec<f64> = curves
                    .iter()
                    .filter_map(|c| value_at_or_before(c, step))
                    .collect();
                if values.is_empty() {
                    return None;
                }
                let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mean = values.iter().sum::<f64>() / super::as_f64_len(values.len());
                Some(BandStat { step, lo, hi, mean })
            })
            .collect()
    }

    fn bits(envelope: &[BandStat]) -> Vec<[u64; 4]> {
        envelope
            .iter()
            .map(|b| {
                [
                    b.step.to_bits(),
                    b.lo.to_bits(),
                    b.hi.to_bits(),
                    b.mean.to_bits(),
                ]
            })
            .collect()
    }

    /// The cursor walk is bit-identical to the per-step rescan on staggered
    /// starts, duplicate and unsorted steps, signed zeros, a NaN step and
    /// values whose sum depends on the summation order.
    #[test]
    fn the_cursor_envelope_equals_the_rescan_bit_for_bit() {
        let curve = |seed: u64, points: &[(f64, f64)]| SeedCurve {
            seed,
            points: points.to_vec(),
        };
        let cases: Vec<Vec<SeedCurve>> = vec![
            vec![],
            vec![curve(0, &[])],
            // Staggered starts: seed 1 starts at 3, seed 2 at 6.
            vec![
                curve(0, &[(1.0, 0.1), (2.0, 0.7), (4.0, 0.3), (8.0, 0.2)]),
                curve(1, &[(3.0, 1e16), (5.0, 1.0), (8.0, -1e16)]),
                curve(2, &[(6.0, 0.3), (7.0, 0.6)]),
            ],
            // Duplicate steps keep the latest report at that step.
            vec![
                curve(0, &[(1.0, 0.5), (1.0, 0.9), (2.0, 0.4), (2.0, 0.1)]),
                curve(1, &[(2.0, 0.2), (2.0, 0.3), (3.0, 0.8)]),
            ],
            // Out of order, with a duplicate reported before an earlier step.
            vec![
                curve(0, &[(3.0, 0.3), (1.0, 0.1), (3.0, 0.33), (2.0, 0.2)]),
                curve(1, &[(2.0, 1.0), (0.0, 2.0)]),
            ],
            // Signed zeros compare equal but order apart.
            vec![
                curve(0, &[(0.0, 0.5), (-0.0, 0.25), (1.0, 0.75)]),
                curve(1, &[(-0.0, 1.5), (0.0, 1.25)]),
            ],
            // A NaN step is never at or before anything.
            vec![
                curve(0, &[(f64::NAN, 9.0), (1.0, 0.5), (2.0, 0.6)]),
                curve(1, &[(-f64::NAN, 7.0), (2.0, 0.1)]),
            ],
        ];
        for (index, curves) in cases.iter().enumerate() {
            assert_eq!(
                bits(&super::band_envelope(curves)),
                bits(&rescanned_envelope(curves)),
                "case {index}"
            );
        }
        // The staggered case omits the late seeds before their first points.
        let staggered = super::band_envelope(&cases[2]);
        assert_eq!(staggered[0].lo, 0.1);
        assert_eq!(staggered[0].hi, 0.1);
        assert_eq!(staggered.len(), 8);
    }
}
