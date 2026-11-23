//! The pure test-function kernels more than one bench evaluates.
//!
//! Each kernel is the bare formula at a point already in its own frame: the
//! callers keep their own shifts, rotations, bounds, and dimension handling, and
//! only the arithmetic lives here, so [`Problem`](crate::problem::Problem) and
//! [`Landscape`](crate::cmaes_bench::Landscape) evaluate the same function bit
//! for bit.

use std::f64::consts::PI;

/// The **sphere**, `Σ xᵢ²`; minimum `0` at the origin.
pub(crate) fn sphere(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// The **Rastrigin** function, `10·n + Σ (xᵢ² − 10·cos(2π·xᵢ))`; minimum `0`
/// at the origin.
///
/// `n` is the dimension term as the caller counts it: the callers disagree on
/// an empty point (one clamps the count at `1`), so the count stays theirs.
pub(crate) fn rastrigin(n: f64, x: &[f64]) -> f64 {
    10.0 * n
        + x.iter()
            .map(|v| v.mul_add(*v, -10.0 * (2.0 * PI * v).cos()))
            .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use crate::cmaes_bench::Landscape;
    use crate::problem::Problem;
    use atune_core::space::{Assignment, ParamValue};
    use std::f64::consts;

    /// Points covering the origin, signs, the box edges, and a non-finite input.
    fn points() -> Vec<Vec<f64>> {
        vec![
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, -2.5, 3.75],
            vec![-5.12, 5.12, 0.1, -0.3],
            vec![1.0e-9, -4.999, 2.0],
            vec![f64::NAN, 1.0],
        ]
    }

    fn assignment(x: &[f64]) -> Assignment {
        x.iter()
            .enumerate()
            .map(|(i, v)| (format!("x{i}"), ParamValue::F64(*v)))
            .collect()
    }

    #[test]
    fn kernels_match_the_formulas_they_replaced_bit_for_bit() {
        for x in points().into_iter().chain([Vec::new()]) {
            let sphere_ref: f64 = x.iter().map(|v| v * v).sum();
            assert_eq!(super::sphere(&x).to_bits(), sphere_ref.to_bits(), "{x:?}");
            #[expect(
                clippy::cast_precision_loss,
                reason = "the test dimensions are tiny; casting to f64 is exact"
            )]
            let n = x.len() as f64;
            let rastrigin_ref = 10.0 * n
                + x.iter()
                    .map(|v| v.mul_add(*v, -10.0 * (2.0 * consts::PI * v).cos()))
                    .sum::<f64>();
            assert_eq!(
                super::rastrigin(n, &x).to_bits(),
                rastrigin_ref.to_bits(),
                "{x:?}"
            );
        }
        // The empty point keeps each caller's own dimension term.
        assert_eq!(super::rastrigin(1.0, &[]).to_bits(), 10.0_f64.to_bits());
    }

    #[test]
    fn problem_and_landscape_evaluate_the_shared_kernels() {
        let finite_points = points()
            .into_iter()
            .filter(|x| x.iter().all(|v| v.is_finite()));
        for x in finite_points {
            let dim = x.len();
            #[expect(
                clippy::cast_precision_loss,
                reason = "the test dimensions are tiny; casting to f64 is exact"
            )]
            let n = dim as f64;
            let at = assignment(&x);
            assert_eq!(
                Problem::new_with_sphere(dim).eval(&at).to_bits(),
                super::sphere(&x).to_bits()
            );
            assert_eq!(
                Problem::new_with_rastrigin(dim).eval(&at).to_bits(),
                super::rastrigin(n, &x).to_bits()
            );
            // The landscapes shift their minimizer: evaluate at `shift + x`, so
            // the kernel sees `x` back up to the subtraction's rounding.
            let frame = |landscape: &Landscape| -> (Assignment, Vec<f64>) {
                let shift = landscape.shift();
                let moved: Vec<f64> = shift.iter().zip(&x).map(|(c, v)| c + v).collect();
                let frame: Vec<f64> = moved.iter().zip(shift).map(|(m, c)| m - c).collect();
                (assignment(&moved), frame)
            };
            let landscape = Landscape::try_new_with_sphere(dim).unwrap();
            let (at, y) = frame(&landscape);
            assert_eq!(landscape.eval(&at).to_bits(), super::sphere(&y).to_bits());
            let landscape = Landscape::try_new_with_rastrigin(dim).unwrap();
            let (at, y) = frame(&landscape);
            assert_eq!(
                landscape.eval(&at).to_bits(),
                super::rastrigin(n, &y).to_bits()
            );
        }
    }
}
