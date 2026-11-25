//! The PBT-lite policy engine — a deterministic scalar-perturbation tuner.
//!
//! The second in-loop policy: each cluster is a
//! *continuous* knob rather than a set of discrete arms. Every `period` rounds
//! the policy looks at whether the just-finished period's mean return improved on
//! the previous period's and perturbs each knob multiplicatively — like PBT's
//! *explore* step, but with **no forking and no RNG**. The perturbation direction
//! is deterministic: keep climbing the same way while a period improves, reverse
//! when it does not. That is a reproducible hill-climb, not a random resample, so
//! the whole trajectory is a pure function of the reward stream.
//!
//! Direction-aware through [`Direction::is_better`]; allocation-free on the hot
//! path (fixed per-cluster scalars, a running period sum/count — no history
//! buffer).
// See `docs/concepts/determinism.md` for the reproducibility guarantees.

use crate::direction::Direction;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// One continuous knob's state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct PbtCluster {
    /// The current live value the knob suggests.
    current: f64,
    /// The feasible lower bound (the minimum of the declared values).
    lo: f64,
    /// The feasible upper bound (the maximum of the declared values).
    hi: f64,
    /// Whether the last perturbation went up (`×up`) or down (`×down`).
    dir_up: bool,
}

/// The PBT-lite engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PbtEngine {
    /// One knob per cluster, in declaration order.
    clusters: Vec<PbtCluster>,
    /// The perturbation period, in rounds.
    period: u32,
    /// The multiplicative *explore up* factor (`> 1` typically).
    up: f64,
    /// The multiplicative *explore down* factor (`< 1` typically).
    down: f64,
    /// Sum of returns seen in the current, not-yet-closed period.
    period_sum: f64,
    /// Count of returns seen in the current period.
    period_count: u32,
    /// The previous closed period's mean return, or `None` before the first
    /// period closes.
    prev_mean: Option<f64>,
}

impl PbtEngine {
    /// Builds the engine from each cluster's declared values.
    ///
    /// The knob starts at each cluster's **first** value and is clamped to the
    /// `[min, max]` of its values; the initial perturbation direction alternates
    /// by cluster index so several knobs do not move in lockstep.
    pub(crate) fn new(cluster_values: &[Vec<f64>], period: u32, up: f64, down: f64) -> Self {
        let clusters: Vec<PbtCluster> = cluster_values
            .iter()
            .enumerate()
            .map(|(index, values)| {
                let current = values.first().copied().unwrap_or(0.0);
                let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                PbtCluster {
                    current: current.clamp(lo, hi),
                    lo,
                    hi,
                    dir_up: index % 2 == 0,
                }
            })
            .collect();
        Self {
            clusters,
            period,
            up,
            down,
            period_sum: 0.0,
            period_count: 0,
            prev_mean: None,
        }
    }

    /// Writes each knob's current value into `out`. Allocation-free.
    pub(crate) fn select(&self, out: &mut [f64]) {
        for (cluster, slot) in self.clusters.iter().zip(out.iter_mut()) {
            *slot = cluster.current;
        }
    }

    /// Accumulates `reward` into the current period; at a period boundary,
    /// perturbs every knob. Allocation-free.
    pub(crate) fn observe(&mut self, direction: Direction, reward: f64) {
        self.period_sum += reward;
        self.period_count += 1;
        if self.period_count < self.period {
            return;
        }
        let this_mean = self.period_sum / f64::from(self.period_count);
        // No previous period ⇒ treat as "improving" and keep exploring outward.
        let improved = self
            .prev_mean
            .is_none_or(|prev| direction.is_better(this_mean, prev));
        for cluster in &mut self.clusters {
            if !improved {
                cluster.dir_up = !cluster.dir_up;
            }
            let factor = if cluster.dir_up { self.up } else { self.down };
            cluster.current = (cluster.current * factor).clamp(cluster.lo, cluster.hi);
        }
        self.prev_mean = Some(this_mean);
        self.period_sum = 0.0;
        self.period_count = 0;
    }

    /// Records the address and capacity of every heap buffer, so a test can prove
    /// the hot path reallocated none of them.
    #[cfg(test)]
    pub(crate) fn buffer_fingerprint(&self, out: &mut Vec<(usize, usize)>) {
        out.push((self.clusters.as_ptr().addr(), self.clusters.capacity()));
    }

    /// `true` if `other` describes the same period, explore factors and
    /// clusters with the same bounds — the policy a snapshot must match to be
    /// restorable into this engine.
    ///
    /// The factors and bounds are compared bit for bit: a restore adopts the
    /// snapshot's engine whole, so a mismatch would silently retune the policy
    /// or move a knob outside the range this tuner was built with.
    pub(crate) fn same_shape(&self, other: &Self) -> bool {
        self.period == other.period
            && self.up.to_bits() == other.up.to_bits()
            && self.down.to_bits() == other.down.to_bits()
            && self.clusters.len() == other.clusters.len()
            && self
                .clusters
                .iter()
                .zip(&other.clusters)
                .all(|(a, b)| a.lo.to_bits() == b.lo.to_bits() && a.hi.to_bits() == b.hi.to_bits())
    }

    /// Refuses decoded snapshot state outside the policy's live invariants.
    pub(crate) fn validate_restored_state(&self) -> Result<()> {
        if self.period == 0 || self.period_count >= self.period {
            return Err(Error::Storage(
                "online snapshot: PbtLite period count is outside its period".into(),
            ));
        }
        if !self.period_sum.is_finite() || self.prev_mean.is_some_and(|mean| !mean.is_finite()) {
            return Err(Error::Storage(
                "online snapshot: PbtLite has a non-finite reward aggregate".into(),
            ));
        }
        if self.period_count == 0 && self.period_sum != 0.0 {
            return Err(Error::Storage(
                "online snapshot: PbtLite has a reward sum without period observations".into(),
            ));
        }
        for (cluster_index, cluster) in self.clusters.iter().enumerate() {
            Self::validate_cluster_restored_state(cluster_index, cluster)?;
        }
        Ok(())
    }

    fn validate_cluster_restored_state(cluster_index: usize, cluster: &PbtCluster) -> Result<()> {
        if !cluster.current.is_finite()
            || !cluster.lo.is_finite()
            || !cluster.hi.is_finite()
            || cluster.lo > cluster.hi
            || cluster.current < cluster.lo
            || cluster.current > cluster.hi
        {
            return Err(Error::Storage(format!(
                "online snapshot: PbtLite cluster {cluster_index} has a current value outside its finite bounds"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "unit tests compare exact reproduced constants"
)]
mod tests {
    use super::PbtEngine;
    use crate::study::Direction;

    /// Within a period the knob does not move; at the boundary it perturbs.
    #[test]
    fn perturbs_only_at_period_boundaries() {
        // One knob starting at 1.0 in [0.1, 10.0], period 2, up 1.5 / down 0.5.
        let mut engine = PbtEngine::new(&[vec![1.0, 0.1, 10.0]], 2, 1.5, 0.5);
        let mut out = [0.0];

        engine.select(&mut out);
        assert_eq!(out[0], 1.0, "starts at the first declared value");
        engine.observe(Direction::Maximize, 1.0); // period not closed yet
        engine.select(&mut out);
        assert_eq!(out[0], 1.0, "unchanged mid-period");

        engine.observe(Direction::Maximize, 1.0); // closes period 1 (first period)
        engine.select(&mut out);
        // First period: prev_mean is None ⇒ improving ⇒ keep dir_up (index 0 → up).
        assert_eq!(out[0], 1.5, "first boundary perturbs up (×1.5)");
    }

    /// A worsening period reverses the perturbation direction.
    #[test]
    fn reverses_direction_when_a_period_worsens() {
        let mut engine = PbtEngine::new(&[vec![1.0, 0.1, 10.0]], 1, 2.0, 0.5);
        let mut out = [0.0];

        // Period 1 (mean 1.0): first period → improving → up. current 1→2.
        engine.observe(Direction::Maximize, 1.0);
        engine.select(&mut out);
        assert_eq!(out[0], 2.0);

        // Period 2 (mean 5.0 > 1.0): improving → keep up. current 2→4.
        engine.observe(Direction::Maximize, 5.0);
        engine.select(&mut out);
        assert_eq!(out[0], 4.0);

        // Period 3 (mean 3.0 < 5.0): worsened → reverse to down. current 4→2.
        engine.observe(Direction::Maximize, 3.0);
        engine.select(&mut out);
        assert_eq!(out[0], 2.0, "a worse period flips the knob's direction");
    }

    /// Minimize flips the notion of "improved": a lower period mean is better.
    #[test]
    fn minimize_treats_lower_period_mean_as_improvement() {
        let mut engine = PbtEngine::new(&[vec![1.0, 0.1, 10.0]], 1, 2.0, 0.5);
        let mut out = [0.0];
        engine.observe(Direction::Minimize, 5.0); // first period → up → 1→2
        engine.select(&mut out);
        assert_eq!(out[0], 2.0);
        engine.observe(Direction::Minimize, 3.0); // 3 < 5 improves → keep up → 2→4
        engine.select(&mut out);
        assert_eq!(out[0], 4.0);
        engine.observe(Direction::Minimize, 9.0); // 9 > 3 worsens → reverse → 4→2
        engine.select(&mut out);
        assert_eq!(out[0], 2.0);
    }

    #[test]
    fn restored_state_accepts_finite_reward_aggregates() {
        let mut engine = PbtEngine::new(&[vec![1.0, 0.1, 10.0]], 2, 1.5, 0.5);
        engine.period_count = 1;
        engine.period_sum = 2.0;
        engine.prev_mean = Some(1.0);

        engine
            .validate_restored_state()
            .expect("finite aggregate state is valid");
    }

    #[test]
    fn restored_state_rejects_non_finite_reward_aggregates() {
        let expected = "storage: online snapshot: PbtLite has a non-finite reward aggregate";
        let mut non_finite_sum = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        non_finite_sum.period_sum = f64::INFINITY;
        assert_eq!(
            non_finite_sum
                .validate_restored_state()
                .unwrap_err()
                .to_string(),
            expected
        );

        let mut non_finite_previous_mean = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        non_finite_previous_mean.prev_mean = Some(f64::NAN);
        assert_eq!(
            non_finite_previous_mean
                .validate_restored_state()
                .unwrap_err()
                .to_string(),
            expected
        );
    }

    #[test]
    fn restored_state_rejects_reward_sum_without_observations() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.period_sum = 0.25;

        assert_eq!(
            engine.validate_restored_state().unwrap_err().to_string(),
            "storage: online snapshot: PbtLite has a reward sum without period observations"
        );
    }

    #[test]
    fn restored_state_rejects_a_non_finite_lower_bound() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].lo = f64::NAN;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("NaN lower bound is invalid")
                .to_string(),
            "storage: online snapshot: PbtLite cluster 0 has a current value outside its finite bounds"
        );
    }

    #[test]
    fn restored_state_rejects_a_non_finite_upper_bound() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].hi = f64::INFINITY;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("infinite upper bound is invalid")
                .to_string(),
            "storage: online snapshot: PbtLite cluster 0 has a current value outside its finite bounds"
        );
    }

    #[test]
    fn restored_state_accepts_a_single_value_bound() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].lo = 1.0;
        engine.clusters[0].hi = 1.0;

        engine
            .validate_restored_state()
            .expect("a value equal to both finite bounds is valid");
    }

    #[test]
    fn restored_state_rejects_reversed_bounds() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].lo = 2.0;
        engine.clusters[0].hi = 1.0;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("reversed bounds are invalid")
                .to_string(),
            "storage: online snapshot: PbtLite cluster 0 has a current value outside its finite bounds"
        );
    }

    #[test]
    fn restored_state_rejects_a_current_value_below_its_lower_bound() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].current = 0.5;
        engine.clusters[0].lo = 1.0;
        engine.clusters[0].hi = 2.0;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("value below lower bound is invalid")
                .to_string(),
            "storage: online snapshot: PbtLite cluster 0 has a current value outside its finite bounds"
        );
    }

    #[test]
    fn restored_state_accepts_a_current_value_at_its_upper_bound() {
        let mut engine = PbtEngine::new(&[vec![1.0]], 2, 1.5, 0.5);
        engine.clusters[0].current = 2.0;
        engine.clusters[0].lo = 1.0;
        engine.clusters[0].hi = 2.0;

        engine
            .validate_restored_state()
            .expect("a value equal to its finite upper bound is valid");
    }
}
