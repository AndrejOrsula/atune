//! The clustered sliding-window UCB bandit — the `Mabc`/ULTHO policy's engine.
//!
//! One [`MabcCluster`] per named hyperparameter, each holding a small set of
//! discrete candidate values (the *arms*). A round picks, per cluster, the arm
//! that maximizes the UCB1 index over a **sliding window** of the last `window`
//! rounds, then credits the round's return to whichever arm was active. Over a
//! non-stationary reward (the whole point of in-loop tuning) the window lets the
//! bandit *forget* — an arm that stops being pulled has its windowed count decay
//! to zero, which re-inflates its exploration term and re-triggers exploration,
//! so the choice tracks a drifting optimum.
//!
//! # The exact rule (pinned; the exact golden checks it by value)
//!
//! Let `n_i` be arm `i`'s pull count **within the window** and `s_i` its summed
//! (direction-signed) reward within the window, and `t = Σ n_i` the number of
//! rounds currently in the window. The selected arm is
//!
//! ```text
//! argmax_i  UCB(i)          UCB(i) = +∞                         if n_i = 0
//!                           UCB(i) = s_i/n_i + c·√(ln t / n_i)   otherwise
//! ```
//!
//! with ties (including several unpulled arms) broken by the **lowest arm
//! index**. Rewards are stored already multiplied by the direction sign (`+1`
//! maximize, `−1` minimize), so selection is a pure `argmax` and one code path
//! serves both directions.
//!
//! # Hot path
//!
//! Both [`select`](MabcEngine::select) and [`observe`](MabcEngine::observe) are
//! `O(clusters × arms)` (arms is a small constant) and **allocation-free**,
//! except that `observe` rescans a cluster's window, `O(window)`, on the
//! exceptional path where a reward sum stops being finite: the
//! per-arm stats and the fixed-capacity ring buffer are sized once at
//! construction, and the hot path only mutates them in place — no `Vec` growth,
//! no `Box`, no `format!`. The
//! `the_hot_path_reallocates_nothing` test pins this: every buffer keeps its
//! exact address and capacity across 10 000 rounds (a counting global allocator
//! is impossible under the crate's `#![forbid(unsafe_code)]`).
use crate::direction::Direction;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// One arm's windowed statistics: how many of the last `window` rounds pulled
/// it, and the sum of the (direction-signed) rewards over exactly those rounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct Arm {
    /// Pulls of this arm within the current window.
    win_count: u32,
    /// Sum of direction-signed rewards credited to this arm within the window.
    win_sum: f64,
}

/// One named hyperparameter and its discrete-arm bandit state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct MabcCluster {
    /// The candidate values (arms); index `active`/ring entries point in here.
    values: Vec<f64>,
    /// Per-arm windowed statistics, `arms.len() == values.len()`.
    arms: Vec<Arm>,
    /// Ring buffer of the last up-to-`window` `(arm_index, signed_reward)`
    /// rounds, so an aged-out round can be subtracted from its arm's stats.
    /// Preallocated to `window` and never grown.
    ring: Vec<(usize, f64)>,
    /// Next write position in `ring` (modulo `window`).
    ring_head: usize,
    /// Current ring occupancy (`≤ window`); this is `t`, the windowed round total.
    ring_len: u32,
    /// The arm the last [`select`](MabcEngine::select) chose — what
    /// [`observe`](MabcEngine::observe) credits.
    active: usize,
}

/// The clustered sliding-window UCB engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct MabcEngine {
    /// One bandit per cluster, in declaration order.
    clusters: Vec<MabcCluster>,
    /// The sliding-window length (rounds).
    window: u32,
    /// The UCB exploration constant `c`.
    c: f64,
}

impl MabcEngine {
    /// Builds the engine from each cluster's arm values.
    ///
    /// `window ≥ 1` and every `values` non-empty are the caller's (builder's)
    /// contract; this allocates the ring and per-arm tables once, here.
    pub(crate) fn new(cluster_values: &[Vec<f64>], window: u32, c: f64) -> Self {
        let ring_cap = window as usize;
        let clusters: Vec<MabcCluster> = cluster_values
            .iter()
            .map(|values| MabcCluster {
                values: values.clone(),
                arms: vec![
                    Arm {
                        win_count: 0,
                        win_sum: 0.0,
                    };
                    values.len()
                ],
                ring: vec![(0_usize, 0.0_f64); ring_cap],
                ring_head: 0,
                ring_len: 0,
                active: 0,
            })
            .collect();
        Self {
            clusters,
            window,
            c,
        }
    }

    /// Writes each cluster's UCB-selected arm value into `out` and records it as
    /// that cluster's active arm. Allocation-free.
    pub(crate) fn select(&mut self, out: &mut [f64]) {
        for (cluster, slot) in self.clusters.iter_mut().zip(out.iter_mut()) {
            // t = the number of rounds currently in the window; ln 1 = 0 keeps the
            // very first pulled-arm comparison well defined.
            let ln_t = f64::from(cluster.ring_len.max(1)).ln();
            let mut best_idx = 0_usize;
            let mut best_ucb = f64::NEG_INFINITY;
            for (idx, arm) in cluster.arms.iter().enumerate() {
                let ucb = if arm.win_count == 0 {
                    // Unpulled arms first — the classic UCB1 initialization.
                    f64::INFINITY
                } else {
                    let n = f64::from(arm.win_count);
                    // Rewards are pre-signed, so this is a pure maximization.
                    self.c.mul_add((ln_t / n).sqrt(), arm.win_sum / n)
                };
                // Strict `>` keeps the lowest index on a tie (deterministic).
                if ucb > best_ucb {
                    best_ucb = ucb;
                    best_idx = idx;
                }
            }
            cluster.active = best_idx;
            if let Some(&value) = cluster.values.get(best_idx) {
                *slot = value;
            }
        }
    }

    /// Credits `reward` (direction-signed here) to every cluster's active arm,
    /// sliding the window forward by one round. Allocation-free.
    pub(crate) fn observe(&mut self, direction: Direction, reward: f64) {
        let signed = super::direction_sign(direction) * reward;
        let window = self.window as usize;
        for cluster in &mut self.clusters {
            observe_cluster(cluster, self.window, window, signed);
        }
    }

    /// Records the address and capacity of every heap buffer, so a test can prove
    /// the hot path reallocated none of them.
    #[cfg(test)]
    pub(crate) fn buffer_fingerprint(&self, out: &mut Vec<(usize, usize)>) {
        for cluster in &self.clusters {
            out.push((cluster.values.as_ptr().addr(), cluster.values.capacity()));
            out.push((cluster.arms.as_ptr().addr(), cluster.arms.capacity()));
            out.push((cluster.ring.as_ptr().addr(), cluster.ring.capacity()));
        }
    }

    /// `true` if `other` describes the same window, exploration constant and
    /// clusters with the same candidate values, arm for arm — the shape a
    /// snapshot must match to be restorable into this engine.
    ///
    /// The values are compared bit for bit, not only counted: a snapshot's arm
    /// statistics are credit for *its* candidates, so adopting them under other
    /// values would silently swap what each arm means, and a restore adopts the
    /// snapshot's values, so even `-0.0` against `0.0` is a different shape.
    /// The exploration constant is compared bit for bit for the same reason.
    pub(crate) fn same_shape(&self, other: &Self) -> bool {
        self.window == other.window
            && self.c.to_bits() == other.c.to_bits()
            && self.clusters.len() == other.clusters.len()
            && self.clusters.iter().zip(&other.clusters).all(|(a, b)| {
                a.values.len() == b.values.len()
                    && a.values
                        .iter()
                        .zip(&b.values)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
            })
    }

    /// Refuses decoded snapshot state that cannot be represented by this
    /// engine's fixed-capacity sliding windows.
    pub(crate) fn validate_restored_state(&self) -> Result<()> {
        for (cluster_index, cluster) in self.clusters.iter().enumerate() {
            self.validate_cluster_restored_state(cluster_index, cluster)?;
        }
        Ok(())
    }

    fn validate_cluster_restored_state(
        &self,
        cluster_index: usize,
        cluster: &MabcCluster,
    ) -> Result<()> {
        let window = self.window as usize;
        self.validate_cluster_shape(cluster_index, cluster, window)?;
        let counts = self.cluster_ring_counts(cluster_index, cluster, window)?;
        for (arm_index, (arm, &ring_count)) in cluster.arms.iter().zip(&counts).enumerate() {
            if arm.win_count != ring_count || !arm.win_sum.is_finite() {
                return Err(Error::Storage(format!(
                    "online snapshot: Mabc cluster {cluster_index} arm {arm_index} disagrees with its ring"
                )));
            }
        }
        Ok(())
    }

    fn validate_cluster_shape(
        &self,
        cluster_index: usize,
        cluster: &MabcCluster,
        window: usize,
    ) -> Result<()> {
        if cluster.values.is_empty() || cluster.arms.len() != cluster.values.len() {
            return Err(Error::Storage(format!(
                "online snapshot: Mabc cluster {cluster_index} has inconsistent values and arms"
            )));
        }
        if cluster.ring.len() != window {
            return Err(Error::Storage(format!(
                "online snapshot: Mabc cluster {cluster_index} ring capacity does not match its window"
            )));
        }
        if cluster.ring_head >= window {
            return Err(Error::Storage(format!(
                "online snapshot: Mabc cluster {cluster_index} ring head is outside its window"
            )));
        }
        if cluster.ring_len > self.window
            || (cluster.ring_len < self.window && cluster.ring_head != cluster.ring_len as usize)
        {
            return Err(Error::Storage(format!(
                "online snapshot: Mabc cluster {cluster_index} has inconsistent ring occupancy"
            )));
        }
        if cluster.active >= cluster.arms.len() {
            return Err(Error::Storage(format!(
                "online snapshot: Mabc cluster {cluster_index} active arm is out of range"
            )));
        }
        Ok(())
    }

    fn cluster_ring_counts(
        &self,
        cluster_index: usize,
        cluster: &MabcCluster,
        window: usize,
    ) -> Result<Vec<u32>> {
        let mut counts = vec![0_u32; cluster.arms.len()];
        for &(arm_index, reward) in &cluster.ring {
            if arm_index >= cluster.arms.len() {
                return Err(Error::Storage(format!(
                    "online snapshot: Mabc cluster {cluster_index} ring arm is out of range"
                )));
            }
            if !reward.is_finite() {
                return Err(Error::Storage(format!(
                    "online snapshot: Mabc cluster {cluster_index} ring has a non-finite reward"
                )));
            }
        }

        let start = if cluster.ring_len == self.window {
            cluster.ring_head
        } else {
            0
        };
        for offset in 0..cluster.ring_len as usize {
            let ring_index = (start + offset) % window;
            if let Some(&(arm_index, _)) = cluster.ring.get(ring_index)
                && let Some(count) = counts.get_mut(arm_index)
            {
                *count += 1;
            }
        }
        Ok(counts)
    }
}

fn observe_cluster(cluster: &mut MabcCluster, window_len: u32, window: usize, signed: f64) {
    let arm = cluster.active;
    let mut recompute_arm = None;
    // Evict the oldest round if the window is already full, subtracting it
    // from its arm before it is overwritten (the sliding part).
    if cluster.ring_len >= window_len {
        if let Some(&(old_arm, old_reward)) = cluster.ring.get(cluster.ring_head)
            && let Some(a) = cluster.arms.get_mut(old_arm)
        {
            a.win_count = a.win_count.saturating_sub(1);
            a.win_sum -= old_reward;
            if !a.win_sum.is_finite() || !old_reward.is_finite() {
                recompute_arm = Some(old_arm);
            }
        }
    } else {
        cluster.ring_len += 1;
    }
    if let Some(entry) = cluster.ring.get_mut(cluster.ring_head) {
        *entry = (arm, signed);
    }
    if window != 0 {
        cluster.ring_head = (cluster.ring_head + 1) % window;
    }
    if let Some(a) = cluster.arms.get_mut(arm) {
        a.win_count += 1;
        a.win_sum += signed;
    }
    if let Some(recompute_arm) = recompute_arm {
        recompute_arm_sum(cluster, recompute_arm);
    }
}

fn recompute_arm_sum(cluster: &mut MabcCluster, arm: usize) {
    // Subtraction cannot recover a finite sum from NaN or infinity.
    // Rebuild only on that exceptional path, after the new round is
    // in the ring, so a same-arm replacement is counted exactly once.
    // Start at the next eviction slot to preserve chronological
    // accumulation order when the ring has wrapped.
    let ring_len = cluster.ring.len();
    let mut recovered_sum = 0.0;
    for offset in 0..ring_len {
        let ring_index = (cluster.ring_head + offset) % ring_len;
        if let Some(&(entry_arm, reward)) = cluster.ring.get(ring_index)
            && entry_arm == arm
        {
            recovered_sum += reward;
        }
    }
    if let Some(a) = cluster.arms.get_mut(arm) {
        a.win_sum = recovered_sum;
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "unit tests compare exact reproduced constants"
)]
mod tests {
    use super::MabcEngine;
    use crate::study::Direction;

    /// The windowed count and sum are exactly the pulls/rewards of the **last
    /// `window` rounds**, and an aged-out round is subtracted from the right arm.
    ///
    /// Hand check (2 arms, window = 2, Maximize). Drive `select` then `observe`:
    /// - r0: both unpulled → arm 0. observe 5.0 → arm0={n1,s5}. window=[a0:5].
    /// - r1: arm1 unpulled → arm 1. observe 1.0 → arm1={n1,s1}. window=[a0:5,a1:1].
    /// - r2: arm0 UCB 5+c·√(ln2/1) > arm1 1+… → arm 0. observe 2.0. The window is
    ///   full, so the OLDEST round (r0's arm0:5) is evicted first: arm0 becomes
    ///   {n1, s2}, then the new pull adds → arm0={n1? }. Concretely: evict a0(5) →
    ///   a0={n0,s0}; insert a0(2) → a0={n1,s2}. window=[a1:1, a0:2], t=2.
    #[test]
    fn sliding_window_evicts_the_oldest_round() {
        let mut engine = MabcEngine::new(&[vec![10.0, 20.0]], 2, 1.0);
        let mut out = [0.0];

        engine.select(&mut out);
        assert_eq!(
            out[0], 10.0,
            "r0 selects arm 0 (both unpulled, lowest index)"
        );
        engine.observe(Direction::Maximize, 5.0);

        engine.select(&mut out);
        assert_eq!(out[0], 20.0, "r1 selects arm 1 (still unpulled)");
        engine.observe(Direction::Maximize, 1.0);

        engine.select(&mut out);
        assert_eq!(out[0], 10.0, "r2 selects arm 0 (its mean 5 dominates)");
        engine.observe(Direction::Maximize, 2.0);

        // After r2 the window holds exactly rounds r1 (arm1:1) and r2 (arm0:2);
        // r0's arm0:5 has aged out. So arm0's windowed sum is 2, not 7.
        let cluster = &engine.clusters[0];
        assert_eq!(cluster.ring_len, 2, "window is full at 2 rounds");
        assert_eq!(cluster.arms[0].win_count, 1);
        assert_eq!(
            cluster.arms[0].win_sum, 2.0,
            "the aged-out 5.0 was subtracted"
        );
        assert_eq!(cluster.arms[1].win_count, 1);
        assert_eq!(cluster.arms[1].win_sum, 1.0);
    }

    /// An off-by-one window that retained one extra round would leave arm0's sum
    /// at 7.0 (5+2) instead of 2.0 — this asserts the eviction is not off by one.
    #[test]
    fn window_does_not_retain_an_extra_round() {
        let mut engine = MabcEngine::new(&[vec![0.0, 1.0]], 2, 1.0);
        let mut out = [0.0];
        for reward in [5.0, 1.0, 2.0] {
            engine.select(&mut out);
            engine.observe(Direction::Maximize, reward);
        }
        assert_ne!(
            engine.clusters[0].arms[0].win_sum, 7.0,
            "a window that kept 3 rounds would sum arm0 to 7"
        );
    }

    /// A zero-length ring has no slot to advance into; observing must remain
    /// safe and arm means still determine the caller-visible selection.
    #[test]
    fn zero_window_observation_keeps_selection_defined() {
        let mut engine = MabcEngine::new(&[vec![10.0, 20.0]], 0, 0.0);
        let mut out = [0.0];

        engine.select(&mut out);
        assert_eq!(out[0], 10.0, "both unpulled arms tie at arm 0");
        engine.observe(Direction::Maximize, 10.0);

        engine.select(&mut out);
        assert_eq!(out[0], 20.0, "unpulled arm 1 is explored next");
        engine.observe(Direction::Maximize, 0.0);

        engine.select(&mut out);
        assert_eq!(out[0], 10.0, "arm 0's greater mean wins");
    }

    /// A non-finite return stops affecting the bandit once its round leaves the
    /// window. Later finite returns still determine the arm ranking.
    #[test]
    fn evicting_nonfinite_rewards_restores_finite_arm_sums_and_ranking() {
        for invalid_reward in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut engine = MabcEngine::new(&[vec![10.0, 20.0]], 2, 0.0);
            let mut out = [0.0];
            let positive_infinity = invalid_reward == f64::INFINITY;

            engine.select(&mut out);
            assert_eq!(out[0], 10.0);
            engine.observe(Direction::Maximize, invalid_reward);

            engine.select(&mut out);
            // A +∞ mean ties an unpulled arm's +∞ UCB, so the lowest-index
            // arm remains selected. NaN and -∞ leave arm 1 as the winner.
            assert_eq!(out[0], if positive_infinity { 10.0 } else { 20.0 });
            engine.observe(Direction::Maximize, 0.0);

            // The invalid round is evicted by this observation. For NaN and
            // -∞, arm 1 is selected and evicts arm 0's invalid reward. For
            // +∞, arm 0 is selected again and evicts its own invalid reward.
            engine.select(&mut out);
            assert_eq!(out[0], if positive_infinity { 10.0 } else { 20.0 });
            engine.observe(Direction::Maximize, 100.0);
            let expected_sum = if positive_infinity { 100.0 } else { 0.0 };
            assert_eq!(
                engine.clusters[0].arms[0].win_sum, expected_sum,
                "arm 0 sum after evicting {invalid_reward}"
            );

            // NaN/-∞ leave arm 0 unpulled; +∞ leaves arm 1 unpulled. Each must
            // be explored first. Then arm 0's retained finite reward ranks it
            // above arm 1 in both traces.
            engine.select(&mut out);
            assert_eq!(
                out[0],
                if positive_infinity { 20.0 } else { 10.0 },
                "unpulled-arm priority after {invalid_reward}"
            );
            engine.observe(
                Direction::Maximize,
                if positive_infinity { 0.0 } else { 101.0 },
            );
            engine.select(&mut out);
            assert_eq!(out[0], 10.0, "finite arm ranking after {invalid_reward}");
        }
    }

    /// Exceptional recovery folds a wrapped ring from oldest to newest, so a
    /// finite sequence that temporarily overflowed recovers its logical sum.
    #[test]
    fn finite_overflow_recovery_follows_wrapped_ring_order() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 3, 0.0);
        let mut out = [0.0];
        let largest = f64::MAX;

        for reward in [largest, largest, -largest] {
            engine.select(&mut out);
            engine.observe(Direction::Maximize, reward);
        }
        assert!(engine.clusters[0].arms[0].win_sum.is_infinite());

        // Evict the first `largest` and wrap the ring. Chronological order for
        // the retained values is [largest, -largest, largest], summing to the
        // finite maximum. Physical slot order would still overflow.
        engine.select(&mut out);
        engine.observe(Direction::Maximize, largest);
        assert_eq!(engine.clusters[0].arms[0].win_sum, largest);
    }

    /// Minimize is Maximize on the negated reward: the lower-reward arm is chosen.
    #[test]
    fn minimize_prefers_the_lower_reward_arm() {
        let mut engine = MabcEngine::new(&[vec![0.0, 1.0]], 8, 1.0);
        let mut out = [0.0];
        // Pull both once (arm0 gets 9.0, arm1 gets 1.0), then see which wins.
        engine.select(&mut out); // arm0
        engine.observe(Direction::Minimize, 9.0);
        engine.select(&mut out); // arm1
        engine.observe(Direction::Minimize, 1.0);
        engine.select(&mut out);
        assert_eq!(out[0], 1.0, "under Minimize the cheaper arm 1 wins");
    }

    #[test]
    fn restored_state_rejects_empty_candidate_values() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 2, 1.0);
        engine.clusters[0].values.clear();
        engine.clusters[0].arms.clear();

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("empty candidate values are invalid")
                .to_string(),
            "storage: online snapshot: Mabc cluster 0 has inconsistent values and arms"
        );
    }

    #[test]
    fn restored_state_rejects_ring_head_at_window_boundary() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 2, 1.0);
        engine.clusters[0].ring_head = 2;
        engine.clusters[0].ring_len = 2;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("ring head must be within the ring")
                .to_string(),
            "storage: online snapshot: Mabc cluster 0 ring head is outside its window"
        );
    }

    #[test]
    fn restored_state_rejects_partial_ring_with_misaligned_head() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 2, 1.0);
        engine.clusters[0].ring_head = 0;
        engine.clusters[0].ring_len = 1;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("partial ring head must equal its occupancy")
                .to_string(),
            "storage: online snapshot: Mabc cluster 0 has inconsistent ring occupancy"
        );
    }

    #[test]
    fn restored_state_rejects_active_arm_at_arm_count() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 2, 1.0);
        engine.clusters[0].active = 1;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("active arm must refer to a candidate")
                .to_string(),
            "storage: online snapshot: Mabc cluster 0 active arm is out of range"
        );
    }

    #[test]
    fn restored_state_rejects_ring_arm_at_arm_count() {
        let mut engine = MabcEngine::new(&[vec![10.0]], 2, 1.0);
        engine.clusters[0].ring[0].0 = 1;

        assert_eq!(
            engine
                .validate_restored_state()
                .expect_err("ring arm must refer to a candidate")
                .to_string(),
            "storage: online snapshot: Mabc cluster 0 ring arm is out of range"
        );
    }

    #[test]
    fn restored_state_counts_partial_ring_from_its_oldest_entry() {
        let mut engine = MabcEngine::new(&[vec![10.0, 20.0]], 3, 1.0);
        let cluster = &mut engine.clusters[0];
        cluster.ring = vec![(1, 5.0), (1, 6.0), (0, 0.0)];
        cluster.ring_head = 2;
        cluster.ring_len = 2;
        cluster.arms[0].win_count = 0;
        cluster.arms[0].win_sum = 0.0;
        cluster.arms[1].win_count = 2;
        cluster.arms[1].win_sum = 11.0;

        // The two live entries both credit arm 1: 5 + 6 = 11. The third slot
        // is unused, so the partial window is valid despite its default arm 0.
        engine
            .validate_restored_state()
            .expect("partial ring with matching arm totals is valid");
    }
}
