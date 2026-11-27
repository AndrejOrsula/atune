//! View 6 — the PBT lineage tree (the unique fork-genealogy view).
//!
//! A population-based scheduler records lineage implicitly: each fork child
//! carries its parent on
//! [`FrozenTrial::parent`](atune_core::trial::FrozenTrial::parent).
//! [`fork_lineage`](atune_core::study::fork_lineage) reconstructs it into
//! [`LineageEntry`] rows (parent pointer + the recovered explore perturbation);
//! this module lays those rows out as a layered tree — depth by ancestry, evenly
//! spaced left-to-right within each level — which the app draws as nodes and
//! parent→child edges.

use super::shared::P;
use atune_core::study::LineageEntry;
use std::collections::BTreeMap;

/// One laid-out lineage node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LineageNode {
    /// The trial number (the node label).
    pub number: u64,
    /// The trial's single objective value, if it has one (a node sub-label).
    pub value: Option<f64>,
    /// Generations from the root (`0` for a root trial).
    pub depth: usize,
    /// Normalized position in the plot box.
    pub pos: P,
    /// Whether this trial is a fork of another (it records a parent).
    pub is_fork: bool,
}

/// A laid-out lineage tree.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LineageTree {
    /// The nodes, in the input order (trial-number order).
    pub nodes: Vec<LineageNode>,
    /// Parent → child edges, as `(parent_index, child_index)` into `nodes`.
    pub edges: Vec<(usize, usize)>,
    /// The deepest generation present (`0` when the population never forked).
    pub max_depth: usize,
}

/// Lays out a lineage into a layered tree.
pub(crate) fn lineage_tree(entries: &[LineageEntry]) -> LineageTree {
    let index: BTreeMap<_, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.trial, i))
        .collect();

    let parents: Vec<Option<usize>> = entries
        .iter()
        .map(|entry| entry.parent.and_then(|parent| index.get(&parent).copied()))
        .collect();
    let depths = depths_of(&parents);
    let max_depth = depths.iter().copied().max().unwrap_or(0);

    // Left-to-right slot within each depth level, assigned in trial-number order.
    let mut per_level_count: BTreeMap<usize, usize> = BTreeMap::new();
    for &d in &depths {
        *per_level_count.entry(d).or_default() += 1;
    }
    let mut per_level_next: BTreeMap<usize, usize> = BTreeMap::new();

    let nodes: Vec<LineageNode> = entries
        .iter()
        .zip(&depths)
        .map(|(entry, &depth)| {
            let slot = per_level_next.entry(depth).or_default();
            let x = super::shared::index_fraction(*slot, per_level_count[&depth]);
            *slot += 1;
            LineageNode {
                number: entry.number.get(),
                value: entry.value,
                depth,
                pos: P::new(x, level_y(depth, max_depth)),
                is_fork: entry.is_fork(),
            }
        })
        .collect();

    let edges: Vec<(usize, usize)> = parents
        .iter()
        .enumerate()
        .filter_map(|(child, parent)| parent.map(|parent| (parent, child)))
        .collect();

    LineageTree {
        nodes,
        edges,
        max_depth,
    }
}

/// Resolve every node's generations from its parent index.
///
/// Parents outside the view and self-references end a walk. A nontrivial cycle
/// preserves `depth_of`'s historical guard result: every node whose ancestry
/// enters the cycle gets `entries.len() + 1` generations. Each node is added to
/// one path at most once, so traversal is linear after parent lookup.
fn depths_of(parents: &[Option<usize>]) -> Vec<usize> {
    let mut state = DepthState::new(parents.len());

    for start in 0..parents.len() {
        if state.resolved[start] {
            continue;
        }
        state.trace(start, parents);
        state.resolve(parents);
    }

    state.depths
}

struct DepthState {
    depths: Vec<usize>,
    resolved: Vec<bool>,
    reaches_cycle: Vec<bool>,
    path_positions: Vec<usize>,
    path: Vec<usize>,
    cycle_depth: usize,
    cycle: bool,
}

impl DepthState {
    fn new(size: usize) -> Self {
        Self {
            depths: vec![0; size],
            resolved: vec![false; size],
            reaches_cycle: vec![false; size],
            path_positions: vec![usize::MAX; size],
            path: Vec::new(),
            cycle_depth: size + 1,
            cycle: false,
        }
    }

    fn trace(&mut self, start: usize, parents: &[Option<usize>]) {
        self.path.clear();
        let mut current = start;
        self.cycle = loop {
            if self.resolved[current] {
                break false;
            }
            if self.path_positions[current] != usize::MAX {
                break true;
            }

            self.path_positions[current] = self.path.len();
            self.path.push(current);
            match parents[current] {
                None => {
                    self.resolved[current] = true;
                    break false;
                }
                Some(parent) if parent == current => {
                    self.resolved[current] = true;
                    break false;
                }
                Some(parent) => current = parent,
            }
        };
    }

    fn resolve(&mut self, parents: &[Option<usize>]) {
        if self.cycle {
            self.resolve_cycle();
        } else {
            self.resolve_ancestry(parents);
        }
        for &node in &self.path {
            self.path_positions[node] = usize::MAX;
        }
    }

    fn resolve_cycle(&mut self) {
        for &node in &self.path {
            self.depths[node] = self.cycle_depth;
            self.resolved[node] = true;
            self.reaches_cycle[node] = true;
        }
    }

    fn resolve_ancestry(&mut self, parents: &[Option<usize>]) {
        for &node in self.path.iter().rev() {
            if !self.resolved[node] {
                match parents[node] {
                    Some(parent) if self.reaches_cycle[parent] => {
                        // A cached nontrivial cycle keeps every incoming
                        // tail at the old walk's same n+1 guard depth.
                        self.depths[node] = self.cycle_depth;
                        self.reaches_cycle[node] = true;
                    }
                    Some(parent) => self.depths[node] = self.depths[parent] + 1,
                    None => self.depths[node] = 0,
                }
                self.resolved[node] = true;
            }
        }
    }
}

/// Root at the top (`y = 1`), deepest generation at the bottom (`y = 0`).
#[expect(
    clippy::cast_precision_loss,
    reason = "generation counts are tiny and exactly representable in f64"
)]
fn level_y(depth: usize, max_depth: usize) -> f64 {
    if max_depth == 0 {
        0.5
    } else {
        1.0 - (depth as f64 / max_depth as f64)
    }
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::Assignment;
    use atune_core::study;
    use atune_core::study::{Direction, LineageEntry, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};
    use std::collections::BTreeMap;

    #[test]
    fn depth_state_tracks_trace_and_resolution_flags() {
        let mut state = super::DepthState::new(1);
        assert!(!state.cycle);

        state.trace(0, &[None]);
        assert!(!state.cycle);
        assert!(state.resolved[0]);

        state.resolve_cycle();
        assert!(state.resolved[0]);

        let mut ancestry = super::DepthState::new(1);
        ancestry.path.push(0);
        ancestry.resolve_ancestry(&[None]);
        assert_eq!(ancestry.depths, [0]);
        assert!(ancestry.resolved[0]);
    }

    fn trial(number: u64, parent: Option<TrialId>, value: f64) -> FrozenTrial {
        let mut t = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(0),
            0,
        );
        t.state = TrialState::Complete;
        t.values = Some(vec![value]);
        t.parent = parent;
        t
    }

    fn entries(parents: &[(u64, Option<u64>)]) -> Vec<LineageEntry> {
        parents
            .iter()
            .enumerate()
            .map(|(number, &(trial, parent))| {
                LineageEntry::new(
                    TrialId::new(trial + 1),
                    TrialNumber::new(number as u64),
                    parent.map(|parent| TrialId::new(parent + 1)),
                    Assignment::new(),
                    None,
                    None,
                )
            })
            .collect()
    }

    /// Independent copy of the original bounded ancestor walk, used as the
    /// regression check for varied parent graphs.
    fn reference_depths(entries: &[LineageEntry]) -> Vec<usize> {
        let index: BTreeMap<_, _> = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.trial, index))
            .collect();
        entries
            .iter()
            .enumerate()
            .map(|(start, _)| {
                let mut current = start;
                let mut depth = 0;
                let mut guard = 0;
                while let Some(parent) = entries[current]
                    .parent
                    .and_then(|parent| index.get(&parent).copied())
                {
                    if parent == current || guard > entries.len() {
                        break;
                    }
                    depth += 1;
                    current = parent;
                    guard += 1;
                }
                depth
            })
            .collect()
    }

    fn assert_depths_match_reference(parents: &[(u64, Option<u64>)]) {
        let entries = entries(parents);
        let actual: Vec<_> = super::lineage_tree(&entries)
            .nodes
            .iter()
            .map(|node| node.depth)
            .collect();
        assert_eq!(actual, reference_depths(&entries), "parents: {parents:?}");
    }

    #[test]
    fn depth_and_edges_follow_the_parent_chain() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        // 0 root; 1 forks 0; 2 forks 1; 3 forks 0 (a second branch).
        view.upsert(trial(0, None, 5.0));
        view.upsert(trial(1, Some(TrialId::new(1)), 3.0));
        view.upsert(trial(2, Some(TrialId::new(2)), 2.0));
        view.upsert(trial(3, Some(TrialId::new(1)), 4.0));
        let tree = super::lineage_tree(&study::fork_lineage(&view));

        assert_eq!(tree.max_depth, 2);
        let depths: Vec<usize> = tree.nodes.iter().map(|n| n.depth).collect();
        assert_eq!(depths, [0, 1, 2, 1]);
        // The root sits at the top, the deepest fork at the bottom.
        assert_eq!(tree.nodes[0].pos.y, 1.0);
        assert_eq!(tree.nodes[2].pos.y, 0.0);
        // Four parent→child edges: 0→1, 1→2, 0→3.
        assert_eq!(tree.edges.len(), 3);
        assert!(tree.edges.contains(&(0, 1)));
        assert!(tree.edges.contains(&(1, 2)));
        assert!(tree.edges.contains(&(0, 3)));
        assert!(!tree.nodes[0].is_fork);
        assert!(tree.nodes[1].is_fork);
    }

    #[test]
    fn a_study_without_forks_is_one_centred_row() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(trial(0, None, 1.0));
        view.upsert(trial(1, None, 2.0));
        let tree = super::lineage_tree(&study::fork_lineage(&view));
        assert_eq!(tree.max_depth, 0);
        assert_eq!(tree.edges, [] as [(usize, usize); 0]);
        assert!(tree.nodes.iter().all(|n| n.pos.y == 0.5));
    }

    #[test]
    fn the_demo_pbt_study_has_a_fork_tree() {
        let data = &demo::demo_studies()[0];
        let tree = super::lineage_tree(&study::fork_lineage(&data.view));
        assert!(
            tree.max_depth >= 1,
            "the demo forks at least one generation"
        );
        assert!(!tree.edges.is_empty(), "and records the parent edges");
    }

    #[test]
    fn depths_match_the_reference_walk_for_varied_parent_graphs() {
        // Reordered roots, branches, and an orphan.
        assert_depths_match_reference(&[
            (3, Some(1)),
            (0, None),
            (2, Some(1)),
            (1, Some(0)),
            (4, Some(99)),
        ]);
        // A self-parent is a root for depth, while its children keep their
        // ordinary distance from it.
        assert_depths_match_reference(&[(2, Some(1)), (1, Some(1)), (3, Some(2)), (4, Some(99))]);
        // Both nodes in a nontrivial cycle, plus a tail entering it, retain the
        // original guard's n+1 depth. An unrelated root stays at zero.
        assert_depths_match_reference(&[
            (4, Some(2)),
            (1, Some(2)),
            (0, None),
            (2, Some(1)),
            (3, Some(4)),
        ]);
        // A cycle with several incoming branches and a longer tail.
        assert_depths_match_reference(&[
            (5, Some(4)),
            (3, Some(5)),
            (4, Some(3)),
            (2, Some(3)),
            (1, Some(2)),
            (0, None),
        ]);
        // A tail visited after its cycle has already been cached must keep the
        // same n+1 depth as the cycle nodes.
        assert_depths_match_reference(&[(0, Some(1)), (1, Some(0)), (2, Some(0))]);
    }

    #[test]
    fn depths_match_the_reference_walk_for_all_parent_graphs_through_four_nodes() {
        for count in 0_u32..=4 {
            let count_as_id = u64::from(count);
            let radix = count_as_id + 1;
            let graph_count = radix.pow(count);
            for mut encoding in 0..graph_count {
                let mut graph = Vec::new();
                for node in 0..count {
                    let parent = encoding % radix;
                    encoding /= radix;
                    graph.push((u64::from(node), (parent < count_as_id).then_some(parent)));
                }
                assert_depths_match_reference(&graph);
            }
        }
    }

    #[test]
    fn depths_match_the_reference_walk_for_long_forward_and_reverse_chains() {
        let count = 1_024_u64;
        let forward: Vec<_> = (0..count)
            .map(|number| (number, (number > 0).then_some(number.saturating_sub(1))))
            .collect();
        assert_depths_match_reference(&forward);

        let reverse: Vec<_> = forward.iter().rev().copied().collect();
        assert_depths_match_reference(&reverse);
    }
}
