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

use super::{P, index_fraction};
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

    let depths: Vec<usize> = (0..entries.len())
        .map(|i| depth_of(i, entries, &index))
        .collect();
    let max_depth = depths.iter().copied().max().unwrap_or(0);

    // Left-to-right slot within each depth level, assigned in trial-number order.
    let mut per_level_count: BTreeMap<usize, usize> = BTreeMap::new();
    for &d in &depths {
        *per_level_count.entry(d).or_default() += 1;
    }
    let mut per_level_next: BTreeMap<usize, usize> = BTreeMap::new();

    let nodes = entries
        .iter()
        .zip(&depths)
        .map(|(entry, &depth)| {
            let slot = per_level_next.entry(depth).or_default();
            let x = index_fraction(*slot, per_level_count[&depth]);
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

    let edges = entries
        .iter()
        .enumerate()
        .filter_map(|(child, entry)| {
            entry
                .parent
                .and_then(|p| index.get(&p))
                .map(|&parent| (parent, child))
        })
        .collect();

    LineageTree {
        nodes,
        edges,
        max_depth,
    }
}

/// The generations between entry `i` and its root, by walking parent pointers.
/// Parents outside the view (a truncated read) or a self-reference end the walk.
fn depth_of(
    mut i: usize,
    entries: &[LineageEntry],
    index: &BTreeMap<atune_core::id::TrialId, usize>,
) -> usize {
    let mut depth = 0;
    let mut guard = 0;
    while let Some(parent) = entries[i].parent.and_then(|p| index.get(&p).copied()) {
        if parent == i || guard > entries.len() {
            break;
        }
        depth += 1;
        i = parent;
        guard += 1;
    }
    depth
}

/// Root at the top (`y = 1`), deepest generation at the bottom (`y = 0`).
#[allow(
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
#[allow(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use super::lineage_tree;
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::study::{Direction, StudyView, fork_lineage};
    use atune_core::trial::{FrozenTrial, TrialState};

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

    #[test]
    fn depth_and_edges_follow_the_parent_chain() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        // 0 root; 1 forks 0; 2 forks 1; 3 forks 0 (a second branch).
        view.upsert(trial(0, None, 5.0));
        view.upsert(trial(1, Some(TrialId::new(1)), 3.0));
        view.upsert(trial(2, Some(TrialId::new(2)), 2.0));
        view.upsert(trial(3, Some(TrialId::new(1)), 4.0));
        let tree = lineage_tree(&fork_lineage(&view));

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
        let tree = lineage_tree(&fork_lineage(&view));
        assert_eq!(tree.max_depth, 0);
        assert_eq!(tree.edges, [] as [(usize, usize); 0]);
        assert!(tree.nodes.iter().all(|n| n.pos.y == 0.5));
    }

    #[test]
    fn the_demo_pbt_study_has_a_fork_tree() {
        let data = &demo::demo_studies()[0];
        let tree = lineage_tree(&fork_lineage(&data.view));
        assert!(
            tree.max_depth >= 1,
            "the demo forks at least one generation"
        );
        assert!(!tree.edges.is_empty(), "and records the parent edges");
    }
}
