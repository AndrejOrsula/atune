//! Persistent AVL map: snapshots share records and updates copy only a path.
//!
//! Each subtree caches the intersection of its visible distributions.
//! Combining in key order preserves the earliest visible record's numeric
//! bounds. Empty visible subtrees are identities; a visible trial with no
//! parameters is not. Assignment names across all states are counted once per
//! map, not per subtree, so their cost follows the distinct names rather than
//! the trials.

use crate::id::TrialNumber;
use crate::pareto::ViolationRank;
use crate::space::{Distribution, ParamValue};
use crate::trial::{FrozenTrial, TrialState};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, OnceLock};
use std::{cmp, fmt, iter, mem, slice};

type Link = Option<Arc<Node>>;
type Intersection = Option<Arc<BTreeMap<String, Distribution>>>;

#[derive(Debug, Clone)]
struct Node {
    key: TrialNumber,
    trial: Arc<FrozenTrial>,
    left: Link,
    right: Link,
    height: usize,
    len: usize,
    /// Exact Running/Paused count; updates and rotations refresh it.
    pending: usize,
    /// Exact Complete/Pruned/Failed count; updates and rotations refresh it.
    finished: usize,
    own: Intersection,
    common: Intersection,
    scalar_block: OnceLock<Arc<Vec<ScalarEntry>>>,
}

/// Immutable scalar fields in bounded contiguous blocks. This avoids
/// chasing the frozen record and its objective/assignment allocations on a
/// one-float marginal scan. Invalidated blocks rebuild from current records.
#[derive(Debug, Clone)]
struct Scalar {
    state: TrialState,
    objective: Option<f64>,
    violation: ViolationRank,
    float: Option<(Arc<str>, f64)>,
}

impl Scalar {
    fn new(trial: &FrozenTrial) -> Self {
        let float = if trial.params.len() == 1 {
            trial
                .params
                .iter()
                .next()
                .and_then(|(name, value)| match value {
                    ParamValue::F64(value) => Some((Arc::from(name.as_str()), *value)),
                    _ => None,
                })
        } else {
            None
        };
        Self {
            state: trial.state,
            objective: trial.single_objective_value(),
            violation: ViolationRank::from_constraints(&trial.constraints),
            float,
        }
    }
}

#[derive(Debug, Clone)]
struct ScalarEntry {
    number: u64,
    scalar: Scalar,
    trial: Arc<FrozenTrial>,
}

fn scalar_entry(node: &Node) -> ScalarEntry {
    ScalarEntry {
        number: node.trial.number.get(),
        scalar: Scalar::new(&node.trial),
        trial: Arc::clone(&node.trial),
    }
}

fn collect_scalar(node: &Node, rows: &mut Vec<ScalarEntry>) {
    if let Some(left) = &node.left {
        collect_scalar(left, rows);
    }
    rows.push(scalar_entry(node));
    if let Some(right) = &node.right {
        collect_scalar(right, rows);
    }
}

fn scalar_value(
    entry: &ScalarEntry,
    name: &str,
) -> (u64, TrialState, Option<f64>, ViolationRank, Option<f64>) {
    let scalar = &entry.scalar;
    let value = match &scalar.float {
        Some((cached_name, value)) if cached_name.as_ref() == name => Some(*value),
        _ => entry.trial.params.get(name).and_then(ParamValue::as_f64),
    };
    (
        entry.number,
        scalar.state,
        scalar.objective,
        scalar.violation.clone(),
        value,
    )
}

fn is_pending(trial: &FrozenTrial) -> bool {
    matches!(trial.state, TrialState::Running | TrialState::Paused)
}

fn height(link: &Link) -> usize {
    link.as_ref().map_or(0, |node| node.height)
}

fn len(link: &Link) -> usize {
    link.as_ref().map_or(0, |node| node.len)
}

fn finished(link: &Link) -> usize {
    link.as_ref().map_or(0, |node| node.finished)
}

fn intersect(first: &Intersection, next: &Intersection) -> Intersection {
    match (first, next) {
        (None, other) | (other, None) => other.clone(),
        (Some(first), Some(next)) => {
            let survives = |name: &str, dist: &Distribution| {
                next.get(name)
                    .is_some_and(|other| dist.is_compatible_with(other))
            };
            if first.iter().all(|(name, dist)| survives(name, dist)) {
                return Some(Arc::clone(first));
            }
            let mut common = first.as_ref().clone();
            common.retain(|name, dist| survives(name, dist));
            Some(Arc::new(common))
        }
    }
}

impl Node {
    fn new(key: TrialNumber, trial: FrozenTrial) -> Self {
        let own = matches!(trial.state, TrialState::Complete | TrialState::Pruned)
            .then(|| Arc::new(trial.distributions.clone()));
        let pending = usize::from(is_pending(&trial));
        let finished = usize::from(trial.is_finished());
        Self {
            key,
            trial: Arc::new(trial),
            left: None,
            right: None,
            height: 1,
            len: 1,
            pending,
            finished,
            scalar_block: OnceLock::new(),
            common: own.clone(),
            own,
        }
    }

    fn refresh(&mut self) {
        // Every replacement, insertion and rotation changes this subtree.
        // Shared snapshots retain their immutable block; this path rebuilds.
        self.scalar_block = OnceLock::new();
        self.height = 1 + height(&self.left).max(height(&self.right));
        self.len = 1 + len(&self.left) + len(&self.right);
        self.pending = usize::from(is_pending(&self.trial))
            + self.left.as_ref().map_or(0, |node| node.pending)
            + self.right.as_ref().map_or(0, |node| node.pending);
        self.finished =
            usize::from(self.trial.is_finished()) + finished(&self.left) + finished(&self.right);
        let left = self.left.as_ref().and_then(|node| node.common.clone());
        let right = self.right.as_ref().and_then(|node| node.common.clone());
        self.common = intersect(&intersect(&left, &self.own), &right);
    }
}

fn rotate_left(mut root: Arc<Node>) -> Arc<Node> {
    // Called only when a right subtree exists. Keeping the fallback avoids a
    // panic even if a future balancing change breaks that precondition.
    let Some(mut pivot) = Arc::make_mut(&mut root).right.take() else {
        return root;
    };
    Arc::make_mut(&mut root).right = Arc::make_mut(&mut pivot).left.take();
    Arc::make_mut(&mut root).refresh();
    Arc::make_mut(&mut pivot).left = Some(root);
    Arc::make_mut(&mut pivot).refresh();
    pivot
}

fn rotate_right(mut root: Arc<Node>) -> Arc<Node> {
    let Some(mut pivot) = Arc::make_mut(&mut root).left.take() else {
        return root;
    };
    Arc::make_mut(&mut root).left = Arc::make_mut(&mut pivot).right.take();
    Arc::make_mut(&mut root).refresh();
    Arc::make_mut(&mut pivot).right = Some(root);
    Arc::make_mut(&mut pivot).refresh();
    pivot
}

/// Inserts or replaces `key`, returning the record it replaced.
fn insert(link: &mut Link, key: TrialNumber, trial: FrozenTrial) -> Option<Arc<FrozenTrial>> {
    let Some(mut root) = link.take() else {
        *link = Some(Arc::new(Node::new(key, trial)));
        return None;
    };
    let node = Arc::make_mut(&mut root);
    let replaced = match key.cmp(&node.key) {
        cmp::Ordering::Less => insert(&mut node.left, key, trial),
        cmp::Ordering::Greater => insert(&mut node.right, key, trial),
        cmp::Ordering::Equal => {
            let replacement = Node::new(key, trial);
            node.own = replacement.own;
            Some(mem::replace(&mut node.trial, replacement.trial))
        }
    };
    node.refresh();
    if height(&node.left) > height(&node.right) + 1 {
        if let Some(left) = &node.left
            && height(&left.right) > height(&left.left)
        {
            node.left = node.left.take().map(rotate_left);
        }
        root = rotate_right(root);
    } else if height(&node.right) > height(&node.left) + 1 {
        if let Some(right) = &node.right
            && height(&right.left) > height(&right.right)
        {
            node.right = node.right.take().map(rotate_right);
        }
        root = rotate_left(root);
    }
    *link = Some(root);
    replaced
}

#[derive(Clone, Default)]
pub(super) struct Trials {
    root: Link,
    /// How many records carry each assignment name, across every state.
    /// Copied on write only while a clone shares it, which costs the number
    /// of distinct names.
    names: Arc<BTreeMap<String, usize>>,
}

impl Trials {
    pub(super) fn insert(&mut self, key: TrialNumber, trial: FrozenTrial) {
        let added: Vec<String> = trial.params.names().cloned().collect();
        let replaced = insert(&mut self.root, key, trial);
        let removed: Vec<&String> = replaced
            .as_deref()
            .map(|old| old.params.names().collect())
            .unwrap_or_default();
        if removed.iter().copied().eq(added.iter()) {
            return;
        }
        let names = Arc::make_mut(&mut self.names);
        for name in removed {
            if let Some(count) = names.get_mut(name) {
                *count -= 1;
                if *count == 0 {
                    names.remove(name);
                }
            }
        }
        for name in added {
            *names.entry(name).or_insert(0) += 1;
        }
    }

    pub(super) fn len(&self) -> usize {
        len(&self.root)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    pub(super) fn get(&self, key: TrialNumber) -> Option<&FrozenTrial> {
        let mut node = self.root.as_deref();
        while let Some(current) = node {
            match key.cmp(&current.key) {
                cmp::Ordering::Less => node = current.left.as_deref(),
                cmp::Ordering::Greater => node = current.right.as_deref(),
                cmp::Ordering::Equal => return Some(&current.trial),
            }
        }
        None
    }

    /// How many finished records have a key at or below `key`, from the cached
    /// subtree counts in `O(log n)`.
    pub(super) fn finished_through(&self, key: TrialNumber) -> usize {
        let mut count = 0;
        let mut node = self.root.as_deref();
        while let Some(current) = node {
            if current.key <= key {
                count += finished(&current.left) + usize::from(current.trial.is_finished());
                node = current.right.as_deref();
            } else {
                node = current.left.as_deref();
            }
        }
        count
    }

    /// The records with a key above `key`, in key order; reaching the first
    /// costs `O(log n)`.
    pub(super) fn values_after(&self, key: TrialNumber) -> impl Iterator<Item = &FrozenTrial> {
        // The ancestors the descent left from are exactly the keys above `key`
        // still to visit, smallest on top: the in-order stack at that point.
        let mut stack = Vec::new();
        let mut node = self.root.as_deref();
        while let Some(current) = node {
            if current.key > key {
                stack.push(current);
                node = current.left.as_deref();
            } else {
                node = current.right.as_deref();
            }
        }
        Iter {
            stack,
            next: None,
            pending_only: false,
        }
        .map(|(_, trial)| trial)
    }

    pub(super) fn common(&self) -> Option<&BTreeMap<String, Distribution>> {
        self.root.as_ref()?.common.as_deref()
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.names.keys().map(String::as_str)
    }

    fn iter(&self) -> Iter<'_> {
        Iter {
            stack: Vec::new(),
            next: self.root.as_deref(),
            pending_only: false,
        }
    }

    pub(super) fn scalar_float_history<'a>(
        &'a self,
        name: &'a str,
    ) -> impl Iterator<Item = (u64, TrialState, Option<f64>, ViolationRank, Option<f64>)> + 'a {
        let mut stack = Vec::new();
        if let Some(root) = self.root.as_deref() {
            stack.push((root, false));
        }
        let mut block: Option<slice::Iter<'a, ScalarEntry>> = None;
        iter::from_fn(move || next_scalar_float(&mut stack, &mut block, name))
    }

    pub(super) fn pending_values(&self) -> impl Iterator<Item = &FrozenTrial> {
        Iter {
            stack: Vec::new(),
            next: self.root.as_deref(),
            pending_only: true,
        }
        .map(|(_, trial)| trial)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.iter().map(|(_, trial)| trial)
    }
}

// Bound each rebuild to 128 rows. Immutable blocks survive view clones
// and unrelated path updates; large nodes are traversal boundaries.
const SCALAR_BLOCK_ROWS: usize = 128;
type ScalarFloatHistoryItem = (u64, TrialState, Option<f64>, ViolationRank, Option<f64>);

fn next_scalar_float<'a>(
    stack: &mut Vec<(&'a Node, bool)>,
    block: &mut Option<slice::Iter<'a, ScalarEntry>>,
    name: &str,
) -> Option<ScalarFloatHistoryItem> {
    loop {
        if let Some(value) = next_scalar_block_value(block, name) {
            return Some(value);
        }
        let (node, visited) = stack.pop()?;
        if let Some(value) = scalar_node_value(node, visited, stack, block, name) {
            return Some(value);
        }
    }
}

fn next_scalar_block_value(
    block: &mut Option<slice::Iter<'_, ScalarEntry>>,
    name: &str,
) -> Option<ScalarFloatHistoryItem> {
    let rows = block.as_mut()?;
    let Some(entry) = rows.next() else {
        *block = None;
        return None;
    };
    Some(scalar_value(entry, name))
}

fn scalar_node_value<'a>(
    node: &'a Node,
    visited: bool,
    stack: &mut Vec<(&'a Node, bool)>,
    block: &mut Option<slice::Iter<'a, ScalarEntry>>,
    name: &str,
) -> Option<ScalarFloatHistoryItem> {
    if visited {
        return Some(scalar_value(&scalar_entry(node), name));
    }
    if node.len <= SCALAR_BLOCK_ROWS {
        *block = Some(scalar_block(node));
    } else {
        queue_scalar_children(node, stack);
    }
    None
}

fn queue_scalar_children<'a>(node: &'a Node, stack: &mut Vec<(&'a Node, bool)>) {
    if let Some(right) = node.right.as_deref() {
        stack.push((right, false));
    }
    stack.push((node, true));
    if let Some(left) = node.left.as_deref() {
        stack.push((left, false));
    }
}

fn scalar_block(node: &Node) -> slice::Iter<'_, ScalarEntry> {
    node.scalar_block
        .get_or_init(|| {
            let mut rows = Vec::with_capacity(node.len);
            collect_scalar(node, &mut rows);
            // Share names within the bounded block. Scans read
            // a few name allocations rather than one per trial.
            let mut names: BTreeMap<Arc<str>, Arc<str>> = BTreeMap::new();
            for row in &mut rows {
                if let Some((name, _)) = &mut row.scalar.float {
                    let shared = names
                        .entry(Arc::clone(name))
                        .or_insert_with(|| Arc::clone(name));
                    *name = Arc::clone(shared);
                }
            }
            Arc::new(rows)
        })
        .iter()
}

struct Iter<'trials> {
    stack: Vec<&'trials Node>,
    next: Option<&'trials Node>,
    pending_only: bool,
}

impl<'trials> Iter<'trials> {
    fn next_node(&mut self) -> Option<&'trials Node> {
        loop {
            while let Some(node) = self.next.take() {
                if self.pending_only && node.pending == 0 {
                    break;
                }
                self.stack.push(node);
                self.next = node.left.as_deref();
            }
            let node = self.stack.pop()?;
            self.next = node.right.as_deref();
            if !self.pending_only || is_pending(&node.trial) {
                return Some(node);
            }
        }
    }
}

impl<'trials> Iterator for Iter<'trials> {
    type Item = (TrialNumber, &'trials FrozenTrial);
    fn next(&mut self) -> Option<Self::Item> {
        self.next_node().map(|node| (node.key, node.trial.as_ref()))
    }
}

impl Debug for Trials {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl PartialEq for Trials {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl Serialize for Trials {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (key, trial) in self.iter() {
            map.serialize_entry(&key, trial)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for Trials {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let records = BTreeMap::<TrialNumber, FrozenTrial>::deserialize(deserializer)?;
        let mut trials = Self::default();
        for (key, trial) in records {
            trials.insert(key, trial);
        }
        Ok(trials)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::{StudyId, TrialId};
    use crate::space::Assignment;
    use std::collections::BTreeSet;
    use std::ops::Bound;
    use std::ptr;

    fn verify(link: &Link) -> (usize, usize) {
        let Some(node) = link else { return (0, 0) };
        let (left_height, left_len) = verify(&node.left);
        let (right_height, right_len) = verify(&node.right);
        assert!(left_height.abs_diff(right_height) <= 1);
        assert_eq!(node.height, 1 + left_height.max(right_height));
        assert_eq!(node.len, 1 + left_len + right_len);
        assert_eq!(
            node.pending,
            usize::from(is_pending(&node.trial))
                + node.left.as_ref().map_or(0, |node| node.pending)
                + node.right.as_ref().map_or(0, |node| node.pending)
        );
        assert_eq!(
            node.finished,
            usize::from(node.trial.is_finished()) + finished(&node.left) + finished(&node.right)
        );
        (node.height, node.len)
    }

    fn assert_scalar_rows(trials: &Trials, reference: &BTreeMap<TrialNumber, FrozenTrial>) {
        let expected: Vec<_> = reference
            .values()
            .map(|trial| {
                (
                    trial.number.get(),
                    trial.state,
                    trial.single_objective_value(),
                    ViolationRank::from_constraints(&trial.constraints),
                    trial.params.get("x").and_then(ParamValue::as_f64),
                )
            })
            .collect();
        assert_eq!(
            trials.scalar_float_history("x").collect::<Vec<_>>(),
            expected
        );
    }

    /// The finished-count and after-key queries agree with the reference map
    /// around `raw` and at the extremes.
    fn assert_range_queries(
        trials: &Trials,
        reference: &BTreeMap<TrialNumber, FrozenTrial>,
        raw: u64,
    ) {
        for probe in [
            0,
            raw.saturating_sub(1),
            raw,
            raw.saturating_add(1),
            u64::MAX / 2,
            u64::MAX,
        ] {
            let probe = TrialNumber::new(probe);
            assert_eq!(
                trials.finished_through(probe),
                reference
                    .range(..=probe)
                    .filter(|(_, trial)| trial.is_finished())
                    .count()
            );
            assert_eq!(
                trials.values_after(probe).collect::<Vec<_>>(),
                reference
                    .range((Bound::Excluded(probe), Bound::Unbounded))
                    .map(|(_, trial)| trial)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn persistent_map_matches_btree_across_rotations_replacements_and_sparse_keys() {
        let mut trials = Trials::default();
        let mut reference = BTreeMap::new();
        for round in 0..4_u64 {
            for index in 0..257_u64 {
                let raw = match round {
                    0 => index,
                    1 => 256 - index,
                    2 => (index * 71) % 257,
                    _ => u64::MAX - index,
                };
                let key = TrialNumber::new(raw);
                let mut record = FrozenTrial::new(TrialId::new(raw), key, StudyId::new(1), round);
                record
                    .params
                    .insert(format!("p{}", (index + round) % 7), ParamValue::Bool(true));
                record.state = match (index + round) % 5 {
                    0 => TrialState::Running,
                    1 => TrialState::Paused,
                    2 => TrialState::Complete,
                    3 => TrialState::Pruned,
                    _ => TrialState::Failed,
                };
                record.values = Some(vec![f64::from(u32::try_from(index + round).unwrap())]);
                record.constraints = vec![f64::from(u32::try_from(round).unwrap()) - 1.0];
                if index % 2 == 0 {
                    // Alternate a single-float cached row and a multi-param
                    // fallback across replacements of the same key.
                    record.params = Assignment::new();
                    record.params.insert(
                        "x",
                        ParamValue::F64(f64::from(u32::try_from(index).unwrap())),
                    );
                    if round % 2 == 0 {
                        record.params.insert("other", ParamValue::Bool(true));
                    }
                }
                let snapshot = trials.clone();
                let old = reference.clone();
                if let (Some(root), Some(shared)) = (&trials.root, &snapshot.root) {
                    assert!(Arc::ptr_eq(root, shared));
                }
                trials.insert(key, record.clone());
                reference.insert(key, record);
                // Prime blocks before the next replacement, then compare
                // both current and shared snapshots against uncached records.
                assert_scalar_rows(&trials, &reference);
                assert_scalar_rows(&snapshot, &old);
                verify(&trials.root);
                assert_range_queries(&trials, &reference, raw);
                assert_eq!(
                    trials.pending_values().collect::<Vec<_>>(),
                    reference
                        .values()
                        .filter(|trial| is_pending(trial))
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    snapshot.pending_values().collect::<Vec<_>>(),
                    old.values()
                        .filter(|trial| is_pending(trial))
                        .collect::<Vec<_>>()
                );
                let names: BTreeSet<_> = reference
                    .values()
                    .flat_map(|trial| trial.params.names().map(String::as_str))
                    .collect();
                assert_eq!(trials.names().collect::<BTreeSet<_>>(), names);
                assert_eq!(
                    trials.iter().collect::<Vec<_>>(),
                    reference
                        .iter()
                        .map(|(key, trial)| (*key, trial))
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    snapshot.iter().collect::<Vec<_>>(),
                    old.iter()
                        .map(|(key, trial)| (*key, trial))
                        .collect::<Vec<_>>()
                );
                for (key, trial) in &reference {
                    assert_eq!(trials.get(*key), Some(trial));
                    if *key != TrialNumber::new(raw) {
                        assert!(ptr::eq(
                            trials.get(*key).unwrap(),
                            snapshot.get(*key).unwrap()
                        ));
                    }
                }
            }
        }
        assert!(trials.get(TrialNumber::new(1_000_000)).is_none());
    }

    #[test]
    fn scalar_history_caches_a_block_at_the_row_limit() {
        let mut trials = Trials::default();
        for raw in 0..SCALAR_BLOCK_ROWS as u64 {
            let key = TrialNumber::new(raw);
            let mut trial = FrozenTrial::new(TrialId::new(raw), key, StudyId::new(1), 0);
            trial.state = TrialState::Complete;
            let value = f64::from(u32::try_from(raw).unwrap());
            trial.values = Some(vec![value]);
            trial.params.insert("x", ParamValue::F64(value));
            trials.insert(key, trial);
        }

        let history = trials.scalar_float_history("x").collect::<Vec<_>>();

        assert_eq!(history.len(), SCALAR_BLOCK_ROWS);
        assert_eq!(
            history.first().map(|row| (row.0, row.4)),
            Some((0, Some(0.0)))
        );
        assert_eq!(
            history.last().map(|row| (row.0, row.4)),
            Some((127, Some(127.0)))
        );
        assert!(trials.root.as_ref().unwrap().scalar_block.get().is_some());
    }
}
