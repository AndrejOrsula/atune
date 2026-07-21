//! Fork genealogy — reconstructing the population tree from storage.
//!
//! A forking scheduler (such as [`Pbt`](crate::scheduler::Pbt)) records lineage
//! *implicitly*: each fork child carries its parent on
//! [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent) and its inherited
//! configuration in [`FrozenTrial::params`](crate::trial::FrozenTrial::params).
//! That is enough to rebuild the whole genealogy — who forked from whom, and with
//! what perturbation — from a plain [`StudyView`], which is exactly the tree the
//! GUI renders and the headline PBT artifact.
//!
//! The **explore** mutation is not stored as a separate field (the frozen
//! [`Storage`](crate::storage::Storage) seam has no place for it); it is
//! *recovered* as the difference between a child's parameters and its parent's —
//! precisely the parameters a [`Fork`](crate::scheduler::Decision::Fork) mutation
//! changed. A trial with no parent has an empty mutation.

use crate::space::Assignment;
use crate::study::StudyView;
use crate::trial::FrozenTrial;

/// One trial's place in the fork genealogy.
#[derive(Debug, Clone, PartialEq)]
pub struct LineageEntry {
    /// Storage-global identity.
    pub trial: crate::id::TrialId,
    /// Per-study ordinal — the order [`fork_lineage`] returns entries in.
    pub number: crate::id::TrialNumber,
    /// The trial this one forked from, if any
    /// ([`FrozenTrial::parent`](crate::trial::FrozenTrial::parent)).
    pub parent: Option<crate::id::TrialId>,
    /// The **explore** perturbation: the parameters whose value differs from the
    /// parent's (the exploit-and-explore mutation the fork applied). Empty for a
    /// root trial, or when the parent is not in the view.
    pub mutation: Assignment,
    /// The trial's single objective value, if it has one — handy for a report or
    /// a GUI node label. `None` for a multi-objective study or an unfinished
    /// trial.
    pub value: Option<f64>,
}

impl LineageEntry {
    /// `true` if this trial is a fork of another (it records a parent).
    #[must_use]
    pub const fn is_fork(&self) -> bool {
        self.parent.is_some()
    }
}

/// Reconstructs the fork genealogy of a study from a [`StudyView`].
///
/// Returns one [`LineageEntry`] per trial, **in trial-number order** (the stable
/// order [`StudyView`] iterates), so the result is deterministic and does not
/// depend on completion order. Each entry's [`mutation`](LineageEntry::mutation)
/// is the parameter difference from its parent — the recovered explore
/// perturbation. This is a pure read of the view; the same tree is available
/// through [`Study::lineage`](crate::study::Study::lineage), which syncs first.
#[must_use]
pub fn fork_lineage(view: &StudyView) -> Vec<LineageEntry> {
    // Index trials by id for parent lookup. A `BTreeMap` keeps the build itself
    // order-independent; the *output* order is the view's trial-number order.
    let by_id: std::collections::BTreeMap<crate::id::TrialId, &FrozenTrial> =
        view.all().map(|trial| (trial.id, trial)).collect();

    view.all()
        .map(|trial| {
            let mutation = trial
                .parent
                .and_then(|parent| by_id.get(&parent))
                .map_or_else(Assignment::new, |parent| mutation_of(parent, trial));
            LineageEntry {
                trial: trial.id,
                number: trial.number,
                parent: trial.parent,
                mutation,
                value: trial.single_objective_value(),
            }
        })
        .collect()
}

/// The parameters of `child` whose value differs from `parent`'s — the fork
/// mutation.
///
/// A parameter present on the child but absent on the parent counts as a
/// difference (it was introduced by the fork); one whose value matches is
/// inherited verbatim and is omitted.
fn mutation_of(parent: &FrozenTrial, child: &FrozenTrial) -> Assignment {
    let mut mutation = Assignment::new();
    for (name, value) in &child.params {
        if parent.params.get(name) != Some(value) {
            mutation.insert(name.clone(), *value);
        }
    }
    mutation
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::fork_lineage;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::space::ParamValue;
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(1);

    fn trial(number: u64, parent: Option<TrialId>, lr: f64, value: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.params.insert("lr", ParamValue::F64(lr));
        trial.params.insert("hidden", ParamValue::Cat(0)); // an inherited shape param
        trial.values = Some(vec![value]);
        trial.parent = parent;
        trial
    }

    /// A root and two forks: the genealogy is rebuilt in number order, the fork
    /// mutation is the recovered `lr` perturbation, and the inherited shape param
    /// is *not* part of the mutation.
    #[test]
    fn genealogy_is_rebuilt_with_the_recovered_perturbation() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        // Trial 0: root (no parent), lr 0.1.
        view.upsert(trial(0, None, 0.1, 5.0));
        // Trial 1: fork of trial 0, lr perturbed to 0.12, hidden inherited.
        view.upsert(trial(1, Some(TrialId::new(1)), 0.12, 3.0));
        // Trial 2: fork of trial 1, lr perturbed to 0.096.
        view.upsert(trial(2, Some(TrialId::new(2)), 0.096, 2.0));

        let lineage = fork_lineage(&view);
        assert_eq!(lineage.len(), 3);
        // Ordered by number.
        assert_eq!(
            lineage.iter().map(|e| e.number.get()).collect::<Vec<_>>(),
            [0, 1, 2]
        );

        // The root has no parent and an empty mutation.
        assert!(!lineage[0].is_fork());
        assert!(lineage[0].mutation.is_empty());
        assert_eq!(lineage[0].value, Some(5.0));

        // The forks record their parent and the perturbed `lr` only.
        assert_eq!(lineage[1].parent, Some(TrialId::new(1)));
        assert_eq!(lineage[1].mutation.len(), 1, "only lr changed");
        assert_eq!(lineage[1].mutation.get("lr"), Some(&ParamValue::F64(0.12)));
        assert!(
            lineage[1].mutation.get("hidden").is_none(),
            "an inherited shape param is not part of the mutation"
        );

        assert_eq!(lineage[2].parent, Some(TrialId::new(2)));
        assert_eq!(lineage[2].mutation.get("lr"), Some(&ParamValue::F64(0.096)));
    }

    /// A study with no forks reconstructs a flat lineage: every entry is a root.
    #[test]
    fn a_study_without_forks_is_all_roots() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(0, None, 0.1, 1.0));
        view.upsert(trial(1, None, 0.2, 2.0));
        let lineage = fork_lineage(&view);
        assert!(lineage.iter().all(|e| !e.is_fork()));
        assert!(lineage.iter().all(|e| e.mutation.is_empty()));
    }

    /// A parent outside the view (e.g. a truncated read) yields an empty mutation
    /// rather than a panic, while the parent link is still reported.
    #[test]
    fn a_missing_parent_is_clean() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(1, Some(TrialId::new(999)), 0.12, 3.0));
        let lineage = fork_lineage(&view);
        assert_eq!(lineage[0].parent, Some(TrialId::new(999)));
        assert!(
            lineage[0].mutation.is_empty(),
            "no parent to diff against, so no recovered mutation"
        );
    }
}
