//! Fork genealogy — reconstructing the population tree from storage.
//!
//! A forking scheduler ([`Pbt`](crate::scheduler::Pbt)) records lineage in two
//! places. Each fork child carries its parent on
//! [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent) and its inherited
//! configuration in [`FrozenTrial::params`](crate::trial::FrozenTrial::params);
//! and the study loop writes a typed `atune.lineage` record ([`ForkOrigin`])
//! when the child starts, naming the donor, the checkpoint step the child
//! starts from, and — for a [`Restart`](crate::scheduler::Decision::Restart) —
//! the restart mode and seed. A fresh restart has no
//! [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent) (it inherits no
//! checkpoint), so the record is its only link to the donor. Trials written
//! before the record existed are legacy forks: their parent link alone still
//! rebuilds the tree.
//!
//! The **explore** mutation is not stored as a separate field (the frozen
//! [`Storage`](crate::storage::Storage) seam has no place for it); it is
//! *recovered* as the difference between a child's parameters and its parent's —
//! precisely the parameters a [`Fork`](crate::scheduler::Decision::Fork) mutation
//! changed. A trial with no parent has an empty mutation.
//!
//! A leaf's [`Recipe`] is the schedule that produced it: the inherited
//! segments from the start of its training to the leaf, each with the
//! configuration that trained it and the fork or restart event that began it.

use crate::error::{Error, Result};
use crate::id::{TrialId, TrialNumber};
use crate::scheduler::RestartMode;
use crate::space::Assignment;
use crate::storage::trial_state::TrialStateSpec;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, Intermediate};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The kind tag of a trial's fork provenance record.
pub const LINEAGE_BLOB_KIND: &str = "atune.lineage";

/// The schema version of a trial's fork provenance record.
pub const LINEAGE_BLOB_VERSION: u32 = 1;

/// Where a trial's [`ForkOrigin`] lives: one named scope per trial.
pub(crate) const LINEAGE_STATE: TrialStateSpec = TrialStateSpec::new(
    LINEAGE_BLOB_KIND,
    LINEAGE_BLOB_VERSION,
    /* legacy_shared_scope */ false,
);

/// The restart a [`Restart`](crate::scheduler::Decision::Restart) child carries.
///
/// Read by the objective through
/// [`TrialCtx::restart`](crate::objective::TrialCtx::restart).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Restart {
    /// How the child restarts.
    pub mode: RestartMode,
    /// The child's restart seed, `seed_for(study_seed, child_number,
    /// Stream::Restart)`, for re-initialization or perturbation noise.
    pub seed: u64,
}

impl Restart {
    /// A restart of `mode` under `seed`.
    #[must_use]
    pub const fn new(mode: RestartMode, seed: u64) -> Self {
        Self { mode, seed }
    }
}

/// A trial's fork provenance: the version-1 `atune.lineage` record.
///
/// Written by the study loop when a fork or restart child starts, atomically
/// with the claim that makes it running, and never changed afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ForkOrigin {
    /// The donor trial: the fork's parent, or the trial a restart copied its
    /// configuration from.
    pub parent: TrialId,
    /// The step of the checkpoint the child started from, or `None` when it
    /// started without one (a fresh restart, or a donor that had recorded no
    /// checkpoint yet).
    pub fork_step: Option<u64>,
    /// The restart mode and seed, or `None` for a plain fork.
    pub restart: Option<Restart>,
}

impl ForkOrigin {
    /// A provenance record.
    #[must_use]
    pub const fn new(parent: TrialId, fork_step: Option<u64>, restart: Option<Restart>) -> Self {
        Self {
            parent,
            fork_step,
            restart,
        }
    }
}

/// One trial's place in the fork genealogy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LineageEntry {
    /// Storage-global identity.
    pub trial: TrialId,
    /// Per-study ordinal — the order [`fork_lineage`] returns entries in.
    pub number: TrialNumber,
    /// The trial this one forked or restarted from, if any: the donor in its
    /// [`origin`](LineageEntry::origin) when it has one, otherwise
    /// [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent).
    pub parent: Option<TrialId>,
    /// The **explore** perturbation: the parameters whose value differs from the
    /// parent's (the exploit-and-explore mutation the fork applied). Empty for a
    /// root trial, or when the parent is not in the view.
    pub mutation: Assignment,
    /// The trial's single objective value, if it has one — handy for a report or
    /// a GUI node label. `None` for a multi-objective study or an unfinished
    /// trial.
    pub value: Option<f64>,
    /// The trial's `atune.lineage` record, or `None` for a root, a legacy fork,
    /// or a reconstruction without side state ([`fork_lineage`]).
    pub origin: Option<ForkOrigin>,
}

impl LineageEntry {
    /// Creates a lineage entry with its full reconstructed data.
    #[must_use]
    pub fn new(
        trial: TrialId,
        number: TrialNumber,
        parent: Option<TrialId>,
        mutation: Assignment,
        value: Option<f64>,
        origin: Option<ForkOrigin>,
    ) -> Self {
        Self {
            trial,
            number,
            parent,
            mutation,
            value,
            origin,
        }
    }

    /// `true` if this trial is a plain fork of another: it records a parent and
    /// is not a restart.
    #[must_use]
    pub const fn is_fork(&self) -> bool {
        self.parent.is_some() && !self.is_restart()
    }

    /// `true` if this trial is a restart child.
    #[must_use]
    pub const fn is_restart(&self) -> bool {
        matches!(
            self.origin,
            Some(ForkOrigin {
                restart: Some(_),
                ..
            })
        )
    }
}

/// Reconstructs the fork genealogy of a study from a [`StudyView`].
///
/// Returns one [`LineageEntry`] per trial, **in trial-number order** (the stable
/// order [`StudyView`] iterates), so the result is deterministic and does not
/// depend on completion order. Each entry's [`mutation`](LineageEntry::mutation)
/// is the parameter difference from its parent — the recovered explore
/// perturbation. This is a pure read of the view: it sees parent links only,
/// so it misses fresh-restart edges and leaves every
/// [`origin`](LineageEntry::origin) empty.
/// [`Study::lineage`](crate::study::Study::lineage) and
/// [`StudySnapshot::lineage`](crate::study::StudySnapshot::lineage) read the
/// `atune.lineage` records too.
#[must_use]
pub fn fork_lineage(view: &StudyView) -> Vec<LineageEntry> {
    fork_lineage_with(view, &BTreeMap::new())
}

/// [`fork_lineage`] with each trial's `atune.lineage` record applied.
pub(crate) fn fork_lineage_with(
    view: &StudyView,
    origins: &BTreeMap<TrialId, ForkOrigin>,
) -> Vec<LineageEntry> {
    // Index trials by id for parent lookup. A `BTreeMap` keeps the build itself
    // order-independent; the *output* order is the view's trial-number order.
    let by_id: BTreeMap<TrialId, &FrozenTrial> =
        view.all().map(|trial| (trial.id, trial)).collect();

    view.all()
        .map(|trial| {
            let origin = origins.get(&trial.id).copied();
            let parent = origin.map_or(trial.parent, |origin| Some(origin.parent));
            let mutation = parent
                .and_then(|parent| by_id.get(&parent))
                .map_or_else(Assignment::new, |parent| mutation_of(parent, trial));
            LineageEntry {
                trial: trial.id,
                number: trial.number,
                parent,
                mutation,
                value: trial.single_objective_value(),
                origin,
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

/// The `schema` field of every exported [`Recipe`].
pub const RECIPE_SCHEMA: &str = "atune.recipe";

/// The `version` field of every exported [`Recipe`].
pub const RECIPE_VERSION: u32 = 1;

/// The schedule that produced one trial: its lineage as replayable segments.
///
/// Built by [`Study::recipe`](crate::study::Study::recipe) from parent links
/// and `atune.lineage` records only — never from reports. The segments run from
/// the start of the leaf's inherited training to the leaf: the first is a root,
/// a fresh restart, or a child that started without a checkpoint (its event
/// still names the donor), and each later segment continues its predecessor's
/// checkpoint. [`to_json`](Recipe::to_json) is the versioned export
/// (`{"schema": "atune.recipe", "version": 1, ...}`), byte-for-byte
/// deterministic for one study state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Recipe {
    /// Always [`RECIPE_SCHEMA`].
    pub schema: String,
    /// Always [`RECIPE_VERSION`].
    pub version: u32,
    /// The per-study number of the trial this recipe produces.
    pub leaf: u64,
    /// The segments, from the start of the inherited training to the leaf.
    pub segments: Vec<RecipeSegment>,
}

/// One trial's stretch of a [`Recipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RecipeSegment {
    /// The per-study number of the trial that trained this stretch.
    pub trial: u64,
    /// The step the stretch starts at: `0` for the first segment's fresh
    /// start, otherwise the step of the checkpoint the trial started from.
    pub start_step: u64,
    /// The step the stretch ends at: the step the next segment forked at, or,
    /// for the leaf, its highest reported step (`None` if it never reported).
    pub end_step: Option<u64>,
    /// The trial's full typed configuration.
    pub params: Assignment,
    /// The fork or restart that began this trial, or `None` for a root.
    pub event: Option<RecipeEvent>,
}

/// The fork or restart at the start of a [`RecipeSegment`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RecipeEvent {
    /// `"fork"` or `"restart"`.
    pub kind: String,
    /// The per-study number of the donor.
    pub parent: u64,
    /// The step of the checkpoint the trial started from, if any.
    pub fork_step: Option<u64>,
    /// The restart mode, for a restart.
    pub mode: Option<RestartMode>,
    /// The restart seed, for a restart.
    pub seed: Option<u64>,
}

impl Recipe {
    /// The versioned JSON export: two-space indented, fields in declaration
    /// order, parameters sorted by name, so equal recipes give equal bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if serialization fails (a non-finite float in a
    /// parameter).
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|error| Error::Storage(format!("recipe serialization failed: {error}")))
    }

    /// The same export on one line, for `ATUNE_RECIPE` and the source of a
    /// stored recipe estimate.
    pub(crate) fn to_compact_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|error| Error::Storage(format!("recipe serialization failed: {error}")))
    }

    /// The configuration the schedule trains with at `step`: that of the
    /// segment whose `[start_step, end_step)` contains it, the last segment
    /// for any step at or after its start, and the first segment for a step
    /// before every start. An empty recipe (never built by
    /// [`Study::recipe`](crate::study::Study::recipe)) has an empty
    /// configuration.
    #[must_use]
    pub fn params_at(&self, step: u64) -> &Assignment {
        static EMPTY: Assignment = Assignment::new();
        // Segments are contiguous — each starts where its predecessor ends —
        // so the last segment starting at or before `step` contains it; an
        // empty segment (a fork at its donor's own start step) is skipped by
        // the later segment starting at the same step.
        self.segments
            .iter()
            .rev()
            .find(|segment| segment.start_step <= step)
            .or_else(|| self.segments.first())
            .map_or(&EMPTY, |segment| &segment.params)
    }
}

/// Builds the [`Recipe`] of `leaf` from a view and its trials' lineage records.
pub(crate) fn build_recipe(
    view: &StudyView,
    origins: &BTreeMap<TrialId, ForkOrigin>,
    leaf: TrialId,
) -> Result<Recipe> {
    let by_id: BTreeMap<TrialId, &FrozenTrial> =
        view.all().map(|trial| (trial.id, trial)).collect();
    let leaf_trial = by_id
        .get(&leaf)
        .copied()
        .ok_or_else(|| Error::NotFound(format!("trial {leaf} is not in the study")))?;

    let chain = build_recipe_chain(&by_id, origins, leaf_trial)?;
    let segments = build_recipe_segments(&chain);
    Ok(Recipe {
        schema: RECIPE_SCHEMA.into(),
        version: RECIPE_VERSION,
        leaf: leaf_trial.number.get(),
        segments,
    })
}

type RecipeChain<'a> = Vec<(&'a FrozenTrial, Option<(ForkOrigin, u64)>)>;

fn build_recipe_chain<'a>(
    by_id: &BTreeMap<TrialId, &'a FrozenTrial>,
    origins: &BTreeMap<TrialId, ForkOrigin>,
    leaf_trial: &'a FrozenTrial,
) -> Result<RecipeChain<'a>> {
    // Walk leaf to root, collecting (trial, origin) while each step inherited
    // its predecessor's checkpoint. A path can be no longer than the study.
    let mut chain = Vec::new();
    let mut current = leaf_trial;
    loop {
        if chain.len() > by_id.len() {
            return Err(Error::Lineage {
                trial: current.number.get(),
                reason: "its lineage contains a cycle".into(),
            });
        }
        let origin = origins.get(&current.id).copied();
        match (origin, current.parent) {
            (None, Some(parent)) => {
                return Err(Error::Lineage {
                    trial: current.number.get(),
                    reason: format!(
                        "it forked from trial id {parent} but has no `{LINEAGE_BLOB_KIND}` record, \
                         so its fork step is unknown"
                    ),
                });
            }
            (None, None) => {
                chain.push((current, None));
                break;
            }
            (Some(origin), _) => {
                let donor = by_id
                    .get(&origin.parent)
                    .copied()
                    .ok_or_else(|| Error::Lineage {
                        trial: current.number.get(),
                        reason: format!(
                            "its donor, trial id {}, is not in the study",
                            origin.parent
                        ),
                    })?;
                chain.push((current, Some((origin, donor.number.get()))));
                if origin.fork_step.is_none() {
                    break;
                }
                current = donor;
            }
        }
    }
    chain.reverse();
    Ok(chain)
}

fn build_recipe_segments(chain: &RecipeChain<'_>) -> Vec<RecipeSegment> {
    let mut segments = Vec::with_capacity(chain.len());
    for (index, (trial, origin)) in chain.iter().enumerate() {
        let start_step = origin.and_then(|(origin, _)| origin.fork_step).unwrap_or(0);
        let end_step = match chain.get(index + 1) {
            Some((_, next)) => next.and_then(|(next, _)| next.fork_step),
            None => trial
                .intermediates
                .iter()
                .map(|Intermediate { step, .. }| *step)
                .max(),
        };
        let event = origin.map(|(origin, parent)| RecipeEvent {
            kind: if origin.restart.is_some() {
                "restart"
            } else {
                "fork"
            }
            .into(),
            parent,
            fork_step: origin.fork_step,
            mode: origin.restart.map(|restart| restart.mode),
            seed: origin.restart.map(|restart| restart.seed),
        });
        segments.push(RecipeSegment {
            trial: trial.number.get(),
            start_step,
            end_step,
            params: trial.params.clone(),
            event,
        });
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::{ForkOrigin, RECIPE_SCHEMA, Restart};
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::RestartMode;
    use crate::space::ParamValue;
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, Intermediate, TrialState};
    use std::collections::BTreeMap;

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

        let lineage = super::fork_lineage(&view);
        let [root, first_fork, second_fork] = lineage.as_slice() else {
            panic!("expected a root and two forks");
        };
        // Ordered by number.
        assert_eq!(
            lineage.iter().map(|e| e.number.get()).collect::<Vec<_>>(),
            [0, 1, 2]
        );

        // The root has no parent and an empty mutation.
        assert!(!root.is_fork());
        assert!(root.mutation.is_empty());
        assert_eq!(root.value, Some(5.0));

        // The forks record their parent and the perturbed `lr` only.
        assert_eq!(first_fork.parent, Some(TrialId::new(1)));
        assert_eq!(first_fork.mutation.len(), 1, "only lr changed");
        assert_eq!(first_fork.mutation.get("lr"), Some(&ParamValue::F64(0.12)));
        assert!(
            first_fork.mutation.get("hidden").is_none(),
            "an inherited shape param is not part of the mutation"
        );

        assert_eq!(second_fork.parent, Some(TrialId::new(2)));
        assert_eq!(
            second_fork.mutation.get("lr"),
            Some(&ParamValue::F64(0.096))
        );
    }

    /// A study with no forks reconstructs a flat lineage: every entry is a root.
    #[test]
    fn a_study_without_forks_is_all_roots() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(0, None, 0.1, 1.0));
        view.upsert(trial(1, None, 0.2, 2.0));
        let lineage = super::fork_lineage(&view);
        assert!(lineage.iter().all(|e| !e.is_fork()));
        assert!(lineage.iter().all(|e| e.mutation.is_empty()));
    }

    /// A parent outside the view (e.g. a truncated read) yields an empty mutation
    /// rather than a panic, while the parent link is still reported.
    #[test]
    fn a_missing_parent_is_clean() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(1, Some(TrialId::new(999)), 0.12, 3.0));
        let lineage = super::fork_lineage(&view);
        assert_eq!(lineage[0].parent, Some(TrialId::new(999)));
        assert!(
            lineage[0].mutation.is_empty(),
            "no parent to diff against, so no recovered mutation"
        );
    }

    fn reporting(mut trial: FrozenTrial, steps: &[u64]) -> FrozenTrial {
        for step in steps {
            trial.intermediates.push(Intermediate {
                step: *step,
                values: vec![1.0],
            });
        }
        trial
    }

    /// Ids are `number + 1`, as [`trial`] assigns them.
    const fn id(number: u64) -> TrialId {
        TrialId::new(number + 1)
    }

    /// A root (0), its fork at step 4 (1), a shrink-and-perturb restart of the
    /// fork at step 8 (2), and a fresh restart of the root (3), which has no
    /// parent link.
    fn population() -> (StudyView, BTreeMap<TrialId, ForkOrigin>) {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(reporting(trial(0, None, 0.1, 5.0), &[4, 8]));
        view.upsert(reporting(trial(1, Some(id(0)), 0.12, 3.0), &[8, 12]));
        view.upsert(reporting(trial(2, Some(id(1)), 0.12, 2.0), &[12, 16]));
        view.upsert(reporting(trial(3, None, 0.1, 4.0), &[4]));
        let shrink = RestartMode::try_new_with_shrink_perturb(0.4, 0.1).unwrap();
        let origins = BTreeMap::from([
            (id(1), ForkOrigin::new(id(0), Some(4), None)),
            (
                id(2),
                ForkOrigin::new(id(1), Some(8), Some(Restart::new(shrink, 77))),
            ),
            (
                id(3),
                ForkOrigin::new(id(0), None, Some(Restart::new(RestartMode::Fresh, 99))),
            ),
        ]);
        (view, origins)
    }

    /// The lineage record supplies a fresh restart's donor edge, which the
    /// parent link alone cannot, and separates restarts from forks.
    #[test]
    fn lineage_records_add_restart_edges() {
        let (view, origins) = population();
        let plain = super::fork_lineage(&view);
        assert_eq!(plain[3].parent, None, "a fresh restart has no parent link");
        assert!(plain.iter().all(|entry| entry.origin.is_none()));

        let lineage = super::fork_lineage_with(&view, &origins);
        assert!(lineage[1].is_fork() && !lineage[1].is_restart());
        assert!(lineage[2].is_restart() && !lineage[2].is_fork());
        assert_eq!(lineage[3].parent, Some(id(0)));
        assert!(lineage[3].is_restart());
        assert!(
            lineage[3].mutation.is_empty(),
            "a restart that copied the donor's configuration has no mutation"
        );
        assert!(!lineage[0].is_fork() && !lineage[0].is_restart());
    }

    /// A recipe walks back while each trial inherited a checkpoint: each
    /// segment ends where the next forked, the leaf ends at its highest report,
    /// and the events carry the fork step and restart mode and seed.
    #[test]
    fn a_recipe_spans_root_to_leaf() {
        let (view, origins) = population();
        let recipe = super::build_recipe(&view, &origins, id(2)).unwrap();
        assert_eq!(recipe.schema, RECIPE_SCHEMA);
        assert_eq!(recipe.leaf, 2);
        let spans: Vec<_> = recipe
            .segments
            .iter()
            .map(|segment| (segment.trial, segment.start_step, segment.end_step))
            .collect();
        assert_eq!(spans, [(0, 0, Some(4)), (1, 4, Some(8)), (2, 8, Some(16))]);
        assert!(recipe.segments[0].event.is_none());
        let fork = recipe.segments[1].event.as_ref().unwrap();
        assert_eq!(
            (fork.kind.as_str(), fork.parent, fork.fork_step),
            ("fork", 0, Some(4))
        );
        assert_eq!((fork.mode, fork.seed), (None, None));
        let restart = recipe.segments[2].event.as_ref().unwrap();
        assert_eq!(restart.kind, "restart");
        assert_eq!(restart.mode.map(|mode| mode.name()), Some("shrink_perturb"));
        assert_eq!(restart.seed, Some(77));
        assert_eq!(
            recipe.segments[1].params.get("lr"),
            Some(&ParamValue::F64(0.12))
        );
    }

    /// A fresh restart inherits no checkpoint, so its recipe is one segment
    /// starting at zero whose event still names the donor.
    #[test]
    fn a_fresh_restart_starts_its_recipe() {
        let (view, origins) = population();
        let recipe = super::build_recipe(&view, &origins, id(3)).unwrap();
        let [segment] = recipe.segments.as_slice() else {
            panic!("expected one recipe segment");
        };
        assert_eq!(
            (segment.trial, segment.start_step, segment.end_step),
            (3, 0, Some(4))
        );
        let event = segment.event.as_ref().unwrap();
        assert_eq!(
            (event.kind.as_str(), event.parent, event.fork_step),
            ("restart", 0, None)
        );
        assert_eq!(event.mode, Some(RestartMode::Fresh));
    }

    /// Equal study states give equal bytes, and the export round-trips.
    #[test]
    fn the_recipe_export_is_deterministic() {
        let (view, origins) = population();
        let first = super::build_recipe(&view, &origins, id(2))
            .unwrap()
            .to_json()
            .unwrap();
        let (view, origins) = population();
        let second = super::build_recipe(&view, &origins, id(2))
            .unwrap()
            .to_json()
            .unwrap();
        assert_eq!(first, second);
        assert!(first.starts_with("{\n  \"schema\": \"atune.recipe\",\n  \"version\": 1,"));
        let decoded: super::Recipe = serde_json::from_str(&first).unwrap();
        assert_eq!(
            decoded,
            super::build_recipe(&view, &origins, id(2)).unwrap()
        );
    }

    /// Nothing is inferred from reports: a fork without a record, a missing
    /// donor, and a missing leaf are typed errors naming the trial.
    #[test]
    fn a_recipe_refuses_an_incomplete_lineage() {
        let (view, mut origins) = population();
        origins.remove(&id(1));
        assert!(matches!(
            super::build_recipe(&view, &origins, id(2)),
            Err(Error::Lineage { trial: 1, .. })
        ));

        let (mut view, mut origins) = population();
        view.upsert(trial(4, None, 0.1, 1.0));
        origins.insert(id(4), ForkOrigin::new(TrialId::new(999), Some(2), None));
        assert!(matches!(
            super::build_recipe(&view, &origins, id(4)),
            Err(Error::Lineage { trial: 4, .. })
        ));

        let (view, origins) = population();
        assert!(matches!(
            super::build_recipe(&view, &origins, TrialId::new(999)),
            Err(Error::NotFound(_))
        ));
    }

    /// `params_at` picks the segment containing the step, the leaf at and
    /// past its start, and the first segment before any start.
    #[test]
    fn params_at_follows_the_schedule() {
        let (view, origins) = population();
        let mut recipe = super::build_recipe(&view, &origins, id(2)).unwrap();
        // Tag each segment so the answer names the segment it came from.
        for (index, segment) in (0_i64..).zip(recipe.segments.iter_mut()) {
            segment.params.insert("segment", ParamValue::I64(index));
        }
        let at = |recipe: &super::Recipe, step| recipe.params_at(step).get("segment").copied();
        // Segments: trial 0 on [0, 4), trial 1 on [4, 8), trial 2 from 8.
        let picked: Vec<_> = [0, 3, 4, 7, 8, 99]
            .into_iter()
            .map(|step| at(&recipe, step))
            .collect();
        let expected: Vec<_> = [0, 0, 1, 1, 2, 2]
            .into_iter()
            .map(|index| Some(ParamValue::I64(index)))
            .collect();
        assert_eq!(picked, expected);
        assert_eq!(
            recipe.params_at(4).get("lr"),
            Some(&ParamValue::F64(0.12)),
            "each segment carries its full configuration"
        );

        // A schedule whose first segment starts late answers earlier steps
        // with the first segment, and an empty recipe with nothing.
        recipe.segments[0].start_step = 2;
        assert_eq!(at(&recipe, 1), Some(ParamValue::I64(0)));
        recipe.segments.clear();
        assert!(recipe.params_at(5).is_empty());
    }

    /// The compact export is the same document on one line.
    #[test]
    fn the_compact_export_matches_the_pretty_one() {
        let (view, origins) = population();
        let recipe = super::build_recipe(&view, &origins, id(2)).unwrap();
        let compact = recipe.to_compact_json().unwrap();
        assert!(!compact.contains('\n'));
        let pretty: serde_json::Value = serde_json::from_str(&recipe.to_json().unwrap()).unwrap();
        let flat: serde_json::Value = serde_json::from_str(&compact).unwrap();
        assert_eq!(pretty, flat);
    }

    /// A leaf that never reported has an open end step.
    #[test]
    fn an_unreported_leaf_has_no_end_step() {
        let (mut view, mut origins) = population();
        view.upsert(trial(4, Some(id(1)), 0.2, 1.0));
        origins.insert(id(4), ForkOrigin::new(id(1), Some(12), None));
        let recipe = super::build_recipe(&view, &origins, id(4)).unwrap();
        let last = recipe.segments.last().unwrap();
        assert_eq!((last.trial, last.start_step, last.end_step), (4, 12, None));
        assert_eq!(
            recipe.segments[recipe.segments.len() - 2].end_step,
            Some(12)
        );
    }
}
