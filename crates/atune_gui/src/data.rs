//! The read-only snapshot every view renders.
//!
//! A [`StudyData`] is a [`StudyView`] — the trials, directions and space — with
//! precomputed PED-ANOVA importances and findings (left empty in an
//! observation, which paints neither: [`StudyData::observed`]). Native loading
//! copies the already hydrated view from [`StudyReader`], so per-seed replicate
//! fans and constraints arrive with the same immutable observation used for
//! ranking. It is built once (from the bundled demo, or, natively, from a study
//! file through the facade) and then only *read*; the GUI never writes a study.

#[cfg(not(target_arch = "wasm32"))]
use crate::findings;
use atune::importance::{self, ParamImportance};
use atune_core::id::TrialNumber;
use atune_core::space::SpacePolicy;
use atune_core::storage::{OutboxRecord, SnapshotConsistency};
use atune_core::study::{StudySnapshot, StudyView};
use atune_core::trial::FrozenTrial;
use std::collections::BTreeSet;

/// One study, ready to render.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StudyData {
    /// A human label for the study selector.
    pub name: String,
    /// Human-readable origin shown in the read-only status line.
    pub source: String,
    /// Consistency guarantee attached to the observation.
    pub consistency: SnapshotConsistency,
    /// Durable terminal finalizations that have not reached `Done`.
    pub pending_finalizations: Vec<OutboxRecord>,
    /// The trials, with replicate fans attached where the study has them.
    pub view: StudyView,
    /// Persisted open-space policies, including names not yet used by a trial.
    pub policies: SpacePolicy,
    /// Normalized PED-ANOVA importances for objective 0, most important first;
    /// empty for a multi-objective study and in an observation.
    pub importances: Vec<(String, f64)>,
    /// The doctor's advisory findings as display lines (see
    /// [`crate::findings`]), precomputed for the same reason the
    /// importances are.
    pub findings: Vec<String>,
}

impl StudyData {
    /// Returns the one stable parameter catalog shared by the GUI controls.
    ///
    /// Names come from the declared schema, every trial state (including
    /// running, paused, failed and pruned trials), and recorded distributions.
    /// A name may therefore be selectable before it has an observation; the
    /// corresponding view renders an explicit no-data state instead of guessing
    /// another parameter.
    pub(crate) fn parameter_names(&self) -> Vec<String> {
        let mut names = BTreeSet::new();
        if let Some(space) = self.view.space() {
            names.extend(space.names().map(str::to_owned));
        }
        names.extend(self.policies.iter().map(|(name, _)| name.to_owned()));
        for trial in self.view.all() {
            names.extend(trial.params.names().cloned());
            names.extend(trial.distributions.keys().cloned());
        }
        names.into_iter().collect()
    }

    /// The numbers of the trials that carry a replicate fan, in view order.
    pub(crate) fn fanned_trials(&self) -> Vec<u64> {
        self.view
            .all()
            .filter(|trial| !trial.replicates.is_empty())
            .map(|trial| trial.number.get())
            .collect()
    }

    /// Loads a study from a storage spec through the facade's
    /// `open_storage_read_only` (journal, `SQLite`, or remote observer backend as
    /// supported by this build), attaching each trial's replicate fan and
    /// computing the importances.
    ///
    /// Native only — the wasm build reads the embedded demo and never touches a
    /// filesystem or a socket.
    ///
    /// The remote `atune://` observer has no authentication or TLS. Use it only
    /// on loopback or a private VPN with firewall and cloud/network ACLs; put
    /// an mTLS-authenticated proxy in front when authentication or TLS is
    /// required.
    ///
    /// # Errors
    ///
    /// Anything [`open_storage_read_only`](atune::open_storage_read_only) or
    /// [`StudyReader`](atune_core::study::StudyReader) reports — a spec whose
    /// backend this build lacks, a missing/ambiguous catalog, or an importance
    /// computation failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn load(spec: &str) -> atune::Result<Self> {
        use atune_core::error::Error;
        use atune_core::study::{StudyLoadOutcome, StudyLocator, StudyReader};

        let storage = atune::open_storage_read_only(spec)?;
        let study_id = match StudyLocator::new(storage.as_ref()).find_only()? {
            StudyLoadOutcome::Loaded(id) => id,
            StudyLoadOutcome::NotFound => {
                return Err(Error::NotFound(format!("no study in storage `{spec}`")));
            }
            StudyLoadOutcome::Conflict => {
                return Err(Error::Conflict(format!(
                    "storage `{spec}` contains multiple studies; the GUI will not guess an id"
                )));
            }
        };
        let reader = StudyReader::try_new(storage, study_id)?;
        let name = reader.config().name().to_owned();
        Self::try_new(name, display_source(spec), reader.snapshot())
    }

    /// Builds the display model from one hydrated observation, importances
    /// and findings included.
    ///
    /// # Errors
    ///
    /// An importance computation failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn try_new(
        name: String,
        source: String,
        snapshot: &StudySnapshot,
    ) -> atune::Result<Self> {
        let mut data = Self::observed(name, source, snapshot);
        if data.view.directions().len() == 1 {
            let raw = importance::param_importances_snapshot(snapshot, 0)?;
            data.importances = normalized_pairs(&raw);
        }
        data.findings = findings::finding_lines_snapshot(snapshot);
        Ok(data)
    }

    /// Builds the display model from one hydrated observation, without the
    /// importances and findings: what an observation's charts read, and no
    /// more, since a live owner rebuilds it on every new snapshot.
    ///
    /// `StudyReader` and `Study::snapshot` have already hydrated the canonical
    /// view with constraint values and replicate fans. Copy that one
    /// observation; do not perform an N+1 per-trial fan read that could
    /// disagree with its epoch.
    pub(crate) fn observed(name: String, source: String, snapshot: &StudySnapshot) -> Self {
        copies::add(snapshot.view().len());
        Self {
            name,
            source,
            consistency: snapshot.consistency(),
            pending_finalizations: snapshot.pending_finalizations().to_vec(),
            view: snapshot.view().clone(),
            policies: snapshot.policies().clone(),
            importances: Vec::new(),
            findings: Vec::new(),
        }
    }

    /// Folds `snapshot`, a later observation of the same study, into data
    /// [`observed`](Self::observed) earlier, copying only the trials numbered
    /// in `changed`: the caller vouches that no other trial differs.
    ///
    /// Returns whether a changed trial moved what the history or Pareto chart
    /// plots, or `None` when `snapshot` cannot be this data's successor —
    /// another study or objective count, a changed trial it lacks, or a new
    /// trial `changed` missed — and the data, now partly folded, must be
    /// observed again.
    pub(crate) fn update(
        &mut self,
        snapshot: &StudySnapshot,
        changed: impl IntoIterator<Item = TrialNumber>,
    ) -> Option<bool> {
        let next = snapshot.view();
        if next.study() != self.view.study() || next.directions() != self.view.directions() {
            return None;
        }
        let mut charts = false;
        for number in changed {
            let trial = next.get(number)?;
            charts |= charted(self.view.get(number)) != charted(Some(trial));
            copies::add(1);
            self.view.upsert(trial.clone());
        }
        if self.view.len() != next.len() {
            return None;
        }
        self.view.apply(Vec::new(), next.cursor()).ok()?;
        self.consistency = snapshot.consistency();
        self.pending_finalizations = snapshot.pending_finalizations().to_vec();
        self.policies.clone_from(snapshot.policies());
        Some(charts)
    }
}

/// What the history and Pareto charts read of a trial: the objective vector it
/// competes on and its constraints. `None` for a trial neither chart counts (a
/// running, paused or failed one, or none at all).
fn charted(trial: Option<&FrozenTrial>) -> Option<(&[f64], &[f64])> {
    let trial = trial?;
    Some((trial.objective_value()?, trial.constraints.as_slice()))
}

/// Normalized importances as the `(name, share)` pairs the charts read, so the
/// pure geometry layer needs no `atune` type.
pub(crate) fn normalized_pairs(raw: &[ParamImportance]) -> Vec<(String, f64)> {
    importance::normalized(raw)
        .into_iter()
        .map(|entry| (entry.name, entry.importance))
        .collect()
}

/// How many trials this thread has copied out of snapshots: what the tests
/// read to see that a revision copies its delta and no more.
#[cfg(test)]
pub(crate) mod copies {
    use std::cell::Cell;

    thread_local! {
        static COPIED: Cell<usize> = const { Cell::new(0) };
    }

    /// Counts `trials` more copied trials.
    pub(crate) fn add(trials: usize) {
        COPIED.with(|copied| copied.set(copied.get() + trials));
    }

    /// The trials copied since the last call.
    pub(crate) fn take() -> usize {
        COPIED.with(|copied| copied.replace(0))
    }
}

/// Outside tests nothing counts copies.
#[cfg(not(test))]
mod copies {
    /// Counts nothing.
    pub(crate) const fn add(_trials: usize) {}
}

/// Native canonical-fixture helpers shared by GUI unit tests.
///
/// The source journals live in `atune_core` so every surface consumes the same
/// immutable bytes. Tests copy one journal into an owned temporary directory
/// before opening it; the checked-in source is never a writable target.
#[cfg(all(test, not(target_arch = "wasm32"), feature = "system"))]
#[expect(
    clippy::expect_used,
    reason = "canonical fixture helper failures should identify the missing test input"
)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{env, fs, io, process};

    /// A directory for one test's files, removed on drop.
    ///
    /// The crate takes no `tempfile` dev-dependency, so its tests share this one
    /// helper instead of each carrying a private copy.
    #[derive(Debug)]
    pub(crate) struct TempDir {
        /// The directory.
        path: PathBuf,
    }

    impl TempDir {
        /// Creates a fresh directory named `atune-gui-<tag>-<process id>-<serial>`
        /// under the system temp directory, removed on drop.
        ///
        /// The directory is created exclusively: a path that already exists (a
        /// leftover from an earlier run, say) is skipped rather than adopted.
        #[allow(
            clippy::panic,
            reason = "test support fails loudly on an unusable temp dir"
        )]
        pub(crate) fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            loop {
                let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
                let path =
                    env::temp_dir().join(format!("atune-gui-{tag}-{}-{serial}", process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self { path },
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("create temporary directory {}: {error}", path.display()),
                }
            }
        }

        /// `name` inside the directory.
        pub(crate) fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    const FIXTURE_DIR: &str = "../atune_core/tests/fixtures/canonical";
    const MANIFEST_BYTES: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../atune_core/tests/fixtures/canonical/manifest.json"
    ));
    const SINGLE_BYTES: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../atune_core/tests/fixtures/canonical/single.atj"
    ));
    const MULTI_BYTES: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../atune_core/tests/fixtures/canonical/multi.atj"
    ));

    fn fixture_bytes(name: &str) -> Option<&'static [u8]> {
        match name {
            "single.atj" => Some(SINGLE_BYTES),
            "multi.atj" => Some(MULTI_BYTES),
            _ => None,
        }
    }

    fn fixture_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURE_DIR)
            .join(name)
    }

    /// A copied canonical journal and its source, with cleanup owned by the
    /// test that created it.
    pub(crate) struct FixtureCopy {
        source: PathBuf,
        copied: PathBuf,
        /// Owns the copy's directory; dropping it removes the copy.
        _dir: TempDir,
    }

    impl FixtureCopy {
        /// The copied journal path, suitable for the read-only GUI loader.
        pub(crate) fn path(&self) -> &Path {
            &self.copied
        }

        /// The checked-in source path, retained for byte-preservation checks.
        pub(crate) fn source(&self) -> &Path {
            &self.source
        }

        /// A UTF-8 storage spec for the copied journal.
        pub(crate) fn spec(&self) -> &str {
            self.copied
                .to_str()
                .expect("temporary fixture path is UTF-8")
        }
    }

    /// Copies one exact embedded canonical journal to an owned temporary
    /// directory, after verifying the checked-in source bytes.
    pub(crate) fn copy_fixture(name: &str) -> FixtureCopy {
        assert_manifest_bytes();
        let source = fixture_path(name);
        let source_bytes = fs::read(&source).expect("read canonical fixture source");
        assert_eq!(
            source_bytes,
            fixture_bytes(name).expect("fixture is embedded in the canonical manifest"),
            "checked-in canonical fixture differs from embedded bytes"
        );

        let dir = TempDir::new("canonical");
        let copied = dir.join(name);
        let embedded = fixture_bytes(name).expect("fixture is embedded in the canonical manifest");
        fs::write(&copied, embedded).expect("copy embedded GUI fixture");
        assert_eq!(
            fs::read(&copied).expect("read copied canonical fixture"),
            embedded,
            "copied canonical fixture must retain identical bytes"
        );
        FixtureCopy {
            source,
            copied,
            _dir: dir,
        }
    }

    /// Verifies the checked-in manifest is the exact embedded manifest.
    pub(crate) fn assert_manifest_bytes() {
        let source =
            fs::read(fixture_path("manifest.json")).expect("read canonical fixture manifest");
        assert_eq!(
            source, MANIFEST_BYTES,
            "checked-in canonical manifest differs from embedded bytes"
        );
    }
}

/// Keeps the source useful in the sidebar without echoing URL userinfo into
/// the rendered UI or a screenshot. Storage specs should not contain
/// credentials, but the display boundary remains defensive for copied URLs.
#[cfg(not(target_arch = "wasm32"))]
fn display_source(spec: &str) -> String {
    let visible = spec
        .split_once("://")
        .and_then(|(scheme, rest)| {
            let authority_end = rest
                .find(|character| ['/', '?', '#'].contains(&character))
                .unwrap_or(rest.len());
            let authority = &rest[..authority_end];
            let (_, host) = authority.rsplit_once('@')?;
            Some(format!(
                "{scheme}://<redacted>@{host}{}",
                &rest[authority_end..]
            ))
        })
        .unwrap_or_else(|| spec.to_owned());
    format!("storage `{visible}`")
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "system"))]
mod tests {
    use super::{StudyData, display_source};
    use atune::id::TrialNumber;
    use atune::importance;
    use atune::space::{Open, Scale, SpacePolicy};
    use atune::storage::JournalStorage;
    use atune::study::{Direction, Study, StudyConfig};
    use atune_core::pareto::constraint;
    use atune_core::storage::SnapshotConsistency;
    use std::fs;
    use std::sync::Arc;

    #[test]
    fn native_loader_keeps_constraints_on_the_canonical_view() {
        let dir = super::test_support::TempDir::new("constrained");
        let path = dir.join("study.atj");
        let storage = Arc::new(JournalStorage::try_new(&path).unwrap());
        let study = Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .create(
                StudyConfig::new("gui-constrained")
                    .with_directions([Direction::Minimize])
                    .unwrap(),
            )
            .unwrap();

        for (objective, constraint) in [(-100.0, Some(5.0)), (10.0, Some(-1.0)), (-1_000.0, None)] {
            let mut ctx = study.ask().unwrap().unwrap();
            ctx.suggest_f64("x", 0.0..=100.0, Scale::Linear).unwrap();
            if let Some(value) = constraint {
                ctx.record_constraints(&[value]).unwrap();
            }
            study.tell(ctx, objective.into()).unwrap();
        }
        drop(study);
        drop(storage);

        let spec = path.to_str().expect("temp path is UTF-8");
        let data = StudyData::load(spec).unwrap();
        assert_eq!(data.name, "gui-constrained");
        assert_eq!(
            data.view.best().map(|trial| trial.number.get()),
            Some(1),
            "a feasible trial beats attractive infeasible and undeclared trials"
        );
        assert_eq!(data.source, format!("storage `{spec}`"));
        assert_eq!(
            data.view.get(TrialNumber::new(0)).unwrap().constraints,
            vec![5.0]
        );
        assert_eq!(
            data.view.get(TrialNumber::new(1)).unwrap().constraints,
            vec![-1.0]
        );
        assert!(
            data.view
                .get(TrialNumber::new(2))
                .unwrap()
                .constraints
                .is_empty(),
            "the undeclared trial remains distinguishable"
        );
    }

    #[test]
    fn source_display_redacts_url_userinfo() {
        assert_eq!(
            display_source("atune://alice:secret@example.test:9000/study"),
            "storage `atune://<redacted>@example.test:9000/study`"
        );
        assert_eq!(
            display_source("experiments/run.atj"),
            "storage `experiments/run.atj`"
        );
    }

    #[test]
    fn native_loader_retains_policy_only_parameter_names() {
        let dir = super::test_support::TempDir::new("policy-only");
        let path = dir.join("study.atj");
        let storage = Arc::new(JournalStorage::try_new(&path).unwrap());
        let policy = SpacePolicy::new()
            .insert("policy_only", Open::new_with_linear(0.0..=1.0))
            .unwrap();
        let study = Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .policy(policy)
            .create(StudyConfig::new("gui-policy-only"))
            .unwrap();
        drop(study);
        drop(storage);

        let spec = path.to_str().expect("temp path is UTF-8");
        let data = StudyData::load(spec).expect("load policy-only study");
        assert_eq!(
            data.parameter_names(),
            vec![String::from("policy_only")],
            "a persisted growth policy is a selectable parameter even before a trial"
        );
        assert!(data.view.space().is_none(), "raw view schema is unchanged");
        assert!(data.policies.get("policy_only").is_some());
    }

    #[test]
    fn canonical_manifest_bytes_are_pinned() {
        super::test_support::assert_manifest_bytes();
    }

    #[test]
    fn native_loader_reads_the_canonical_single_snapshot_without_mutation() {
        use super::test_support::copy_fixture;
        use atune::diagnose::Diagnosis;
        use atune_core::id::{StudyId, TrialNumber};
        use atune_core::storage::{JournalStorage, Storage};
        use atune_core::study::StudyReader;
        use atune_core::trial::TrialState;

        let fixture = copy_fixture("single.atj");
        let source_before = fs::read(fixture.source()).expect("read source before load");
        let copied_before = fs::read(fixture.path()).expect("read copy before load");
        let data = StudyData::load(fixture.spec()).expect("load canonical single fixture");

        assert_eq!(data.name, "canonical-single");
        assert_eq!(data.source, format!("storage `{}`", fixture.spec()));
        assert_eq!(data.consistency, SnapshotConsistency::Atomic);
        assert_eq!(data.view.len(), 45);
        assert_eq!(data.view.completed().count(), 44);
        assert_eq!(
            data.view.best().map(|trial| trial.number),
            Some(TrialNumber::new(1)),
            "the feasible winner outranks the attractive infeasible trial"
        );
        assert_eq!(
            data.view
                .pareto_front()
                .into_iter()
                .map(|trial| trial.number)
                .collect::<Vec<_>>(),
            vec![TrialNumber::new(1)]
        );

        assert_eq!(
            data.view
                .get(TrialNumber::new(0))
                .expect("infeasible trial")
                .constraints,
            vec![1.0]
        );
        assert_eq!(
            data.view
                .get(TrialNumber::new(1))
                .expect("feasible trial")
                .constraints,
            vec![-1.0]
        );
        for number in [42, 43] {
            assert!(
                data.view
                    .get(TrialNumber::new(number))
                    .expect("undeclared fixture trial")
                    .constraints
                    .is_empty(),
                "trial {number} is semantically undeclared"
            );
        }
        let malformed = data
            .view
            .get(TrialNumber::new(44))
            .expect("malformed-objective fixture trial");
        assert_eq!(malformed.state, TrialState::Pruned);
        assert_eq!(malformed.objective_value().map(<[f64]>::len), Some(2));

        let storage = Arc::new(
            JournalStorage::try_new_read_only(fixture.path())
                .expect("open copied fixture read-only"),
        );
        let reader =
            StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
                .expect("hydrate copied canonical fixture");
        let expected_importances = super::normalized_pairs(
            &importance::param_importances_snapshot(reader.snapshot(), 0)
                .expect("canonical importance"),
        );
        assert_eq!(data.importances, expected_importances);
        assert!(
            data.importances.iter().all(|(_, value)| value.is_finite()),
            "malformed objective does not poison importance"
        );
        let diagnosis = Diagnosis::compute_snapshot(reader.snapshot(), None);
        assert_eq!(diagnosis.completed, 44);
        assert!(!diagnosis.insufficient_data);
        assert_eq!(
            data.findings,
            super::super::findings::finding_lines_snapshot(reader.snapshot())
        );
        assert!(
            !data.findings.is_empty(),
            "canonical diagnosis has a display state"
        );

        assert_eq!(
            fs::read(fixture.source()).expect("read source after load"),
            source_before,
            "GUI read loading must not mutate the checked-in fixture"
        );
        assert_eq!(
            fs::read(fixture.path()).expect("read copy after load"),
            copied_before,
            "GUI read loading must not mutate its copied fixture"
        );
    }

    #[test]
    fn native_loader_keeps_explicit_empty_and_absent_constraints_undeclared() {
        use super::test_support::copy_fixture;
        use atune_core::id::{StudyId, TrialId, TrialNumber};
        use atune_core::pareto::constraint::CONSTRAINT_BLOB_KIND;
        use atune_core::storage::{JournalStorage, SnapshotRequest, Storage};
        use atune_core::study::StudyReader;

        let fixture = copy_fixture("single.atj");
        let data = StudyData::load(fixture.spec()).expect("load canonical single fixture");
        assert_eq!(
            data.view
                .get(TrialNumber::new(42))
                .expect("explicit empty")
                .constraints,
            [] as [f64; 0]
        );
        assert_eq!(
            data.view
                .get(TrialNumber::new(43))
                .expect("absent state")
                .constraints,
            [] as [f64; 0]
        );

        let storage = Arc::new(
            JournalStorage::try_new_read_only(fixture.path())
                .expect("open copied fixture read-only"),
        );
        let reader =
            StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
                .expect("hydrate copied canonical fixture");
        let raw = storage
            .read_snapshot(
                &SnapshotRequest::new(StudyId::new(0)).with_trial_state_kind(CONSTRAINT_BLOB_KIND),
            )
            .expect("read canonical constraint state");
        assert!(
            raw.state(&constraint::constraint_scope(
                StudyId::new(0),
                TrialId::new(42),
            ))
            .is_some(),
            "explicit empty state remains persisted"
        );
        assert!(
            raw.state(&constraint::constraint_scope(
                StudyId::new(0),
                TrialId::new(43),
            ))
            .is_none(),
            "absent state remains absent"
        );
        assert!(reader.snapshot().view().get(TrialNumber::new(42)).is_some());
        assert!(reader.snapshot().view().get(TrialNumber::new(43)).is_some());
    }

    #[test]
    fn native_loader_reads_the_canonical_multi_front_and_malformed_trial_safely() {
        use super::test_support::copy_fixture;
        use atune_core::id::TrialNumber;
        use atune_core::trial::TrialState;

        let fixture = copy_fixture("multi.atj");
        let data = StudyData::load(fixture.spec()).expect("load canonical multi fixture");
        assert_eq!(data.name, "canonical-multi");
        assert_eq!(data.view.len(), 8);
        assert_eq!(data.view.completed().count(), 7);
        assert!(
            data.view.best().is_none(),
            "multi-objective has no scalar winner"
        );
        assert_eq!(
            data.view
                .pareto_front()
                .into_iter()
                .map(|trial| trial.number)
                .collect::<Vec<_>>(),
            vec![TrialNumber::new(1), TrialNumber::new(2)],
            "feasible front excludes the attractive infeasible trial"
        );
        assert!(
            !data
                .view
                .pareto_front()
                .iter()
                .any(|trial| trial.number == TrialNumber::new(0))
        );
        for number in [5, 6] {
            assert_eq!(
                data.view
                    .get(TrialNumber::new(number))
                    .expect("undeclared fixture trial")
                    .constraints,
                [] as [f64; 0]
            );
        }
        let malformed = data
            .view
            .get(TrialNumber::new(7))
            .expect("malformed-objective fixture trial");
        assert_eq!(malformed.state, TrialState::Pruned);
        assert_eq!(malformed.objective_value().map(<[f64]>::len), Some(1));
        assert!(
            data.importances.is_empty(),
            "multi-objective importance is omitted"
        );
        assert!(
            !data.findings.is_empty(),
            "canonical diagnosis has a display state"
        );
    }
}
