//! The read-only snapshot every view renders.
//!
//! A [`StudyData`] is a [`StudyView`] — the trials, directions and space — with
//! the two things a view needs that a bare snapshot read does not carry: the
//! per-seed replicate fans attached onto each trial, and the precomputed
//! PED-ANOVA importances. It is built once (from the bundled demo, or, natively,
//! from a study file through the facade) and then only *read*; the GUI never
//! writes a study.

use atune_core::study::StudyView;

/// One study, ready to render.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StudyData {
    /// A human label for the study selector.
    pub name: String,
    /// The trials, with replicate fans attached where the study has them.
    pub view: StudyView,
    /// Normalized PED-ANOVA importances for objective 0, most important first;
    /// empty for a multi-objective study.
    pub importances: Vec<(String, f64)>,
}

impl StudyData {
    /// Loads a study from a storage spec through the facade's `open_storage`
    /// (`:memory:`, an `*.atj` journal, a `*.db`/`*.sqlite` database, or an
    /// `atune://host:port` server, subject to the build's features), attaching
    /// each trial's replicate fan and computing the importances.
    ///
    /// Native only — the wasm build reads the embedded demo and never touches a
    /// filesystem or a socket.
    ///
    /// # Errors
    ///
    /// Anything [`open_storage`](atune::open_storage) or
    /// [`Study::load`](atune_core::study::Study::load) reports — a spec whose
    /// backend this build lacks, a missing/ambiguous catalog, or an importance
    /// computation failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn load(spec: &str) -> atune::Result<Self> {
        use atune_core::error::Error;
        use atune_core::study::{Study, StudyLoadOutcome, StudyLocator};

        let storage = atune::open_storage(spec)?;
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
        let study = Study::builder().storage(storage).load(study_id)?;

        // Start from the synced view, then attach each trial's replicate fan
        // (storage leaves `replicates` empty — the fan lives in a state blob).
        let mut view = study.view()?;
        let trials: Vec<atune_core::trial::FrozenTrial> = view.all().cloned().collect();
        for mut trial in trials {
            if let Some(fan) = study.trial_fan(trial.id)? {
                trial.replicates = fan.tune;
                view.upsert(trial);
            }
        }

        let importances = if view.directions().len() == 1 {
            let raw = atune::importance::param_importances(&view, 0)?;
            atune::importance::normalized(&raw)
        } else {
            Vec::new()
        };

        Ok(Self {
            name: spec.to_owned(),
            view,
            importances,
        })
    }
}
