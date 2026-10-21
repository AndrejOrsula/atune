//! `SQLite` CRUD and study-catalog trait implementations.

use super::{
    AtomicImportStorage, Clock, Cursor, Distribution, Error, FinalizationWriteKind, FrozenTrial,
    OptionalExtension, ParamValue, PathBuf, Result, Scope, SnapshotRequest, SqliteStorage,
    StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyConfig, StudyCreateOutcome, StudyId,
    StudyLoadOutcome, StudySummary, SyncPage, TrialDelta, TrialId, TrialLifecycleStorage,
    TrialNumber, TrialRecord, TrialState, TrialTemplate, UserAttrs, bump_seq, finalization_blob,
    from_json, insert_study, is_reserved_finalization_scope, lifecycle_row, lock_trial,
    managed_trial_for_scope, no_study, no_trial, overflow, put_param, put_param_batch, put_report,
    put_state_row, put_trial_user_attr, put_values, read, read_snapshot_tx, scope_key, sql,
    state_from_text, study_row, to_i64, to_json, to_u64, touch, unsupported,
    validate_guarded_access, validate_param_batch, validate_user_attr_key,
};

impl Storage for SqliteStorage {
    fn backing_paths(&self) -> Option<Vec<PathBuf>> {
        Some(self.backing_paths.clone())
    }

    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        cfg.validate()?;
        self.write(|tx| insert_study(tx, &cfg))
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.read(|tx| {
            let raw: String = tx
                .query_row(
                    "SELECT config FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a study configuration", &err))?
                .ok_or_else(|| no_study(study))?;
            from_json("the study configuration", &raw)
        })
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.read(|tx| {
            let raw: String = tx
                .query_row(
                    "SELECT user_attrs FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading study user attributes", &err))?
                .ok_or_else(|| no_study(study))?;
            from_json("study user attributes", &raw)
        })
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        self.write(|tx| {
            let raw: String = tx
                .query_row(
                    "SELECT user_attrs FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading study user attributes", &err))?
                .ok_or_else(|| no_study(study))?;
            let mut attrs: UserAttrs = from_json("study user attributes", &raw)?;
            attrs.insert(key.to_owned(), value);
            let encoded = to_json("study user attributes", &attrs)?;
            tx.execute(
                "UPDATE study SET user_attrs = ?1 WHERE id = ?2",
                rusqlite::params![encoded, to_i64(study.get())],
            )
            .map_err(|err| sql("writing study user attributes", &err))?;
            Ok(())
        })
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        let now = self.options.clock.now_millis();
        let worker = self.options.worker;
        self.write(|tx| {
            // Read, insert and bump inside one IMMEDIATE transaction: this is
            // the whole race-safe-contiguous-numbering story. No application
            // counter, no AUTOINCREMENT that could leave a gap.
            let row = study_row(tx, study)?;
            let number = row.next_number;
            let next_number = number
                .checked_add(1)
                .ok_or_else(|| overflow("trial number"))?;
            let seq = bump_seq(tx, study, row.seq)?;

            tx.execute(
                "INSERT INTO trial(study, number, state, seq, created_at_millis, worker, parent)
                 VALUES (?1, ?2, 'waiting', ?3, ?4, ?5, ?6)",
                rusqlite::params![
                    to_i64(study.get()),
                    to_i64(number),
                    to_i64(seq),
                    to_i64(now),
                    to_i64(worker.get()),
                    // Recorded verbatim and never resolved: nothing follows the
                    // link, so validating it would only invent a failure mode.
                    template
                        .as_ref()
                        .and_then(|template| template.parent)
                        .map(|parent| to_i64(parent.get())),
                ],
            )
            .map_err(|err| sql("creating a trial", &err))?;
            let id = TrialId::new(to_u64(tx.last_insert_rowid()));

            if let Some(template) = &template {
                // A template's fixed parameters are known before sampling; their
                // distributions are not, so they carry none and do not enter the
                // compatibility gate until a `write_params` supplies them.
                for (name, value) in &template.fixed {
                    put_param(tx, id, name, *value, None)?;
                }
            }
            tx.execute(
                "UPDATE study SET next_number = ?1 WHERE id = ?2",
                [to_i64(next_number), to_i64(study.get())],
            )
            .map_err(|err| sql("advancing the trial counter", &err))?;

            Ok(TrialRecord {
                id,
                number: TrialNumber::new(number),
                study,
                state: TrialState::Waiting,
                created_at_millis: now,
            })
        })
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        let now = self.options.clock.now_millis();
        let worker = self.options.worker;
        self.write(|tx| {
            let (study, current): (i64, String) = tx
                .query_row(
                    "SELECT study, state FROM trial WHERE id = ?1",
                    [to_i64(trial.get())],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .map_err(|err| sql("reading a trial state", &err))?
                .ok_or_else(|| no_trial(trial))?;

            if lifecycle_row(tx, trial)?.is_some() {
                return Err(unsupported("try_transition"));
            }

            // The current-state check comes FIRST: a caller whose `from` is
            // stale has lost a race, whatever it went on to ask for. Losing a
            // race is normal, so it is `Ok(false)` and never an error.
            if state_from_text(&current)? != from {
                return Ok(false);
            }
            if !from.can_transition_to(to) {
                return Err(Error::Conflict(format!(
                    "{trial}: {from:?} -> {to:?} is not a legal transition"
                )));
            }

            let study = StudyId::new(to_u64(study));
            let row = study_row(tx, study)?;
            let seq = row.seq.checked_add(1).ok_or_else(|| overflow("sequence"))?;
            // The conditional UPDATE is what decides the boolean: its affected
            // row count is 1 for the winner and 0 for everyone who arrived after
            // the state had already moved. The study's own sequence is advanced
            // only *after* that count is known, so a lost race leaves the study
            // exactly as it was — no phantom delta, no cursor movement.
            //
            // The worker stamp is claimed on `-> Running` and nowhere else: a
            // worker failing somebody else's stale trial over must not end up
            // recorded as its owner.
            let changed = tx
                .execute(
                    "UPDATE trial
                       SET state = ?1, seq = ?2,
                           worker = CASE WHEN ?3 THEN ?4 ELSE worker END,
                           finished_at_millis = CASE WHEN ?5 THEN ?6 ELSE finished_at_millis END
                     WHERE id = ?7 AND state = ?8",
                    rusqlite::params![
                        to.as_str(),
                        to_i64(seq),
                        to == TrialState::Running,
                        to_i64(worker.get()),
                        to.is_finished(),
                        to_i64(now),
                        to_i64(trial.get()),
                        from.as_str(),
                    ],
                )
                .map_err(|err| sql("transitioning a trial", &err))?;
            if changed == 0 {
                // Unreachable while this transaction holds the write lock, and
                // still the honest answer if it ever were not: somebody else
                // moved the trial first.
                return Ok(false);
            }
            bump_seq(tx, study, row.seq)?;
            Ok(true)
        })
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "write_params")?;

            // ---- validate the whole batch, mutating nothing -----------------
            validate_param_batch(tx, lock.study, batch)?;

            // ---- commit -----------------------------------------------------
            put_param_batch(tx, lock.study, trial, batch)?;
            touch(tx, trial, &lock)
        })
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "report")?;
            put_report(tx, trial, step, values)?;
            touch(tx, trial, &lock)
        })
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_values")?;
            if values.len() != lock.row.objectives {
                return Err(Error::Conflict(format!(
                    "set_values: study declares {} objective(s), got {}",
                    lock.row.objectives,
                    values.len()
                )));
            }
            put_values(tx, trial, values)?;
            touch(tx, trial, &lock)
        })
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_error")?;
            // Verbatim, and replacing rather than appending: the last thing that
            // went wrong is what the record should say.
            tx.execute(
                "UPDATE trial SET error = ?1 WHERE id = ?2",
                rusqlite::params![message, to_i64(trial.get())],
            )
            .map_err(|err| sql("recording a trial error", &err))?;
            touch(tx, trial, &lock)
        })
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "heartbeat")?;
            // The CALLER's timestamp, verbatim: staleness is a comparison
            // between a value one worker wrote and a value another read, so
            // storage must never substitute a clock reading of its own.
            tx.execute(
                "UPDATE trial SET heartbeat_millis = ?1 WHERE id = ?2",
                [to_i64(now_millis), to_i64(trial.get())],
            )
            .map_err(|err| sql("recording a heartbeat", &err))?;
            touch(tx, trial, &lock)
        })
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_trial_user_attr")?;
            put_trial_user_attr(tx, trial, key, value)?;
            touch(tx, trial, &lock)
        })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let data = to_json("a state blob", &blob.data)?;
        self.write(|tx| {
            if let Scope::Named(study, _) = &scope
                && is_reserved_finalization_scope(&scope, *study)
            {
                return Err(Error::Unsupported(
                    "the finalization claim state is reserved for lifecycle ownership".into(),
                ));
            }
            if let Some(trial) = managed_trial_for_scope(tx, &scope)? {
                return Err(unsupported(&format!("put_state for {trial}")));
            }
            match &scope {
                Scope::Study(study) | Scope::Named(study, _) => {
                    study_row(tx, *study)?;
                }
                Scope::Sampler(study) | Scope::Scheduler(study) => {
                    study_row(tx, *study)?;
                    let claim = finalization_blob(tx, *study)?;
                    validate_guarded_access(
                        claim.as_ref(),
                        *study,
                        None,
                        FinalizationWriteKind::CanonicalState,
                    )?;
                }
                Scope::Trial(trial) => {
                    let known: Option<i64> = tx
                        .query_row(
                            "SELECT id FROM trial WHERE id = ?1",
                            [to_i64(trial.get())],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(|err| sql("reading a trial", &err))?;
                    if known.is_none() {
                        return Err(no_trial(*trial));
                    }
                }
            }
            // A state write replaces; it never appends or merges, and `kind`
            // and `version` are part of what it replaces.
            put_state_row(tx, &scope, &blob, &data)?;
            // Deliberately NO `touch`: a state write is not a trial change, so
            // it produces no delta and does not advance the study's cursor.
            Ok(())
        })
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        Some(self)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.read(|tx| {
            let (kind, owner, name) = scope_key(&scope);
            let found: Option<(String, i64, String)> = tx
                .query_row(
                    "SELECT kind, version, data FROM state
                     WHERE scope = ?1 AND owner = ?2 AND name = ?3",
                    rusqlite::params![kind, owner, name],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()
                .map_err(|err| sql("reading a state blob", &err))?;
            found
                .map(|(blob_kind, version, data)| {
                    let version = u32::try_from(version).map_err(|_| {
                        Error::Storage(format!("sqlite: state blob version {version} is not a u32"))
                    })?;
                    Ok(StateBlob::new(
                        blob_kind,
                        version,
                        from_json("a state blob", &data)?,
                    ))
                })
                .transpose()
        })
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        self.read(|tx| read_snapshot_tx(tx, request, |_| {}))
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.read(|tx| {
            let head: Option<i64> = tx
                .query_row(
                    "SELECT seq FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a study head", &err))?;
            let head = to_u64(head.ok_or_else(|| no_study(study))?);
            let deltas = read::load_deltas(tx, study, cursor)?;
            // Monotone by contract, and equal to the input exactly when nothing
            // is new — including for a cursor from the future.
            Ok((deltas, Cursor::new(head.max(cursor.get()))))
        })
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        self.read(|tx| {
            let head: Option<i64> = tx
                .query_row(
                    "SELECT seq FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a study head", &err))?;
            let head = to_u64(head.ok_or_else(|| no_study(study))?);
            let (deltas, more) = read::load_deltas_limited(tx, study, cursor, max_trials)?;
            // A truncated page may only cover what it hands out, or the changes
            // the `LIMIT` left behind would be lost; an untruncated one is a
            // whole `sync` and so lands on the study head like one, which is
            // what lets a caller stop paging without a final empty round trip.
            let page = if more {
                deltas.last().map_or(cursor, |delta| Cursor::new(delta.seq))
            } else {
                Cursor::new(head.max(cursor.get()))
            };
            Ok(SyncPage {
                deltas,
                cursor: page,
                more,
            })
        })
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.read(|tx| read::load_trial(tx, trial))
    }
}

impl StudyCatalog for SqliteStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        // Validate before checking occupancy: an invalid candidate remains an
        // error even when another process already owns the catalog.
        cfg.validate()?;
        self.write(|tx| {
            // `write` starts BEGIN IMMEDIATE, so this check and the insert
            // below share the same SQLite write lock with no TOCTOU window.
            let occupied: Option<i64> = tx
                .query_row("SELECT id FROM study LIMIT 1", [], |row| row.get(0))
                .optional()
                .map_err(|err| sql("checking whether the study catalog is empty", &err))?;
            if occupied.is_some() {
                return Ok(StudyCreateOutcome::Occupied);
            }
            Ok(StudyCreateOutcome::Created(insert_study(tx, &cfg)?))
        })
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        self.read(|tx| {
            let mut statement = tx
                .prepare("SELECT id, name FROM study ORDER BY id ASC")
                .map_err(|err| sql("preparing the study catalog listing", &err))?;
            let mut rows = statement
                .query([])
                .map_err(|err| sql("reading the study catalog listing", &err))?;
            let mut studies = Vec::new();
            while let Some(row) = rows
                .next()
                .map_err(|err| sql("reading a study catalog row", &err))?
            {
                let id = row
                    .get::<_, i64>(0)
                    .map_err(|err| sql("reading a study catalog id", &err))?;
                let name = row
                    .get::<_, String>(1)
                    .map_err(|err| sql("reading a study catalog name", &err))?;
                studies.push(StudySummary::new(StudyId::new(to_u64(id)), name));
            }
            Ok(studies)
        })
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        self.read(|tx| {
            let mut statement = tx
                .prepare("SELECT id FROM study WHERE name = ?1 ORDER BY id ASC LIMIT 2")
                .map_err(|err| sql("preparing the study-name lookup", &err))?;
            let mut rows = statement
                .query([name])
                .map_err(|err| sql("reading the study-name lookup", &err))?;
            let Some(row) = rows
                .next()
                .map_err(|err| sql("reading the first study-name match", &err))?
            else {
                return Ok(StudyLoadOutcome::NotFound);
            };
            let id = row
                .get::<_, i64>(0)
                .map_err(|err| sql("reading the matching study id", &err))?;
            if rows
                .next()
                .map_err(|err| sql("checking for duplicate study-name matches", &err))?
                .is_some()
            {
                return Ok(StudyLoadOutcome::Conflict);
            }
            Ok(StudyLoadOutcome::Loaded(StudyId::new(to_u64(id))))
        })
    }
}
