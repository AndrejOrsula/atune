//! The define-by-run suggest API of [`TrialCtx`]: the `suggest_*` methods and
//! the sampling priority chain every one of them resolves a name through.

use super::TrialCtx;
use crate::error::{Error, Result};
use crate::sampler::Sampler;
use crate::space::{Distribution, Open, ParamValue, Scale};
use crate::storage::{FencedMutation, ParamWrite};
use crate::study::{runtime, space_policy};
use core::ops::RangeInclusive;

/// Who supplied the range a suggest resolves under — the closed-suggest
/// refusal's discriminant. Three spellings, one rule each: a caller-owned
/// range is refused on a policy-open parameter; a study-owned
/// range *is* the policy's live answer and cannot contradict it.
#[derive(Clone, Copy)]
enum RangeOwner {
    /// `suggest`/`suggest_f64`/… — the range came from the call site.
    Caller,
    /// `suggest_declared`/`suggest_open_*` — the range came from the study.
    Study,
}

impl TrialCtx<'_> {
    /// Suggests a float in `range`.
    ///
    /// The first call for a name samples and persists the value; a repeat call
    /// replays the stored value after a [compatibility
    /// check](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the range is malformed (see
    /// [`Distribution::try_new_with_float_options`]); [`Error::Incompatible`] if the name was
    /// already used with an incompatible distribution;
    /// [`Error::TrialPruned`] if the trial was pruned meanwhile.
    pub fn suggest_f64(
        &mut self,
        name: &str,
        range: RangeInclusive<f64>,
        scale: Scale,
    ) -> Result<f64> {
        let dist =
            Distribution::try_new_with_float_options(*range.start(), *range.end(), scale, None)?;
        let value = self.suggest(name, &dist)?;
        value
            .as_f64()
            .ok_or_else(|| wrong_kind(name, "float", value))
    }

    /// Suggests an integer in `range`.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    pub fn suggest_int(
        &mut self,
        name: &str,
        range: RangeInclusive<i64>,
        scale: Scale,
    ) -> Result<i64> {
        let dist = Distribution::try_new_with_int_options(*range.start(), *range.end(), scale, 1)?;
        let value = self.suggest(name, &dist)?;
        value
            .as_i64()
            .ok_or_else(|| wrong_kind(name, "integer", value))
    }

    /// Suggests one of `choices`, returning its index.
    ///
    /// The index refers to `choices` as given; the labels are persisted with
    /// the trial, so a later run that passes a *different* choice set is
    /// rejected rather than silently reinterpreted.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64), plus
    /// [`Error::InvalidSpace`] if `choices` is empty or contains duplicates.
    pub fn suggest_cat<I>(&mut self, name: &str, choices: I) -> Result<usize>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let dist = Distribution::try_new_with_categorical_labels(
            choices.into_iter().map(|choice| choice.as_ref().to_owned()),
        )?;
        let value = self.suggest(name, &dist)?;
        let index = value
            .as_cat()
            .ok_or_else(|| wrong_kind(name, "categorical", value))?;
        // `usize` is at least 32 bits on every target this crate supports, so
        // the conversion is infallible in practice; it is still checked rather
        // than cast, because a lossy index would silently pick another choice.
        usize::try_from(index).map_err(|_| Error::OutOfRange {
            param: name.to_owned(),
            detail: format!("choice index {index} does not fit in a usize"),
        })
    }

    /// Suggests a boolean.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    pub fn suggest_bool(&mut self, name: &str) -> Result<bool> {
        let value = self.suggest(name, &Distribution::new_with_boolean())?;
        value
            .as_bool()
            .ok_or_else(|| wrong_kind(name, "boolean", value))
    }

    /// Suggests `name` using the distribution declared for it by this trial's
    /// space, rather than one the caller restates.
    ///
    /// This is what objective-side code that already holds a fully declared
    /// [`SpaceSchema`](crate::space::SpaceSchema) actually wants: walking the
    /// schema and calling [`suggest`](TrialCtx::suggest) with each spec's own
    /// distribution only hands back a range the study already knows, and ties
    /// the caller to keeping the whole schema around just to do that. Here the
    /// caller supplies a name and nothing else; the range comes from the
    /// trial's ask-time space — the same one [`suggest`](TrialCtx::suggest)'s
    /// relative step already draws from. Afterwards,
    /// [`distribution`](TrialCtx::distribution) reads back what `name` was
    /// resolved under, which is what a caller that renders the value (say, a
    /// categorical index back to its label) needs and this method does not
    /// itself return — except in the resumed/held-out case below, where there
    /// is nothing real to read back.
    ///
    /// Step 1 (replay) needs no distribution and always runs first: a name
    /// already resolved this trial keeps its value, in every trial state.
    /// Past that, this method never invents a [`Distribution`] to make a
    /// later step succeed. A distribution it did not get from a real source
    /// — the ask-time space, or (transitively) a prior
    /// [`suggest`](TrialCtx::suggest) call this trial — is never persisted,
    /// never recorded, and never handed to [`suggest`](TrialCtx::suggest) as
    /// a stand-in; when none is available, resolution stops with
    /// [`Error::UnknownParam`] instead. A fabricated distribution would not
    /// just be a wrong internal detail: it is what
    /// [`distribution`](TrialCtx::distribution) reads back afterward, what
    /// gets written to the durable trial record on a live ask, and what a
    /// categorical value's label would (wrongly) be resolved against.
    ///
    /// # Resumed and held-out trials
    ///
    /// The ask-time space this method otherwise falls back to is only
    /// populated for a fresh, live ask. A resumed trial and a held-out
    /// re-evaluation both replay a recorded configuration by **value**
    /// instead — the trial's own record outranks any sampler — and neither
    /// carries the ask-time space that produced it, nor allows anything to
    /// be written back onto the trial. So there, `name` resolves straight
    /// from that record with no distribution consulted at all:
    /// [`Error::UnknownParam`] if `name` is not in it, the recorded value
    /// otherwise. A following [`distribution`](TrialCtx::distribution) read
    /// for `name` answers from the trial's own per-trial audit trail — the
    /// distribution each recorded value was actually drawn under, which the
    /// replay context is seeded with — so a caller that must render the
    /// value (a categorical index back to its label, say) has the one
    /// honest source. Nothing is invented: a name the record never drew
    /// still reads back `None`.
    ///
    /// # A live ask and an undeclared name
    ///
    /// A live ask's `name` being fixed (enqueued, forked, or retried) does
    /// not by itself resolve `name`: unlike a resumed or held-out trial, a
    /// live ask's space is missing `name` only because the study — or its
    /// currently inferred relative space — genuinely carries no such range,
    /// not because one is deliberately being withheld. So a fixed name the
    /// ask-time space does not declare is [`Error::UnknownParam`] here, the
    /// same as an unfixed one. When the space *does* declare `name`,
    /// [`suggest`](TrialCtx::suggest) is called with that real distribution
    /// and resolves and persists exactly as it always has — fixed still
    /// outranks the sampler there, through
    /// [`suggest`](TrialCtx::suggest)'s own priority chain, with no special
    /// case needed in this method for that path.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownParam`] if `name` is not already resolved this trial
    /// and either: this is a resumed or held-out trial and `name` is not in
    /// its fixed record, or this is a live ask and its ask-time space does
    /// not declare `name`. Otherwise whatever [`suggest`](TrialCtx::suggest)
    /// returns for the distribution it resolves under.
    pub fn suggest_declared(&mut self, name: &str) -> Result<ParamValue> {
        if self.run.pruned {
            return Err(Error::TrialPruned);
        }
        // 1. Replay needs no distribution, in any trial state: a name
        //    already resolved this trial keeps its value, full stop.
        if let Some(&value) = self.run.resolved.get(name) {
            return Ok(value);
        }
        // A resumed trial and a held-out replay both clear the ask-time
        // space by design and answer every parameter from the trial's own
        // record instead (see "Resumed and held-out trials" above). There,
        // `fixed` is the only source that will ever exist for `name`, and it
        // is consulted directly rather than through `suggest`: routing it
        // through `suggest` would require handing that call a
        // `Distribution`, and none exists to hand it truthfully. Nothing is
        // recorded, so a later `distribution(name)` read correctly comes
        // back empty rather than reporting an invented range.
        if self.run.params_are_settled() {
            return self
                .run
                .fixed
                .get(name)
                .copied()
                .ok_or_else(|| Error::UnknownParam(name.to_owned()));
        }
        // A live ask: the only legitimate source for a distribution this
        // method was not handed directly is the space this trial was asked
        // under (see "A live ask and an undeclared name" above) — being
        // fixed does not exempt `name` from that. `suggest`'s own priority
        // chain already resolves a fixed name over the sampler once given a
        // real distribution, so no special case is needed here for that
        // path.
        let dist = self
            .run
            .space
            .distribution(name)
            .cloned()
            .ok_or_else(|| Error::UnknownParam(name.to_owned()))?;
        self.suggest_inner(name, &dist, RangeOwner::Study)
    }

    /// The on-demand, per-trial-memoised read of `name`'s policy slot.
    ///
    /// `Ok(None)` is cached too, so one storage read per name per trial is
    /// the ceiling — and a policy registered by another worker mid-trial is
    /// seen by the *next* trial's reads, the replayable standing every
    /// history-derived quantity already has.
    fn open_policy(&mut self, name: &str) -> Result<Option<Open>> {
        if let Some(cached) = self.run.policy_memo.get(name) {
            return Ok(cached.clone());
        }
        let read = space_policy::read(self.run.storage, self.run.study, name)?;
        self.run.policy_memo.insert(name.to_owned(), read.clone());
        Ok(read)
    }

    /// Suggests a float whose range **may exceed the seed you pass** — the
    /// define-by-run declaration of an open parameter: the first call
    /// for `name` registers `open` in the study's per-parameter policy slot,
    /// write-once, and every later call must pass an equal policy or
    /// is refused.
    ///
    /// The value is drawn from the **live** range: the ask-time space where
    /// it carries `name` (which, once growth is active, is the widened
    /// range), and the seed itself on first use. The method's own name is
    /// what keeps the signature honest — the returned value may exceed the
    /// seed, and nothing lies.
    ///
    /// On a resumed trial or a held-out replay the recorded value is
    /// returned and **nothing is registered** — an immutable record takes no
    /// policy write.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`]/[`Error::Unsupported`] if `open` fails its own
    /// declaration-time validation ([`Open::validate`]), or its seed is not a
    /// float distribution;
    /// [`Error::Incompatible`] if `name` was already declared with a
    /// different policy, naming both;
    /// [`Error::UnknownParam`] on a settled replay whose record never drew
    /// `name`; otherwise as [`suggest`](TrialCtx::suggest).
    pub fn suggest_open_f64(&mut self, name: &str, open: Open) -> Result<f64> {
        // Only the wrong *ordered* kind earns the cross-reference; an
        // unordered seed (categorical, boolean) falls through to
        // `Open::validate`'s own refusal, which names the real problem.
        if matches!(open.seed(), Distribution::Int { .. }) {
            return Err(Error::InvalidSpace(format!(
                "suggest_open_f64(\"{name}\") needs a float seed, got {seed}: use \
                 suggest_open_int for an integer range",
                seed = open.seed(),
            )));
        }
        let value = self.suggest_open(name, open)?;
        value
            .as_f64()
            .ok_or_else(|| wrong_kind(name, "float", value))
    }

    /// Suggests an integer whose range **may exceed the seed you pass** —
    /// [`suggest_open_f64`](TrialCtx::suggest_open_f64)'s integer twin, with
    /// the same registration, write-once and replay rules.
    ///
    /// # Errors
    ///
    /// As [`suggest_open_f64`](TrialCtx::suggest_open_f64), with the kinds
    /// swapped.
    pub fn suggest_open_int(&mut self, name: &str, open: Open) -> Result<i64> {
        // Only the wrong *ordered* kind earns the cross-reference; an
        // unordered seed falls through to `Open::validate`'s own refusal.
        if matches!(open.seed(), Distribution::Float { .. }) {
            return Err(Error::InvalidSpace(format!(
                "suggest_open_int(\"{name}\") needs an integer seed, got {seed}: use \
                 suggest_open_f64 for a float range",
                seed = open.seed(),
            )));
        }
        let value = self.suggest_open(name, open)?;
        value.as_i64().ok_or_else(|| wrong_kind(name, "int", value))
    }

    /// The live-range resolution for an open parameter, shared by both typed
    /// spellings.
    fn suggest_open(&mut self, name: &str, open: Open) -> Result<ParamValue> {
        if self.run.pruned {
            return Err(Error::TrialPruned);
        }
        // Replay first, exactly as every suggest does: a name resolved this
        // trial keeps its value, and a settled record answers from itself
        // with no registration attempted against the immutable trial.
        if let Some(&value) = self.run.resolved.get(name) {
            return Ok(value);
        }
        if self.run.params_are_settled() {
            return self
                .run
                .fixed
                .get(name)
                .copied()
                .ok_or_else(|| Error::UnknownParam(name.to_owned()));
        }

        open.validate()?;
        if let Some(stored) = self.open_policy(name)? {
            // Registered already: the passed policy must equal the stored
            // one — a seed is fixed when it is first declared, and so
            // are the sides, limits and knobs it was declared with.
            if stored != open {
                return Err(Error::Incompatible {
                    param: name.to_owned(),
                    reason: format!(
                        "the stored space policy seeds {stored_seed} and this call passes \
                         {seed}; a policy is fixed when it is first declared — pass the \
                         original, or start a new study",
                        stored_seed = stored.seed(),
                        seed = open.seed(),
                    ),
                });
            }
        } else {
            // First use: this call IS the declaration. Write-once per
            // independent per-parameter slot — two workers racing the same
            // name with the same seed write the same bytes.
            space_policy::write(self.run.storage, self.run.study, name, &open)?;
        }

        // The live range: the ask-time space where it carries the name
        // (under active growth that is the widened range), else the seed —
        // which is also the trial-0 bootstrap. Computed before the memo
        // consumes the policy.
        let dist = self
            .run
            .space
            .distribution(name)
            .cloned()
            .unwrap_or_else(|| open.seed().clone());
        self.run.policy_memo.insert(name.to_owned(), Some(open));
        self.suggest_inner(name, &dist, RangeOwner::Study)
    }

    /// Suggests a value from an explicit distribution.
    ///
    /// The primitive the typed helpers above are written in terms of; also the
    /// path a generated `impl Space` takes. It walks the priority chain
    /// documented on [`TrialCtx`] and persists whatever it resolves, so that
    /// the trial record always explains itself.
    ///
    /// The returned value always satisfies
    /// [`Distribution::contains`] for `dist` — with one documented exception:
    /// a **repeat** suggest replays exactly what was recorded, even if `dist`
    /// has meanwhile narrowed around it (Optuna's rule; the recorded value is
    /// the truth about what was evaluated).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed;
    /// [`Error::Incompatible`] if the name was already recorded — in this trial
    /// or, through storage's study-wide gate, in an earlier one — with an
    /// incompatible distribution;
    /// [`Error::OutOfRange`] if an enqueued fixed value does not lie in
    /// `dist`; [`Error::Sampler`] if the sampler answers outside the support;
    /// [`Error::TrialPruned`] if the trial has already been pruned;
    /// [`Error::Storage`] on a backend fault.
    pub fn suggest(&mut self, name: &str, dist: &Distribution) -> Result<ParamValue> {
        self.suggest_inner(name, dist, RangeOwner::Caller)
    }

    /// [`suggest`](TrialCtx::suggest), with the closed-suggest refusal keyed on
    /// who owns the range. The refusal fires only for [`RangeOwner::Caller`]: a
    /// caller-supplied range on a policy-open parameter is the contradiction
    /// the error names, while [`suggest_declared`](TrialCtx::suggest_declared)
    /// and [`suggest_open_f64`](TrialCtx::suggest_open_f64)/`_int` resolve the
    /// range from the study itself and are exactly the sanctioned spellings.
    fn suggest_inner(
        &mut self,
        name: &str,
        dist: &Distribution,
        owner: RangeOwner,
    ) -> Result<ParamValue> {
        dist.validate()?;
        if self.run.pruned {
            return Err(Error::TrialPruned);
        }

        // 1. Replay. A name suggested twice in one trial keeps its value; only
        //    the compatibility of the two distributions is checked.
        if let Some(value) = self.replay(name, dist)? {
            return Ok(value);
        }

        // A closed suggest on an open parameter is refused, and the
        // error names the fix. Live asks only — a settled replay answers from
        // the trial's own record and never consults the registry —
        // and only for a caller-owned range: `suggest_declared` and
        // `suggest_open_*` take the study's own range and cannot contradict
        // it. On a fresh study the slot is empty and a closed suggest simply
        // declares the parameter closed, so this cannot misfire.
        self.refuse_closed_policy_suggest(name, owner)?;

        let (value, already_persisted) = self.resolve(name, dist)?;
        self.persist_and_record(name, dist, value, already_persisted)?;
        Ok(value)
    }

    /// Persists a live value once, then updates both per-trial replay caches.
    fn persist_and_record(
        &mut self,
        name: &str,
        dist: &Distribution,
        value: ParamValue,
        already_persisted: bool,
    ) -> Result<()> {
        // The re-evaluation stage replays a finished trial's fixed configuration
        // and must not write to that immutable record, so a read-only context
        // resolves the value without persisting it.
        if !already_persisted && !self.run.params_are_settled() {
            self.run
                .fenced_mutate(FencedMutation::WriteParams(vec![ParamWrite {
                    name: name.to_owned(),
                    distribution: dist.clone(),
                    value,
                }]))?;
        }
        self.run.resolved.insert(name, value);
        self.run.recorded.insert(name.to_owned(), dist.clone());
        Ok(())
    }

    fn replay(&self, name: &str, dist: &Distribution) -> Result<Option<ParamValue>> {
        if let Some(previous) = self.run.recorded.get(name) {
            if !previous.is_compatible_with(dist) {
                return Err(Error::Incompatible {
                    param: name.to_owned(),
                    reason: format!("suggested as {previous:?}, then as {dist:?}"),
                });
            }
            return Ok(self.run.resolved.get(name).copied());
        }
        Ok(None)
    }

    fn refuse_closed_policy_suggest(&mut self, name: &str, owner: RangeOwner) -> Result<()> {
        if matches!(owner, RangeOwner::Caller)
            && !self.run.params_are_settled()
            && self.open_policy(name)?.is_some()
        {
            return Err(Error::Incompatible {
                param: name.to_owned(),
                reason: format!(
                    "parameter `{name}` is declared open by this study's space policy, so its range lives in the policy and not at the call site. Replace the closed `suggest` with `suggest_open_*` and pass the same seed the policy was declared with"
                ),
            });
        }
        Ok(())
    }

    /// Steps 2–5 of the priority chain.
    ///
    /// Returns the value and whether the ask-time batch write already
    /// persisted it under exactly this distribution — which is what keeps a
    /// declared-space study at **one** parameter write per trial instead of
    /// one per suggest.
    fn resolve(&self, name: &str, dist: &Distribution) -> Result<(ParamValue, bool)> {
        // 2. An enqueued (or forked, or retried) fixed parameter outranks
        //    every sampler. It is persisted by the caller with the
        //    distribution the objective just supplied, which is also what
        //    range-checks it.
        if let Some(fixed) = self.run.fixed.get(name) {
            return Ok((*fixed, false));
        }

        // 3. A single-valued support is assigned, never sampled.
        if dist.is_single_valued() {
            let value = runtime::sole_value(dist)?;
            let persisted = self.run.space.distribution(name) == Some(dist)
                && self.run.relative.get(name) == Some(&value);
            return Ok((value, persisted));
        }

        // 4. The joint sample drawn at ask time.
        if let Some(relative) = self.relative_value(name, dist)? {
            return Ok(relative);
        }

        // 5. Anything the relative space did not cover.
        let sampler = self.run.sampler;
        let value = self.run.seam_call(|| {
            Sampler::sample_independent(sampler, &self.run.view, &self.meta, name, dist)
        })?;
        if !dist.contains(&value) {
            return Err(Error::Sampler(format!(
                "sampled {value:?} for `{name}`, which is outside {dist:?}"
            )));
        }
        Ok((value, false))
    }

    /// Checks whether the ask-time joint draw was made under this exact distribution.
    fn relative_value(
        &self,
        name: &str,
        dist: &Distribution,
    ) -> Result<Option<(ParamValue, bool)>> {
        let Some(value) = self.run.relative.get(name) else {
            return Ok(None);
        };
        let Some(declared) = self.run.space.distribution(name) else {
            return Ok(None);
        };
        if !declared.is_compatible_with(dist) {
            return Err(Error::Incompatible {
                param: name.to_owned(),
                reason: format!("the relative space declares {declared:?}, suggested {dist:?}"),
            });
        }
        // The joint draw is accepted only if it was made under **exactly**
        // the distribution the objective is now asking for.
        //
        // Compatibility is not enough, and this is the determinism-critical
        // line of the whole chain. A relative draw is
        // `from_unit(u)` of the *declared* support; the same `u` through a
        // different support is a different value, so accepting a merely
        // compatible draw (numeric bound drift is compatible) would make
        // the returned value a function of which distribution the inferred
        // space happened to carry. For a define-by-run study that space is
        // the intersection of the **completed** trials, which under
        // `parallelism(n)` is empty for the first `n` trials and populated
        // afterwards — so the value of trial `n` would depend on thread
        // interleaving, breaking the determinism contract
        // (`docs/concepts/determinism.md`).
        //
        // Everything else falls through to step 5, which is keyed on
        // `(sampler seed, name, dist)` and is therefore a pure function of
        // inputs the trial number determines. For `Random` the two agree
        // whenever `declared == dist`, so a declared-space study still
        // costs exactly one parameter write.
        if declared == dist && dist.contains(value) {
            return Ok(Some((*value, true)));
        }
        Ok(None)
    }
}

/// The error for a stored value whose kind does not match the typed helper.
///
/// Unreachable through the public API — storage's compatibility gate refuses a
/// distribution-kind change for a name — but the helpers convert rather than
/// assume: a library path returns `Result` and never relies on an unchecked
/// cast.
fn wrong_kind(name: &str, expected: &str, value: ParamValue) -> Error {
    Error::OutOfRange {
        param: name.to_owned(),
        detail: format!("expected a {expected} value, got {value:?}"),
    }
}

#[cfg(test)]
mod tests {
    use crate::clock::ManualClock;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::sampler::{Random, Sampler};
    use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
    use crate::storage::{
        AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutation,
        FencedMutationRequest, LeaseObservation, MemStorage, ParamWrite, RenewRequest,
        ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, SyncPage,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    use crate::study::{Budget, Study, StudyConfig};
    use crate::trial::{FrozenTrial, TrialMeta, TrialRecord, TrialState, TrialTemplate};
    use crate::view::StudyView;
    use std::iter;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts lifecycle parameter batches while retaining the reference backend.
    #[derive(Debug)]
    struct CountingStorage {
        inner: MemStorage,
        claim_parameter_batches: AtomicUsize,
        fenced_parameter_batches: AtomicUsize,
    }

    impl CountingStorage {
        fn new() -> Self {
            Self {
                inner: MemStorage::new(),
                claim_parameter_batches: AtomicUsize::new(0),
                fenced_parameter_batches: AtomicUsize::new(0),
            }
        }
    }

    impl Storage for CountingStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(self)
        }
    }

    impl TrialLifecycleStorage for CountingStorage {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            self.inner.reserve_and_create_if_budget(request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            self.inner.abandon(request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            self.inner.observe(trial)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            if !request.params.is_empty() {
                self.claim_parameter_batches.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.claim(request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            self.inner.renew(request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            self.inner.fail_stale(request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            if matches!(request.mutation, FencedMutation::WriteParams(_)) {
                self.fenced_parameter_batches.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.fenced_mutate(request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            self.inner.terminal(request)
        }
    }

    /// Makes the relative result observably different from independent fallback.
    struct RelativeFirstSampler;

    impl Sampler for RelativeFirstSampler {
        fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
            Random::new().infer_relative_space(study)
        }

        fn sample_relative(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            space: &SpaceSchema,
        ) -> Result<Assignment> {
            let mut assignment = Assignment::new();
            for spec in space {
                assignment.insert(spec.name(), ParamValue::F64(0.25));
            }
            Ok(assignment)
        }

        fn sample_independent(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _name: &str,
            _dist: &Distribution,
        ) -> Result<ParamValue> {
            Ok(ParamValue::F64(0.75))
        }

        fn reseed(&self, _seed: u64) {}
    }

    fn study() -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new())
            .create(StudyConfig::new("suggest-cat-iterator").with_seed(42))
            .unwrap()
    }

    #[test]
    fn suggest_cat_accepts_lazy_and_owned_label_iterators() {
        let study = study();
        let labels = [
            String::from("adam"),
            String::from("ignored"),
            String::from("rmsprop"),
        ];
        let mut ctx = study.ask().unwrap().unwrap();
        let seed = ctx.meta().sampler_seed;
        let got = ctx
            .suggest_cat("optimizer", labels.iter().step_by(2).map(String::as_str))
            .unwrap();
        let expected_dist =
            Distribution::try_new_with_categorical_labels(["adam", "rmsprop"]).unwrap();
        assert_eq!(ctx.distribution("optimizer"), Some(&expected_dist));
        assert_eq!(
            got,
            usize::try_from(
                Random::new()
                    .draw(seed, "optimizer", &expected_dist)
                    .unwrap()
                    .as_cat()
                    .unwrap(),
            )
            .unwrap()
        );

        let mut ctx = study.ask().unwrap().unwrap();
        let owned: [String; 2] = [String::from("sgd"), String::from("adam")];
        let got = ctx.suggest_cat("optimizer_owned", owned).unwrap();
        assert_eq!(
            ctx.distribution("optimizer_owned"),
            Some(&Distribution::try_new_with_categorical_labels(["sgd", "adam"]).unwrap())
        );
        assert!(got < 2);
    }

    #[test]
    fn suggest_cat_keeps_invalid_choice_errors_typed() {
        let study = study();
        let mut ctx = study.ask().unwrap().unwrap();
        assert!(matches!(
            ctx.suggest_cat("empty", iter::empty::<&str>()),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            ctx.suggest_cat("duplicate", ["adam", "adam"]),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn exact_relative_suggest_does_not_write_the_parameter_again() {
        let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
        let storage = Arc::new(CountingStorage::new());
        let study = Study::builder()
            .storage(Arc::<CountingStorage>::clone(&storage))
            .sampler(Arc::new(RelativeFirstSampler))
            .clock(Arc::new(ManualClock::new(0)))
            .create(
                StudyConfig::new("relative-suggest-write")
                    .with_seed(42)
                    .with_space(space),
            )
            .unwrap();
        let mut ctx = study.ask().unwrap().unwrap();
        assert_eq!(
            storage.claim_parameter_batches.load(Ordering::SeqCst),
            1,
            "ask persists the relative sample in one batch"
        );
        assert_eq!(
            storage.fenced_parameter_batches.load(Ordering::SeqCst),
            0,
            "ask includes its initial parameters in the claim"
        );

        let value = ctx.suggest("x", &dist).unwrap();

        assert_eq!(
            value,
            ParamValue::F64(0.25),
            "an exact suggest reuses the relative draw instead of independent fallback"
        );
        assert_eq!(
            storage.fenced_parameter_batches.load(Ordering::SeqCst),
            0,
            "the exact relative suggest reuses the ask-time parameter write"
        );
    }
}
