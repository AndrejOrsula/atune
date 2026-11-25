use super::{
    Distribution, Error, OperationId, Result, SpacePolicy, SpaceSchema, Storage, Study,
    StudyBuilder, StudyEvent, StudyId, StudyView,
};
use crate::space;
use crate::space::{GrowthReplay, Open, ParamSpec};
use crate::study::space_policy;
use core::mem;
use std::collections::BTreeSet;

impl Study {
    /// Persists `policy` into this study's per-parameter slots — the
    /// create-time half of declaring open parameters, shared by
    /// [`StudyBuilder::policy`] and every surface that creates its study through
    /// [`StudyLocator`](crate::study::StudyLocator) rather than
    /// [`StudyBuilder::create`] (the CLI does).
    ///
    /// Each [`Open`](crate::space::Open) is validated
    /// ([`Open::validate`](crate::space::Open::validate)), and a policy naming
    /// a *declared* parameter must seed exactly the declared distribution — the
    /// range has one home, not two. Writing is
    /// per-parameter and replace-on-write, so re-registering an **equal**
    /// policy is idempotent; refusing a *disagreement* with an already-stored
    /// slot is the suggest-time and resume-time comparison's job, not
    /// this method's.
    ///
    /// An empty policy writes nothing at all — the property that keeps every
    /// existing journal golden byte-identical.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`]/[`Error::Unsupported`] from validation, or
    /// [`Error::Storage`] on a backend fault.
    pub fn register_policy(&self, policy: &SpacePolicy) -> Result<()> {
        if !policy.is_empty() {
            self.refuse_bound_coupled_sampler()?;
        }
        for (name, open) in policy.iter() {
            open.validate()?;
            if let Some(declared) = self
                .config
                .space()
                .and_then(|space| space.distribution(name))
                && declared != open.seed()
            {
                return Err(Error::InvalidSpace(format!(
                    "the policy for `{name}` seeds {seed}, but the declared space says \
                     {declared}: an open parameter's seed is its declared range, stated once",
                    seed = open.seed(),
                )));
            }
        }
        for (name, open) in policy.iter() {
            space_policy::write(&*self.storage, self.id, name, open)?;
        }
        Ok(())
    }

    /// A bound-coupled sampler cannot honour a
    /// growing space, so a study that has (or is registering) a policy
    /// refuses it — clause 1 for a sampler that enumerates a construction
    /// snapshot (`Grid`), clause 2 for one that persists bound-relative
    /// state (`Cmaes`, `Dehb`, `Nsga2`, `Nsga3`, and fail-closed any future sampler
    /// whose [`state`](crate::sampler::Sampler::state) is `Some`).
    fn refuse_bound_coupled_sampler(&self) -> Result<()> {
        if self.sampler.snapshots_space() {
            return Err(Error::Unsupported(
                "this study declares an open search space, and the configured sampler (Grid) \
                 enumerates a snapshot of the space it was constructed with — a growing bound \
                 would change the grid's cardinality underneath it; use a \
                 stateless-by-recomputation sampler (Random, Qmc, Tpe, GpEi, Carbs)"
                    .into(),
            ));
        }
        if self.seam_call(|| self.sampler.state())?.is_some() {
            return Err(Error::Unsupported(
                "this study declares an open search space, and the configured sampler persists \
                 bound-relative state that a moved bound would silently reinterpret; use a \
                 stateless-by-recomputation sampler (Random, Qmc, Tpe, GpEi, Carbs)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The distribution `name` would be asked under **right now**: `seed`
    /// widened by the replayed growth rule, or `seed` itself when no policy
    /// names `name` (the scripted path — `join_and_sample` has no lease to
    /// interpose on, so it asks the handle
    /// directly and must record the widened range, not the caller's seed).
    ///
    /// Emits the same growth-decision events an ordinary ask would, so a
    /// scripted study's decisions are observable too.
    ///
    /// # Errors
    ///
    /// As the ask-path widening: [`Error::Unsupported`] for a stateful
    /// sampler or a multi-objective study under a policy, or a storage
    /// fault from the on-demand policy reads.
    pub fn live_distribution(&self, name: &str, seed: &Distribution) -> Result<Distribution> {
        let view = self.view()?;
        let schema = SpaceSchema::try_new([ParamSpec::try_new(name, seed.clone())?])?;
        let widened = self.widened_space(&view, schema, OperationId::next())?;
        Ok(widened
            .distribution(name)
            .cloned()
            .unwrap_or_else(|| seed.clone()))
    }

    /// The ask-time space with growth applied (the ask path's interposition,
    /// seen from the handle): consults the per-parameter policy slots on demand,
    /// advances the replayed growth cache over the view, emits a
    /// [`StudyEvent::SpaceGrowthDecided`] per new decision, and returns the
    /// widened space — or `space` untouched when no parameter is open.
    ///
    /// The replay is advanced in place under the growth lock, so an error
    /// leaves it, and the count of decisions already emitted, intact for the
    /// next call. Events are delivered after the lock is released, so an
    /// observer may re-enter this handle (an `ask` from its callback).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when a policy exists and either the study is
    /// multi-objective or the sampler persists bound-relative state
    /// (a mechanical check — a fail-closed default for any future
    /// stateful sampler); otherwise storage faults from the slot reads.
    pub(crate) fn widened_space(
        &self,
        view: &StudyView,
        space: SpaceSchema,
        operation: OperationId,
    ) -> Result<SpaceSchema> {
        let (widened, events) = self.widen_and_collect(view, space, operation)?;
        for event in events {
            self.emit(event);
        }
        Ok(widened)
    }

    /// [`widened_space`](Self::widened_space) under the growth lock: the
    /// widened space and the events of decisions not emitted before. The
    /// emitted count advances here, so each decision is delivered once even
    /// when concurrent asks deliver theirs in either order.
    fn widen_and_collect(
        &self,
        view: &StudyView,
        space: SpaceSchema,
        operation: OperationId,
    ) -> Result<(SpaceSchema, Vec<StudyEvent>)> {
        let mut cache = self
            .growth
            .lock()
            .map_err(|_| Error::Storage("the study growth cache lock is poisoned".into()))?;
        cache.refresh_policy(&*self.storage, self.id, self.config.space(), view)?;
        if cache.policy.is_empty() {
            return Ok((space, Vec::new()));
        }
        // Both refusals, fail-closed — also asserted at `create` by
        // `register_policy`; re-checked here because a policy can be born
        // mid-study by a define-by-run first use, which has no create moment.
        self.refuse_bound_coupled_sampler()?;
        if self.config.directions().len() > 1 {
            return Err(Error::Unsupported(
                "multi-objective growth is unsupported: growth replay orders candidate trials \
                 by a single objective, which is undefined for multi-objective studies; the \
                 advisory half (`atune doctor`) still reads multi-objective studies"
                    .into(),
            ));
        }

        let policy = cache.policy.clone();
        let replay_stale = cache
            .replay
            .as_ref()
            .is_none_or(|replay| !replay.covers(&policy));
        if replay_stale {
            cache.replay = Some(GrowthReplay::new(&policy, self.config.directions()));
            cache.emitted = 0;
        }
        // Growth is an observer decision, so it must see the same hydrated
        // population as `best_trial` and the other canonical readers. Keep
        // the raw view above for sampler/scheduler seams and policy-name
        // discovery; only the growth replay consumes the side-state-bearing
        // snapshot.
        let snapshot = self.snapshot()?;
        let GrowthCache {
            replay, emitted, ..
        } = &mut *cache;
        let Some(replay) = replay.as_mut() else {
            return Ok((space, Vec::new()));
        };
        replay.advance(snapshot.view());

        let widened = space::widen_with(replay, &policy, space)?;
        // One event per new decision, the parameter as an index into
        // the widened space's name-sorted list.
        let mut sorted: Vec<&str> = widened.names().collect();
        sorted.sort_unstable();
        let decisions = replay.decisions();
        let events: Vec<StudyEvent> = decisions
            .iter()
            .skip(*emitted)
            .map(|decision| StudyEvent::SpaceGrowthDecided {
                study: self.id,
                param: sorted
                    .iter()
                    .position(|name| *name == decision.name)
                    .and_then(|index| u32::try_from(index).ok())
                    .unwrap_or(u32::MAX),
                side: decision.side,
                reason: decision.reason,
                operation,
            })
            .collect();
        *emitted = decisions.len();
        Ok((widened, events))
    }

    /// Reads the stored policy slot for `name`, if one was ever declared —
    /// the read half of [`register_policy`](Study::register_policy), for the
    /// CLI's resume comparison and `atune doctor`'s policy
    /// reporting.
    ///
    /// # Errors
    ///
    /// A foreign blob kind or a future version is [`Error::Incompatible`];
    /// [`Error::Storage`] on a backend fault or an undecodable payload.
    pub fn policy_for(&self, name: &str) -> Result<Option<Open>> {
        space_policy::read(&*self.storage, self.id, name)
    }
}

impl StudyBuilder {
    /// Declares this study's growth policy — which parameters are open, and
    /// how.
    ///
    /// Create-time plumbing, exactly as [`sampler`](StudyBuilder::sampler) is:
    /// [`create`](StudyBuilder::create) persists one
    /// [`Scope::Named`](crate::storage::Scope::Named) slot per named
    /// parameter, and [`load`](StudyBuilder::load) ignores this field — a
    /// resumed handle reads the stored slots on demand, so the storage is the
    /// single source of truth. [`StudyConfig`](crate::study::StudyConfig) is
    /// untouched.
    ///
    /// Every [`Open`](crate::space::Open) is validated at
    /// [`create`](StudyBuilder::create), and a policy naming a *declared*
    /// parameter must seed exactly the declared distribution — the range has
    /// one home, not two.
    #[must_use]
    pub fn policy(mut self, policy: SpacePolicy) -> Self {
        self.policy = policy;
        self
    }
}

/// The handle's growth state: memoised policy reads and the replayed growth
/// cache.
#[derive(Debug, Default)]
pub(super) struct GrowthCache {
    /// Every policy slot read so far.
    policy: SpacePolicy,
    /// Names whose slot was read and found absent. A name later *seen in a
    /// trial* is re-read once (another worker may have registered it
    /// define-by-run — a state write advances no cursor, so the trial is
    /// the only signal this worker gets) and then trusted.
    absent: BTreeSet<String>,
    /// Absent names already re-read after appearing in a trial.
    confirmed_closed: BTreeSet<String>,
    /// The replayed growth state, rebuilt when the known policy set grows.
    replay: Option<GrowthReplay>,
    /// How many replay decisions have been emitted as events.
    emitted: usize,
}

impl GrowthCache {
    /// On-demand policy reads: consult the slot of every name this worker
    /// can currently see — the declared space, the policy already known,
    /// and every name any known trial records — memoising both presence
    /// and absence.
    fn refresh_policy(
        &mut self,
        storage: &dyn Storage,
        study: StudyId,
        declared: Option<&SpaceSchema>,
        view: &StudyView,
    ) -> Result<()> {
        for name in self.policy_candidates(declared, view) {
            self.refresh_policy_name(storage, study, name)?;
        }
        Ok(())
    }

    fn policy_candidates(
        &self,
        declared: Option<&SpaceSchema>,
        view: &StudyView,
    ) -> BTreeSet<String> {
        let mut candidates: BTreeSet<String> = declared
            .map(|space| space.names().map(str::to_owned).collect())
            .unwrap_or_default();
        for name in view.parameter_names() {
            if !self.confirmed_closed.contains(name) && self.policy.get(name).is_none() {
                candidates.insert(name.to_owned());
            }
        }
        candidates
    }

    fn refresh_policy_name(
        &mut self,
        storage: &dyn Storage,
        study: StudyId,
        name: String,
    ) -> Result<()> {
        if self.policy.get(&name).is_some() || self.confirmed_closed.contains(&name) {
            return Ok(());
        }
        let seen_before = self.absent.contains(&name);
        match space_policy::read(storage, study, &name)? {
            Some(open) => {
                self.absent.remove(&name);
                self.policy = mem::take(&mut self.policy).insert(name, open)?;
            }
            None if seen_before => {
                // Second miss, and the name is in a trial now: closed.
                self.absent.remove(&name);
                self.confirmed_closed.insert(name);
            }
            None => {
                self.absent.insert(name);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Distribution, GrowthCache, Open, SpacePolicy, SpaceSchema, Storage, Study, space_policy,
    };
    use crate::clock::ManualClock;
    use crate::space::ParamSpec;
    use crate::storage::{MemStorage, StateBlob};
    use crate::study::StudyConfig;
    use serde_json::json;
    use std::sync::Arc;

    /// A cached policy avoids exposing a later invalid replacement to the reader.
    #[test]
    fn a_cached_policy_survives_a_bad_later_storage_slot() {
        let storage = Arc::new(MemStorage::new());
        let seed = Distribution::try_new_with_float(0.0, 100.0)
            .expect("the test seed is a valid float range");
        let schema = SpaceSchema::try_new([
            ParamSpec::try_new("x", seed).expect("the test parameter is valid")
        ])
        .expect("the one-parameter schema is valid");
        let policy = SpacePolicy::new()
            .insert("x", Open::new_with_linear(0.0..=100.0).up())
            .expect("the open policy is valid");
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .clock(Arc::new(ManualClock::new(0)))
            .policy(policy)
            .create(
                StudyConfig::new("cached-open-policy")
                    .with_seed(11)
                    .with_space(schema),
            )
            .expect("the test study is valid");

        let mut cache = GrowthCache::default();
        cache
            .refresh_policy_name(&*storage, study.id(), "x".to_owned())
            .expect("the policy is cached from its valid slot");
        storage
            .put_state(
                space_policy::scope(study.id(), "x"),
                StateBlob::new("foreign", 1, json!({})),
            )
            .expect("storage accepts the replacement slot");

        cache
            .refresh_policy_name(&*storage, study.id(), "x".to_owned())
            .expect("the cached policy does not reread the replacement slot");
    }
}
