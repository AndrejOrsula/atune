use super::{Error, ReplacementSpec, Result, Study, TrialTemplate};
use crate::space::ParamValue;
use crate::study::runtime::ForkRequest;

/// `true` if `value` is a scalar (numeric) parameter a fork may perturb.
///
/// Continuous hyperparameters ([`F64`](ParamValue::F64), [`I64`](ParamValue::I64))
/// are scalar. A categorical or boolean value selects a *shape* — an
/// architecture, whether a component exists — which a fork must not change,
/// because the parent checkpoint the child resumes from would not load
/// into it.
const fn is_scalar_mutation(value: &ParamValue) -> bool {
    matches!(value, ParamValue::F64(_) | ParamValue::I64(_))
}

impl Study {
    /// Builds a fork or restart child's replacement: the parent's parameters
    /// with the mutation applied, and the parent recorded as lineage.
    ///
    /// The child's `fixed` parameters are the parent's params overridden by the
    /// mutation, so the child reproduces the parent's configuration and only the
    /// perturbed dimensions differ (PBT exploit-and-explore). For a fork or a
    /// shrink-and-perturb restart the parent reference rides
    /// [`TrialTemplate::parent`] into
    /// [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent) and the child
    /// starts from the parent's checkpoint. A fresh restart inherits no
    /// checkpoint, so its template has no parent; the donor rides
    /// [`ReplacementSpec::restart`] into the child's `atune.lineage` record.
    ///
    /// # Scalar mutations only, unless the child starts fresh
    ///
    /// A child that resumes from the parent's checkpoint may only perturb
    /// **scalar** (numeric) hyperparameters — a learning rate, a clip range. A
    /// categorical or boolean mutation changes the *shape* of the model (its
    /// architecture, which components exist), and the parent checkpoint would
    /// not load into it; such a mutation is refused with
    /// [`Error::InvalidSpace`] rather than producing a child that cannot start.
    /// A fresh restart loads nothing, so any mutation is allowed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for a non-scalar mutation of a checkpointed
    /// child; [`Error::Scheduler`] for an invalid restart mode; a storage error
    /// reading the parent.
    pub(super) fn build_fork_replacement(&self, fork: &ForkRequest) -> Result<ReplacementSpec> {
        if let Some(mode) = fork.restart {
            mode.validate()?;
        }
        let inherits_checkpoint = fork.restart.is_none_or(|mode| mode.inherits_checkpoint());
        validate_fork_mutations(fork, inherits_checkpoint)?;
        let mut params = self.storage.get_trial(fork.parent)?.params;
        for (name, value) in &fork.mutation {
            params.insert(name.clone(), *value);
        }
        let template = if inherits_checkpoint {
            TrialTemplate::new_with_parent_and_mutation(fork.parent, params)
        } else {
            TrialTemplate::new_with_fixed_params(params)
        };
        let replacement =
            ReplacementSpec::new(template, 0, None).with_max_trials(self.budget.max_trials);
        Ok(match fork.restart {
            Some(mode) => replacement.with_restart(fork.parent, mode),
            None => replacement,
        })
    }
}

fn validate_fork_mutations(fork: &ForkRequest, inherits_checkpoint: bool) -> Result<()> {
    if !inherits_checkpoint {
        return Ok(());
    }
    for (name, value) in &fork.mutation {
        if !is_scalar_mutation(value) {
            return Err(Error::InvalidSpace(format!(
                "fork mutation for `{name}` is {value:?}, which is not a scalar: a fork may \
                 only perturb continuous hyperparameters — a shape (categorical/boolean) \
                 parameter is resume-blocked because the parent checkpoint would not load \
                 (https://andrejorsula.github.io/atune/latest/howto/population-based-training/)"
            )));
        }
    }
    Ok(())
}
