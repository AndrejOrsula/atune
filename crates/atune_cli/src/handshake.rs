//! `atune ask` and `atune tell` — the recoverable scripted handshake.
//!
//! The journal remains the coordination point, but a trial id is no longer
//! treated as authority to mutate a running record. A standalone `ask` writes
//! an atomic sibling session containing the storage, study, trial, worker,
//! owner epoch, and sampler identity before its
//! [`TrialCtx`](atune::objective::TrialCtx) is released.
//! `tell` reconstructs that exact operation and uses Study's durable
//! finalization outbox, so a process failure can be replayed safely.
//!
//! A child launched by `atune run` receives the same identity in
//! `ATUNE_STUDY`, `ATUNE_TRIAL`, `ATUNE_TRIAL_WORKER`,
//! `ATUNE_TRIAL_EPOCH`, and `ATUNE_SAMPLER`. Partial handoffs fail loudly;
//! `ATUNE_TRIAL` alone never falls back to raw storage writes.

mod ask;
mod pending_session;
mod session;
mod tell;

pub(crate) use ask::ask;
pub(crate) use tell::tell;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::SamplerKind;
    use crate::common;

    #[test]
    fn every_scripted_sampler_is_stateless() {
        for kind in [
            SamplerKind::Random,
            SamplerKind::Tpe,
            SamplerKind::Qmc,
            SamplerKind::Gp,
        ] {
            let sampler = common::build_sampler(kind, None).unwrap();
            pending_session::reject_stateful_script_sampler(sampler.as_ref()).unwrap();
        }
    }
}
