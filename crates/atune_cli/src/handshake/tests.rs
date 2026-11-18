use super::pending_session;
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
