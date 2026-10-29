//! Growth measurement and policy vocabulary for [open search
//! spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/):
//! declaration, validation and the growth rule.
//!
//! This module provides the complete open-range vocabulary and engine. It
//! measures evidence (`top_set`, `band`, `pressure`), validates declarations,
//! and replays/applies growth (`GrowthReplay`, [`widen`]) deterministically.
//! The helpers themselves do not sample or persist study state; study
//! orchestration owns policy storage and inserts the resulting live range into
//! the ask path.
//!
//! | Item | Answers |
//! |---|---|
//! | [`top_set`] | which completed trials get a vote on where the optimum is |
//! | [`band`] | what counts as "at the bound" for one distribution |
//! | [`pressure`] | what fraction of the top set sits in that band |
//! | [`Open`] | one parameter's declared growth policy, and its builder |
//! | [`Open::validate`] | whether that declaration is well-formed |
//! | [`SpacePolicy`] | a whole study's growth policy, by parameter name |
//!
//! # Continuous vs. discrete bands
//!
//! A parameter's unit coordinate ([`crate::space::Distribution::to_unit`]) already folds in
//! log scaling, so [`pressure`] measures a continuous band through it and
//! needs no separate case for `loguniform`. A discrete support (an
//! [`Int`](crate::space::Distribution::Int), or a stepped
//! [`Float`](crate::space::Distribution::Float))
//! instead counts grid points exactly, in the parameter's own value domain —
//! see [`band`] for why a fixed unit-coordinate epsilon cannot serve a coarse
//! grid.
//!
//! # The active half
//!
//! [`widen`] and [`widen_with`] are what actually move a bound:
//! [`GrowthReplay`] replays the growth rule — the expansion formulas, the
//! cooldown, the failure veto and the sign barrier — deterministically over
//! a study view, and the ask path interposes the result between space
//! inference and sampling. Persisting a policy, the write-once seed check,
//! the DSL and derive spellings and the `suggest_open_*` methods live with
//! the study handle and its callers; what is *here* is everything that
//! computes, and nothing that stores.
// Design provenance: open spaces — `docs/concepts/search-spaces.md`.

mod measurement;
mod policy;
mod proposal;
mod replay;

pub use measurement::{Band, Side, band, pressure, top_set};
pub use policy::{GrowthReason, LimitBound, Open, Sides, SpacePolicy, Spread};
pub use replay::{GrowthDecision, GrowthReplay, widen, widen_with};
