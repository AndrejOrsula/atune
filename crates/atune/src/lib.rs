#![forbid(unsafe_code)]
//! `atune` — Rust-native hyperparameter optimization, built for reinforcement
//! learning.
//!
//! This crate is the facade: it re-exports [`atune_core`] and wires the
//! optional, heavier-dependency algorithms and storage backends behind feature
//! flags. Depend on this crate rather than on `atune_core` directly, so that
//! feature unification happens in exactly one place.
//!
//! # Features
//!
//! - **`system`** *(default)* — forwards `atune_core/system`: OS facilities
//!   (system clock, thread-parallel `optimize`).
//! - **`conformance`** — forwards `atune_core/conformance`: the storage
//!   conformance suite.
//!
//! The following names are reserved and currently no-ops (see `Cargo.toml`):
//! `gp`, `cmaes`, `sqlite`, `fanova`,
//! `optuna-compat`, `async`.
//!
//! # Status
//!
//! Implemented so far. The re-export surface and the prelude
//! land in slice.

pub use atune_core;
