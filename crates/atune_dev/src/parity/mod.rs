//! Checks that paired Rust and Python examples produce matching results and
//! runs every Rust example.
//!
//! atune's samples depend on the study seed, trial number, and search space.
//! The Python package uses the same core sampler, so paired examples should
//! produce the same result.
//!
//! `check-parity` runs both examples and needs the Python wheel.
//! `check-parity --rust-golden` compares Rust output with saved results and needs
//! only the workspace.
//!
//! Saved Rust results include float bits from platform math libraries. Current
//! Rust CI runs on `ubuntu-latest`, so one file per example matches the matrix.
//! If CI adds another OS, use per-platform files or omit platform-dependent
//! values; do not add a tolerance.

pub mod block;
mod check;
mod golden;
pub mod manifest;
mod runner;

pub use check::check;
pub use runner::run_examples;
