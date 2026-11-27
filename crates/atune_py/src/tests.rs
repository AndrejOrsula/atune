//! Embedded-Python tests cover the FFI in the crate's regular test run.
//!
//! Each test initializes the interpreter with [`crate::init_python`] (which
//! registers `atune` via `append_to_inittab!`, so `import atune` exercises the
//! real module) and runs a Python objective as a code string, the way a user
//! would. Extension-module is off in this build, so libpython is linked and the
//! interpreter runs in-process.
// The checked-in stubs are generated from the live module by `atune_dev`.

#![allow(clippy::float_cmp, reason = "tests assert exact values")]

mod analysis;
mod ask_tell;
mod attrs;
mod categorical;
mod diagnose;
mod enqueue;
mod freeze_thaw;
mod frozen_trial;
mod module;
mod online;
mod optuna_interop;
mod pbt;
mod population;
mod remote;
mod replicates;
mod run_control;
mod samplers;
mod storage;
mod study;
mod support;
