//! The native `atune_gui` binary: a thin shell over [`atune_gui::run_native`].
//!
//! Usage: `atune_gui [STUDY]`, where `STUDY` is an optional storage spec
//! (`study.atj`, `study.db`, `atune://host:port`, `:memory:`); with no argument
//! it opens the bundled deterministic demo. On `wasm32` the browser entry is the
//! library's `start`, so this binary's `main` is an empty stub there.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    // The first positional argument, if any, is the study spec to load.
    let spec = std::env::args().nth(1);
    atune_gui::run_native(spec)
}

#[cfg(target_arch = "wasm32")]
fn main() {}
