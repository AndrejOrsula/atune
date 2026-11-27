//! The native `atune_gui` binary: a thin shell over [`atune_gui::run_native`].
//!
//! Run `atune_gui [STUDY]`. `STUDY` is an optional storage spec
//! (`study.atj`, `study.db`, `atune://host:port`, or `:memory:`). Without it,
//! the viewer opens the bundled deterministic demo. The remote `atune://`
//! observer has no authentication or TLS. Use loopback or a private VPN with
//! firewall and cloud/network ACLs, or put an mTLS-authenticated proxy in front
//! when those protections are required. On `wasm32`, the library's `start`
//! function is the browser entry point and this binary's `main` is an empty
//! stub.
#[cfg(not(target_arch = "wasm32"))]
use std::io;
use std::{env, error};

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn error::Error>> {
    init_tracing();
    // The first positional argument, if any, is the study spec to load.
    let spec = env::args().nth(1);
    atune_gui::run_native(spec.as_deref())
}

/// Installs native stderr diagnostics while preserving host-owned subscribers.
#[cfg(not(target_arch = "wasm32"))]
fn init_tracing() {
    // The GUI's native subscriber enables `tracing-log`, so eframe's `log!`
    // diagnostics reach this same stderr stream instead of the no-op logger.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("atune_gui=warn"));
    drop(
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .try_init(),
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {}
