//! `atune serve` — expose a study over TCP for remote workers.
//!
//! Opens the backing storage by spec (the same `open_storage` front door every
//! tool shares), binds a listener (loopback by default), prints the bound
//! address, warns loudly if the bind is non-loopback, and hands off to the
//! `RemoteStorage` accept loop — which never returns. The security posture is
//! deliberate: no auth, no TLS; identity is the
//! network's (tailscale / VPN / trusted LAN).
use std::net::TcpListener;

use crate::cli::ServeArgs;
use crate::common::{CliError, CliResult};

/// Runs the server until the process is stopped.
///
/// # Errors
///
/// [`CliError::Atune`] if the backing storage cannot be opened;
/// [`CliError::Usage`] if the bind address is malformed or already in use.
pub(crate) fn serve(args: &ServeArgs) -> CliResult<()> {
    let storage = atune::open_storage(&args.storage)?;

    let bind = args.bind.as_deref().unwrap_or(atune::remote::DEFAULT_BIND);
    let listener = TcpListener::bind(bind)
        .map_err(|err| CliError::usage(format!("cannot bind `{bind}`: {err}")))?;
    let local = listener.local_addr().map_err(CliError::Io)?;

    if local.ip().is_loopback() {
        println!(
            "atune serve: listening on {local} (loopback), serving `{}`",
            args.storage
        );
    } else {
        println!(
            "atune serve: listening on {local} (NON-LOOPBACK), serving `{}`",
            args.storage
        );
        eprintln!(
            "atune serve: WARNING — {local} is not a loopback address. This store is \
             UNAUTHENTICATED and UNENCRYPTED: anyone who can reach it can read and modify every \
             study. Only expose it on a network that supplies the transport identity atune does \
             not — tailscale, a VPN, or a private LAN. See https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/"
        );
    }

    // The accept loop never returns; the `!` coerces to `CliResult<()>`.
    atune::remote::serve(storage, listener)
}
