//! `atune serve` — expose a study over TCP for remote workers.
//!
//! Opens the backing storage by spec (the same `open_storage` front door every
//! tool shares), binds a listener (loopback by default), prints the bound
//! address and the connection limit, warns loudly if the bind is non-loopback,
//! and hands off to the `RemoteStorage` accept loop — which never returns. The
//! security posture is deliberate: no auth, no TLS; identity and access
//! control belong to an outer VPN/firewall/ACL or layer-4 mTLS proxy.
// The CLI opens storage and configures the listener; the remote backend owns
// the request protocol and storage operations.

use std::net::TcpListener;

use crate::cli::ServeArgs;
use crate::common::{self, CliError, CliResult};
use atune::remote;
use atune::remote::ServeConfig;

/// Runs the server until the process is stopped.
///
/// # Errors
///
/// [`CliError::Atune`] if the backing storage cannot be opened;
/// [`CliError::Usage`] if the bind address is malformed or already in use.
pub(crate) fn serve(args: &ServeArgs) -> CliResult<()> {
    let storage = common::open_storage(&args.storage, &args.journal)?;

    let bind = args.bind.as_deref().unwrap_or(remote::DEFAULT_BIND);
    let listener = TcpListener::bind(bind)
        .map_err(|err| CliError::usage(format!("cannot bind `{bind}`: {err}")))?;
    let local = listener.local_addr().map_err(CliError::Io)?;

    // Bounded concurrency is policy the operator chose, so the banner states it:
    // a worker refused at the limit reports that limit, and the two numbers
    // should be readable in the same place.
    let config = ServeConfig::new().with_max_connections(args.max_connections);
    let limit = config.max_connections();
    let display_storage = common::escape_plain_text(&args.storage);

    if local.ip().is_loopback() {
        common::write_stdout(&format!(
            "atune serve: listening on {local} (loopback), serving `{display_storage}`, up to \
             {limit} concurrent workers\n"
        ))?;
    } else {
        common::write_stdout(&format!(
            "atune serve: listening on {local} (NON-LOOPBACK), serving `{display_storage}`, up to \
             {limit} concurrent workers\n"
        ))?;
        common::write_stderr_line(&format!(
            "atune serve: WARNING — non-loopback bind {local}. This store has no authentication \
             or TLS: anyone who can reach it can read and modify every study. Restrict access \
             with a VPN or mTLS proxy and a host firewall/ACL; never expose it directly to the \
             internet. See https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/"
        ));
    }

    // The accept loop never returns; the `!` coerces to `CliResult<()>`.
    remote::serve_with(storage, listener, config)
}
