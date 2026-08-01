//! Network storage: [`RemoteStorage`] (the client) ↔ `atune serve` (the loop).
//!
//! A thin wire protocol over blocking `std::net` TCP — newline-delimited compact
//! JSON, one request per [`Storage`](atune_core::storage::Storage) method,
//! opened by a version handshake — that lets workers on separate machines share
//! one study without a shared filesystem ([several workers, one
//! study](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
//! The server wraps *any* [`Storage`](atune_core::storage::Storage) (a journal, a
//! database, or `:memory:`); the client is a fourth backend that passes the same
//! conformance suite as the other three.
//!
//! # Shape
//!
//! - `wire` — the protocol: the request/response grammar, the `WireError` that
//!   rebuilds each typed `Error` variant, the `WireF64` non-finite-float encoding
//!   and the `*Repr` types that route every float through it, and the
//!   length-capped framing.
//! - `server` — the accept loop ([`serve`]), thread-per-connection, plus the
//!   self-owning embedded server the conformance factory uses.
//! - `client` — [`RemoteStorage`] and its
//!   [`Storage`](atune_core::storage::Storage) impl.
//!
//! # Failure modes (kept aligned, never silently wrong)
//!
//! - **Frame cap, both directions.** Every frame *read* is capped at 64 MiB so a
//!   peer cannot size an allocation, and every frame *write* is capped too: an
//!   over-cap frame is never transmitted, because the peer's reader rejects it at
//!   the cap *without draining to the newline*, which would offset the byte
//!   stream by a whole frame and turn a later read into silent wrong data. A
//!   response that would overflow (a whole-study `sync`, a `get_trial` with dense
//!   intermediates) is replaced by a small aligned `Storage` error instead — the
//!   connection stays usable and the study must be pulled **incrementally**, the
//!   client advancing the cursor across several `sync` calls. A request that
//!   would overflow (a huge `put_state` blob, a large `report`/`write_params`
//!   batch) is a clean per-call error raised *before* anything is sent.
//! - **Poison on a broken stream.** If a read or write ever fails mid-protocol
//!   (a torn frame, an EOF mid-frame, a timeout), the client marks the connection
//!   broken and every later call returns immediately without touching the socket
//!   — a desynced stream is never reused, so a call can never read a stale,
//!   offset frame belonging to another call.
//! - **I/O timeout.** Both sides set a generous read/write timeout, so a *silent*
//!   partition (no FIN/RST — the tailscale/VPN case) fails the in-flight call and
//!   releases the shared connection `Mutex` rather than wedging every thread on
//!   the handle forever; a stalled server handler thread likewise returns and
//!   frees itself.
//! - **Faithful validation.** `create_study` validates the config client-side, so
//!   a config the wrapped backend would reject (e.g. a non-finite risk-aversion λ
//!   that JSON encodes as `null`) fails with the *same* typed error the
//!   in-process backends return, and no undeserializable value reaches the wire.
//! - **Unbounded thread-per-connection (accepted).** [`serve`] spawns one thread
//!   per connection with no cap; under the trusted-network posture below this is
//!   accepted (the non-loopback bind is a loud, explicit opt-in), with a
//!   per-connection semaphore left as future hardening.
//!
//! # Security posture (see [add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/))
//!
//! No authentication, no encryption: identity is the network's job (tailscale /
//! VPN / trusted LAN). Consequences, all deliberate: [`serve`] binds
//! [`DEFAULT_BIND`] (loopback) unless told otherwise; a non-loopback bind is an
//! explicit opt-in the CLI warns about; and every frame read is capped (64 MiB)
//! so a peer cannot size an allocation (the no-unbounded-allocation ground
//! rule, applied to the network).

mod client;
mod server;
mod wire;

pub use client::RemoteStorage;
pub use server::serve;
pub use wire::DEFAULT_BIND;
