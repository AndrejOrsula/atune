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
//! - `server` — the accept loop ([`serve`] / [`serve_with`]), one thread per
//!   admitted connection under a [`ServeConfig`], plus the self-owning embedded
//!   server the conformance factory uses.
//! - `client` — [`RemoteStorage`] and its
//!   [`Storage`](atune_core::storage::Storage) impl.
//!
//! # Failure modes (kept aligned, never silently wrong)
//!
//! - **Paged reads, not a cap to trip over.** The two reads whose size the study
//!   — not the protocol — decides are paged: `sync` carries a per-request
//!   `PageLimit` (trials, intermediate reports and bytes) and answers with a
//!   `more` flag, and `get_trial` resumes at an intermediate index, so a trial
//!   denser than one frame is still retrievable, one window at a time. The
//!   server measures each page with a counting writer *before* building it, so
//!   the response it allocates is bounded by the requested budget rather than by
//!   the study's history.
//! - **Frame cap, both directions.** Every frame *read* is capped at 64 MiB so a
//!   peer cannot size an allocation, and every frame *write* is capped too: an
//!   over-cap frame is never transmitted, because the peer's reader rejects it at
//!   the cap *without draining to the newline*, which would offset the byte
//!   stream by a whole frame and turn a later read into silent wrong data. With
//!   paging in front of it the cap is the backstop, not the working budget: a
//!   response that would still overflow is replaced by a small aligned `Storage`
//!   error and the client can retry with a smaller page. A request that would
//!   overflow (a huge `put_state` blob, a large `report`/`write_params` batch)
//!   is a clean per-call error raised *before* anything is sent.
//! - **Poison on a broken stream.** If a read or write ever fails mid-protocol
//!   (a torn frame, an EOF mid-frame, a timeout), the client marks that
//!   connection broken and ordinary calls fail fast without touching its
//!   desynced socket. Lifecycle V1 calls carry an operation id; they instead
//!   reconnect and replay the exact request against the server ledger, so a
//!   committed reservation or claim is not orphaned by a lost response.
//! - **I/O timeout.** Both sides set a generous read/write timeout, so a *silent*
//!   partition (no FIN/RST — the tailscale/VPN case) fails the in-flight call and
//!   releases the shared connection `Mutex` rather than wedging every thread on
//!   the handle forever; a stalled server handler thread likewise returns and
//!   frees itself.
//! - **Faithful validation.** `create_study` validates the config client-side, so
//!   a config the wrapped backend would reject (e.g. a non-finite risk-aversion λ
//!   that JSON encodes as `null`) fails with the *same* typed error the
//!   in-process backends return, and no undeserializable value reaches the wire.
//! - **Bounded concurrency, loud at the bound.** [`serve`] spawns one thread per
//!   connection, and [`ServeConfig::max_connections`] bounds how many exist at
//!   once (`atune serve --max-connections`). A peer arriving at the bound is not
//!   queued and not left to time out: it gets one small typed error frame in the
//!   handshake it is already waiting on, so the call fails with a real
//!   [`Error`](atune_core::error::Error) naming the limit, and the accept loop
//!   never blocks behind it. A slot is held by a guard, so a handler that ends
//!   any way at all — including by panicking — gives its capacity back.
//! - **Bounded replay ledger.** The completed-lifecycle-mutation ledger that
//!   makes a replayed operation idempotent is capacity-bounded
//!   ([`ServeConfig::max_replay_entries`]) and evicts oldest-first. Eviction has
//!   a real cost — a replay whose entry is gone re-executes — so the bound sits
//!   orders of magnitude above the live replay window rather than at a memory
//!   target; see the server's own documentation for the argument.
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
pub use server::{
    DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_REPLAY_ENTRIES, ServeConfig, serve, serve_with,
};
pub use wire::DEFAULT_BIND;
