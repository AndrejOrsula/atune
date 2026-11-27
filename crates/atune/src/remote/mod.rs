//! Network storage with [`RemoteStorage`] and the `atune serve` loop.
//!
//! A blocking `std::net` TCP connection carries compact, newline-delimited
//! JSON. Each [`Storage`](atune_core::storage::Storage) method sends one
//! request after a version handshake. Workers on separate machines can share a
//! shared filesystem ([several workers, one
//! study](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
//! The server can wrap any [`Storage`](atune_core::storage::Storage), including
//! a journal, database, or `:memory:`. `RemoteStorage` is a fourth backend and
//! passes the same conformance suite as the others.
//!
//! Atomic imports negotiate capability V1 or V2 within wire v5. V2 retains
//! optional pruned objective vectors; V1 requests keep their original bytes.
//! A value-bearing pruned batch requires V2 and is refused before staging on
//! V1-only peers. Lifecycle V4 cannot carry that vector: terminal writes
//! return `Error::Unsupported` rather than discard values, and outbox reads
//! report such a terminal as plain `Pruned` while the trial keeps the vector.
//!
//! # Target support
//!
//! This module is functional on native hosts. It is also compile-checked with
//! `remote` explicitly enabled on `wasm32-unknown-unknown`, where Rust provides
//! `std` but operating-system services such as `std::net` return errors. That
//! configuration is compile evidence only; it is not a browser network
//! transport. The ordinary no-default-features WASM build excludes this module.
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
//! <a id="failure-modes-kept-aligned-never-silently-wrong"></a>
//!
//! # Failure handling
//!
//! - **Paged reads.** Reads whose size depends on the study are paged: `sync`,
//!   `get_trial`, and canonical
//!   `read_snapshot` carry a per-request `PageLimit` (trials, intermediate
//!   reports and bytes), retain one server-pinned revision, and answer with a
//!   `more` flag. A trial denser than one frame is still retrievable, one window
//!   at a time. The server measures each page with a counting writer *before*
//!   building it, and bounds retained page sessions by entries, bytes, and idle
//!   lifetime. A paged `sync` reads one bounded backend page per response at a
//!   sequence-bound epoch. The [`Storage`](atune_core::storage::Storage)
//!   snapshot seam still materializes a complete backend result before the page
//!   cache can admit it; for a snapshot the cache bound therefore limits
//!   retained encoded accounting, not that transient backend allocation or the
//!   page/session container overhead. The client bounds its
//!   side too: a `sync` or snapshot walk whose page cannot advance, or that
//!   runs past a fixed page budget, fails with a `Storage` error instead of
//!   spinning, and a trial whose encoded reports would exceed
//!   [`DEFAULT_MAX_PAGE_SESSION_BYTES`] fails with a `ResourceLimit` error,
//!   even from a server whose `with_max_page_session_bytes` was raised above
//!   it: the client cannot learn the server's setting.
//! - **Frame limits.** Every frame *read* is capped at 64 MiB so a
//!   peer cannot size an allocation (the server reads a client's handshake
//!   frame under a 4 KiB cap), and every frame *write* is capped too: an
//!   over-cap frame is never transmitted, because the peer's reader rejects it at
//!   the cap *without draining to the newline*, which would offset the byte
//!   stream by a whole frame and turn a later read into silent wrong data. With
//!   paging in front of it the cap is the backstop, not the working budget: a
//!   response that would still overflow is replaced by a small aligned `Storage`
//!   error and the client can retry with a smaller page. A request that would
//!   overflow (a huge `put_state` blob, a large `report`/`write_params` batch)
//!   is a clean per-call error raised *before* anything is sent.
//! - **Broken streams.** If a read or write fails mid-protocol
//!   (a torn frame, an EOF mid-frame, a timeout), the client marks that
//!   connection broken and ordinary calls fail fast without touching its
//!   desynced socket. Lifecycle V1 calls carry an operation id; they instead
//!   reconnect and replay the exact request against the server ledger, so a
//!   committed reservation or claim is not orphaned by a lost response. A
//!   reconnect that reaches a restarted server finds no ledger and replays
//!   nothing: a lifecycle mutation then fails with
//!   [`Error::OutcomeUncertain`](atune_core::error::Error::OutcomeUncertain),
//!   since it may have committed before the restart.
//! - **Sequence numbers.** The rules
//!   above all catch a stream that is broken. None of them can catch one that is
//!   merely shifted — a peer emitting one surplus frame leaves every later
//!   answer well-formed and one call late, and the client has no way to notice
//!   if a response is identified only by its position. Since wire 4 the client
//!   stamps each request with a per-connection sequence number and the server
//!   echoes it, so an offset stream is a mismatch on the very next call and
//!   poisons the connection instead of returning another call's `Ok`.
//! - **I/O timeout.** Both sides set a generous read/write timeout, so a *silent*
//!   partition (no FIN/RST) fails the in-flight call and
//!   releases the shared connection `Mutex` rather than wedging every thread on
//!   the handle forever; a stalled server handler thread likewise returns and
//!   frees itself.
//! - **Connect deadline.** Once address resolution yields, all resolved TCP
//!   endpoints share one ten-second connect budget and the handshake has its
//!   own five-second absolute deadline. Rust's standard `ToSocketAddrs`
//!   resolver has no cancellation hook, so hostname DNS can still block before
//!   that budget; callers needing a strict resolver bound should pass a
//!   pre-resolved [`SocketAddr`](std::net::SocketAddr).
//! - **Faithful validation.** `create_study` validates the config client-side, so
//!   a config the wrapped backend would reject (e.g. a non-finite risk-aversion λ
//!   that JSON encodes as `null`) fails with the *same* typed error the
//!   in-process backends return, and no undeserializable value reaches the wire.
//! - **Connection limit.** [`serve`] spawns one thread per
//!   connection, and [`ServeConfig::max_connections`] bounds how many exist at
//!   once (`atune serve --max-connections`). A peer arriving at the bound is not
//!   queued and not left to time out: it gets one small typed error frame in the
//!   handshake it is already waiting on, so the call fails with a real
//!   [`Error`](atune_core::error::Error) naming the limit, and the accept loop
//!   never blocks behind it. A slot is held by a guard, so a handler that ends
//!   any way at all — including by panicking — gives its capacity back.
//! - **Bounded replay ledger.** The completed-lifecycle-mutation ledger that
//!   makes a replayed operation idempotent is bounded by entries and bytes
//!   ([`ServeConfig::max_replay_entries`]). It evicts oldest-first; a replay
//!   whose entry is gone fails closed with a typed unavailable result and never
//!   re-executes a mutation. The in-memory ledger does not survive a restart.
//!
//! # Security posture (see [add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/))
//!
//! The protocol provides no authentication, TLS, or encryption. [`serve`] binds
//! [`DEFAULT_BIND`] (loopback) unless told otherwise; a non-loopback bind is an
//! explicit opt-in. Protect it with a private VPN and a firewall, cloud/network
//! ACL, or an mTLS proxy. Network reachability does not verify identity. Every
//! frame read is capped (64 MiB; 4 KiB for the
//! handshake frame the server reads first) so a peer cannot size an
//! unbounded framing allocation (the bounded-allocation rule, applied to the
//! network). Without authentication a peer that completes the handshake can
//! still send full-size frames; the caps bound memory per connection, not
//! who may connect.

mod client;
mod server;
mod wire;

#[cfg(test)]
mod import_e2e;

pub use client::RemoteStorage;
pub use server::{
    DEFAULT_LIFECYCLE_WAIT_TIMEOUT, DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_LIFECYCLE_OWNERS,
    DEFAULT_MAX_LIFECYCLE_WAITERS, DEFAULT_MAX_PAGE_SESSION_BYTES,
    DEFAULT_MAX_PAGE_SESSION_ENTRIES, DEFAULT_MAX_REPLAY_BYTES, DEFAULT_MAX_REPLAY_ENTRIES,
    DEFAULT_PAGE_SESSION_TTL, ServeConfig, serve, serve_with,
};
pub use wire::DEFAULT_BIND;
