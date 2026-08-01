//! The generators themselves — one module per page.
//!
//! Each is a `GeneratedDoc` over a *registry the code already keeps*: clap's
//! command tree, the manifests' `[features]` tables, the `Error` enum. None of
//! them reads a hand-written list, because a hand-written list is the thing that
//! goes stale.

pub mod api_links;
pub mod catalog;
pub mod cli;
pub mod environment;
pub mod errors;
pub mod features;
pub mod journal;
pub mod pystub;
pub mod space_dsl;
