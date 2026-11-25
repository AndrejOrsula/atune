//! The page's readable text and query: the half of the browser shell that
//! needs no browser. `web` (wasm only) shows and reads them; host tests check
//! them.

pub(crate) mod query;
pub(crate) mod text;
