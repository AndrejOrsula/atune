//! The page's query through the browser: `URLSearchParams` decodes the keys
//! [`crate::page::query`] reads, and `encodeURIComponent` escapes the share
//! link's formula.

use web_sys::UrlSearchParams;

use crate::app::Session;
use crate::page;
use crate::page::query::Requested;

/// Reads the run and view the page's `search` string asks for.
pub(super) fn requested(search: &str) -> Requested {
    // `URLSearchParams` reads `+` as a space, as the form encoding that
    // shared links may use does; the page's own links escape it.
    let query = UrlSearchParams::new_with_str(search).ok();
    page::query::requested(|key| query.as_ref().and_then(|query| query.get(key)))
}

/// The share link's query for the current run and view.
pub(super) fn share_query(session: &Session) -> String {
    page::query::share_query(session, |source| {
        String::from(js_sys::encode_uri_component(source))
    })
}
