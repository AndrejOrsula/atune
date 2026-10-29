//! `atune top` — a live terminal view of a study, read from its journal.
//!
//! The live viewer renders a live study from storage without a server. It opens
//! the journal read-only, builds a [`StudyReader`] over it, and refreshes on a
//! timer, so a study being written concurrently shows its latest observed
//! state. `q`, `Esc`, or `Ctrl-C` quits; a resize is handled by the next redraw.
//!
//! The rendering is a pure function of a [`StudySummary`]: [`render_into`]
//! draws into a [`Buffer`] without a terminal or storage. The live loop is a
//! thin wrapper over the renderer.

#[cfg(doc)]
use crate::summary::StudySummary;
#[cfg(doc)]
use atune::study::StudyReader;
#[cfg(doc)]
use ratatui::buffer::Buffer;

mod live;
mod render;

pub(crate) use live::top;
#[cfg(doc)]
pub(crate) use render::render_into;
