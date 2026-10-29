//! The browser shell (wasm only): DOM controls, the eframe canvas, and page
//! lifecycle.
//!
//! One [`Session`] drives everything. The semantic controls in `index.html`
//! mutate it between frames; each eframe frame advances it at its pace and
//! paints it; and [`Dom::sync`] copies its state into the readable text, the
//! stats, the formula field, the trial table, the share link, and the
//! machine-readable `data-*` attributes. The page pauses itself when hidden
//! and waits for an explicit Resume.

use std::cell::RefCell;
use std::rc::Rc;

mod dom;
mod events;
mod frame;
mod model;
mod query;
mod startup;
mod status;
mod text;

use self::dom::Dom;
use self::frame::ShowcaseApp;
/// Starts the live demo on the page's `#atune_canvas`. Called once by the
/// `atune_showcase` binary's `main`.
pub use self::startup::start;

/// The largest seed the random-seed button draws, so drawn seeds stay short
/// enough to read and type.
const RANDOM_SEED_LIMIT: f64 = 1_000_000.0;

type Shared<T> = Rc<RefCell<T>>;
