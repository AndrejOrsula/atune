//! The browser entry of the `atune_gui` fixture gallery.
//!
//! Trunk builds this binary (`data-bin="atune_gui_gallery"` in `index.html`)
//! for `wasm32-unknown-unknown`; `main` mounts the read-only viewer over the
//! bundled deterministic studies. The library registers no start hook of its
//! own.
#[cfg(not(target_arch = "wasm32"))]
use std::process;

#[cfg(target_arch = "wasm32")]
fn main() {
    atune_gui::start_gallery();
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!(
        "atune_gui_gallery is the browser entry point; build it with `trunk build` in \
         crates/atune_gui, or run the native viewer with `cargo run -p atune_gui`"
    );
    process::exit(2);
}
