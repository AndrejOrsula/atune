# Rust API

The Rust API reference is [rustdoc](https://doc.rust-lang.org/rustdoc/), and it
is published in two places on purpose.

- **`docs.rs`** is canonical for a released version of a published crate:
  [`atune`](https://docs.rs/atune), [`atune_core`](https://docs.rs/atune_core),
  [`atune_cli`](https://docs.rs/atune_cli) and
  [`atune_derive`](https://docs.rs/atune_derive). It builds every crate feature,
  and each gated item carries a badge saying which feature it needs.

- **This site** carries `cargo doc --workspace --all-features` for the exact
  version of the documentation you are reading, including the crates that are
  never published to crates.io and so will never appear on `docs.rs`:
  {{ api("atune_bench") }}, {{ api("atune_dev") }}, {{ api("atune_gui") }},
  {{ api("atune_oniro") }} and {{ api("atune_plugin_example") }}.

  The published four are here too, at the version you are reading:
  {{ api("atune", lang="rust") }}, {{ api("atune_core", lang="rust") }},
  {{ api("atune_cli", lang="rust") }} and {{ api("atune_derive", lang="rust") }}.

  **`atune_py` is not in either list, and that is deliberate.** Its compiled
  module has to be `atune.so` for `import atune` to work, so its library target
  is named `atune` — the same name the facade uses — and it is marked
  `doc = false` rather than have two crates write into one rustdoc directory.
  Its public API is Python, and it is documented in full at
  [the Python reference](python.md).

  Every link in this bullet goes through the generated link map, so it follows
  whatever this site's Rust-reference policy is for the version you are reading
  rather than hard-coding a location. The four `docs.rs` links above are
  spelled out on purpose — that sentence is *about* `docs.rs`, so a link resolved
  through the policy would send you to the wrong one of the two. The `lang=`
  on this line is not decoration either: `atune` is the facade crate **and** the
  root CLI command, the only name the map spells twice, so the resolver refuses
  to guess which reference a page means.

!!! warning "`docs.rs` has nothing to show yet"
    No version has been published, so the four `docs.rs` links above have nothing
    behind them. The in-site copy is a different matter: the deploy job builds and
    attaches it, so if you are reading this on the site it is there. From a clone,
    `cargo doc --workspace --all-features --no-deps --open`.
