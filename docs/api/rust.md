{# Historical build notes omitted from the public page. #}

# Rust API

The Rust API reference is [rustdoc](https://doc.rust-lang.org/rustdoc/). It is
published in two places:

- **`docs.rs`** is canonical for a released version of a published crate:
  [`atune`](https://docs.rs/atune), [`atune_core`](https://docs.rs/atune_core),
  [`atune_cli`](https://docs.rs/atune_cli) and
  [`atune_derive`](https://docs.rs/atune_derive). It builds every feature and
  badges feature-gated items.

- **This site** carries `cargo doc --workspace --all-features` for this version,
  including crates never published to crates.io:
  {{ api("atune_bench") }}, {{ api("atune_dev") }}, {{ api("atune_gui") }},
  {{ api("atune_plugin_example") }} and {{ api("atune_showcase") }}.

  The four publishable crates are here too:
  {{ api("atune", lang="rust") }}, {{ api("atune_core", lang="rust") }},
  {{ api("atune_cli", lang="rust") }} and {{ api("atune_derive", lang="rust") }}.

  **`atune_py` is omitted intentionally.** Its native `atune.atune` module
  shares the facade's `atune` library name, so `doc = false` prevents a rustdoc
  directory collision. Its public API is documented in [the Python reference](python.md).

!!! warning "`docs.rs` has nothing to show yet"
    No version has been published, so the `docs.rs` links are empty. The deploy
    job builds the in-site copy. From a clone, run
    `cargo +1.95.0 doc --workspace --all-features --no-deps --open`; GUI crates
    need Rust 1.95. On Rust 1.92, add `--exclude atune_gui --exclude atune_showcase`.
