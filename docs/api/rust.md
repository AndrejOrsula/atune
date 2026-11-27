{# Jinja comment: `mkdocs-macros` strips it, unlike `<!-- -->`. This page renders
to `site/api/rust/index.html`, the root of the copied rustdoc tree; a workspace
`cargo doc` writes no root `index.html`, and `docs/_build/assemble.py` excludes
one defensively. #}

# Rust API

Find the [rustdoc](https://doc.rust-lang.org/rustdoc/) reference here:

- **`docs.rs`** is the reference for each published crate release:
  [`atune`](https://docs.rs/atune), [`atune_core`](https://docs.rs/atune_core),
  [`atune_cli`](https://docs.rs/atune_cli) and
  [`atune_derive`](https://docs.rs/atune_derive). It builds every feature and
  badges items behind features.

- **This site** carries this version's `cargo doc --workspace --all-features`,
  including unpublished crates:
  {{ api("atune_bench") }}, {{ api("atune_dev") }}, {{ api("atune_gui") }},
  {{ api("atune_plugin_example") }} and {{ api("atune_showcase") }}.

  It also documents the four publishable crates:
  {{ api("atune", lang="rust") }}, {{ api("atune_core", lang="rust") }},
  {{ api("atune_cli", lang="rust") }} and {{ api("atune_derive", lang="rust") }}.

  **`atune_py` is omitted.** Its native `atune.atune` module shares the
  facade's library name, so `doc = false` prevents a rustdoc directory
  collision. See [Python API](python.md).

!!! note "Build the workspace reference"
    From a clone, run
    `cargo +1.95.0 doc --workspace --all-features --no-deps --open`; GUI crates
    need Rust 1.95. On Rust 1.92, add `--exclude atune_gui --exclude atune_showcase`.
