# Contributing

[Install](../tutorial/install.md) covers setup. Use Rust 1.95 for workspace
checks; published crates support Rust 1.92.

## Principles

- Do not add unreviewed `unsafe` code. Workspace crates forbid it except for
  the reviewed operations in `atune_py`, which `cargo dev check-lints`
  inventories.
- Report library failures with `Result`, not panics. User callbacks may unwind
  through library calls; catch them only at a boundary that needs recovery.
- Keep `atune_core` free of operating-system facilities unless the `system`
  feature is enabled. The core must build for `wasm32-unknown-unknown` without
  default features.
- Seed random sources and keep iteration order stable where results depend on
  order.
- Document public items and keep examples compiling.
- Do not weaken checks to make a change pass.

Rust follows the [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html).

<a id="the-gates"></a>

## Checks

Run the targeted checks for the code you changed. For a broad Rust change,
start with formatting, linting, tests, and documentation:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets
cargo test --workspace --doc
```

The core also supports a browser build without default features:

```sh
cargo check -p atune_core --target wasm32-unknown-unknown --no-default-features
```

When editing a public Rust or Python surface, regenerate and review the
reference pages:

```sh
cargo dev generate-all --mode check
```

Do not edit generated reference sections by hand. If a change affects the
documented API or examples, update the source and its guide together.

## Documentation

- Keep guide pages focused; split pages that become difficult to navigate.
- Put reusable examples in `examples/` and link to them from the guide.
- Add a page and its navigation entry together.
- Keep Rust and Python examples aligned where they demonstrate the same
  behavior.

Preview the site with:

```sh
uv run --with-requirements docs/requirements.txt mkdocs serve
```

<a id="the-parity-gate"></a>

## Compare Rust and Python

`cargo dev check-parity` runs the examples listed in `examples/parity.toml`.
The default comparison requires matching trial numbers, parameters, and
objective values. Pairs that declare `params-only` compare parameter values
and trial numbers while allowing their documented objective tolerance.
Update the parity manifest when adding or changing a paired example.

## Bug reports and security issues

Report bugs with a small reproduction, version, and platform details. Report
suspected vulnerabilities privately through
[GitHub security advisories](https://github.com/AndrejOrsula/atune/security/advisories/new), not as public issues.

## Where to go next

| If you want to | Go to |
|---|---|
| Understand compatibility promises | [Versioning and stability](versioning-and-stability.md) |
| See user-facing changes | [Changelog](changelog.md) |
| Write a sampler, scheduler, or storage backend | [Extending](../extending/sampler.md) |
| Publish a plugin crate | [Publishing a plugin crate](../extending/publishing-a-plugin-crate.md) |
| Understand deterministic behavior | [Determinism](../concepts/determinism.md) |
