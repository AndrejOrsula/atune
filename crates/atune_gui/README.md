# `atune_gui`

Read-only native and browser study viewer. The unpublished crate also provides
charts used by `atune_showcase`.

## Run it

Native, from the repository root:

```sh
cargo run -p atune_gui                 # opens the bundled demo study
cargo run -p atune_gui -- study.atj    # a journal file written by any atune study
```

The viewer accepts journal, SQLite, and `atune://host:port` specs through the
facade's `open_storage_read_only`; a failed explicit spec exits instead of
showing demo data. The remote observer has no authentication or TLS. Use it on
loopback or a protected private network; put an mTLS proxy in front when
needed.

For the browser build, install Trunk 0.22.2 and the WASM target:

```sh
cargo +stable install --locked --version 0.22.2 trunk
rustup target add wasm32-unknown-unknown
```

```sh
cd crates/atune_gui && trunk serve
```

The browser embeds demo studies because it has no filesystem. The docs site
serves this viewer at `demo/gallery/`; the live tuner at `demo/` is
[`atune_showcase`](../atune_showcase/README.md).

## Deterministic visual evidence

Run the scoped native and browser capture harness:

```sh
bash crates/atune_gui/scripts/visual_evidence.sh --iteration 1
```

It captures nine views with fixed viewport, theme, fonts, and browser profile.
Evidence and a renderer/source manifest go under
`target/visual/<commit>/iteration-N/`. Allow at most three sequential attempts
per commit; failed or existing iterations are not reused. Trust the measured
renderer in the manifest: Chrome may use a host GPU despite SwiftShader flags.
Browser evidence is WASM/WebGL2, not WebGPU.

Routes: `history`, `bands`, `parallel`, `importance`, `pareto`, `lineage`,
`slice`, `growth`, `findings`. Native capture uses `ATUNE_GUI_VIEW`,
`ATUNE_GUI_STUDY`, `ATUNE_GUI_TRIAL`, and `ATUNE_GUI_PARAM`; the browser uses
the matching query keys.

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
