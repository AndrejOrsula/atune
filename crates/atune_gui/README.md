# `atune_gui`

Native and browser study viewer. It is read-only; the library exposes charts
that `atune_showcase` also uses. This crate is `publish = false`.

## Run it

Native, from a clone of the repository:

```sh
cargo run -p atune_gui                 # opens the bundled demo study
cargo run -p atune_gui -- study.atj    # a journal file written by any atune study
```

The argument is a storage spec, opened through the facade's
`open_storage_read_only`. The default native build enables its journal, SQLite
and remote observer backends, so `.atj`, `.db`/`.sqlite` and
`atune://host:port` specs are supported. With no argument the viewer opens the
bundled demo. An explicit spec that fails to load is reported and exits; it is
never silently replaced with demo data. The `--no-default-features` browser
build deliberately omits all native storage backends.

The remote `atune://` observer has no authentication or TLS. Use it only on
loopback or a private VPN protected by firewall and cloud/network ACLs. Put an
mTLS-authenticated proxy in front when authentication or TLS is required.

In the browser, with [trunk](https://trunkrs.dev/) installed
(`cargo install --locked trunk` and `rustup target add wasm32-unknown-unknown`):

```sh
cd crates/atune_gui && trunk serve
```

That compiles the `atune_gui_gallery` binary for `wasm32-unknown-unknown`,
runs `wasm-bindgen`, and serves `index.html`, whose `#egui_canvas` element the
binary's `main` mounts the app onto. The browser build has no filesystem, so it
renders the embedded demo studies only. The published docs serve it at
`demo/gallery/`; the live optimization demo at `demo/` is
[`atune_showcase`](../atune_showcase/README.md), which reuses this crate's
history and Pareto charts: it observes its run through the renderer-neutral
`StudyObservation` and paints it through the `EguiChartsExt` extension trait.

## Deterministic visual evidence

The scoped harness captures all nine views through both the native
Glow/OpenGL path and the browser Glow/WebGL2 path:

```sh
bash crates/atune_gui/scripts/visual_evidence.sh --iteration 1
```

It fixes a private Xvfb display, a 1280×800 viewport at 1 pixel per point, dark
visuals, default fonts, disabled animations and dithering, and a fresh,
credential-free Chrome profile per route (`--password-store=basic`, loopback
only, sandboxes on). The native pass adds four `edge_captures` (Slice and
Growth over running-only and policy-only studies). Evidence, logs, and a
`manifest.json` binding the commit, source and untracked-tree hashes, the
producing Python's identity, and each capture's measured renderer land in
`target/visual/<commit>/iteration-N/`.

- **Attempts:** at most three per commit, strictly sequential; an existing or
  failed `iteration-N` is never reused or deleted, and a fourth run needs a new
  committed HEAD.
- **Acceptance:** a PNG counts only if a strict decoder finds rendered pixels
  over the fixed background and it matches its capture record; any missing or
  changing renderer identity fails the attempt.
- **Renderer:** requested SwiftShader flags do not decide the driver (Chrome has
  chosen NVIDIA/ANGLE despite them), so trust the identity in the manifest.
  Browser captures use WASM/WebGL2, not WebGPU.

Route slugs: `history`, `bands`, `parallel`, `importance`, `pareto`, `lineage`,
`slice`, `growth`, `findings`. Native capture reads `ATUNE_GUI_VIEW`,
`ATUNE_GUI_STUDY`, `ATUNE_GUI_TRIAL`, and `ATUNE_GUI_PARAM`; the browser uses
the matching `view`, `study`, `trial`, and `param` query keys.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at
your option.
