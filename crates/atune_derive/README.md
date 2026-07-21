# `atune_derive`

Procedural macros for [`atune`](https://crates.io/crates/atune).

## `#[derive(Space)]`

Turns a flat configuration struct into a typed search space — the static,
well-lit half of atune's two-layer space model (the string DSL is the dynamic
half; both lower to the same `SpaceSchema`/`Distribution` engine).

```rust,ignore
use atune::prelude::*;

#[derive(Space, Default)]
struct Ppo {
    #[space(log, range = 1e-5..=1e-2)] learning_rate: f64,
    #[space(range = 0.9..=0.999)]      gae_lambda: f64,
    #[space(choices = [64, 128, 256])] hidden: usize,
    #[space(range = 1..=16)]           epochs: u32,
    #[space(fixed)]                    seed_base: u64, // present, not tuned
}
```

The generated `impl Space` provides `schema()` (name → `Distribution`, in
declaration order), `decode(&Assignment)` and `encode(&self)`. See the crate
docs for the full `#[space(...)]` attribute grammar and the list of
compile-time errors.

## Don't depend on this crate directly

The facade re-exports the derive (and the `Space` trait); the generated code
names `::atune::…`, so a `#[derive(Space)]` user depends on `atune`, not on
`atune_derive`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
