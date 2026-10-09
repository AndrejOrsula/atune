# `atune_derive`

Procedural macros for [`atune`](https://crates.io/crates/atune).

## `#[derive(Space)]`

Turns a flat configuration struct into a typed search space — the static,
well-lit half of atune's two-layer space model (the string DSL is the dynamic
half; both lower to the same `SpaceSchema`/`Distribution` engine).

```rust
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

A field's range may also be declared **open** — `#[space(range = 0.0..=10.0, open = up, limit = ..=200.0)]`, or `#[space(around = 0.01, times = 100.0)]` for
a centre with no hard bounds — and the bound then grows while the study runs;
the same `open`/`limit`/`around`/`times`/`plus` keywords as the string DSL.

The generated `impl Space` provides `schema()` (name → `Distribution`, in
declaration order), `decode(&Assignment)`, `encode(&self)` and `policy()` —
the growth policy the struct declares, empty unless a field opts in with
`open` or `around`.

On the struct, `#[space(crate = path)]` overrides the generated code's default
`::atune` path, for renamed dependencies or code inside the facade itself.

The full `#[space(...)]` grammar, the field-type mapping and the list of things
that are a *compile* error rather than a runtime one are on the
[search-space reference](https://andrejorsula.github.io/atune/latest/reference/space-dsl/),
alongside the string DSL they lower to.

## Don't depend on this crate directly

The facade re-exports the derive (and the `Space` trait); the generated code
names `::atune::…`, so a `#[derive(Space)]` user depends on `atune`, not on
`atune_derive`.

## Compatibility

Pre-release; APIs may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
