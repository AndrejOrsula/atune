# `atune_derive`

Procedural macros re-exported by [`atune`](https://crates.io/crates/atune).

## `#[derive(Space)]`

Turns a flat configuration struct into a typed search space. The string DSL
and derive macro both use the same `SpaceSchema` and `Distribution` engine.

```rust
use atune::Space;

#[derive(Space, Default)]
struct Ppo {
    #[space(log, range = 1e-5..=1e-2)] learning_rate: f64,
    #[space(range = 0.9..=0.999)]      gae_lambda: f64,
    #[space(choices = [64, 128, 256])] hidden: usize,
    #[space(range = 1..=16)]           epochs: u32,
    #[space(fixed)]                    seed_base: u64, // present, not tuned
}
```

Ranges can grow during a study, for example
`#[space(range = 0.0..=10.0, open = up, limit = ..=200.0)]`; `around`, `times`,
`plus`, and `sides` also declare growth policies. The generated `Space`
implementation provides `schema()`, `decode(&Assignment)`, `encode(&self)`,
and `policy()`.

Use `#[space(crate = path)]` to override generated code's default `::atune`
path. The full grammar, field mapping, and compile-time errors are in the
[search-space reference](https://andrejorsula.github.io/atune/latest/reference/space-dsl/).

## Don't depend on this crate directly

Generated code refers to `::atune`. Depend on the facade, which re-exports
`#[derive(Space)]` and the `Space` trait.

## Compatibility

Pre-release; APIs may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
