# `atune_derive`

Procedural macros for [`atune`](https://crates.io/crates/atune).

## What this crate is today

**Empty.** It exports no macros at all. It ships as a placeholder so that the
workspace layout, the crate name and the release gate are real.

`#[derive(Space)]` (and `#[derive(Categorical)]`), which turn a plain
configuration struct into a typed search space, are planned. Until
then a search space is described either define-by-run, through the `suggest_*`
methods on `atune::TrialCtx`, or statically, by building an `atune::SpaceSchema`
by hand.

Do not depend on this crate directly — the `atune` facade will re-export the
macros once they exist, and today it does not depend on this crate at all.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
