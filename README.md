# tracky

Fast, configurable object tracking for Python.

tracky is a 2D multi-object tracker with a Rust core and a Python API.

## Status

Early development. **There is no tracker yet.** The Rust building blocks
(box overlap, motion filter, matching and track storage) work and are tested, but
the Python package only installs and reports its version. Nothing is published to
PyPI or crates.io.

The plan is in [`docs/PLAN.md`](docs/PLAN.md).

## Build and test

You need Rust 1.85 or newer, [uv](https://docs.astral.sh/uv/) and Python 3.11 or
newer.

```sh
uv venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
uv pip install --group dev
maturin develop --features testing    # the tests need this feature
pytest
```

Run `maturin develop` again after changing Rust code. Add `--release` before
measuring speed.

[`CONTRIBUTING.md`](CONTRIBUTING.md) lists every check that a change must pass.

## Licence

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT licence](LICENSE-MIT), at your option. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for bundled dependencies.

Unless you say otherwise, any contribution you submit for inclusion in tracky, as
defined in the Apache-2.0 licence, is dual licensed as above, without any extra
terms or conditions.
