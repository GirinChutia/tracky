# Contributing to tracky

## Write code from scratch

- Work from papers and specifications. Do not open, copy, or translate source code from
  other trackers, whatever its license.
- Cite the paper of each algorithm, and list every difference from it, in
  [`docs/presets.md`](docs/presets.md) or [`docs/config.md`](docs/config.md).
- Coding agents follow the same rules. We run a code-similarity scan before each
  release and rewrite anything it flags.
- Never commit or ship benchmark data: no videos, images, labels, boxes, or tracks. Scores and
  times, such as `docs/benchmarks/results.json`, are fine. Check the terms of every dataset and any
  model weights before use.
- A new dependency needs a good reason and a compatible license. Add it to
  `THIRD_PARTY_NOTICES.md` if it ends up in a wheel.

## Definition of done for each pull request

1. It covers one focused change.
2. Rust and Python tests pass, and lint and strict type checks pass.
3. Changes to `core`, `engine`, or `camera` include before-and-after benchmarks,
   with no slowdown beyond noise.
4. New options have validation, a default, documentation, and a test.
5. New algorithms cite their paper in the docs and have a reference version in
   `tests/reference/`.
6. Nothing falls back silently. If something requested cannot run, raise a clear
   error.

## Checks

Set up once: install [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/), and Python 3.11 or
later, create and activate a virtual environment, and run `uv pip install --group dev .`. Then run:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked --features tracky-py/testing -- -D warnings
cargo test --workspace --locked
maturin develop --features testing
ruff format --check
ruff check
mypy
pytest
```

The `testing` feature gives the Python tests direct access to the Rust core. It
is off by default, so released wheels never contain it, and the default ABI
features stay on when it is added.

`mypy` checks the code for Python 3.11, as CI does. NumPy 2.5 and later has type stubs that need Python
3.12, so on Python 3.12 or later `mypy` reports errors that are not real. Run
`uv pip install "numpy<2.5"` before `mypy` there.

The Rust bindings need a Python 3.11 or newer interpreter at build time. Activate
the virtual environment first, or set `PYO3_PYTHON`.

## Release

1. Set `version` in `Cargo.toml`, run `cargo check` to update `Cargo.lock`, and add
   a `## VERSION` section to `CHANGELOG.md`.
2. Check that the crates listed in `THIRD_PARTY_NOTICES.md` match `Cargo.lock`.
3. Run the similarity scan. Extract the source of other trackers into one folder per
   project, outside this repository and without reading it, then run
   `python tools/similarity.py FOLDER`. Look only at our lines that it lists.
   Rewrite anything that is more than a standard formula or boilerplate.
4. Merge to `main`, and start the Release workflow by hand on `main` to build and
   check everything without publishing.
5. Push the tag `vVERSION`. The same workflow then publishes to PyPI and creates the
   GitHub release. A version on PyPI can never be replaced, only followed by a new one.

Only files built by the workflow are published. PyPI trusts the workflow
`release.yml` with the environment `pypi`, so there is no token.
