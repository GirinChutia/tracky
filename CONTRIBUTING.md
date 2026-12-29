# Contributing to tracky

The plan is in [`docs/PLAN.md`](docs/PLAN.md). Milestones run in order. Each one
starts only after the one before passes its gate.

## From scratch

- Work from papers and the plan. Do not open, copy or translate source code from
  other trackers, whatever its licence.
- Record each algorithm in [`PROVENANCE.md`](PROVENANCE.md).
- Coding agents follow the same rules. A code-similarity scan runs before each
  release. Anything it flags is rewritten.
- Never commit or ship benchmark data. Check the terms of every dataset and any
  model weights before use.
- A new dependency needs a good reason and a compatible licence. Add it to
  `THIRD_PARTY_NOTICES.md` if it ends up in a wheel.

## Definition of done for each pull request

1. It covers one checklist item.
2. Rust and Python tests pass, and lint and strict type checks are clean.
3. Changes to `core`, `engine` or `camera` include before-and-after benchmarks,
   with no slowdown beyond noise.
4. New options have validation, a default, documentation and a test.
5. New algorithms have a `PROVENANCE.md` entry and a reference version in
   `tests/reference/`.
6. Nothing falls back silently. If something requested cannot run, raise a clear
   error.

## Checks

Set up once as described in the [README](README.md), then run:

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

The Rust bindings need a Python 3.11 or newer interpreter at build time. Activate
the virtual environment first, or set `PYO3_PYTHON`.
