# 0001: Which wheels we ship

Status: accepted, M0.

## Decision

Build three wheels per platform (Linux x86_64 and aarch64, macOS arm64, Windows
x86_64):

| Wheel tag | Built with | Serves |
|---|---|---|
| `cp311-abi3` | CPython 3.11 | GIL-enabled CPython 3.11 and newer |
| `cp314-cp314t` | CPython 3.14t | free-threaded 3.14 |
| `cp315-abi3.abi3t` | CPython 3.15t | CPython 3.15 and newer, mainly free-threaded |

Free-threaded 3.13t is not supported. The module declares `gil_used = false`.

## Evidence

Tested on macOS arm64 with PyO3 0.30.1, numpy crate 0.30.0 and maturin 1.17.2.

- `test_package.py` passed with the installed wheels on 3.11, 3.14, 3.14t, 3.15
  and 3.15t. On 3.14t and 3.15t the GIL stayed off after import.
- Free-threaded 3.14 cannot use `abi3`. maturin warns and builds `cp314t`.
- Forcing the `abi3` wheel onto 3.14t by file path failed at import with
  `SystemError`.
- Building for 3.13t fails: PyO3 0.30 supports free-threading from 3.14 only.
- One maturin run given 3.11, 3.14t and 3.15t built `cp311-cp311`, not `abi3`.
  So each wheel needs its own run.
- PyO3's guide and maturin's bindings page describe the same split between
  `abi3`, version-specific `cp314t` and `abi3t` (PEP 803, 3.15 and newer).

## Consequences

- Twelve wheels per release. A new GIL-enabled CPython needs no new wheel.
- Once 3.14t is dropped, two wheels per platform remain.
- `gil_used = false` holds because the module has no shared mutable state. If
  another thread writes to an input array during a call, the copy may mix old
  and new values. NumPy behaves the same way. Recheck this before adding state
  or releasing the lock.
- `tracky.Tracker` must later reject simultaneous `update()` calls itself
  (plan 4.4). Without the GIL nothing else will.
- Linux wheels use `manylinux_2_28`.
