# tracky

Fast, configurable object tracking for Python.

tracky is a 2D multi-object tracker with a Rust core and a Python API. You give
it the boxes that your object detector finds in each video frame, and it gives each
object an id that stays the same from frame to frame. It works with any detector,
because it only reads boxes, scores and class numbers.

tracky is not published yet. You have to [build it from source](#install).

```python
import numpy as np
import tracky

tracker = tracky.Tracker("bytetrack", fps=30)
for frame in range(3):
    # One row per detection: x1, y1, x2, y2, score, class
    x = 100 + 5 * frame
    dets = np.array([[x, 50, x + 40, 130, 0.9, 0]], dtype=np.float32)
    tracks = tracker.update(dets)
    print(tracks.ids, tracks.boxes.shape)
```

```text
[1] (1, 4)
[1] (1, 4)
[1] (1, 4)
```

## Install

You need Rust 1.85 or newer and Python 3.11 or newer. Get a copy of the source,
and in its top folder run:

```sh
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install .
```

## Guides

- [Quickstart](docs/quickstart.md): input, output, time and common problems.
- [Configuration](docs/config.md): what each setting does, and which one to change.
- [Accuracy](docs/accuracy.md): results on MOT17.
- [Motion noise](docs/motion-noise.md): where the motion defaults come from, and
  better ones for fixed cameras.

## Status

Early development. The `sort` and `bytetrack` trackers work. Nothing is
published to PyPI or crates.io.

The plan is in [`docs/PLAN.md`](docs/PLAN.md).

## Build and test

For work on tracky itself you also need [uv](https://docs.astral.sh/uv/).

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
