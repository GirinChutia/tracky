# tracky

Fast, configurable object tracking for Python.

tracky is a 2D multi-object tracker with a Rust core and a Python API. You give
it the boxes that your object detector finds in each video frame, and it gives each
object an id that stays the same from frame to frame. It works with any detector,
because it only reads boxes, scores and class numbers.

```sh
pip install tracky
```

tracky is not on PyPI yet, so this fails until the first release. To use it now,
build it from a copy of the repository; see [Build and test](#build-and-test).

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
[] (0, 4)
[1] (1, 4)
[1] (1, 4)
```

The first frame has no track yet: `bytetrack` uses `confirm_hits=2`, so a new object
is reported on its second match.

## Install

tracky needs Python 3.11 or newer, and installs NumPy if you do not have it. There
are ready-made wheels for Linux (x86_64 and aarch64, glibc 2.28 or newer), macOS on
Apple silicon and Windows (x86_64). On other systems pip builds tracky from source,
which needs Rust 1.85 or newer.

## Speed

Median time of one `update()` call with the `bytetrack` preset, called from Python
on an Apple M5, one thread, synthetic scenes:

| Boxes per frame | Time |
|---:|---:|
| 30 | 0.003 ms |
| 100 | 0.007 ms |
| 200 | 0.016 ms |
| 500 | 0.048 ms |

We have not measured other machines yet. To measure yours, see the
[benchmarks](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md).

## Guides

- [Quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md): input, output, time and common problems.
- [Configuration](https://github.com/GirinChutia/tracky/blob/main/docs/config.md): what each setting does, and which one to change.
- [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md): results on MOT17.
- [Motion noise](https://github.com/GirinChutia/tracky/blob/main/docs/motion-noise.md): where the motion defaults come from, and
  better ones for fixed cameras.
- [Appearance embeddings](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md): crops and an ONNX embedder for your
  own model.
- [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md): HOTA, CLEAR MOT and IDF1 evaluation, a sequence cache, a config tuner and a debug trace.

## Status

Early development: settings and names may still change between versions. The
[changelog](https://github.com/GirinChutia/tracky/blob/main/CHANGELOG.md) lists what did. This version has eleven
trackers, `sort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`, `botsort`, `deepocsort`, `tracky`,
`hybridsort`, `boosttrack` and `tracktrack`, for upright boxes (`[N, 6]`: `x1, y1, x2, y2,
score, class_id`) and rotated/oriented boxes (`[N, 7]`: `cx, cy, w, h, angle, score,
class_id`, with `geometry="oriented"`; output boxes are `[M, 5]`). It has
camera motion compensation: `CameraMotion` measures the motion, and `camera=` applies it. It has appearance:
`update(..., embeddings=...)` takes the embeddings of your own model, for `botsort(appearance=True)`,
`hybridsort(appearance=True)`, `boosttrack(appearance=True)`, `tracktrack(appearance=True)` and
`deepocsort`, which choose among overlapping boxes. `Appearance()` matches by looks alone with no box overlap,
and `tracky(reid=True)` uses it to find a lost person again elsewhere. Selective ReID
(`update(..., image=..., embedder=...)`, also in `StreamPool`) calls your embedder only
for ambiguous or stale detections: `AppearanceMemory.refresh_s` (default 1.0 s, preset
option `appearance_refresh_s`) sets how long a stored look stays fresh, and
`Stats.embedder_calls` / `Stats.embedded_boxes` report the calls and boxes. `tracky.reid` supplies crops and
`OnnxEmbedder` for an ONNX model (extra `tracky[onnx]`); no model weights are included. See
[Appearance embeddings](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md).

Settings can be changed per class with `ClassOverride` / `Config.per_class`, and `Config.class_groups` lets classes share a track. `reconfigure()` changes a live tracker between frames without losing its tracks. `to_state()` / `from_state()` and `save_state()` / `load_state()` save and restore a running tracker bit for bit. `calibrate(sample)` suggests score levels for your detector, `Custom(fn)` adds your own similarity factor (or Rust's `CustomFactor` trait), and `StreamPool` tracks many camera streams on shared worker threads with per-stream FIFO order.

Tools for the work around tracking:

- `tracky.eval` scores tracks with HOTA, CLEAR MOT and IDF1 for axis-aligned or oriented boxes, over one sequence, several sequences, or MOTChallenge files.
- `tracky.cache` stores detections, timestamps, camera matrices, embeddings and ground truth in a pickle-free `.npz` cache, and replays it through any tracker.
- `tracky.tune` searches any config field for accuracy against speed, reports the Pareto frontier and saves the best result as an ordinary `Config`.
- `tracky.debug` traces every match, miss, recovery, removal and CLEAR ID switch, with the root cause of each switch.

See [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md).

The plan is in [`docs/PLAN.md`](https://github.com/GirinChutia/tracky/blob/main/docs/PLAN.md).

## Build and test

For work on tracky itself you need Rust 1.85 or newer and
[uv](https://docs.astral.sh/uv/). In a copy of the repository, run:

```sh
uv venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
uv pip install --group dev
maturin develop --features testing    # the tests need this feature
pytest
```

Run `maturin develop` again after changing Rust code. Add `--release` before
measuring speed.

[`CONTRIBUTING.md`](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) lists every check that a change must pass.

## Licence

Licensed under either of the [Apache License, Version 2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE) or the
[MIT licence](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT), at your option. See
[`THIRD_PARTY_NOTICES.md`](https://github.com/GirinChutia/tracky/blob/main/THIRD_PARTY_NOTICES.md) for bundled dependencies.

Unless you say otherwise, any contribution you submit for inclusion in tracky, as
defined in the Apache-2.0 licence, is dual licensed as above, without any extra
terms or conditions.
