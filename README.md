# tracky

Fast, configurable 2D object tracking for Python, backed by a single Rust engine.

Pass the boxes, scores, and class IDs from any detector, and `tracky` assigns persistent track IDs across frames. NumPy is the only required runtime dependency.

```sh
pip install tracky
```

`tracky` is not on PyPI yet, so this command fails until the first release. Build from source in the meantime; see [Build and test](#build-and-test).

## Quick example

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))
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

The first frame returns no track because `tracky` uses `confirm_hits=2`, reporting a new object on its second match.

## Benchmarks

### Accuracy and speed on standard datasets (YOLOX-X, boxes only)

Single default `tracky` preset evaluated with `python -m benchmarks.compare` (single thread, Apple M5, release build) on shared Apache-2.0 YOLOX-X detections:

| Dataset (split, frames) | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FPS (median ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT20 (`half-val`, 4,467) | 71.53 | 73.18 | 70.13 | 88.36 | 86.43 | 838 | 47,619 (0.0210 ms) |
| DanceTrack (`val`, 25,508) | 56.45 | 78.17 | 40.99 | 90.14 | 56.71 | 1,785 | 489,956 (0.0020 ms) |
| SportsMOT (`val`, 26,970) | 80.93 | 91.26 | 71.80 | 98.38 | 83.79 | 520 | 428,449 (0.0023 ms) |
| MOT17 (`half-val`, 2,659) | 61.45 | 58.70 | 64.98 | 61.97 | 71.87 | 210 | 311,624 (0.0032 ms) |

With `CameraMotion` enabled on MOT17 `half-val` (YOLOX-X), `tracky` reaches 62.19 HOTA, 73.86 IDF1, and 159 IDSW at 1,387 FPS (0.721 ms median). The `tracky` preset defaults were tuned after diagnosing errors on these four validation splits; confirmation on unseen test splits is still pending.

For reference context from peer-reviewed papers (motion-only, YOLOX detections, evaluated on official `test` servers, so not directly comparable to the local `val` / `half-val` splits above):

| Benchmark (official `test` server) | Published paper baselines (HOTA) |
|---|---|
| DanceTrack `test` | ByteTrack 47.3, SORT 47.9, OC-SORT 54.6, Hybrid-SORT 62.2 (AAAI 2024) |
| SportsMOT `test` | ByteTrack 64.1, OC-SORT 73.7 (SportsMOT, ICCV 2023) |
| MOT17 `half-val` (ablation) | ByteTrack 63.1, OC-SORT 63.2, BoT-SORT 63.0 to 64.6 (ECCV 2022 / CVPR 2023 / arXiv 2022) |

Run the exact same benchmark pipeline on your own hardware, datasets, or installed trackers:

```sh
python -m benchmarks.compare \
  --dataset mot17 --root /path/to/MOT17/train --detector SDP --half-val \
  --output-dir benchmarks/results/mot17
```

See [benchmarks/README.md](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) for MOT20, DanceTrack, SportsMOT, `SequenceCache`, and multi-environment (`--env`) commands, and [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md) for full preset tables, MOT17 public-detection splits, camera motion, and real-model ReID (`osnet_x0_25.onnx`) results.

### Synthetic scaling and camera motion

Median `update()` time on an Apple M5, single thread, NumPy input and output:

| Workload | Median time |
|---|---:|
| `bytetrack`, 30 boxes | 0.003 ms |
| `bytetrack`, 100 boxes | 0.007 ms |
| `bytetrack`, 200 boxes | 0.016 ms |
| `bytetrack`, 500 boxes | 0.048 ms |
| Any preset + `CameraMotion` (1080p MOT17) | 0.73 to 0.75 ms |

Linux x86_64 speed numbers have not been recorded yet.

## What tracky includes

### Eleven presets on one engine

Every preset is a validated `Config` compiled into the same native plan, so building blocks can be mixed freely: `tracky`, `tracktrack`, `hybridsort`, `boosttrack`, `botsort`, `deepocsort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`, and `sort`.

### Tracking capabilities

- Axis-aligned boxes (`[N, 6]`: `x1, y1, x2, y2, score, class_id`) and rotated boxes (`[N, 7]`: `cx, cy, w, h, angle, score, class_id` with `geometry="oriented"`, outputting `[M, 5]`) across all eleven presets.
- Built-in `CameraMotion` estimator with no OpenCV dependency, or pass your own 2x3 affine matrix via `camera=`.
- Appearance matching via `update(..., embeddings=...)`, appearance-only re-identification via `Appearance()` and `tracky(reid=True)`, and Selective ReID via `update(..., image=..., embedder=...)` so your embedder runs only on ambiguous or stale detections (`tracky.reid.OnnxEmbedder` via `tracky[onnx]`; no weights bundled).
- Time-in-seconds filtering for variable frame rates and dropped frames, per-class overrides (`ClassOverride`, `Config.per_class`), shared-track `Config.class_groups`, live `reconfigure()`, bit-identical `to_state()` / `from_state()`, `calibrate()`, `Custom(fn)` similarity factors, and `StreamPool` for concurrent multi-camera streams.

### Built-in tools

- `tracky.eval` computes HOTA, CLEAR MOT, and IDF1 in Rust (`f64`) for axis-aligned or oriented boxes, matching TrackEval to `4.44e-16`.
- `tracky.cache` saves detections, timestamps, camera matrices, embeddings, and ground truth in pickle-free `.npz` files and replays them through any tracker.
- `tracky.tune` searches any `Config` field for accuracy against speed, returns the Pareto frontier, and saves the winner as a standard `Config`.
- `tracky.debug` traces matches, misses, recoveries, removals, and CLEAR ID switches with root-cause classification.

## Install

`tracky` requires Python 3.11 or newer and installs NumPy automatically. Prebuilt wheels target Linux (`x86_64` and `aarch64`, glibc 2.28+), macOS Apple silicon, and Windows (`x86_64`). Building from source requires Rust 1.85 or newer.

## Guides

- [Quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md): inputs, outputs, timestamps, and common errors.
- [Configuration](https://github.com/GirinChutia/tracky/blob/main/docs/config.md): every config block, preset option, and live-reconfiguration rule.
- [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md): MOT17, MOT20, DanceTrack, and SportsMOT benchmarks plus camera and ReID ablations.
- [Motion noise](https://github.com/GirinChutia/tracky/blob/main/docs/motion-noise.md): how the Kalman defaults were chosen and when to adjust them.
- [Appearance embeddings](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md): image crops, `OnnxEmbedder`, and Selective ReID.
- [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md): `tracky.eval`, `tracky.cache`, `tracky.tune`, and `tracky.debug`.
- [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) and [Plan](https://github.com/GirinChutia/tracky/blob/main/docs/PLAN.md): current progress, known limits, and roadmap.
- [Changelog](https://github.com/GirinChutia/tracky/blob/main/CHANGELOG.md): version-by-version changes.

## Build and test

Development requires Rust 1.85 or newer and [uv](https://docs.astral.sh/uv/):

```sh
uv venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
uv pip install --group dev
maturin develop --features testing    # test hooks need this feature
pytest
```

Rebuild with `maturin develop --release` before measuring speed. See [CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) for all required checks.

## Licence

Dual-licensed under the [Apache License, Version 2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE) or the [MIT licence](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT), at your option. See [THIRD_PARTY_NOTICES.md](https://github.com/GirinChutia/tracky/blob/main/THIRD_PARTY_NOTICES.md) for bundled dependencies.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in `tracky`, as defined in the Apache-2.0 licence, is dual-licensed as above with no additional terms or conditions.
