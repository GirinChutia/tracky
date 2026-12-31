<div align="center">
  <img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/logo.svg" alt="tracky logo" width="112" height="112" />
  <h1>tracky</h1>
  <p><strong>Fast, configurable 2D object tracking for Python and Rust, built on a single zero-allocation Rust engine.</strong></p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/rust-1.85%2B-orange.svg" alt="Rust 1.85+" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-teal.svg" alt="License: MIT OR Apache-2.0" /></a>
  </p>
</div>

Pass detections from any object detector (boxes, scores, class IDs) and `tracky` assigns persistent track IDs across frames. NumPy is the only required Python dependency.

```sh
pip install tracky   # not on PyPI yet; see Build and test below
```

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))
for frame in range(3):
    # Each row: x1, y1, x2, y2, score, class_id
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

`tracky` confirms new objects on their second match (`confirm_hits=2`), so the first frame returns an empty `Tracks` result.

## Why Rust (and using tracky directly from Rust)

Most multi-object trackers in Python allocate arrays every frame, rely on OpenCV or a C++ build step for camera motion, and stall behind the GIL when scaling to multiple camera streams. `tracky` is written from scratch in Rust as a Cargo workspace (`tracky-core`, `tracky-engine`, `tracky-camera`, `tracky-eval`), exposed to Python through PyO3 wheels and usable directly in native Rust binaries.

- Zero heap allocation per frame after warm-up: struct-of-arrays (`f32`) track storage and preallocated scratch buffers keep p99 latency within 1.3x of the median (enforced by automated `no_allocation` tests).
- No C++ toolchain or OpenCV runtime dependency: `CameraMotion` optical flow and robust affine fitting, sparse assignment, oriented-box IoU, and HOTA/CLEAR/IDF1 evaluation all run in native Rust.
- Safe multi-camera parallelism: `StreamPool` schedules concurrent streams across worker threads with deterministic, per-stream FIFO output and zero GIL contention.
- Native Rust embedding: depend on `crates/engine` (and `crates/camera`, `crates/eval`) directly for edge or server services without a Python runtime.

## Highlights

- Eleven presets compiled into one Rust engine (`tracky`, `tracktrack`, `hybridsort`, `boosttrack`, `botsort`, `deepocsort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`, `sort`), so building blocks can be mixed without slowing the default path.
- Axis-aligned boxes (`[N, 6]`) and rotated boxes (`[N, 7]` with `geometry="oriented"`) across all eleven presets, with time-in-seconds filtering for variable frame rates and dropped frames.
- Built-in `CameraMotion`, optional appearance matching and looks-only re-identification (`tracky(reid=True)`), and Selective ReID so your embedder runs only on ambiguous or stale detections.
- Included tooling for evaluation and debugging: pure-Rust `tracky.eval` (HOTA, CLEAR MOT, IDF1 matching TrackEval to `4.44e-16`), `tracky.cache`, `tracky.tune`, and `tracky.debug`.

## Benchmarks and cross-package evaluation

### How we compared tracky against other tracking packages

We benchmarked `tracky` head-to-head against five widely used Python and Rust tracking packages (25 trackers total) across four standard datasets (**MOT17**, **MOT20**, **DanceTrack**, and **SportsMOT**) using one shared, reproducible harness (`python -m benchmarks.compare`):

- Identical inputs: shared Apache-2.0 YOLOX-X detections (`800x1440`, `score >= 0.01`, NMS `0.7`), strictly online with no future-frame peeking or offline interpolation.
- Identical scoring: every tracker's MOT output is scored by the same `tracky.eval` implementation (verified against TrackEval to `4.44e-16`).
- Fair timing: single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1` set before NumPy loads), 30 warm-up frames excluded from timing, Python/NumPy boundary conversion included, reporting both median and p99.

Across the 25 benchmarked trackers on shared YOLOX-X detections (boxes only), the single default `tracky` preset ranked **#1 on MOT20 `half-val`**, **#1 on DanceTrack `val`**, and **#1 on SportsMOT `val`**, and **#2 on MOT17 `half-val`** (with the #1 lowest ID-switch count on MOT17, MOT20, and SportsMOT), while running **330x to 2,000x faster** than Python tracking packages. Full per-package tables and exact versions are in [docs/accuracy.md](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md).

### Accuracy across four standard datasets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/accuracy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/accuracy-light.svg">
  <img alt="tracky HOTA across SportsMOT, MOT20, MOT17, and DanceTrack" src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/accuracy-light.svg">
</picture>

Single default `tracky` preset on shared Apache-2.0 YOLOX-X detections (boxes only, single thread, Apple M5 release build):

| Dataset (split, frames) | HOTA | MOTA | IDSW | FPS |
|---|---:|---:|---:|---:|
| MOT20 (`half-val`, 4,467) | 71.53 | 88.36 | 838 | 47,619 |
| DanceTrack (`val`, 25,508) | 56.45 | 90.14 | 1,785 | 489,956 |
| SportsMOT (`val`, 26,970) | 80.93 | 98.38 | 520 | 428,449 |
| MOT17 (`half-val`, 2,659) | 61.45 | 61.97 | 210 | 311,624 |

<details>
<summary>Full metrics, CameraMotion results, published paper baselines, and caveats</summary>

Full metrics for the default `tracky` preset (boxes only, YOLOX-X):

| Dataset | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT20 `half-val` | 71.53 | 73.18 | 70.13 | 88.36 | 86.43 | 838 | 0.0210 | 0.0328 |
| DanceTrack `val` | 56.45 | 78.17 | 40.99 | 90.14 | 56.71 | 1,785 | 0.0020 | 0.0043 |
| SportsMOT `val` | 80.93 | 91.26 | 71.80 | 98.38 | 83.79 | 520 | 0.0023 | 0.0050 |
| MOT17 `half-val` | 61.45 | 58.70 | 64.98 | 61.97 | 71.87 | 210 | 0.0032 | 0.0100 |

With `CameraMotion` enabled on MOT17 `half-val` (YOLOX-X), `tracky` reaches 62.19 HOTA, 66.44 AssA, 73.86 IDF1, and 159 IDSW at 1,387 FPS (0.721 ms median).

Published paper baselines (motion-only, YOLOX detections, official `test` servers where noted, so not directly comparable to the local `val` / `half-val` splits above):

| Benchmark | Published paper HOTA |
|---|---|
| DanceTrack `test` | ByteTrack 47.3, SORT 47.9, OC-SORT 54.6, Hybrid-SORT 62.2 (AAAI 2024) |
| SportsMOT `test` | ByteTrack 64.1, OC-SORT 73.7 (SportsMOT, ICCV 2023) |
| MOT17 `half-val` | ByteTrack 63.1, OC-SORT 63.2, BoT-SORT 63.0 to 64.6 (ECCV 2022 / CVPR 2023 / arXiv 2022) |

Caveats: `tracky` preset defaults were chosen after diagnosing errors on these four validation splits; confirmation on unseen test splits is still pending. Speed numbers are from an Apple M5; Linux x86_64 measurements have not been recorded yet. See [docs/accuracy.md](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md) for all per-package tables, MOT17 public-detection splits, and `osnet_x0_25.onnx` ReID results.

</details>

### Speed and 1080p pipeline budget

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/speed-light.svg">
  <img alt="tracky per-frame latency scaling and 1080p pipeline budget" src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/speed-light.svg">
</picture>

### Reproduce on Linux, macOS, or Windows

Every benchmark is platform-independent and sets single-thread limits automatically before NumPy loads.

1. Measure pure tracker latency on your CPU (no dataset download required):

```sh
python -m benchmarks run --adapter tracky-tracky --adapter tracky-bytetrack
python -m benchmarks.camera_motion
```

2. Run the full accuracy and speed comparison on any MOTChallenge dataset or `SequenceCache` file (auto-detects other installed tracking packages in your environment, or pass `--env pkg=<path-to-python>` for isolated virtual environments):

```sh
python -m benchmarks.compare --dataset mot17 --root MOT17/train --detector SDP --half-val --output-dir results/mot17
```

Each run writes a hardware- and version-tagged `report.md`, machine-readable `results.json`, and per-tracker MOT output files under `tracks/`. See [benchmarks/README.md](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) for MOT20, DanceTrack, SportsMOT, `--dets-dir`, `--mode camera|appearance|selective`, and `--env` examples.

## Common workflows

Swap presets, add camera motion, or enable oriented boxes without changing your loop:

```python
# Moving camera compensation (no OpenCV required)
cam = tracky.CameraMotion()
tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))
# tracks = tracker.update(dets, camera=cam.update(frame_rgb))

# Rotated / oriented boxes ([N, 7]: cx, cy, w, h, angle, score, class_id)
obb_tracker = tracky.Tracker("tracky", fps=30, geometry="oriented")

# Live reconfiguration and bit-identical state snapshots
tracker.reconfigure(max_unseen_s=2.0)
state = tracker.to_state()
restored = tracky.Tracker.from_state(state)
```

## Documentation

- [Quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md): inputs, outputs, timestamps, and common errors.
- [Configuration](https://github.com/GirinChutia/tracky/blob/main/docs/config.md): every config block, preset option, and live-reconfiguration rule.
- [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md): MOT17, MOT20, DanceTrack, and SportsMOT benchmarks plus camera and ReID results.
- [Motion noise](https://github.com/GirinChutia/tracky/blob/main/docs/motion-noise.md): how the Kalman defaults were chosen and when to adjust them.
- [Appearance embeddings](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md): image crops, `OnnxEmbedder`, and Selective ReID.
- [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md): `tracky.eval`, `tracky.cache`, `tracky.tune`, and `tracky.debug`.
- [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md), [Plan](https://github.com/GirinChutia/tracky/blob/main/docs/PLAN.md), and [Changelog](https://github.com/GirinChutia/tracky/blob/main/CHANGELOG.md).

## Build and test

Requires Python 3.11+, Rust 1.85+, and [uv](https://docs.astral.sh/uv/):

```sh
uv venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
uv pip install --group dev
maturin develop --features testing
pytest
```

Rebuild with `maturin develop --release` before measuring speed. See [CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) for all required checks.

## Licence

Dual-licensed under the [Apache License, Version 2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE) or the [MIT licence](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT), at your option. See [THIRD_PARTY_NOTICES.md](https://github.com/GirinChutia/tracky/blob/main/THIRD_PARTY_NOTICES.md) for bundled dependencies.
