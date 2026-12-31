<div align="center">
  <img src="docs/assets/logo.svg" alt="tracky logo" width="112" height="112" />
  <h1>tracky</h1>
  <p><strong>Fast, configurable 2D object tracking for Python and Rust, built on a single zero-allocation Rust engine.</strong></p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/rust-1.85%2B-orange.svg" alt="Rust 1.85+" /></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-teal.svg" alt="License: MIT OR Apache-2.0" /></a>
  </p>

  <p>
    <a href="#quickstart">Quickstart</a> &middot;
    <a href="#why-rust-and-using-tracky-from-rust">Why Rust</a> &middot;
    <a href="#benchmarks-and-cross-package-evaluation">Benchmarks</a> &middot;
    <a href="#whats-inside">What's inside</a> &middot;
    <a href="#build-and-test">Build and test</a>
  </p>
</div>

Pass detections from any object detector (boxes, scores, class IDs) and `tracky` assigns persistent track IDs across frames. Prebuilt Python wheels require only NumPy and no Rust toolchain.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pipeline-light.svg">
  <img alt="tracky pipeline: detections and optional camera motion or ReID feed a zero-allocation Rust engine producing persistent tracks for Python and Rust" src="docs/assets/pipeline-light.svg">
</picture>

## Quickstart

```sh
pip install tracky   # not on PyPI yet; see Build and test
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
    # frame 0 -> ids: []   (confirm_hits=2 confirms on the second match)
    # frame 1 -> ids: [1]
    # frame 2 -> ids: [1]

assert tracks.ids.tolist() == [1]
assert tracks.boxes.shape == (1, 4)
```

<details>
<summary>Plugging in any detector (YOLO, RF-DETR, ONNX)</summary>

Pack your detector's `xyxy` boxes, confidence scores, and integer class IDs into a contiguous `float32` array of shape `(N, 6)`:

```python
# Replace these three arrays with outputs from your detector (for example,
# result.boxes.xyxy, result.boxes.conf, result.boxes.cls).
boxes_xyxy = np.array([[115, 50, 155, 130]], dtype=np.float32)
scores = np.array([0.92], dtype=np.float32)
class_ids = np.array([0], dtype=np.float32)

dets = np.column_stack([boxes_xyxy, scores, class_ids]).astype(np.float32)
tracks = tracker.update(dets)
assert tracks.ids.tolist() == [1]
```

</details>

## Why Rust and using tracky from Rust

Most Python object trackers allocate arrays every frame, depend on OpenCV or a C++ build step for camera motion, and stall behind the GIL when scaling across camera streams. `tracky` is written from scratch in Rust as a modular Cargo workspace, packaged for Python with PyO3 wheels and embeddable directly in Rust binaries.

- Zero heap allocation per frame after warm-up: struct-of-arrays (`f32`) storage and preallocated scratch buffers keep p99 latency within 1.3x of the median (enforced by automated `no_allocation` tests).
- No C++ toolchain or OpenCV runtime dependency: `CameraMotion` optical flow and affine fitting, sparse assignment, oriented-box IoU, and HOTA/CLEAR/IDF1 evaluation run in native Rust.
- Safe multi-camera parallelism: `StreamPool` schedules concurrent streams across worker threads with deterministic, per-stream FIFO output and zero GIL contention.
- Direct Rust embedding: depend on `tracky-engine` (plus `tracky-camera`, `tracky-reid`, or `tracky-eval`) in edge or server binaries without a Python runtime.

<details>
<summary>Using tracky from Rust (Cargo.toml and minimal example)</summary>

Add the workspace crates from a local checkout or git dependency (`crates.io` release pending `v0.1.0`):

```toml
[dependencies]
tracky-engine = { git = "https://github.com/GirinChutia/tracky", package = "tracky-engine" }
```

```rust
use tracky_engine::{
    ConstantVelocity, Engine, Geometry, Lifecycle, Motion, Options, Plan, ScoreLevels, Spec, Stage,
    Term, dets, states,
};

let all = states::TENTATIVE | states::CONFIRMED | states::LOST;
let spec = Spec {
    scores: ScoreLevels {
        strong: 0.6, weak: 0.1, new_track: 0.6,
        strong_per_tenfold: 0.0, new_track_per_tenfold: 0.0,
    },
    geometry: Geometry::AxisAligned,
    motion: Motion::ConstantVelocity(ConstantVelocity {
        position_noise: 0.35, velocity_noise: 0.75, detection_noise: 0.05,
        start_position_noise: 0.05, start_velocity_noise: 1.0,
        replay_gaps: false, noise_by_score: true, noise_score_scale: 2.5,
        noise_score_floor: 0.25, freeze_lost_size: true,
    }),
    stages: vec![Stage {
        dets: dets::STRONG, tracks: all, similarity: vec![Term::Iou { buffer: 0.0 }],
        min_similarity: 0.2, min_similarity_per_tenfold: 0.0, prefer: Vec::new(),
        confidence: None, floor: None, bonus: None, shape: None, mahalanobis: None,
    }],
    lifecycle: Lifecycle {
        confirm_hits: 2, max_unseen_s: 1.0, new_track_max_iou: 0.5, max_tracks: 1000,
        edge_margin: 0.0, edge_unseen_s: 1.0, fade_s: 0.0, fade_to: 0.5,
        reentry_unseen_s: 0.0, reentry_margin: 0.0, reentry_min_pan: 0.35,
        reentry_pan_tau_s: 3.0,
    },
    same_class: true, image_size: Some((1920.0, 1080.0)), memory: None,
    per_class: Vec::new(), class_groups: Vec::new(),
};

let mut engine = Engine::new(Plan::new(&spec)?, Options::default())?;
// Flat rows of [x1, y1, x2, y2, score, class_id]
let dets_frame = [100.0_f32, 50.0, 140.0, 130.0, 0.9, 0.0];
let out = engine.update(&dets_frame, 0.0, None, None)?;
```

</details>

<details>
<summary>Workspace crates</summary>

| Crate | Role | Why separate |
|---|---|---|
| `tracky-core` | Struct-of-arrays track state, Kalman filters, AABB/OBB IoU, sparse assignment, binary state serialization | Pure math kernel with zero runtime or I/O dependencies |
| `tracky-engine` | Compiled `Plan`, multi-stage `Engine`, `StreamPool`, live reconfiguration | Embeddable tracking engine without camera, ReID, or Python overhead |
| `tracky-camera` | Sparse optical flow and affine camera motion estimation | Optional; skip when cameras are static |
| `tracky-reid` | Fast image cropping, resizing, and embedding helpers | Optional; skip when running box-only tracking |
| `tracky-eval` | HOTA, CLEAR MOT, and IDF1 metrics matching TrackEval to `4.44e-16` | Reusable offline evaluator without pulling in the tracker |
| `tracky-py` | PyO3 bindings exposing the Python API and NumPy zero-copy adapters | Isolated Python FFI layer |

</details>

## Benchmarks and cross-package evaluation

<!-- BENCH-XREF: YOLOX-X and CameraMotion numbers synced with docs/accuracy.md and docs/STATUS.md -->

We benchmarked `tracky` head-to-head against five widely used Python and Rust tracking packages (25 trackers total) across four standard datasets (**MOT17**, **MOT20**, **DanceTrack**, and **SportsMOT**) using one shared harness (`python -m benchmarks.compare`):

- Identical inputs: shared Apache-2.0 YOLOX-X detections (`800x1440`, `score >= 0.01`, NMS `0.7`), strictly online with no future-frame peeking or offline interpolation.
- Identical scoring: every tracker's MOT output runs through the same `tracky.eval` scorer (verified against TrackEval to `4.44e-16`).
- Fair timing: single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1` set before NumPy loads), 30 warm-up frames excluded, Python/NumPy boundary conversion included, reporting median and p99.

Across all 25 trackers on shared YOLOX-X detections (boxes only), the single default `tracky` preset ranked **#1 on MOT20 `half-val`**, **#1 on DanceTrack `val`**, and **#1 on SportsMOT `val`**, and **#2 on MOT17 `half-val`** (with the lowest ID-switch count on MOT17, MOT20, and SportsMOT), while running **330x to 2,000x faster** than Python tracking packages. Full per-package tables and exact versions are in [docs/accuracy.md](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pareto-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pareto-light.svg">
  <img alt="Accuracy vs. speed Pareto chart comparing tracky against 24 other trackers across MOT20, DanceTrack, SportsMOT, and MOT17" src="docs/assets/pareto-light.svg">
</picture>

### Accuracy across four standard datasets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/accuracy-light.svg">
  <img alt="tracky HOTA across SportsMOT, MOT20, MOT17, and DanceTrack" src="docs/assets/accuracy-light.svg">
</picture>

Single default `tracky` preset on shared Apache-2.0 YOLOX-X detections (boxes only, single thread, Apple M5 release build):

| Dataset (split, frames) | HOTA | MOTA | IDSW | FPS |
|---|---:|---:|---:|---:|
| MOT20 (`half-val`, 4,467) | 71.53 | 88.36 | 838 | 47,619 |
| DanceTrack (`val`, 25,508) | 56.45 | 90.14 | 1,785 | 489,956 |
| SportsMOT (`val`, 26,970) | 80.93 | 98.38 | 520 | 428,449 |
| MOT17 (`half-val`, 2,659) | 61.45 | 61.97 | 210 | 311,624 |

> [!NOTE]
> **Status and caveats:** `tracky` is pre-`v0.1.0`. Preset defaults were chosen after diagnosing errors on these four validation splits; confirmation on unseen test splits is pending. Speed numbers are from an Apple M5; Linux x86_64 measurements have not been recorded yet.

<details>
<summary>Full metrics, CameraMotion results, and published paper baselines</summary>

Full metrics for the default `tracky` preset (boxes only, YOLOX-X):

| Dataset | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT20 `half-val` | 71.53 | 73.18 | 70.13 | 88.36 | 86.43 | 838 | 0.0210 | 0.0328 |
| DanceTrack `val` | 56.45 | 78.17 | 40.99 | 90.14 | 56.71 | 1,785 | 0.0020 | 0.0043 |
| SportsMOT `val` | 80.93 | 91.26 | 71.80 | 98.38 | 83.79 | 520 | 0.0023 | 0.0050 |
| MOT17 `half-val` | 61.45 | 58.70 | 64.98 | 61.97 | 71.87 | 210 | 0.0032 | 0.0100 |

With `CameraMotion` turned on for MOT17 `half-val` (YOLOX-X), `tracky` reaches 62.19 HOTA, 66.44 AssA, 73.86 IDF1, and 159 IDSW at 1,387 FPS (0.721 ms median).

Published paper baselines (motion-only, YOLOX detections, official `test` servers where noted, so not directly comparable to the local `val` and `half-val` splits):

| Benchmark | Published paper HOTA |
|---|---|
| DanceTrack `test` | ByteTrack 47.3, SORT 47.9, OC-SORT 54.6, Hybrid-SORT 62.2 (AAAI 2024) |
| SportsMOT `test` | ByteTrack 64.1, OC-SORT 73.7 (SportsMOT, ICCV 2023) |
| MOT17 `half-val` | ByteTrack 63.1, OC-SORT 63.2, BoT-SORT 63.0 to 64.6 (ECCV 2022 / CVPR 2023 / arXiv 2022) |

See [docs/accuracy.md](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md) for all per-package tables, MOT17 public-detection splits, and `osnet_x0_25.onnx` ReID results.

</details>

### Speed and 1080p pipeline budget

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/speed-light.svg">
  <img alt="tracky per-frame latency scaling and 1080p pipeline budget" src="docs/assets/speed-light.svg">
</picture>

### Reproduce on Linux, macOS, or Windows

Every benchmark is platform-independent and sets single-thread limits automatically before NumPy loads.

1. Measure pure tracker latency on your CPU (no dataset download required):

```sh
python -m benchmarks run --adapter tracky-tracky --adapter tracky-bytetrack
python -m benchmarks.camera_motion
```

2. Run the full accuracy and speed comparison on any MOTChallenge dataset or `SequenceCache` file (auto-detects other installed tracking packages, or pass `--env pkg=<path-to-python>` for isolated virtual environments):

```sh
python -m benchmarks.compare --dataset mot17 --root MOT17/train --detector SDP --half-val --output-dir results/mot17
```

Each run writes a hardware- and version-tagged `report.md`, machine-readable `results.json`, and per-tracker MOT output files under `tracks/`. See [benchmarks/README.md](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) for MOT20, DanceTrack, SportsMOT, `--dets-dir`, `--mode camera|appearance|selective`, and `--env` examples.

## Common workflows

Swap presets, add camera motion, or track rotated boxes without changing your loop:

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

## What's inside

| Area | What you get | Guide |
|---|---|---|
| Tracking and 11 presets | `tracky`, `tracktrack`, `hybridsort`, `boosttrack`, `botsort`, `deepocsort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`, `sort` | [Quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md) |
| Composable config | Every motion, stage, lifecycle, per-class, and live-reconfiguration option | [Configuration](https://github.com/GirinChutia/tracky/blob/main/docs/config.md) |
| Camera motion and noise | Pure-Rust affine `CameraMotion` and time-in-seconds Kalman defaults | [Motion noise](https://github.com/GirinChutia/tracky/blob/main/docs/motion-noise.md) |
| Appearance and ReID | Fast crops, `OnnxEmbedder`, looks-only re-ID, and Selective ReID | [Appearance embeddings](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md) |
| Evaluation and debugging | Pure-Rust `tracky.eval`, `tracky.cache`, `tracky.tune`, and `tracky.debug` | [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md) |
| Benchmarks | MOT17, MOT20, DanceTrack, SportsMOT, camera motion, and ReID tables | [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md) |
| Roadmap and changes | Current status, architecture plan, design decisions, and changelog | [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) &middot; [Plan](https://github.com/GirinChutia/tracky/blob/main/docs/PLAN.md) &middot; [Changelog](https://github.com/GirinChutia/tracky/blob/main/CHANGELOG.md) |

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

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@software{tracky,
  title = {tracky: Fast, configurable 2D object tracking for Python and Rust},
  url = {https://github.com/GirinChutia/tracky},
  version = {0.1.0}
}
```

</details>

## License

Dual-licensed under the [Apache License, Version 2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE) or the [MIT license](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT), at your option. See [THIRD_PARTY_NOTICES.md](https://github.com/GirinChutia/tracky/blob/main/THIRD_PARTY_NOTICES.md) for bundled dependencies.
