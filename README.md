<div align="center">
  <img src="docs/assets/banner.png" alt="tracky" width="320">

  <p><strong>Ultra-fast, microsecond-latency 2D object tracking in Rust, for Python and Rust.<br />
  ~3 µs/frame at 30 boxes (56 µs at 500) &middot; zero heap allocations &middot; NumPy only.</strong></p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/ci.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CI&labelColor=0f172a" alt="CI"></a>
    <a href="https://app.codecov.io/gh/GirinChutia/tracky"><img src="https://img.shields.io/codecov/c/github/GirinChutia/tracky?style=flat-square&logo=codecov&logoColor=5eead4&label=coverage&labelColor=0f172a" alt="Coverage"></a>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CodeQL&labelColor=0f172a" alt="CodeQL"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/tracky"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/tracky?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f172a" alt="OpenSSF Scorecard"></a>
  </p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-0d9488?style=flat-square&logo=python&logoColor=5eead4&labelColor=0f172a" alt="Python 3.11+"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/rust-1.85%2B-0d9488?style=flat-square&logo=rust&logoColor=5eead4&labelColor=0f172a" alt="Rust 1.85+"></a>
    <a href="#benchmarks"><img src="https://img.shields.io/badge/latency-~3%20%C2%B5s%2Fframe-0d9488?style=flat-square&labelColor=0f172a" alt="Latency ~3 us/frame"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-0d9488?style=flat-square&labelColor=0f172a" alt="License: MIT OR Apache-2.0"></a>
  </p>
</div>

Pass in detections from any object detector, and `tracky` returns persistent track IDs across frames on one Apple M5 core in microseconds (NumPy conversion included).

<!-- Demo clip goes here: 6 to 10 seconds of real footage with boxes, IDs and trails. -->

## Install

tracky isn't on PyPI or crates.io yet. Building it needs Rust 1.85 or later and Python 3.11 or later:

```sh
pip install git+https://github.com/GirinChutia/tracky
```

## Track from Python

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))

for frame in range(3):
    x = 100 + 5 * frame  # stand-in for your detector
    detections = np.array([[x, 50, x + 40, 130, 0.9, 0]], dtype=np.float32)
    tracks = tracker.update(detections)
    print(frame, tracks.ids, tracks.boxes.round())
```

```text
0 [] []
1 [1] [[105.  50. 145. 130.]]
2 [1] [[109.  50. 149. 130.]]
```

Each detection row is `x1, y1, x2, y2, score, class`. An object gets its ID on its second match, which keeps one-frame false detections out of the output. The [quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md) shows how to convert the output of common detectors.

## Track from Rust

The Python package runs on `tracky-engine`, a crate you can also use without Python:

```toml
[dependencies]
tracky-engine = { git = "https://github.com/GirinChutia/tracky" }
```

```rust
let mut engine = Engine::new(Plan::new(&spec)?, Options::default())?;
for (time, detections) in frames {
    let tracks = engine.update(detections, time, None, None)?;
    println!("{:?} {:?}", tracks.ids, tracks.boxes);
}
```

`Spec` describes the motion model, the matching stages, and the track lifecycle. [`examples/track.rs`](https://github.com/GirinChutia/tracky/blob/main/crates/engine/examples/track.rs) is a complete program. The named presets are Python-only for now.

## Why Rust

A tracker does many small steps that depend on each other: predict, gate, match, update, retire. In NumPy, each step is a separate call that allocates its result. tracky runs the whole frame in one Rust call.

- After warm-up, the engine doesn't allocate memory. A [test with a counting allocator](https://github.com/GirinChutia/tracky/blob/main/crates/engine/tests/no_allocation.rs) fails if a frame does.
- Camera motion and HOTA scoring are written in Rust too, so tracky needs neither OpenCV nor SciPy.
- The Rust `StreamPool` tracks many cameras on native threads, and its output is the same for any number of workers.

## Benchmarks

<!-- BENCH-XREF: single-session YOLOX-X numbers synced with docs/accuracy.md and docs/STATUS.md -->

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pareto-dark.svg">
  <img alt="HOTA against frames per second for 25 trackers on MOT20, DanceTrack, SportsMOT and MOT17. The default tracky preset has the highest HOTA on the first three and the second highest on MOT17." src="docs/assets/pareto-light.svg">
</picture>
</p>

These are 11 tracky presets and 14 trackers from three other packages, all at default settings on the same YOLOX-X boxes, timed in one session on an Apple M5. In the same session, `tracky` runs **43x to 67x faster** than the fastest other tracker (and **187x to 373x faster** than the highest-HOTA other tracker).

| Dataset | tracky HOTA | Best other HOTA | tracky ID switches | Median | p99 |
|---|---:|---:|---:|---:|---:|
| MOT20 half-val | **71.53** | 71.35 | 838 | 19.4 µs | 28.9 µs |
| DanceTrack val | **56.45** | 54.78 | 1,785 | 2.0 µs | 4.0 µs |
| SportsMOT val | **80.93** | 80.51 | 520 | 2.7 µs | 4.5 µs |
| MOT17 half-val | 61.45 | **62.01** | 210 | 3.0 µs | 7.1 µs |

We chose the preset's settings on these same four splits, so expect smaller margins on unseen video. A paired bootstrap over sequences separates tracky from the best other tracker only on MOT20. All times are from an Apple M5; we haven't measured x86 yet.

Every tracker gets identical boxes and runs online on one thread. Times include the NumPy conversion and leave out the first 30 frames of each video. One scorer, `tracky.eval`, rates all of them, and it agrees with TrackEval to 15 decimal places. [Accuracy](https://github.com/GirinChutia/tracky/blob/main/docs/accuracy.md) names every package and version and has the full tables.

### Run the benchmarks yourself

The harness runs on Linux, macOS, and Windows. From a clone, time tracky on synthetic scenes, with no dataset to download:

```sh
python -m benchmarks run --adapter tracky-tracky
```

To compare against the other packages you have installed, point it at a dataset and a folder of detections:

```sh
python -m benchmarks.compare --dataset mot20 --root MOT20/train \
    --dets-dir dets/mot20-yolox --half-val --output-dir results/mot20
```

Each run writes a report with the CPU, package versions, and command it used. The [benchmark guide](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) covers the other datasets.

## What else it does

| | |
|---|---|
| [11 presets](https://github.com/GirinChutia/tracky/blob/main/docs/config.md) | SORT, ByteTrack, OC-SORT, BoT-SORT, and others as configs of one engine, so you can mix their parts |
| [Moving cameras](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md#moving-cameras) | `CameraMotion` measures camera movement in about 0.7 ms per 1080p frame |
| [Appearance](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md) | Bring an ONNX model; tracky can embed only the boxes that are ambiguous |
| [Rotated boxes](https://github.com/GirinChutia/tracky/blob/main/docs/config.md) | Every preset takes `cx, cy, w, h, angle` input |
| [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md) | HOTA, MOTA, and IDF1 scoring, a config tuner, and a trace that explains each ID switch |

## Contributing

[CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) has the build steps and checks. [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) lists what is done and what is next.

## License

[MIT](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE), at your option.
