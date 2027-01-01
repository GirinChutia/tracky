<div align="center">
  <img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/banner.png" alt="tracky" width="320">

  <p><strong>Multi-object tracking in Rust, with a Python API</strong><br />
  One compiled engine, 11 presets. Works with any detector.</p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/ci.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CI&labelColor=0f172a" alt="CI"></a>
    <a href="https://app.codecov.io/gh/GirinChutia/tracky"><img src="https://img.shields.io/codecov/c/github/GirinChutia/tracky?style=flat-square&logo=codecov&logoColor=5eead4&label=coverage&labelColor=0f172a" alt="Coverage"></a>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CodeQL&labelColor=0f172a" alt="CodeQL"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/tracky"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/tracky?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f172a" alt="OpenSSF Scorecard"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-0d9488?style=flat-square&labelColor=0f172a" alt="License: MIT OR Apache-2.0"></a>
  </p>
</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/clips/street.webp" width="800" alt="People crossing a busy street in Toronto. Each person has a colored box, an ID number, and a trail that shows where they walked.">
</p>

- 2.1 to 2.9 µs median per frame on MOT17, SportsMOT, and DanceTrack on one Apple M5 thread: 138x to 334x faster than the highest-HOTA Python trackers on the same boxes
- Zero heap allocations per frame after warm-up, enforced by a counting-allocator test across 32 configurations
- Zero external Rust dependencies in the core, camera, and ReID crates, with `unsafe_code` denied workspace-wide
- One Python dependency (NumPy), free-threaded Python (3.13t/3.14t) ready, and one default preset across all four benchmarks

[Install](#install) · [Try it](#try-it-on-a-video) · [Python and Rust](#use-it-in-your-code) · [Results](#results) · [Why it is fast](#why-it-is-fast) · [Features](#features) · [Documentation](https://github.com/GirinChutia/tracky/blob/main/docs/README.md)

## Install

You need Python 3.11 and [Rust 1.85](https://rustup.rs), or later. tracky isn't on PyPI or crates.io yet, so `pip` builds it from source:

```sh
pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"
pip install ultralytics
```

`[video]` adds the packages for drawing and the `tracky` command. Ultralytics detects the objects in these examples; it has its own license (AGPL-3.0), and you can use any other detector. For the tracker alone, run `pip install git+https://github.com/GirinChutia/tracky`.

## Try it on a video

```sh
tracky run video.mp4 --model yolo26n.pt --save out.mp4
```

`out.mp4` shows each object with a box, an ID, and a trail. Export tracks as CSV, MOT, or COCO with `--export tracks.csv`. To switch trackers, add `--tracker bytetrack`. The [command line guide](https://github.com/GirinChutia/tracky/blob/main/docs/command-line.md) lists all options.

## Use it in your code

Run a detector on each frame and pass its boxes to tracky:

<table>
<tr><th width="50%">Python</th><th width="50%">Rust</th></tr>
<tr><td valign="top">

```python
import tracky
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
tracker = tracky.Tracker("tracky", fps=30)

video = model(
    "video.mp4", stream=True, conf=0.1
)
for result in video:
    tracks = tracker.update_from(result)
    print(tracks.ids, tracks.boxes)
```

</td><td valign="top">

```rust
let config = InferenceConfig::new()
    .with_confidence(0.1);
let mut model =
    YOLOModel::load_with_config(
        "yolo26n.onnx", config)?;
let mut tracker = Engine::new(
    Plan::new(&presets::tracky())?,
    Options::default())?;

for (i, image) in (0..).zip(&images) {
    let results = model.predict(image)?;
    // x1, y1, x2, y2, score, class
    let boxes: Vec<f32> = results[0].boxes
        .iter().flat_map(|b| b.data.iter())
        .copied().collect();

    let time = f64::from(i) / 30.0;
    let tracks = tracker.update(
        &boxes, time, None, None)?;
    println!("{:?}", tracks.ids);
}
```

</td></tr>
</table>

`tracks.ids` has one ID for each box in `tracks.boxes`. tracky confirms a track on its second detection so single-frame false positives do not produce IDs.

For other detectors, `update_from` reads results from supervision, torchvision, and Hugging Face. You can also call `tracker.update(boxes)` with one row per box: `x1, y1, x2, y2, score, class`. The [quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md) covers both input paths, and [Use tracky in an application](https://github.com/GirinChutia/tracky/blob/main/docs/deployment.md) covers live cameras.

In Rust, place the snippet inside `main`, where `images` is a list of image files (one per frame). Add both crates and import the types used:

```sh
cargo add ultralytics-inference
cargo add tracky-engine --git https://github.com/GirinChutia/tracky
```

`presets::tracky()` matches the Python `"tracky"` preset, except it leaves `image_size: None` (border re-entry off) until you set `image_size`. The other presets are only in the Python package for now; [`examples/custom.rs`](https://github.com/GirinChutia/tracky/blob/main/crates/engine/examples/custom.rs) shows how to define a custom tracker in Rust.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/accuracy-latency-dark.svg">
  <img alt="Accuracy (HOTA) against median time per frame for tracky's default preset and 14 other trackers on MOT17, SportsMOT, MOT20, and DanceTrack." src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/accuracy-latency-light.svg">
</picture>

Default settings on four public datasets, compared against the highest-HOTA external tracker on each dataset:

| Dataset | tracky HOTA ↑ | tracky IDF1 ↑ | IDSW ↓ | tracky median ↓ | tracky p99 ↓ | Best external tracker (HOTA / median) |
|---|---:|---:|---:|---:|---:|---|
| MOT17 | 68.15 | 80.14 | 172 | 2.9 µs | 6.7 µs | BoxMOT OccluBoost (68.05 / 765.7 µs) |
| SportsMOT | 81.75 | 84.11 | 507 | 2.6 µs | 4.4 µs | BoxMOT HybridSORT (82.63 / 820.1 µs) |
| MOT20 | 73.79 | 88.68 | 603 | 19.0 µs | 28.9 µs | BoxMOT BoT-SORT (74.03 / 2,622.2 µs) |
| DanceTrack | 61.50 | 62.07 | 1,235 | 2.1 µs | 4.5 µs | BoxMOT HybridSORT (59.62 / 695.6 µs) |

↑ higher is better, ↓ lower is better. HOTA weights detection and association equally; IDF1 measures how consistently each object keeps one ID.

We evaluated 25 trackers (11 tracky presets and 14 trackers from BoxMOT, Roboflow trackers, and supervision) on the same YOLOX-X boxes, scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval). Times cover tracker execution only, without the detector, on one thread of an Apple M5. We chose tracky's default settings using these same four datasets, so scores on unseen videos can be lower.

tracky has the highest HOTA on MOT17 and DanceTrack. On SportsMOT, BoxMOT's HybridSORT scores higher, and on MOT20, BoxMOT's BoT-SORT and OccluBoost score higher. On MOT17 and SportsMOT, the HOTA differences fall within the 95% paired-bootstrap interval. The [detailed benchmark results](https://github.com/GirinChutia/tracky/blob/main/docs/benchmark.md) report all 25 trackers, the bootstrap intervals, the method, and its limits.

### Reproduce the results

You need [uv](https://docs.astral.sh/uv/), Rust, and macOS or Linux:

```sh
git clone https://github.com/GirinChutia/tracky
cd tracky
benchmarks/setup_envs.sh              # installs every tracker, about 2 GB
benchmarks/reproduce.sh DATA mot17    # MOT17 only, about 20 minutes
benchmarks/reproduce.sh DATA          # all four datasets, about 5 hours
```

Replace `DATA` with a folder for the videos. The script downloads the videos and the detector, runs all 25 trackers, and prints `matches` or `DIFFERS` for each dataset. Times are from an Apple M5 with a fast connection, and your speeds will differ. We have not tested the scripts on Linux or with an NVIDIA GPU yet. The datasets are for non-commercial use. The [benchmark guide](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) explains each step.

## Why it is fast

Python trackers run separate NumPy calls for each step and allocate intermediate arrays along the way. tracky compiles a configuration into a native plan and executes the entire frame in one Rust call, with zero heap allocations after warm-up. A [counting-allocator test](https://github.com/GirinChutia/tracky/blob/main/crates/engine/tests/no_allocation.rs) fails if any frame allocates.

The core, camera, and ReID crates have zero external Rust dependencies, and `unsafe_code = "deny"` is enforced across the workspace. For multi-camera workloads, `StreamPool` runs streams concurrently on native Rust threads without holding the Python GIL.

## Features

| Feature | What you get |
|---|---|
| [11 presets, one engine](https://github.com/GirinChutia/tracky/blob/main/docs/choose-a-tracker.md) | `tracky`, SORT, ByteTrack, OC-SORT, BoT-SORT, HybridSORT, C-BIoU, SFSORT, BoostTrack, TrackTrack, and Deep OC-SORT. Override settings or compose your own tracker from stages and metrics |
| [Moving cameras](https://github.com/GirinChutia/tracky/blob/main/docs/moving-cameras.md) | Camera motion compensation without OpenCV, about 0.7 ms per 1080p frame |
| [Selective appearance matching (ReID)](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md) | Bring an ONNX model. Runs only on ambiguous boxes where appearance can change a match |
| [Oriented bounding boxes (OBB)](https://github.com/GirinChutia/tracky/blob/main/docs/rotated-boxes.md) | Rotated-box tracking for aerial, maritime, and top-down scenes |
| [Multi-stream concurrency (`StreamPool`)](https://github.com/GirinChutia/tracky/blob/main/docs/deployment.md#many-cameras-streampool) | Tracks multiple camera streams concurrently on native Rust threads |
| [Export and visualization](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md#export-tracks-trackyexport) | CSV, MOT, and COCO export, plus H.264 video drawing with boxes, labels, and trails |
| [Evaluation, tuning, and ID-switch diagnostics](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md) | HOTA, MOTA, and IDF1 scoring, parameter search, and root-cause reports for ID switches |
| [State snapshots and live reconfiguration](https://github.com/GirinChutia/tracky/blob/main/docs/deployment.md#save-and-restore-a-running-tracker) | Save and restore running tracker state and update settings without restarting |

## More examples

<table>
<tr>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/clips/dance.webp" width="380" alt="Six dancers in matching costumes on a stage, each with a box, an ID, and a trail"><br>Dancers in matching costumes</td>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/clips/boats.webp" width="380" alt="Boats around a wharf, filmed from a drone, each with a box, an ID, and a trail"><br>Boats from a moving drone</td>
</tr>
<tr>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/clips/football.webp" width="380" alt="Football players in matching kits, each with a box, an ID, and a trail"><br>Football, filmed from the stands</td>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/GirinChutia/tracky/main/docs/assets/clips/workers.webp" width="380" alt="Two workers in hard hats cross a marked safety zone, each with a box, an ID, and a trail"><br>Workers in a safety zone</td>
</tr>
</table>

Unedited output with default settings. These clips are not part of the benchmark. [Video credits and licenses](https://github.com/GirinChutia/tracky/blob/main/docs/assets/clips/CREDITS.md).

## Provenance and contributing

Every algorithm in tracky is implemented from its paper, recorded in [`PROVENANCE.md`](https://github.com/GirinChutia/tracky/blob/main/PROVENANCE.md), and checked with an automated code-similarity scan before release.

[CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) covers build steps and checks, and [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) lists what is next. If a video gives bad tracks, [open an issue](https://github.com/GirinChutia/tracky/issues) with the detector and settings you used.

## License

[MIT](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE), at your option.
