<div align="center">
  <img src="docs/assets/banner.png" alt="tracky" width="320">

  <p><strong>Multi-object tracking in Rust, with a Python API</strong><br />
  One compiled engine: presets based on 10 published trackers (ByteTrack, BoT-SORT, OC-SORT, and more) plus tracky's own default preset. Works with any detector.</p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/ci.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CI&labelColor=0f172a" alt="CI"></a>
    <a href="https://app.codecov.io/gh/GirinChutia/tracky"><img src="https://img.shields.io/codecov/c/github/GirinChutia/tracky?style=flat-square&logo=codecov&logoColor=5eead4&label=coverage&labelColor=0f172a" alt="Coverage"></a>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CodeQL&labelColor=0f172a" alt="CodeQL"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/tracky"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/tracky?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f172a" alt="OpenSSF Scorecard"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-0d9488?style=flat-square&labelColor=0f172a" alt="License: MIT OR Apache-2.0"></a>
  </p>
</div>

<p align="center">
  <img src="docs/assets/clips/street.webp" width="800" alt="People crossing a busy street in Toronto. Each person has a colored box, an ID number, and a trail that shows where they walked.">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#try-it-on-a-video">Try it</a> ·
  <a href="#use-it-in-your-code">Python and Rust</a> ·
  <a href="#results">Results</a> ·
  <a href="#why-it-is-fast">Why it is fast</a> ·
  <a href="#features">Features</a> ·
  <a href="https://github.com/GirinChutia/tracky/blob/main/docs/README.md">Documentation</a>
</p>

## Install

You need Python 3.11 and [Rust 1.85](https://rustup.rs), or later. tracky isn't on PyPI or crates.io yet, so `pip` builds it from source:

```sh
pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"
pip install ultralytics
```

`[video]` adds the packages for drawing and the `tracky` command. Ultralytics detects the objects in these examples; it has its own license (AGPL-3.0), and you can use any other detector. For the tracker alone (NumPy as the only Python dependency, free-threaded Python ready), run `pip install git+https://github.com/GirinChutia/tracky`.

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

`presets::tracky()` matches the Python `"tracky"` preset, except it leaves `image_size: None` (border re-entry off) until you set `image_size`. Re-entry also needs a camera matrix in `update`. The other presets are only in the Python package for now; [`examples/custom.rs`](https://github.com/GirinChutia/tracky/blob/main/crates/engine/examples/custom.rs) shows how to define a custom tracker in Rust.

### Switch trackers

`"tracky"` selects [tracky's default tracker](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#tracky), a five-stage Kalman and IoU/height-overlap preset built on the engine. To use one of the other 10 presets instead, pass its name (and any option overrides):

```python
import tracky

tracker = tracky.Tracker("bytetrack", fps=30)
tracker = tracky.Tracker("botsort", fps=30, max_unseen_s=2.0)
tracker = tracky.Tracker("ocsort", fps=30)
```

You can also pass a custom or loaded `Config` object to `Tracker(...)`, or a `.toml`/`.json` file path to `--tracker` on the CLI. All 11 presets are listed in the table below; see [Choose and tune a tracker](https://github.com/GirinChutia/tracky/blob/main/docs/choose-a-tracker.md) and [Presets](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md) for details.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-latency-dark.svg">
  <img alt="Accuracy (HOTA) against median time per frame for tracky's default preset and 14 other trackers on MOT17, SportsMOT, MOT20, and DanceTrack." src="docs/assets/accuracy-latency-light.svg">
</picture>

All 11 presets with default settings, on the same YOLOX-X boxes, without camera motion or appearance:

| Preset | MOT17 | SportsMOT | MOT20 | DanceTrack | µs per frame |
|---|---:|---:|---:|---:|---:|
| [`tracky`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#tracky) | **68.20** | 79.37 | 73.81 | **61.50** | 2.9 |
| [`hybridsort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#hybridsort) | 67.14 | 78.27 | 73.57 | 60.27 | 3.1 |
| [`tracktrack`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#tracktrack) | 67.28 | 76.15 | 72.78 | 60.50 | 2.5 |
| [`cbiou`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#cbiou) | 67.60 | 79.38 | 72.25 | 55.55 | 2.4 |
| [`botsort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#botsort) | 67.73 | 75.48 | 73.46 | 57.33 | 2.4 |
| [`bytetrack`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sort-and-bytetrack) | 67.22 | 75.46 | 73.54 | 57.34 | 2.5 |
| [`ocsort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#ocsort) | 66.57 | 76.95 | 72.25 | 57.52 | 2.7 |
| [`deepocsort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#deepocsort) | 66.57 | 76.95 | 72.25 | 57.52 | 7.3 |
| [`boosttrack`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#boosttrack) | 66.27 | 74.77 | 71.90 | 54.33 | 2.9 |
| [`sfsort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sfsort) | 65.67 | 75.57 | 29.55 | 55.55 | 2.2 |
| [`sort`](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sort-and-bytetrack) | 61.95 | 71.47 | 67.86 | 49.24 | 2.2 |
| Best BoxMOT tracker | 68.05<br>OccluBoost | **82.63**<br>HybridSORT | **74.03**<br>BoT-SORT | 59.62<br>HybridSORT | 765.7 |

Scores are HOTA, where higher is better, and bold is the best of all 25 trackers we tested. Times are medians on MOT17, for the tracker alone, on one thread of an Apple M5; `tracky` takes 19 µs in MOT20's crowds. `deepocsort` equals `ocsort` here because appearance is off. The last row is the most accurate tracker from another package on each dataset. All four are from BoxMOT.

- **Speed:** on each dataset, `tracky` is 43 to 55 times faster than the fastest tracker from another package, and 138 to 334 times faster than the most accurate one.
- **Accuracy:** `tracky` leads on DanceTrack. On MOT17 its lead is too small to be certain. BoxMOT is ahead on SportsMOT and slightly ahead on MOT20.
- **Moving cameras:** with `camera=`, `tracky` rises from 79.37 to 80.72 on SportsMOT. Measuring the camera motion takes about 2 ms per frame.
- **Limits:** we chose the defaults of `tracky` on these four datasets, so expect lower scores on other videos.

The [detailed results](https://github.com/GirinChutia/tracky/blob/main/docs/benchmark.md) cover all 25 trackers, the method, and its limits.

### Reproduce the results

With [uv](https://docs.astral.sh/uv/) and Rust on macOS, in a clone of this repository:

```sh
benchmarks/reproduce.sh DATA mot17    # MOT17 only, about 20 minutes
benchmarks/reproduce.sh DATA          # all four datasets, about 5 hours
```

`DATA` is a folder for the videos. The first run also installs every tracker, about 2 GB. The datasets are for non-commercial use only. See the [benchmark guide](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md).

## Why it is fast

Python trackers run separate NumPy calls for each step and allocate intermediate arrays along the way. tracky compiles a configuration into a native plan and executes the entire frame in one Rust call, with zero heap allocations after warm-up. A [counting-allocator test](https://github.com/GirinChutia/tracky/blob/main/crates/engine/tests/no_allocation.rs) checks 32 configurations and fails if any frame allocates.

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
<td width="50%" align="center"><img src="docs/assets/clips/dance.webp" width="380" alt="Six dancers in matching costumes on a stage, each with a box, an ID, and a trail"><br>Dancers in matching costumes</td>
<td width="50%" align="center"><img src="docs/assets/clips/boats.webp" width="380" alt="Boats around a wharf, filmed from a drone, each with a box, an ID, and a trail"><br>Boats from a moving drone</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/assets/clips/football.webp" width="380" alt="Football players in matching kits, each with a box, an ID, and a trail"><br>Football, filmed from the stands</td>
<td width="50%" align="center"><img src="docs/assets/clips/workers.webp" width="380" alt="Two workers in hard hats cross a marked safety zone, each with a box, an ID, and a trail"><br>Workers in a safety zone</td>
</tr>
<tr>
<td colspan="2" align="center"><img src="docs/assets/clips/harbor.webp" width="380" alt="Cargo boats in a harbor seen from directly above. Each boat has a rotated box and an ID, and a moving boat leaves a trail."><br>Boats in a harbor, tracked with rotated boxes</td>
</tr>
</table>

Unedited output with default settings. These clips are not part of the benchmark. [Video credits and licenses](https://github.com/GirinChutia/tracky/blob/main/docs/assets/clips/CREDITS.md).

## Sources and contributing

tracky is written from papers, without code from other trackers, and checked with an automated code-similarity scan before release. [Presets](https://github.com/GirinChutia/tracky/blob/main/docs/presets.md) cites each paper and lists where a preset differs from it.

[CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) covers build steps, checks, and contribution rules. If a video gives bad tracks, [open an issue](https://github.com/GirinChutia/tracky/issues) with the detector and settings you used.

## License

[MIT](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE), at your option.
