<div align="center">
  <img src="docs/assets/banner.png" alt="tracky" width="320">

  <p><strong>Object tracking for Python and Rust, in microseconds.</strong><br />
  Give it the boxes from any detector. It gives every object an ID that stays the same from frame to frame.</p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/ci.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CI&labelColor=0f172a" alt="CI"></a>
    <a href="https://app.codecov.io/gh/GirinChutia/tracky"><img src="https://img.shields.io/codecov/c/github/GirinChutia/tracky?style=flat-square&logo=codecov&logoColor=5eead4&label=coverage&labelColor=0f172a" alt="Coverage"></a>
    <a href="https://github.com/GirinChutia/tracky/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/tracky/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=5eead4&label=CodeQL&labelColor=0f172a" alt="CodeQL"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/tracky"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/tracky?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f172a" alt="OpenSSF Scorecard"></a>
  </p>

  <p>
    <a href="https://github.com/GirinChutia/tracky/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-0d9488?style=flat-square&logo=python&logoColor=5eead4&labelColor=0f172a" alt="Python 3.11+"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/rust-1.85%2B-0d9488?style=flat-square&logo=rust&logoColor=5eead4&labelColor=0f172a" alt="Rust 1.85+"></a>
    <a href="https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-0d9488?style=flat-square&labelColor=0f172a" alt="License: MIT OR Apache-2.0"></a>
  </p>
</div>

<p align="center">
  <img src="docs/assets/clips/street.webp" width="800" alt="People crossing a busy street in Toronto. Each person has a colored box, an ID number and a trail that shows where they walked.">
</p>

- Tracks 30 objects in about 3 µs per frame on an Apple M5
- Works with any detector, and with the same default settings on every video
- Has one Python dependency, NumPy

[Install](#install) · [Example](#track-objects-in-a-video) · [Results](#results) · [Reproduce the results](#reproduce-the-results) · [Features](#features)

## Install

tracky isn't on PyPI or crates.io yet, so `pip` builds it from source. You need Rust 1.85 or later and Python 3.11 or later:

```sh
pip install git+https://github.com/GirinChutia/tracky
```

## Track objects in a video

Run a detector on each frame, and give its boxes to tracky. These examples use a [YOLO](https://docs.ultralytics.com) model:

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

`tracks.ids` has one ID for each box in `tracks.boxes`. tracky reports an object the second time it sees it, so a false detection in a single frame doesn't show up.

**Another detector:** `update_from` reads Ultralytics `Results` (including rotated `obb`), supervision `Detections`, and torchvision or Hugging Face mappings with `boxes`, `scores` and `labels`. For any other detector, pass one row for each box, `x1, y1, x2, y2, score, class`; the [quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md) shows the formats. YOLO is only an example. Ultralytics has its own license (AGPL-3.0).

**Python:** install the detector with `pip install ultralytics`.

**Rust:** the code goes inside `main`, and `images` is a list of image files, one for each frame. Add both crates, and import the types the code uses:

```sh
cargo add ultralytics-inference
cargo add tracky-engine --git https://github.com/GirinChutia/tracky
```

`presets::tracky()` has the same settings as `"tracky"` in Python. The other presets are only in the Python package for now. [`examples/custom.rs`](https://github.com/GirinChutia/tracky/blob/main/crates/engine/examples/custom.rs) shows how to define your own tracker.

## More examples

tracky works with anything a detector can find, not only people:

<table>
<tr>
<td width="50%" align="center"><img src="docs/assets/clips/dance.webp" width="380" alt="Six dancers in matching costumes on a stage, each with a box, an ID and a trail"><br>Dancers in matching costumes</td>
<td width="50%" align="center"><img src="docs/assets/clips/boats.webp" width="380" alt="Boats around a wharf, filmed from a drone, each with a box, an ID and a trail"><br>Boats from a moving drone</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/assets/clips/sheep.webp" width="380" alt="A flock of grazing sheep, each with a box, an ID and a trail"><br>A flock of sheep</td>
<td width="50%" align="center"><img src="docs/assets/clips/shop.webp" width="380" alt="Five people in a shop aisle, each with a box, an ID and a trail"><br>People in a shop aisle</td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/assets/clips/workers.webp" width="380" alt="Two workers in hard hats cross a marked safety zone, each with a box, an ID and a trail"><br>Workers in a safety zone</td>
<td width="50%" align="center"><img src="docs/assets/clips/football.webp" width="380" alt="Football players in matching kits, each with a box, an ID and a trail"><br>Football, filmed from the stands</td>
</tr>
</table>

All clips use tracky's default settings, and nobody corrected the boxes or IDs. They are examples and not part of the benchmark. [Video credits and licenses](https://github.com/GirinChutia/tracky/blob/main/docs/assets/clips/CREDITS.md).

**Draw and save a video:** run `pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"` and `pip install ultralytics` (Ultralytics has its own license, AGPL-3.0), then:

```sh
tracky run video.mp4 --model yolo26n.pt --save out.mp4
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker bytetrack
```

The command writes an H.264 MP4 with boxes, labels and trails, but no sound. For small or distant objects, try `--imgsz 1280`. [Drawing and the command line](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md#drawing-and-the-command-line) covers the options, presets and config files.

Add `--export tracks.csv`, `--export tracks.txt` or `--export tracks.json` to write the tracks as CSV, MOT or COCO files, with or without `--save`.

## Results

These are tracky's results on four public datasets, with its default settings:

| Dataset | Shows | HOTA ↑ | IDF1 ↑ | ID switches ↓ | Typical time ↓ | Slow frames ↓ |
|---|---|---:|---:|---:|---:|---:|
| MOT17 | People walking in streets | 68.15 | 80.14 | 172 | 2.9 µs | 6.7 µs |
| SportsMOT | Basketball, volleyball and football players | 81.75 | 84.11 | 507 | 2.6 µs | 4.4 µs |
| MOT20 | Dense crowds | 73.79 | 88.68 | 603 | 19.0 µs | 28.9 µs |
| DanceTrack | Dancers in similar clothes | 61.50 | 62.07 | 1,235 | 2.1 µs | 4.5 µs |

↑ higher is better, ↓ lower is better.

| Column | Meaning |
|---|---|
| HOTA | The main accuracy score, 0 to 100. Finding objects and keeping their IDs count equally |
| IDF1 | How consistently each object keeps the same ID, 0 to 100 |
| ID switches | How often an object gets a new ID by mistake |
| Typical time | The median time for one frame |
| Slow frames | 99% of frames take less time than this |

The boxes come from a YOLOX-X detector, and [TrackEval](https://github.com/JonathonLuiten/TrackEval) calculated the scores. The times are for tracky only, without the detector, on one thread of an Apple M5. We chose the default settings using these same datasets, so scores on other videos can be lower.

We ran 25 trackers on the same boxes. tracky has the highest HOTA on MOT17 and DanceTrack. On SportsMOT, BoxMOT's HybridSORT scores higher, and on MOT20, BoxMOT's BoT-SORT and OccluBoost do. On MOT17 and SportsMOT, the difference is too small to say which tracker is more accurate.

See **[Detailed results](https://github.com/GirinChutia/tracky/blob/main/docs/benchmark.md)** for the method, its limits, and the results of trackers from other packages on the same boxes.

## Reproduce the results

You need [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs), and macOS or Linux. First, clone the repository:

```sh
git clone https://github.com/GirinChutia/tracky
cd tracky
benchmarks/setup_envs.sh
```

The setup script installs tracky, the other trackers and TrackEval at the exact versions we used. It puts them in `.bench-envs`, which takes about 2 GB, and doesn't change your other Python packages.

Then choose how much to check:

| Check | Command | Time |
|---|---|---|
| tracky's speed, without any videos | `.bench-envs/tracky/bin/python -m benchmarks run --adapter tracky-tracky` | Seconds |
| All 25 trackers on MOT17 | `benchmarks/reproduce.sh DATA mot17` | About 20 minutes |
| All 25 trackers on all four datasets | `benchmarks/reproduce.sh DATA` | About 5 hours |

Replace `DATA` with a folder for the videos. The script downloads the videos and the detector, finds the boxes, runs every tracker, calculates the scores and compares them with ours. For each dataset it prints `matches` or `DIFFERS`. If you stop it, run the same command again: it keeps finished downloads and boxes.

The times are from an Apple M5 with a fast connection. Your accuracy scores should be close to ours. Your speeds will differ, because they depend on your computer. We have not tested the scripts on Linux or with an NVIDIA GPU yet.

The datasets are for non-commercial use. The [benchmark guide](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) explains each step, the sources and the disk space you need.

## Why it is fast

In each frame, a tracker predicts where objects moved, rules out unlikely pairs of tracks and boxes, matches the rest, and removes tracks that have been lost for too long. Each step needs the result of the one before. In NumPy, each step is a separate call that allocates its result. tracky runs the whole frame in one Rust call.

- After warm-up, the engine doesn't allocate memory. A [test with a counting allocator](https://github.com/GirinChutia/tracky/blob/main/crates/engine/tests/no_allocation.rs) fails if any frame allocates.
- Camera motion estimation and accuracy scoring are written in Rust too, so tracky needs neither OpenCV nor SciPy.
- The Rust `StreamPool` tracks many cameras on native threads, and its output is the same for any number of workers.

## Features

| Feature | What it does |
|---|---|
| [11 presets](https://github.com/GirinChutia/tracky/blob/main/docs/config.md) | SORT, ByteTrack, OC-SORT, BoT-SORT, and others as configs of one engine, so you can mix their parts |
| [Moving cameras](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md#moving-cameras) | `CameraMotion` measures camera movement in about 0.7 ms per 1080p frame |
| [Matching by appearance](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md) | Supply an ONNX model; tracky can run it only on the boxes where appearance can help |
| [Rotated boxes](https://github.com/GirinChutia/tracky/blob/main/docs/config.md) | Every preset takes `cx, cy, w, h, angle` input |
| [Tools](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md) | Accuracy scoring, a settings tuner, and a trace that gives the cause of each ID switch |

## Contributing

[CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) has the build steps and checks. [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) lists what is done and what is next.

## License

[MIT](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE), at your option.
