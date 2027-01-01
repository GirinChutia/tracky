<div align="center">
  <img src="docs/assets/banner.png" alt="tracky" width="320">

  <p><strong>Ultra-fast multi-object tracking</strong><br />
  Written in Rust, with a Python API. Works with any detector.</p>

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
- Uses the same default settings on every video
- Has one Python dependency, NumPy

[Install](#install) · [Try it](#try-it-on-a-video) · [Python and Rust](#use-it-in-your-code) · [Features](#features) · [Results](#results) · [Documentation](https://github.com/GirinChutia/tracky/blob/main/docs/README.md)

## Install

You need Python 3.11 and [Rust 1.85](https://rustup.rs), or later. tracky isn't on PyPI or crates.io yet, so `pip` builds it from source:

```sh
pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"
pip install ultralytics
```

`[video]` adds the packages for drawing and for the `tracky` command. Ultralytics finds the objects in these examples; it has its own license (AGPL-3.0), and you can use any other detector. For the tracker alone, run `pip install git+https://github.com/GirinChutia/tracky`.

## Try it on a video

```sh
tracky run video.mp4 --model yolo26n.pt --save out.mp4
```

`out.mp4` shows each object with a box, an ID and a trail, as in the clips on this page. To get the tracks as data, use `--export tracks.csv`; MOT and COCO files work too. To use another tracker, add `--tracker bytetrack`. The [command line guide](https://github.com/GirinChutia/tracky/blob/main/docs/command-line.md) has all the options.

## Use it in your code

Run a detector on each frame, and give its boxes to tracky:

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

**Your own detector:** `update_from` also reads results from supervision, torchvision and Hugging Face. For anything else, call `tracker.update(boxes)` with one row for each box: `x1, y1, x2, y2, score, class`. The [quickstart](https://github.com/GirinChutia/tracky/blob/main/docs/quickstart.md) covers both, and [Use tracky in an application](https://github.com/GirinChutia/tracky/blob/main/docs/deployment.md) covers live cameras.

**Rust:** the code goes inside `main`, and `images` is a list of image files, one for each frame. Add both crates, and import the types the code uses:

```sh
cargo add ultralytics-inference
cargo add tracky-engine --git https://github.com/GirinChutia/tracky
```

`presets::tracky()` has the same settings as `"tracky"` in Python. The other presets are only in the Python package for now; [`examples/custom.rs`](https://github.com/GirinChutia/tracky/blob/main/crates/engine/examples/custom.rs) shows how to define your own tracker.

## Features

| Feature | What you get |
|---|---|
| [11 trackers](https://github.com/GirinChutia/tracky/blob/main/docs/choose-a-tracker.md) | `tracky`, SORT, ByteTrack, OC-SORT, BoT-SORT and others on one engine. Change their settings, or build your own from their parts |
| [Moving cameras](https://github.com/GirinChutia/tracky/blob/main/docs/moving-cameras.md) | Tracks that keep their IDs when the camera pans or shakes, for about 0.7 ms per 1080p frame |
| [Matching by appearance](https://github.com/GirinChutia/tracky/blob/main/docs/reid.md) | Bring an ONNX model to tell people apart by their looks. tracky runs it only on the boxes where it can help |
| [Rotated boxes](https://github.com/GirinChutia/tracky/blob/main/docs/rotated-boxes.md) | Tracking for ships, parcels or vehicles seen from above |
| [Many cameras](https://github.com/GirinChutia/tracky/blob/main/docs/deployment.md#many-cameras-streampool) | A pool that tracks many streams on native threads |
| [Export and drawing](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md#export-tracks-trackyexport) | CSV, MOT and COCO files, and videos with boxes, labels and trails |
| [Scoring and tuning](https://github.com/GirinChutia/tracky/blob/main/docs/tools.md) | HOTA, MOTA and IDF1 scores, a settings search, and a report on the cause of each ID switch |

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

All clips use tracky's default settings, and nobody corrected the boxes or IDs. They are not part of the benchmark. [Video credits and licenses](https://github.com/GirinChutia/tracky/blob/main/docs/assets/clips/CREDITS.md).

## Results

These are tracky's results on four public datasets, with its default settings:

| Dataset | Shows | HOTA ↑ | IDF1 ↑ | ID switches ↓ | Typical time ↓ | Slow frames ↓ |
|---|---|---:|---:|---:|---:|---:|
| MOT17 | People walking in streets | 68.15 | 80.14 | 172 | 2.9 µs | 6.7 µs |
| SportsMOT | Basketball, volleyball and football players | 81.75 | 84.11 | 507 | 2.6 µs | 4.4 µs |
| MOT20 | Dense crowds | 73.79 | 88.68 | 603 | 19.0 µs | 28.9 µs |
| DanceTrack | Dancers in similar clothes | 61.50 | 62.07 | 1,235 | 2.1 µs | 4.5 µs |

↑ higher is better, ↓ lower is better. HOTA is the main accuracy score, and counts finding objects and keeping their IDs equally. IDF1 measures how consistently each object keeps one ID. Typical time is the median for one frame, and 99% of frames take less than the slow-frame time.

The boxes come from a YOLOX-X detector, and [TrackEval](https://github.com/JonathonLuiten/TrackEval) calculated the scores. The times are for tracky only, without the detector, on one thread of an Apple M5. We chose the default settings using these same datasets, so scores on other videos can be lower.

We ran 25 trackers on the same boxes. tracky has the highest HOTA on MOT17 and DanceTrack. On SportsMOT, BoxMOT's HybridSORT scores higher, and on MOT20, BoxMOT's BoT-SORT and OccluBoost do. On MOT17 and SportsMOT, the difference is too small to say which tracker is more accurate. [Detailed results](https://github.com/GirinChutia/tracky/blob/main/docs/benchmark.md) has every tracker's numbers, the method and its limits.

### Reproduce the results

You need [uv](https://docs.astral.sh/uv/), Rust, and macOS or Linux:

```sh
git clone https://github.com/GirinChutia/tracky
cd tracky
benchmarks/setup_envs.sh              # installs every tracker, about 2 GB
benchmarks/reproduce.sh DATA mot17    # MOT17 only, about 20 minutes
benchmarks/reproduce.sh DATA          # all four datasets, about 5 hours
```

Replace `DATA` with a folder for the videos. The script downloads the videos and the detector, runs all 25 trackers, and prints `matches` or `DIFFERS` for each dataset. The times are from an Apple M5 with a fast connection, and your speeds will differ. We have not tested the scripts on Linux or with an NVIDIA GPU yet. The datasets are for non-commercial use. The [benchmark guide](https://github.com/GirinChutia/tracky/blob/main/benchmarks/README.md) explains each step.

## Why it is fast

In NumPy, each step of a tracker is a separate call that allocates its result. tracky runs the whole frame in one Rust call, and after warm-up the engine doesn't allocate memory. A [test with a counting allocator](https://github.com/GirinChutia/tracky/blob/main/crates/engine/tests/no_allocation.rs) fails if any frame does.

## Contributing

[CONTRIBUTING.md](https://github.com/GirinChutia/tracky/blob/main/CONTRIBUTING.md) has the build steps and checks, and [Status](https://github.com/GirinChutia/tracky/blob/main/docs/STATUS.md) lists what is next. If a video gives bad tracks, [open an issue](https://github.com/GirinChutia/tracky/issues) with the detector and settings you used.

## License

[MIT](https://github.com/GirinChutia/tracky/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/GirinChutia/tracky/blob/main/LICENSE-APACHE), at your option.
