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

All 11 supported presets at default settings (boxes only, no camera motion or appearance), alongside the highest-HOTA external tracker on each dataset. HOTA is higher-is-better; µs is median time per frame on one Apple M5 thread (lower is better).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Preset</th>
      <th rowspan="2" align="left">ReID</th>
      <th colspan="2" align="center">MOT17 ablation</th>
      <th colspan="2" align="center">SportsMOT val</th>
      <th colspan="2" align="center">MOT20 ablation</th>
      <th colspan="2" align="center">DanceTrack val</th>
    </tr>
    <tr>
      <th align="right">HOTA ↑</th>
      <th align="right">µs ↓</th>
      <th align="right">HOTA ↑</th>
      <th align="right">µs ↓</th>
      <th align="right">HOTA ↑</th>
      <th align="right">µs ↓</th>
      <th align="right">HOTA ↑</th>
      <th align="right">µs ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#tracky"><code>tracky</code></a></td>
      <td>Optional</td>
      <td align="right"><strong>68.20</strong></td>
      <td align="right">2.9</td>
      <td align="right">79.37</td>
      <td align="right">2.6</td>
      <td align="right">73.81</td>
      <td align="right">19.0</td>
      <td align="right"><strong>61.50</strong></td>
      <td align="right">2.1</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#hybridsort"><code>hybridsort</code></a></td>
      <td>Optional</td>
      <td align="right">67.14</td>
      <td align="right">3.1</td>
      <td align="right">78.27</td>
      <td align="right">2.8</td>
      <td align="right">73.57</td>
      <td align="right">21.8</td>
      <td align="right">60.27</td>
      <td align="right">2.2</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#tracktrack"><code>tracktrack</code></a></td>
      <td>Optional</td>
      <td align="right">67.28</td>
      <td align="right">2.5</td>
      <td align="right">76.15</td>
      <td align="right">2.2</td>
      <td align="right">72.78</td>
      <td align="right">16.9</td>
      <td align="right">60.50</td>
      <td align="right">1.9</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#cbiou"><code>cbiou</code></a></td>
      <td>No</td>
      <td align="right">67.60</td>
      <td align="right">2.4</td>
      <td align="right">79.38</td>
      <td align="right">2.2</td>
      <td align="right">72.25</td>
      <td align="right">19.3</td>
      <td align="right">55.55</td>
      <td align="right">1.8</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#botsort"><code>botsort</code></a></td>
      <td>Optional</td>
      <td align="right">67.73</td>
      <td align="right">2.4</td>
      <td align="right">75.48</td>
      <td align="right">2.2</td>
      <td align="right">73.46</td>
      <td align="right">17.2</td>
      <td align="right">57.33</td>
      <td align="right">1.9</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sort-and-bytetrack"><code>bytetrack</code></a></td>
      <td>No</td>
      <td align="right">67.22</td>
      <td align="right">2.5</td>
      <td align="right">75.46</td>
      <td align="right">2.2</td>
      <td align="right">73.54</td>
      <td align="right">16.2</td>
      <td align="right">57.34</td>
      <td align="right">1.8</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#ocsort"><code>ocsort</code></a></td>
      <td>No</td>
      <td align="right">66.57</td>
      <td align="right">2.7</td>
      <td align="right">76.95</td>
      <td align="right">2.6</td>
      <td align="right">72.25</td>
      <td align="right">18.5</td>
      <td align="right">57.52</td>
      <td align="right">2.1</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#deepocsort"><code>deepocsort</code></a></td>
      <td>Required</td>
      <td align="right">66.57</td>
      <td align="right">7.3</td>
      <td align="right">76.95</td>
      <td align="right">6.2</td>
      <td align="right">72.25</td>
      <td align="right">213.2</td>
      <td align="right">57.52</td>
      <td align="right">4.7</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#boosttrack"><code>boosttrack</code></a></td>
      <td>Optional</td>
      <td align="right">66.27</td>
      <td align="right">2.9</td>
      <td align="right">74.77</td>
      <td align="right">2.5</td>
      <td align="right">71.90</td>
      <td align="right">23.7</td>
      <td align="right">54.33</td>
      <td align="right">2.2</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sfsort"><code>sfsort</code></a></td>
      <td>No</td>
      <td align="right">65.67</td>
      <td align="right">2.2</td>
      <td align="right">75.57</td>
      <td align="right">2.3</td>
      <td align="right">29.55</td>
      <td align="right">7.5</td>
      <td align="right">55.55</td>
      <td align="right">1.9</td>
    </tr>
    <tr>
      <td><a href="https://github.com/GirinChutia/tracky/blob/main/docs/presets.md#sort-and-bytetrack"><code>sort</code></a></td>
      <td>No</td>
      <td align="right">61.95</td>
      <td align="right">2.2</td>
      <td align="right">71.47</td>
      <td align="right">2.2</td>
      <td align="right">67.86</td>
      <td align="right">14.7</td>
      <td align="right">49.24</td>
      <td align="right">1.8</td>
    </tr>
    <tr>
      <td><em>Best external</em></td>
      <td>Off</td>
      <td align="right">68.05</td>
      <td align="right">765.7</td>
      <td align="right"><strong>82.63</strong></td>
      <td align="right">820.1</td>
      <td align="right"><strong>74.03</strong></td>
      <td align="right">2,622.2</td>
      <td align="right">59.62</td>
      <td align="right">695.6</td>
    </tr>
  </tbody>
</table>

All 11 presets support moving cameras (`camera=`) and oriented bounding boxes (`geometry="oriented"`). In this box-only run, `deepocsort` received constant embeddings so appearance had no effect. The *Best external* row shows the highest-HOTA tracker from other packages on each dataset: BoxMOT OccluBoost (MOT17), BoxMOT HybridSORT (SportsMOT and DanceTrack), and BoxMOT BoT-SORT (MOT20).

We evaluated 25 trackers (11 tracky presets and 14 trackers from BoxMOT, Roboflow trackers, and supervision) on the same YOLOX-X boxes, scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval). Times cover tracker execution only, without the detector, on one thread of an Apple M5. We chose tracky's default settings using these same four datasets, so scores on unseen videos can be lower.

The `"tracky"` preset has the highest HOTA on MOT17 and DanceTrack, running 138x to 334x faster than the highest-HOTA external tracker across the four datasets, and 43x to 55x faster than the fastest one. On SportsMOT, BoxMOT's HybridSORT scores 3.3 points higher, and on MOT20, BoxMOT's BoT-SORT and OccluBoost score higher. On MOT17, the 95% paired-bootstrap interval of the difference includes 0. With `camera=`, `tracky` scores 80.72 on SportsMOT. The [detailed benchmark results](https://github.com/GirinChutia/tracky/blob/main/docs/benchmark.md) report all 25 trackers, IDF1, ID switches, p99 latency, bootstrap intervals, the method, and its limits.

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
