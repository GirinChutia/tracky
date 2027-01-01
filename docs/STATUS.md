# Status

<!-- BENCH-XREF: YOLOX-X and CameraMotion headline numbers synced with README.md and docs/accuracy.md -->

Work paused on 2026-12-30. This page lists what is done, what we learned and what is next. The full roadmap is in
[`PLAN.md`](PLAN.md), the reasons for each design in [`decisions/`](decisions/).

**Priorities:** 1. build the package, 2. research and add new techniques.

**Summary:** tracky has eleven trackers for upright and rotated boxes, camera motion,
appearance matching and looks-only re-identification, all on one Rust engine. It also has tools:
HOTA, CLEAR MOT and IDF1 evaluation, a sequence cache, a config tuner and a debug trace. On
shared YOLOX-X detections without camera motion, the `tracky` preset has the highest HOTA among 25
trackers (11 tracky presets and 14 from three other packages) on MOT17 (66.16), SportsMOT
(80.93), MOT20 (71.54) and DanceTrack (56.45). The leads are small. The settings were
chosen on the same datasets. Nothing is published on PyPI yet.

## Done

### Trackers

All are configs of the same engine, so their parts can be mixed.

| Preset | Based on | Notes |
|---|---|---|
| `sort` | SORT, 2016 | removes a track at its first miss, as in the paper |
| `bytetrack` | ByteTrack, 2022 | |
| `ocsort` | OC-SORT, 2023 | the paper's direction rule is toned down, see "Learned" |
| `cbiou` | C-BIoU, 2023 | |
| `sfsort` | SFSORT, 2024 | needs `image_size` |
| `botsort` | BoT-SORT, 2022 | appearance is optional |
| `deepocsort` | Deep OC-SORT, 2023 | needs embeddings |
| `tracky` | our own | 5 HMIoU stages, including rescue and camera-gated re-entry, with NSA noise ([decision 0010](decisions/0010-tracky-preset-v2.md)); optional appearance and `reid=True` |
| `hybridsort` | Hybrid-SORT, 2024 | weak detections and height overlap; appearance is optional |
| `boosttrack` | BoostTrack++, 2024 | shape and Kalman motion cues; appearance is optional |
| `tracktrack` | TrackTrack, 2025 | confirmed-first stages; suppresses new tracks overlapping live ones |

### Package

- [x] Rust core and engine, Python API with type hints; NumPy is the only required dependency
- [x] Configs that are checked strictly, saved as TOML or JSON, and explained by `explain()`
- [x] Per-class overrides (`ClassOverride`, `Config.per_class`) and class groups
      (`Config.class_groups`); config schema 4 still loads schema 3, schema 2 and schema 1 files
- [x] Oriented boxes: `Config.geometry="oriented"`, `[N, 7]` input and `[M, 5]` output,
      oriented IoU with AABB pre-gating, angle filtering and 90°/180° alignment, on all
      eleven presets, see [decision 0008](decisions/0008-oriented-boxes.md)
- [x] Custom similarity blocks: `tracky.Custom(fn)` in Python and the `CustomFactor` trait in
      Rust, called once per stage with all candidate pairs
- [x] Live `Tracker.reconfigure()` with atomic validation, keeping existing tracks
- [x] `tracky.calibrate(sample)` suggests score levels from detector scores with Otsu's method
- [x] Bit-identical tracker state: `to_state()` / `from_state()` and `save_state()` / `load_state()`
- [x] `StreamPool` for many camera streams, with per-stream FIFO order and deterministic output,
      in Rust and Python
- [x] Time in seconds, so dropped frames and changing frame rates are handled
- [x] Camera motion: `update(..., camera=)` with any matrix, and `CameraMotion`, which measures it without OpenCV
- [x] Appearance: `update(..., embeddings=)`, a memory per track, two matching rules
- [x] Appearance-only re-identification: `Appearance()` similarity and `tracky(reid=True)`,
      see [decision 0007](decisions/0007-appearance-only-reid.md)
- [x] Selective ReID: `Tracker.update(..., image=, embedder=)` and `StreamPool` call the
      embedder only for ambiguous or stale strong detections, with `AppearanceMemory.refresh_s`,
      `Stats.embedder_calls` and `Stats.embedded_boxes`; see
      [decision 0009](decisions/0009-selective-reid.md)
- [x] `tracky.reid`: image crops, and `OnnxEmbedder` for your own ONNX model (`tracky[onnx]`); no weights included
- [x] Guides: quickstart, configuration, accuracy, motion noise, appearance models, [tools](tools.md)
- [x] Release workflow for PyPI, prepared but never run
- [x] Joint review of appearance, the image tools and the `tracky` preset; all its fixes are done
- [x] Written from papers only, MIT or Apache-2.0, with sources in [`PROVENANCE.md`](../PROVENANCE.md)

### Tools

All five are documented in [docs/tools.md](tools.md).

- [x] `tracky.eval`: pure-Rust `f64` HOTA (19 alphas), CLEAR MOT and IDF1 for axis-aligned and
      oriented boxes, multi-sequence aggregation and MOTChallenge CSV files; matches TrackEval to
      `4.44e-16` maximum absolute difference (`< 1e-6` gate)
- [x] `tracky.cache`: pickle-free `.npz` `SequenceCache` / `CacheWriter` for detections,
      timestamps, camera matrices, embeddings and ground truth, with `replay(tracker)` and
      `ground_truth()`
- [x] `tracky.tune`: accuracy-vs-speed search over any `Config` field with `Choice`, `FloatRange`,
      `IntRange`, `apply_overrides`, a Pareto frontier and an optional `max_ms_per_frame` budget;
      saves the best result as an ordinary `Config`
- [x] `tracky.debug`: `trace` with match, miss, recovery, removal and CLEAR-matched ID-switch
      events, root-cause reasons, `summary()`, `switches_by_reason()`, `to_dict()` and `to_json()`
- [x] `tracky.export`: `TrackWriter` exports CSV, MOT and COCO files, with temporary-file safety,
      rotated boxes in CSV and COCO, and float32-exact numbers; the command line adds `--export`

### How it is tested

- A slow, plain Python version of the tracker, written from the design, has to agree with the Rust engine on random videos.
- We also plant mistakes in new features to check that the tests catch them.
- There are fuzz tests, a 100,000-frame endurance test and a check that no frame allocates memory after warm-up.
- Every larger change is reviewed separately. The reviews found real bugs each time.

### Joint review fixes

The joint review found no crash, no wrong matching that matters, and no slowdown. All its fixes are done.

- [x] **`tracky` with appearance:** fading no longer turns the appearance floor off for lost tracks.
      The floor's `min_iou` compares the overlap before fading. Fixed in the engine (`Matcher::run`
      in `stage.rs`), with tests
- [x] **Wrong or outdated sentences:** fixed in `CHANGELOG.md`, `README.md`, `docs/config.md`,
      `docs/quickstart.md`, `docs/accuracy.md`, `docs/reid.md` and decision 0006
- [x] **Missing tests:** memory slots of removed tracks are given back; errors about embeddings
      name the input row; a changed `fade_to` is refused when `fade_s=0`
- [x] **Rare differences between the engine and the Python reference:** an overlap of about a
      hundredth of a pixel with `BBSI`, and similarities too small for float32
- [x] `tracky(fade_s=0, fade_to=0.2)` is an error, because `fade_to` does nothing there

## Results

### Speed

Median time of one update on an Apple M5, one thread, at default settings, on battery; plugged-in and Linux measurements are still to be repeated.

| | tracky | Fastest other package |
|---|---:|---:|
| 30 boxes | 0.003 to 0.004 ms | 0.19 ms |
| 100 boxes | 0.007 to 0.010 ms | 0.43 ms |
| 500 boxes | 0.048 to 0.067 ms | 2.7 ms |
| Any preset with `CameraMotion`, MOT17 full HD | **0.73 to 0.75 ms** | 0.80 to 0.84 ms (BoxMOT BoT-SORT) |

- On MOT17-train, every one of the 11 presets with `CameraMotion` totals 0.73 to 0.75
  ms/frame (median, SDP and FRCNN), faster than `boxmot-botsort` at 0.80 to 0.84 ms/frame. The
  camera estimate takes about 0.73 ms/frame at 1920 x 1080, now about 99% of tracky's
  per-frame camera time; the tracker update itself is still about 0.003 ms.
- Without camera motion, tracky presets run at 0.0020 to 0.0078 ms/frame, about 50 to 600
  times faster than the fastest other package (`boxmot-sfsort`, 0.1336 ms/frame).
- BoxMOT has an optional C++ version that we could not build, so it is not included.
- `botsort` with appearance (512 numbers per person): 0.04 ms for 100 people, 0.19 ms for 500, without the model. `deepocsort`: 0.4 and 8.3 ms.
- 50 crops from a full HD frame: about 3 to 5 ms. The target was 1.5 ms.
- The full benchmarks, exact package versions and conditions are in [`accuracy.md`](accuracy.md).

### Accuracy

MOT17 training videos with the detections that come with them, every tracker at default settings with camera
motion on and no appearance. These are the ten best of the 20 trackers we ran, by HOTA with SDP. These scores are not comparable with published ones.

| Tracker | HOTA, SDP | ID switches, SDP | HOTA, FRCNN | ID switches, FRCNN |
|---|---:|---:|---:|---:|
| BoxMOT OccluBoost | 56.6 | 590 | 49.5 | 467 |
| BoxMOT BoT-SORT | 56.1 | 581 | 49.3 | 409 |
| **tracky `hybridsort`** | 55.6 | 961 | 49.2 | 580 |
| **tracky `ocsort`** | 55.4 | 1,091 | 48.6 | 612 |
| **tracky `tracky`** | 55.3 | 764 | 48.6 | 547 |
| **tracky `tracktrack`** | 55.3 | 585 | 48.7 | 453 |
| **tracky `botsort`** | 55.1 | 989 | 49.3 | 602 |
| **tracky `deepocsort`** | 55.1 | 1,079 | 48.5 | 616 |
| **tracky `bytetrack`** | 54.9 | 1,128 | 49.3 | 629 |
| BoxMOT ByteTrack | 54.8 | 633 | 47.5 | 440 |

All four full MOT17 public-detection tables are in [`accuracy.md`](accuracy.md), along with the
[benchmark on four datasets](benchmark.md) that
[`benchmarks/reproduce.sh`](../benchmarks/reproduce.sh) repeats. The settings were chosen on these
datasets, so confirmation on unseen videos is still needed.

## Learned

### About tracking

1. **Camera motion matters most.** On videos from moving cameras it did more than any matching rule: HOTA of `botsort` rose by 1.4 (SDP) and 1.2 (FRCNN), and ID switches fell by 22% and 36%.
2. **Why IDs switch.** In about half of the cases with SDP detections, and a third with FRCNN, another track, often one that has lost its own person, takes the detection of someone who is still being tracked. In about a quarter to a third, a track jumps to a neighbor or to a partial box.
3. **Trusting lost tracks less over time helps,** if the detector rarely misses people. With a detector that misses many it can hurt, because the tracker cannot tell "missed for a moment" from "gone".
4. **A paper's rule can fail when read literally.** OC-SORT's direction rule multiplied ID switches for people who stand or walk slowly: over three frames their direction is mostly detector noise.
5. **Ideas that did not work:** matching tracks that are still followed before lost ones, letting the speed of lost tracks fade, a higher minimum overlap, and no new track on top of another.
6. **Appearance as in these papers does not find people again.** It only helps to choose between boxes that already overlap a track. Finding a lost person by looks alone needs a separate stage with no spatial gate: `Appearance()` and `tracky(reid=True)`.
7. **A low ID-switch count can come from reporting less.** A tracker that reports people later, or leaves out hard ones, switches less.

### About testing

1. **Check improvements carefully.** The first test of the ID-switch fix looked better than it was: our loader dropped most of the MEVA boxes. One of the three fixes turned out not to help at all.
2. **Fix the pass rule before seeing results,** and confirm once on data nobody has looked at.
3. **Keep test data apart.** We chose the settings of the presets that come from papers on MEVA and made-up scenes, and used MOT17 only as a test. The current `tracky` preset is an exception: we chose its settings on the benchmark datasets, so its results need confirming on other videos.
4. **Turn on the same features for every tracker.** We looked best until the other packages had their camera compensation on too.
5. **Check that each test can fail.** Planting mistakes found several that could not.
6. **Our simulated detectors were too easy.** None missed about half the people, and that is the case where the preset failed.

## Known limits

- The S2 `tracky` preset defaults were chosen after diagnosing errors on MOT17, MOT20, DanceTrack,
  and SportsMOT validation splits; unseen test-split confirmation is still pending.
- `CameraMotion` can mistake a moving object for the camera if the background is completely blank.
- Re-identification (`reid=True`) is bounded by `max_unseen_s` / `edge_unseen_s` and usable
  prediction bounds; its 0.75 cosine threshold has not been tuned across diverse ReID models.
- Speed has only been measured on an Apple M5 (Linux `x86_64` and GPU pipeline numbers pending).

## To do next

1. [x] Finish the fixes from the joint review
2. [x] Find lost people again by their looks alone, even in another place, as an option of `tracky`
3. [x] Make `CameraMotion` faster; the goal is to beat 1.0 ms at full HD
4. [x] Test appearance on MOT17 with a real model whose license allows it (`osnet_x0_25.onnx`, MIT)
5. [x] Presets `hybridsort`, `boosttrack`, `tracktrack`
6. [ ] Repeat the speed comparison on Linux (done plugged in on the M5)
7. [x] Put the reproducible multi-package benchmark pipeline (`benchmarks/compare.py`) into the repository, so that others can repeat every benchmark (fading experiment still separate)
8. [x] Benchmark on MOT17, SportsMOT, MOT20 and DanceTrack with YOLOX-X detections (still to do: unseen videos, other kinds of objects)
9. [ ] **Fix the detector input, then rerun the whole benchmark.** Do this before making the
   repository public. It affects every package, because all of them read the same saved boxes.
   - `benchmarks/detect.py` does not apply the ImageNet mean and standard deviation. On 23 to 77
     labelled frames per dataset, adding them raised detection AP50 on all four: MOT17 88.19 to
     89.54, MOT20 93.77 to 94.95, SportsMOT 99.47 to 99.93, DanceTrack 94.24 to 96.35.
   - `benchmarks/yolox.py` uses a batch normalization `eps` of 1e-5. The official value is
     believed to be 1e-3; confirm it first, because the test results were mixed.
   - Score MOT20 with TrackEval's MOT20 rules (`BENCHMARK`, and class 6 as a distractor in
     `benchmarks/compare.py`). In a test the top 12 trackers rose by 0.02 to 0.04 HOTA.
   - Then regenerate the boxes, rerun all packages on all four datasets on an idle Mac on mains
     power, and update the README, `docs/benchmark.md`, `docs/accuracy.md` and this page,
     whatever the ranking turns out to be.
10. [ ] Smaller benchmark script fixes: retry a download that drops partway; reject an oversized
    partial file and add checksums for the video archives; do not treat a failed
    `setup_envs.sh` as finished; handle a tracker missing from one session in `publish.py`; read
    `seqlength` in `compare.py`; handle equal times in `frontier()`; publish whether the checkout
    had uncommitted changes; test the detector, download and scoring scripts.

11. [ ] Publish 0.1 on PyPI and make the repository public, after the benchmark rerun (item 9)
12. [x] Detector adapters: `tracker.update_from(result)` for Ultralytics, supervision, torchvision
    and Hugging Face results, without new required dependencies
13. [x] `tracky.draw` (boxes, labels, trails) and a command line such as
    `tracky run video.mp4 --model yolo26n.pt --save out.mp4`, with `--tracker` taking a
    preset name or a `.toml` or `.json` config file, as an optional install
14. [ ] Line counting, zones, time in a zone, and speed from a calibrated view
15. [ ] Clean up finished videos: fill gaps and smooth tracks. Report it apart from live scores
16. [ ] Carry keypoints and masks along with each track
17. [x] Export to CSV, MOT and COCO formats
18. [ ] Presets by use case (traffic, sports, drone), each tested on real data first
19. [ ] GStreamer element in Python for 1.24 and newer, as an optional extra. A prototype gave the same
    IDs as calling tracky directly on one MOT17 video. A Rust plugin only if people ask for it

### Benchmark & publication protocol (agreed)

Follow the same evaluation protocol as peer-reviewed MOT papers (ByteTrack, OC-SORT, BoT-SORT, Hybrid-SORT, BoostTrack++, TrackTrack), BoxMOT, and Roboflow `trackers`:

- **Datasets and splits:** MOT17 (`ablation`), MOT20 (`ablation`), DanceTrack (`val`, 25 sequences), SportsMOT (`val`, 45 sequences).
- **Columns:** `HOTA` (primary), `DetA`, `AssA`, `MOTA`, `IDF1`, `IDSW`, plus **both** paper-style `FPS` (Hz) and engineering-grade **median + p99 `ms/frame`** (stating hardware, thread count, and per-stage breakdown: detector / `CameraMotion` / ReID / tracker).
- **Fairness & reproducibility:** Strictly online (any offline interpolation reported separately); bit-identical precomputed detections and embeddings shared across all packages via `tracky.cache`; separate **default** and **`tracky.tune`-tuned** tables; single CLI (`benchmarks/compare.py`) anyone can rerun.

### Deferred: Google Colab / GPU run (do later when compute units are free)

- Spin up a dedicated Colab GPU session (`T4` or `L4`, separate from any other running session) to:
  1. Generate standard **YOLOX-X** private detections and `osnet_x0_25` ReID embeddings on MOT20, DanceTrack `val`, and SportsMOT `val`, saved as compact `tracky.cache` `.npz` files.
  2. Measure end-to-end GPU pipeline FPS (`YOLOX-X` + `CameraMotion` + `OnnxEmbedder` / Selective ReID + `tracky`) against BoxMOT and Roboflow `trackers`.
  3. Capture a **Linux `x86_64`** CPU baseline (3-run median, explicitly labelled as a shared Xeon VM so p99 jitter is documented honestly).

## Planned

**Research, when the package work allows it:**
- Learn how often the detector misses objects, and fade trust in lost tracks accordingly
- One probability instead of several hand-set limits: is the track still there, and how likely is this overlap?
- Trust a detection less when two tracks could have taken it
- One setting for all frame rates, tested from 5 to 60 frames per second

An arXiv paper is possible later. It needs tests on MOT20, DanceTrack and SportsMOT with the detections that
others use, and a closer look at related work. Fading trust alone is too small a step.

## Decisions for the owner

- [ ] Official trademark search for "tracky"
- [ ] When to publish 0.1 on PyPI and make the repository public. Until then the name is not reserved
- [ ] An appearance model and its license, for testing
- [ ] A Linux machine for speed tests, if there is one
