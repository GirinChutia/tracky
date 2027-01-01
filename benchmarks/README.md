# tracky benchmarks

- [Reproduce the README results](#reproduce-the-readme-results): 25 trackers on four datasets
- [Compare on your own data](#multi-package-accuracy--speed-benchmarks-benchmarkscompare)
- [Time tracky on synthetic scenes](#run)

## Reproduce the README results

You need [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs), and macOS or Linux. An NVIDIA
GPU or an Apple silicon Mac makes finding the boxes much faster. We ran everything on an Apple M5
and have not tested Linux or NVIDIA GPUs yet.

From a copy of the repository:

```sh
benchmarks/setup_envs.sh               # once
benchmarks/reproduce.sh DATA mot17     # one dataset, about 20 minutes on an Apple M5
benchmarks/reproduce.sh DATA           # all four, about 5 hours
```

`DATA` is a folder for the videos. You can also name several datasets: `mot17`, `sportsmot`, `mot20`
and `dancetrack`. To save time, `SESSIONS=1 benchmarks/reproduce.sh DATA mot17` times every tracker
once instead of three times.

### What the script does

| Step | Script | Result |
|---|---|---|
| 1. Download | `benchmarks.download` | Videos, labels and detector in `DATA` |
| 2. Detect | `benchmarks.detect` | Boxes in `DATA/<dataset>/detections`, the same for every tracker |
| 3. Track | `benchmarks.compare` | Tracks and times in `benchmarks/results/rerun` |
| 4. Score | `benchmarks.trackeval_scores` | TrackEval's scores |
| 5. Compare | `benchmarks.check_results` | `matches` or `DIFFERS` for each dataset |

Step 3 runs one tracker at a time, because parallel runs would disturb the times. Close other
programs and plug in the computer first. If you stop the script, run it again: it keeps finished
downloads and boxes, and repeats the tracking.
It also redoes any boxes made with other detector settings.

### What it downloads

| Dataset | Part | Source | Disk space |
|---|---|---|---:|
| MOT17 | Second half of 7 training videos | [MOTChallenge](https://motchallenge.net/data/MOT17/) | 0.5 GB |
| SportsMOT | 45 validation videos | [Authors' upload](https://huggingface.co/datasets/MCG-NJU/SportsMOT) | 6 GB |
| MOT20 | Second half of 4 training videos | [MOTChallenge](https://motchallenge.net/data/MOT20/) | 2 GB |
| DanceTrack | 25 validation videos | [Authors' upload](https://huggingface.co/datasets/noahcao/dancetrack) | 4 GB |
| Detectors | One YOLOX-X model for each dataset | [Lekim89/yolox](https://huggingface.co/Lekim89/yolox) | 0.8 GB each |

SportsMOT and DanceTrack need twice their space while the script unpacks them. Everything comes
from the sources in the table; this repository doesn't contain any of it. The datasets are for
non-commercial use, so read their terms first.

### If the result is DIFFERS

A dataset matches if the HOTA of all 25 trackers is within 0.3 points of ours. Boxes vary slightly
between GPUs, so a small difference in one tracker is normal. If a tracker is missing, look in
`benchmarks/results/rerun/s1/<dataset>/report.md` for the reason. A speed difference never makes a dataset fail. It
prints how many times faster tracky is than the fastest other tracker, for your computer and ours.

### Draw the plot

This command does not need videos. It redraws the plot in `docs/benchmark.md` from the published results:

```sh
.bench-envs/tracky/bin/python -m benchmarks.render_figures docs/benchmarks/results.json --out-dir docs/assets
```

## Multi-package accuracy & speed benchmarks (`benchmarks.compare`)

`python -m benchmarks.compare` runs all 11 tracky presets against every installed
competitor package on MOTChallenge data or `SequenceCache` files, scores every tracker
with `tracky.eval.evaluate_sequences`, and writes a Markdown report, a JSON report and
per-tracker MOT result files.

It reports `HOTA`, `DetA`, `AssA`, `MOTA`, `IDF1`, `IDSW`, `FPS` (Hz),
`median ms` per frame and `p99 ms` per frame, plus an Environment & Provenance header
(CPU, OS, Python, NumPy, tracky version and git commit, competitor versions, dataset,
split, `--half-val`, `--mode`, warm-up and timed frame count).

Outputs in `--output-dir` (default `benchmarks/results`):

- `report.md`: Markdown tables you can paste, and the provenance header
- `results.json`: the same data, including per-sequence metrics and timings
- `tracks/<tracker>/<sequence>.txt`: MOTChallenge result files for external TrackEval

### MOT17

```sh
# Box-only, all detected trackers, evaluated on the second half of each train video
python -m benchmarks.compare \
  --dataset mot17 --root /data/MOT17/train --detector SDP \
  --half-val --mode boxes --output-dir benchmarks/results/mot17-sdp

# With camera motion (images are needed; they may live inside --root or in --images-dir)
python -m benchmarks.compare \
  --dataset mot17 --root /data/MOT17/train --detector SDP \
  --half-val --mode camera --output-dir benchmarks/results/mot17-sdp-camera

# Labels and images in separate trees (for example MOT17 labels + MOT17 images)
python -m benchmarks.compare \
  --dataset mot17 --root /data/mot17-labels/train \
  --images-dir /data/mot17-images/MOT17/train --detector SDP \
  --half-val --mode camera --output-dir benchmarks/results/mot17-sdp-camera

# External detections: files named <sequence>.txt (or <MOT17-02>.txt) in --dets-dir
python -m benchmarks.compare \
  --dataset mot17 --root /data/MOT17/train \
  --dets-dir /data/dets/mot17-yolox-x --detector SDP \
  --half-val --output-dir benchmarks/results/mot17-yolox
```

### MOT20

MOT20 sequence folders are named `MOT20-01` and so on, so no `--detector` filter is
needed. The data may be laid out directly under `MOT20/train`.

```sh
python -m benchmarks.compare \
  --dataset mot20 --root /data/MOT20/train \
  --half-val --output-dir benchmarks/results/mot20

# With private detections (one MOT-format file per sequence: MOT20-01.txt, ...)
python -m benchmarks.compare \
  --dataset mot20 --root /data/MOT20/train \
  --dets-dir /data/dets/mot20-yolox \
  --half-val --output-dir benchmarks/results/mot20-yolox
```

### DanceTrack

Use the full `val` split because it has ground truth. The benchmark uses `det/det.txt` if it is present;
otherwise pass external detections with `--dets-dir`.

```sh
python -m benchmarks.compare \
  --dataset dancetrack --root /data/DanceTrack/val \
  --output-dir benchmarks/results/dancetrack

# With YOLOX-style detections: /data/dets/dancetrack/dancetrack0001.txt, ...
python -m benchmarks.compare \
  --dataset dancetrack --root /data/DanceTrack/val \
  --dets-dir /data/dets/dancetrack \
  --output-dir benchmarks/results/dancetrack-yolox
```

### SportsMOT

SportsMOT `val` has `gt/gt.txt` and `img1/`; you supply detections with
`--dets-dir`. `seqinfo.ini` is optional: a missing frame rate defaults to 30, and the
benchmark reads the sequence length from the detection and ground truth files. Images are only needed for
`--mode camera`, `appearance` and `selective`.

```sh
python -m benchmarks.compare \
  --dataset sportsmot --root /data/SportsMOT/val \
  --dets-dir /data/dets/sportsmot-yolox \
  --images-dir /data/SportsMOT/val \
  --output-dir benchmarks/results/sportsmot
```

### SequenceCache files

`--cache` accepts one or more `.npz` files made by `tracky.cache.CacheWriter` or
`SequenceCache.save`, and they must contain ground truth. A cache is the easiest way to
benchmark on stored detections, embeddings or camera motion.

```sh
python -m benchmarks.compare \
  --cache /data/cache/seq1.npz --cache /data/cache/seq2.npz \
  --trackers tracky-tracktrack,tracky-tracky \
  --warmup 30 --output-dir benchmarks/results/cache

# Cache with stored embeddings: appearance/selective need no --reid-model
python -m benchmarks.compare \
  --cache /data/cache/embedded-seq.npz \
  --mode appearance --trackers tracky-tracky \
  --output-dir benchmarks/results/cache-appearance
```

A minimal cache writer looks like:

```python
from tracky.cache import CacheWriter

writer = CacheWriter(fps=30.0, image_size=(1920, 1080))
for frame_index in range(len(frames)):
    writer.append(
        dets,                     # [N, 6] x1, y1, x2, y2, score, class
        timestamp=frame_index / 30.0,
        gt_ids=gt_ids,           # [M]
        gt_boxes=gt_boxes,       # [M, 4] x1, y1, x2, y2
    )
writer.save("seq.npz")
```

### Competitors and `--env`

The benchmark detects installed competitor packages (`boxmot`, `trackers`, `supervision`,
`norfair`, `similari`) and uses only their public Python APIs. If a package lives in another
virtual environment (for example because it needs a different NumPy version), pass
`--env PACKAGE=PYTHON`; the benchmark runs a small subprocess worker in that
interpreter and reads back the tracks and per-frame times.

```sh
# Auto-detect packages installed in this environment
python -m benchmarks.compare \
  --dataset mot17 --root /data/MOT17/train --detector SDP \
  --half-val --output-dir benchmarks/results/mot17-all

# Packages from separate environments, all in one command
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.compare \
  --dataset mot17 --root /data/MOT17/train --detector SDP \
  --env boxmot=/data/venvs/boxmot/bin/python \
  --env trackers=/data/venvs/trackers/bin/python \
  --env norfair=/data/venvs/norfair/bin/python \
  --half-val --output-dir benchmarks/results/mot17-all
```

If no competitor package is installed, the benchmark runs only the 11 tracky presets and
prints a note showing how to install one or add it with `--env`. To run a subset, pass
`--trackers` with a comma-separated list such as
`tracky-tracktrack,tracky-tracky,boxmot-botsort`.

### Modes and trackers

- `--mode boxes` (default): detections only. All 11 tracky presets plus all competitor
  trackers. `tracky-deepocsort` always needs embeddings, so it gets constant
  128-D ones embeddings (its appearance bonus is zero).
- `--mode camera`: `tracky.CameraMotion()` is run once per frame and shared by all
  tracky presets; its time is added to each preset's frame time. Competitors with a
  camera-motion switch get the frame images (`boxmot`: all except `sfsort`;
  `trackers`: `botsort` and `ocsort`; `supervision`, `norfair`, `similari`: none).
  Needs image files, or a cache with camera matrices for tracky.
- `--mode appearance`: full ReID embeddings via `--reid-model model.onnx`, for tracky's
  appearance presets (`botsort`, `deepocsort`, `hybridsort`, `boosttrack`,
  `tracktrack`, `tracky` with `reid=True`). Embedding time is measured once per frame
  and added to each preset that uses embeddings. Needs images unless the cache already
  holds embeddings.
- `--mode selective`: tracky's selective ReID via `--reid-model model.onnx`; embedding
  calls happen inside each tracky tracker's `update`, so their cost is included in its
  frame time. Needs images unless the cache already holds embeddings.

The 11 tracky CLI names are
`tracky-boosttrack`, `tracky-botsort`, `tracky-bytetrack`, `tracky-cbiou`,
`tracky-deepocsort`, `tracky-hybridsort`, `tracky-ocsort`, `tracky-sfsort`,
`tracky-sort`, `tracky-tracktrack` and `tracky-tracky`. Competitor names are
`<package>-<tracker>`, such as `boxmot-botsort`, `trackers-sort`,
`supervision-bytetrack`, `norfair-iou` and `similari-sort`.

### Reproducibility guarantees

- `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `BLIS_NUM_THREADS` and
  `RAYON_NUM_THREADS` are pinned to `1` before NumPy is imported.
- Each frame's image is decoded once per process and excluded from tracker timing.
  Every tracker sees the same detections, frame rate and image size.
- The first `--warmup` frames of each sequence are tracked and scored but excluded from
  timing (default 30). `--half-val` keeps frames `floor(N/2)+1..N` of each sequence,
  where `N` is the sequence length.
- Every tracker is scored with the same `tracky.eval.evaluate_sequences`, using
  TrackEval-compatible MOT pedestrian preprocessing (zero-marked and non-pedestrian GT
  rows are ignored and predictions matched to distractor classes are removed).
- `FPS` is `1e9 / median_ns`; `median ms` and `p99 ms` are over all timed frames across
  all sequences. Per-sequence numbers are in `results.json`.

## Run

`python -m benchmarks run` times one `update()` call per frame on synthetic scenes. To time
the parts of one association step in the Rust core alone, run
`cargo run --release -p tracky-core --example step`.

From the repository root, with NumPy installed:

```sh
python -m benchmarks list
python -m benchmarks run                                   # every adapter and scene
python -m benchmarks run --adapter greedy-iou --scene steady-100 --repeats 5 --json new.json
python -m benchmarks compare old.json new.json --threshold 0.10
```

`--adapter` and `--scene` can be repeated.

## What is measured

- The time of one `update(dets, timestamp, camera)` call, measured with `time.perf_counter_ns`.
- Scenes are generated before timing. Each repeat starts a new tracker.
- The first 30 frames of each repeat are warm-up frames and are excluded from timing (`--warmup`).
- Garbage collection is off while timing.
- Numeric libraries are limited to one thread before NumPy loads.
- Each call gets its own copy of the detections. The copy is not timed.
- Adapters take turns within each repeat, and the starting adapter rotates.

## Read the results

`crowded-200` has 200 objects, though occlusion hides many of them and produces far fewer detections per frame.

| Column | Meaning |
|---|---|
| dets | Mean detections per frame in the scene |
| median | Median time over all timed frames of all repeats |
| p99 | 99th percentile. Flagged when a repeat has fewer than 200 timed frames |
| mean | Average, which outliers pull up |
| spread | `(highest - lowest repeat median) / median`. High spread indicates a noisy machine |

The `noop` adapter shows the cost of the harness itself. Times close to it say
little, and its spread is high because of timer resolution. `greedy-iou` exercises the
harness with real matching work and is not a baseline for tracker comparisons.

The `tracky-...` adapters are tracky's presets at their default
settings, fed with each frame's timestamp. Only `tracky-botsort` takes the camera
matrix of each frame; the others ignore it.

`compare` marks a case `slower` only if all of these are true:

1. The new median is more than the threshold above the old one.
2. Every new repeat median is above every old repeat median.
3. The difference is more than 500 ns.

A case over the threshold whose repeat medians overlap is `within noise`.

On a busy machine, two runs of the same code can still differ by more than the
repeats within each run, and give a false `slower`. Confirm a slowdown by
rerunning both versions on a quiet machine.

Each file records the 1-minute load average per CPU at the start and end of the
run. Above 0.5, `run` prints a warning and `compare` adds a note. Neither blocks
the comparison.

| Exit code | Meaning |
|---|---|
| 0 | No slowdown |
| 1 | At least one case is slower |
| 2 | Not comparable: scenes, harness version, machine type, thread settings or warm-up differ |

## Accuracy

`benchmarks.accuracy` scores the presets on a dataset in MOTChallenge format. Tracking
and scoring are separate steps, because TrackEval needs NumPy below 1.24 and so needs its
own environment:

```sh
python -m benchmarks.accuracy track MOT17/train results --detector SDP

uv venv --python 3.11 .venv-eval
uv pip install --python .venv-eval "numpy==1.23.5" "scipy==1.10.1"
uv pip install --python .venv-eval --no-deps \
    "git+https://github.com/JonathonLuiten/TrackEval@12c8791b303e0a0b50f753af204249e622d0281a"
.venv-eval/bin/python -m benchmarks.accuracy score MOT17/train results --detector SDP
```

Results from the earlier MOT17 public-detection and camera-motion study are in
[`docs/accuracy.md`](../docs/accuracy.md); the current four-dataset YOLOX-X benchmark is in
[`docs/benchmark.md`](../docs/benchmark.md). MOT17 is licensed for non-commercial use, so do not
commit or ship its data. Because `tracky`'s current default settings were evaluated using the four
public datasets (as disclosed in `docs/benchmark.md`), confirming generalization requires separate
holdout videos.

`benchmarks.camera_accuracy` tracks `botsort`, `bytetrack`, `ocsort` and `tracky` with
`CameraMotion()` on every frame. It reads the MOT17 images, with Pillow (`pip install
pillow`), which tracky does not need:

```sh
python -m benchmarks.camera_accuracy IMAGES/train MOT17/train results --detector SDP
```

To score the folders it writes, run `benchmarks.accuracy score` with `--tracker botsort+camera`
and the others.

`benchmarks.motion_noise` repeats the [choice of the motion
defaults](../docs/motion-noise.md).
`benchmarks.direction_shift` counts the ID switches of `ocsort` with and without the
minimum shift of its direction, on made-up crowds; see
[decision 0003](../docs/decisions/0003-motion-trackers.md#one-departure-from-a-paper).
`benchmarks.appearance` counts the ID switches of `botsort` and `deepocsort` with and without
appearance on made-up crowds with noisy embeddings, and times one update with 512 numbers per
embedding; see [Match by appearance](../docs/reid.md#how-much-it-helps).

## Plug in a tracker

Write a class with `name`, `version` and `create(scene_config)`, and register it.

```python
from benchmarks.adapters import REGISTRY


class MyAdapter:
    name = "mine"
    version = "0.1"

    def create(self, scene_config):
        import my_tracker

        tracker = my_tracker.Tracker()
        return lambda dets, timestamp, camera: tracker.update(
            dets, timestamp=timestamp, camera=camera
        )


REGISTRY.register(MyAdapter(), requires=("my_tracker",))
```

Put it in `adapters.py`, or in its own module and pass `--plugin that.module`.
`dets` is a float32 `[N, 6]` array: `x1, y1, x2, y2, score, class_id`. Convert it
inside the returned function, so that conversion time is counted. If a required
module is missing, the adapter is reported as unavailable.
`camera` is a read-only float32 `[2, 3]` matrix from the previous frame to this
one, or None.

## Fair comparisons

- Run both sides on the same machine, plugged in, with little else running.
- Compare files from the same harness version. Each file stores a hash of its scenes.
- Pin tracker, Python and NumPy versions. `compare` notes version differences.
- Give every tracker the same detections, thresholds that mean the same thing, and
  one thread. A tracker with its own thread pool needs its adapter to limit it.
- Speed alone is not enough: a tracker that does less work is faster. Report
  accuracy next to speed.
- Repeat medians only measure noise within one run. If a result matters, run both
  sides again, alternating old and new.

Result files hold no host name, user name or paths.
