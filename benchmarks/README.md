# tracky benchmarks

Times one `update()` call per frame on synthetic scenes.

To time the parts of one association step in the Rust core alone, run
`cargo run --release -p tracky-core --example step`.

## Run

From the repository root, with NumPy installed:

```sh
python -m benchmarks list
python -m benchmarks run                                   # every adapter and scene
python -m benchmarks run --adapter greedy-iou --scene steady-100 --repeats 5 --json new.json
python -m benchmarks compare old.json new.json --threshold 0.10
```

`--adapter` and `--scene` can be repeated.

## What is measured

- The time of one `update(dets, timestamp, camera)` call, from `time.perf_counter_ns`.
- Scenes are generated before timing. Each repeat starts a new tracker.
- The first 30 frames of each repeat are warm-up and are not counted (`--warmup`).
- Garbage collection is off while timing.
- Numeric libraries are limited to one thread before NumPy loads.
- Each call gets its own copy of the detections. The copy is not timed.
- Adapters take turns within each repeat, and the one that starts rotates.

## Read the results

`crowded-200` has 200 objects but delivers far fewer detections per frame,
because occlusion hides some and makes others easier to miss.

| Column | Meaning |
|---|---|
| dets | Mean detections per frame in the scene |
| median | Middle time over all timed frames of all repeats |
| p99 | 99th percentile. Flagged when a repeat has fewer than 200 timed frames |
| mean | Average, which outliers pull up |
| spread | (highest - lowest repeat median) / median. High spread means a noisy machine |

The `noop` adapter shows the cost of the harness itself. Times close to it say
little, and its spread is high because of timer resolution. `greedy-iou` is an example that gives the rig work to do. It is not a
tracker to compare against.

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
and scoring are separate steps, because TrackEval needs NumPy below 1.24 and so its
own environment:

```sh
python -m benchmarks.accuracy track MOT17/train results --detector SDP

uv venv --python 3.11 .venv-eval
uv pip install --python .venv-eval "numpy==1.23.5" "scipy==1.10.1"
uv pip install --python .venv-eval --no-deps \
    "git+https://github.com/JonathonLuiten/TrackEval@12c8791b303e0a0b50f753af204249e622d0281a"
.venv-eval/bin/python -m benchmarks.accuracy score MOT17/train results --detector SDP
```

Results are in [`docs/accuracy.md`](../docs/accuracy.md). Do not tune defaults on
MOT17: its licence is non-commercial, and it would no longer be a test.

`benchmarks.camera_accuracy` makes the results with `CameraMotion()` on every frame, for
`botsort`, `bytetrack` and `ocsort`. It reads the MOT17 images, with Pillow (`pip install
pillow`), which tracky does not need:

```sh
python -m benchmarks.camera_accuracy IMAGES/train MOT17/train results --detector SDP
```

`benchmarks.accuracy score` then takes the folders it writes, with `--tracker botsort+camera`
and the others.

`benchmarks.motion_noise` repeats the [choice of the motion
defaults](../docs/motion-noise.md).
`benchmarks.direction_shift` counts the ID switches of `ocsort` with and without the
minimum shift of its direction, on made-up crowds; see
[decision 0003](../docs/decisions/0003-motion-trackers.md#one-departure-from-a-paper).
`benchmarks.appearance` counts the ID switches of `botsort` and `deepocsort` with and without
appearance on made-up crowds with noisy embeddings, and times one update with 512 numbers per
embedding; see [Appearance](../docs/config.md#appearance).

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
