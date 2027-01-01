# Tools

tracky ships five tools around the tracker, plus drawing and a command line:

| Module | What it does |
|---|---|
| `tracky.eval` | HOTA, CLEAR MOT and IDF1 scores |
| `tracky.cache` | Saves a sequence and replays it through any tracker |
| `tracky.export` | Writes tracks to CSV, MOT or COCO files |
| `tracky.tune` | Searches for config values that balance accuracy and speed |
| `tracky.debug` | Traces every match, miss, removal and ID switch |
| `tracky.draw` | Draws boxes, labels and trails on frames |
| `tracky` command | Tracks and draws or exports a video with Ultralytics |

The Python examples run in order, as one program.

```python
import json
from pathlib import Path

import numpy as np
import tracky
from tracky.cache import CacheWriter, load_cache
from tracky.debug import trace
from tracky.export import TrackWriter
from tracky.tune import FloatRange, IntRange, apply_overrides, tune
```

## Evaluating: `tracky.eval`

`tracky.eval.evaluate(gt, pred)` scores one sequence. `gt` and `pred` hold one
`(ids, boxes)` pair per frame; a `pred` frame may also be a `Tracks` object returned by
`Tracker.update()`. Axis-aligned boxes are `[N, 4]` (`x1, y1, x2, y2`) and
oriented boxes are `[N, 5]` (`cx, cy, w, h, angle`), selected with
`geometry="oriented"`. `iou_threshold` (default `0.5`) is the minimum IoU for
CLEAR MOT and IDF1 matches. HOTA always uses its own 19 thresholds,
`0.05, 0.10, ..., 0.95`.

```python
# 12 frames of one object moving right, a two-frame gap, and one false positive.
gt = []
dets = []
for f in range(12):
    box = [60.0 + 4.0 * f, 100.0, 100.0 + 4.0 * f, 180.0]
    gt.append((np.array([1], dtype=np.int64), np.array([box], dtype=np.float32)))
    rows = []
    if f not in (5, 6):
        rows.append([*box, 0.9, 0])
        if f == 9:
            rows.append([500.0, 400.0, 540.0, 480.0, 0.8, 0])
    dets.append(np.array(rows, dtype=np.float32).reshape(-1, 6))

tracker = tracky.Tracker("bytetrack", fps=30)
pred = [tracker.update(frame) for frame in dets]
result = tracky.eval.evaluate(gt, pred)
print(round(result.hota, 4), round(result.mota, 4), round(result.idf1, 4))
print(result.tp, result.fp, result.fn, result.idsw)
```

```text
0.7876 0.75 0.8696
10 1 2 0
```

`EvalResult` has these fields:

| Group | Fields |
|---|---|
| HOTA | `hota`, `deta`, `assa`, `loca` |
| CLEAR MOT | `mota`, `motp`, `idsw`, `fp`, `fn`, `tp`, `frag`, `mt`, `pt`, `ml` |
| ID | `idf1`, `idp`, `idr` |
| Counts | `gt_dets`, `pred_dets`, `gt_ids`, `pred_ids` |

`evaluate_sequences` combines several sequences as TrackEval's combined summary
does: it sums the counts and weights HOTA association and localization by
each sequence's HOTA true positives.

```python
combined = tracky.eval.evaluate_sequences([(gt, pred), (gt, pred)])
print(combined.tp, combined.gt_dets)
```

```text
20 24
```

`evaluate_mot(gt_path, pred_path)` reads MOTChallenge text files directly.
Each row is `frame,id,x,y,w,h,conf,...`, with 1-based frames and `[x, y, w, h]`
boxes. For ground truth in the 8-column MOT format, it applies TrackEval's pedestrian
preprocessing: it ignores zero-marked and non-pedestrian rows and removes
tracker boxes matched to distractor classes.

```python
Path("gt.txt").write_text(
    "1,1,60,100,40,80,1,1,1\n2,1,64,100,40,80,1,1,1\n", encoding="utf-8"
)
Path("pred.txt").write_text(
    "1,1,60,100,40,80,0.9,-1,-1\n2,1,64,100,40,80,0.9,-1,-1\n", encoding="utf-8"
)
from_files = tracky.eval.evaluate_mot("gt.txt", "pred.txt")
print(from_files.hota)
```

```text
1.0
```

`tracky.evaluate` is an alias for `tracky.eval.evaluate`.

## Caching: `tracky.cache`

`CacheWriter` collects frames, and `writer.save(path)` writes them to one NumPy
`.npz` file and returns a `SequenceCache`. `load_cache(path)` reads it back.
The file holds plain numeric arrays and strict JSON metadata. `load_cache`
always reads it with `allow_pickle=False` and checks every array, shape and offset.

```python
writer = CacheWriter(fps=30, image_size=(640, 480), metadata={"video": "clip"})
for frame_index, det in enumerate(dets):
    gt_ids, gt_boxes = gt[frame_index]
    writer.append(det, gt_ids=gt_ids, gt_boxes=gt_boxes)
cache = writer.save("clip.npz")
loaded = load_cache("clip.npz")
print(len(loaded), loaded.fps, loaded.has_gt, loaded.metadata)
replayed = loaded.replay(tracky.Tracker("bytetrack", fps=30))
print(len(replayed), len(loaded[5].detections))
```

```text
12 30.0 True {'video': 'clip'}
12 0
```

- On a `CacheWriter(geometry=..., fps=..., image_size=..., metadata=...)`, call
  `append(detections, timestamp=..., camera=..., embeddings=..., gt_ids=...,
  gt_boxes=...)` once for each frame.
- Supply timestamps, embeddings and ground truth for every frame of a sequence
  or for none (an empty frame may omit embeddings). A camera matrix is optional
  for each frame.
- `loaded[i]`, or a loop over `loaded`, gives a `CachedFrame` with `detections`,
  `timestamp`, `camera`, `embeddings`, `gt_ids` and `gt_boxes`.
- `loaded.replay(tracker)` calls `tracker.update` for every frame, passing
  timestamps, camera matrices and embeddings when present.
  `loaded.ground_truth()` returns `(ids, boxes)` pairs ready for
  `tracky.eval.evaluate`.
- `save_cache(cache, path)` does the same as `cache.save(path)`, and
  `SequenceCache.load(path)` the same as `load_cache(path)`. Saving with
  `compressed=True` uses `np.savez_compressed`.

## Exporting: `tracky.export`

`TrackWriter(path, *, format=None, names=None, image_size=None, video=None,
overwrite=False)` writes one frame per `append(tracks, time=...)` call, in order,
including frames with no tracks. The first frame is number 1 in all three
formats. Every track the tracker returned is written, including tentative and
lost tracks. `names` maps class IDs to names, or lists the names in order from class ID 0.
`time` is in seconds. Pass it on every frame or on none; the values must be
finite and increasing.

`format` is `"csv"`, `"mot"` or `"coco"`; `None` picks it from the suffix
`.csv`, `.txt` or `.json`. The writer writes to a temporary file beside `path`
and renames it on `close()`, or when a `with` block ends normally. Leaving the
block because of an exception, or calling `discard()`, leaves no output. The
writer refuses to replace an existing file unless `overwrite=True`. A refused
`append` changes nothing, and error messages give the frame number.

| Format | Suffix | Boxes | What it writes |
|---|---|---|---|
| CSV | `.csv` | axis-aligned and rotated | A header row and one row per track: `frame,time_s,track_id,class_id,class_name,score`, then `x1,y1,x2,y2` or `cx,cy,w,h,angle`, then `state`. `time_s` and `class_name` are empty when unknown. Names starting with `=`, `+`, `-`, `@`, tab or carriage return get a leading apostrophe so spreadsheets do not read them as formulas. |
| MOT | `.txt` | axis-aligned only | No header. `frame,id,left,top,width,height,score,-1,-1,-1`, the MOTChallenge result format. Rotated boxes are refused. The file reads back through `tracky.eval.evaluate_mot` with a perfect score against itself. |
| COCO | `.json` | axis-aligned and rotated | One JSON object with `videos` (one entry from `video`, a name or dict), `images` (every frame, including empty ones), `annotations` (IDs from 1) and `categories`. `image_size` is required. Category IDs are the class IDs unchanged, including 0, and classes without a name are called `class 7`. Rotated boxes keep `area = w * h`, an upright `bbox` around the four corners and a `segmentation` polygon of the four corners, with the width axis `(cos a, -sin a)`. |

The writer writes each box number as the shortest float32 decimal that reads back as
the same float32 value, without scientific notation in CSV or MOT. COCO output is
strict UTF-8 JSON with no `NaN` or `Infinity`.

```python
with TrackWriter("tracks.csv", names={0: "person"}) as writer:
    replay = tracky.Tracker("bytetrack", fps=30)
    for frame_index, det in enumerate(dets):
        writer.append(replay.update(det), time=frame_index / 30)
print(Path("tracks.csv").read_text(encoding="utf-8").splitlines()[0])
```

```text
frame,time_s,track_id,class_id,class_name,score,x1,y1,x2,y2,state
```

On the command line, repeat `--export` to write the same files:

```sh
tracky run video.mp4 --model yolo26n.pt --export tracks.csv --export tracks.txt --export tracks.json
```

## Tuning: `tracky.tune`

`tune(base, sequences, space, ...)` searches config fields. `base` is a `Config`
or a preset name, with preset options as extra keywords. `sequences` is one
`SequenceCache` or a list of them; each needs ground truth and a time source
(timestamps or `fps`). Each entry in `space` is a list of values, a `Choice`, an
`IntRange`, or a `FloatRange`.

With only discrete entries and no `trials`, `tune` evaluates the whole grid in
deterministic order. With `trials=N`, it draws `N` random candidates using `seed`, so a run can be
repeated. A `FloatRange` requires `trials`. Invalid candidates are skipped and
still count toward `N`; if none is valid, `tune` raises `ValueError`.

Field paths are dotted, with `[index]` for lists: `scores.strong`,
`stages[0].min_similarity`, `stages[0].similarity[0].buffer`,
`motion.position_noise`, `appearance.keep`, `per_class.2.max_unseen_s` or
`per_class[2].max_unseen_s`. `apply_overrides(config, params)` applies the same
paths directly and returns a new validated `Config`.

```python
base = tracky.Config(
    stages=[tracky.Match(dets="any", similarity=tracky.IoU(), min_similarity=0.99)],
    scores=tracky.ScoreLevels(strong=0.5, weak=0.1, new_track=0.5, new_track_per_tenfold=-0.1),
    lifecycle=tracky.Lifecycle(max_unseen_s=0.0),
)
tuned = tune(
    base,
    loaded,
    {
        "scores.strong": [0.85, 0.95],
        "lifecycle.max_unseen_s": [0.0, 0.5],
        "stages[0].min_similarity": [0.3, 0.99],
    },
)
print(tuned.best.params)
print(round(tuned.best.metrics.hota, 4), len(tuned.trials))
tuned.save("best.json")
print(tracky.Config.load("best.json") == tuned.config)
```

```text
{'scores.strong': 0.85, 'lifecycle.max_unseen_s': 0.5, 'stages[0].min_similarity': 0.3}
0.8195 8
True
```

`TuneResult` holds `best` (a `Trial`), `trials` (every valid trial in search
order), `pareto` (the trials that no other trial beats on both the metric and speed,
fastest first),
`metric`, `.config` (the best `Config`) and `.save(path)`. Each `Trial` has
`params`, `config`, `metrics` (an `EvalResult`), `ms_per_frame` and `objective`.
`metric` is one of `"hota"`, `"mota"`, `"idf1"`, `"deta"` or `"assa"`, default
`"hota"`. `max_ms_per_frame` limits `best` to trials within that time per frame.

`tuned.save(path)` writes the best config to a TOML or JSON file, as
`Config.save` does, so `Config.load(path)` returns a config equal to it.

```python
sampled = tune(
    base,
    loaded,
    {
        "lifecycle.max_unseen_s": FloatRange(0.05, 1.0, log=True),
        "lifecycle.confirm_hits": IntRange(1, 3),
    },
    trials=4,
    seed=0,
)
print(sampled.metric, len(sampled.trials), round(sampled.best.metrics.hota, 4))
```

```text
hota 4 0.2532
```

```python
changed = apply_overrides(base, {"scores.strong": 0.7, "stages[0].min_similarity": 0.3})
print(changed.scores.strong, changed.stages[0].min_similarity)
```

```text
0.7 0.3
```

## Debugging: `tracky.debug`

`trace(config_or_preset, sequence, ground_truth=None, ...)` replays a sequence
through a tracker that returns tentative, confirmed and lost tracks, and records
every event. `sequence` is a `SequenceCache` or an iterable of detection frames.
If you omit `ground_truth`, `trace` uses the ground truth in the cache, if it has
any. The trace is built from the returned tracks in
Python and NumPy, so the normal `Tracker.update()` path is unchanged.

```python
traced = trace("bytetrack", loaded, max_unseen_s=0.02)
print(traced.switches_by_reason())
print(traced.summary())
print(traced.frames[5].removals[0])
print(traced.frames[7].switches[0])
```

```text
{'track_removed_before_reappear': 1}
Trace over 12 frames:
  total_matches: 11
  total_misses: 0
  total_starts: 3
  total_recoveries: 0
  total_removals: 2
  total_switches: 1
switches by reason:
  track_removed_before_reappear: 1
switches:
  frame 7: gt 1: track 1 -> track 2 (track_removed_before_reappear; old=removed, new=started, gap=2, old_iou=0.512, new_iou=1.000, det_score=0.900)
RemoveEvent(frame=5, track_id=1, last_state='confirmed', last_unseen_s=0.0, reason='unseen_timeout')
IdSwitch(frame=7, gt_id=1, old_track_id=1, new_track_id=2, reason='track_removed_before_reappear', gap_frames=2, old_track_state='removed', new_track_state='started', old_iou=0.512413148920286, new_iou=1.0, det_score=0.8999999761581421)
```

- `Trace` has `frames` (a `FrameTrace` per frame), `switches` (every `IdSwitch`
  in frame order), and the totals `total_matches`, `total_misses`, `total_starts`,
  `total_recoveries` and `total_removals`.
- `Trace.summary(max_switches=10)` returns a short report.
  `Trace.switches_by_reason()` counts switches per reason, in a fixed order.
- `Trace.to_dict()` returns plain dicts, lists, numbers, strings and booleans.
  `Trace.to_json()` is `json.dumps(trace.to_dict(), allow_nan=False)`.
- Each `FrameTrace` has `frame`, `timestamp`, `matches`, `misses`, `removals` and
  `switches`.

The event records are:

| Record | Fields |
|---|---|
| `MatchEvent` | `frame`, `track_id`, `det_index`, `score`, `class_id`, `prev_state`, `new_state`, `was_recovery` |
| `MissEvent` | `frame`, `track_id`, `prev_state`, `unseen_s`, `reason` |
| `RemoveEvent` | `frame`, `track_id`, `last_state`, `last_unseen_s`, `reason` |
| `IdSwitch` | `frame`, `gt_id`, `old_track_id`, `new_track_id`, `reason`, `gap_frames`, `old_track_state`, `new_track_state`, `old_iou`, `new_iou`, `det_score` |

Miss reasons are `no_detections`, `below_min_similarity_or_unmatched` and
`class_mismatch`. Removal reasons are `unseen_timeout`, `tentative_missed` and
`evicted_or_removed`. Switch reasons are `track_removed_before_reappear`,
`stolen_by_lost_track`, `stolen_by_active_track`, `missed_and_new_track`,
`tentative_removed` and `other`.

```python
data = traced.to_dict()
print(data["total_matches"], data["switches_by_reason"])
print(json.loads(traced.to_json()) == data)
```

```text
11 {'track_removed_before_reappear': 1}
True
```

## Drawing and the command line

`tracky.draw.Drawer` draws boxes, labels and trails with skia-python. Install the
optional packages with `pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"`; the command line also needs
`pip install ultralytics`. Ultralytics has its own license (AGPL-3.0). On Linux,
skia-python needs the system packages `libegl1`, `libgl1` and `libfontconfig1`.

`Drawer(*, names=None, trail_s=2.4, boxes=True, labels=True, brightness=0.86,
color_order="bgr")` takes names as a mapping or sequence from class ID to name. A
label is `person 12`, or `12` without a name. `drawer.draw(image, tracks, time)`
takes a `[height, width, 3]` uint8 image in the chosen color order, a `Tracks`
object and the time in seconds, which must not go backwards. It returns a new
array in the same color order and never changes `image`. A trail starts at the
bottom center of a box, is smoothed, and tapers and fades with age. It fades out
when the track is no longer returned. Rotated `[M, 5]` boxes are drawn at their
angle, with an upright label above the highest corner and a trail from the
center. Labels stay
inside the image. `drawer.reset()` forgets the trails.

```python
import numpy as np
from tracky import Tracker
from tracky.draw import Drawer

tracker = Tracker("bytetrack", fps=30)
drawer = Drawer(names={0: "person"})
image = np.zeros((120, 200, 3), dtype=np.uint8)
dets = np.array([[80, 30, 120, 110, 0.9, 0]], dtype=np.float32)
tracker.update(dets)
tracks = tracker.update(dets + np.array([4, 0, 4, 0, 0, 0], dtype=np.float32))
drawn = drawer.draw(image, tracks, time=1 / 30)
print(drawn.shape, drawn.dtype)
```

```text
(120, 200, 3) uint8
```

The command line tracks a video with an Ultralytics model and writes a drawn
H.264 MP4 (yuv420p) that browsers play. It reads and writes the video with PyAV.
The output has the input's size, padded by one pixel when a side is odd, and the
input's own frame times, including variable frame rate. Rotation metadata is
applied so phone videos come out upright. Colors are converted to BT.709 limited
range and tagged, and sound is left out. For small or distant objects,
`--imgsz 1280` usually helps most, but runs slower.

```sh
tracky run video.mp4 --model yolo26n.pt --save out.mp4
tracky run video.mp4 --model yolo26n.pt --save out.mp4 \
  --tracker tracky --imgsz 1280 --conf 0.1 --classes 0 2 --no-trails --no-labels --device cpu
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker config.json
tracky run video.mp4 --model yolo26n.pt --export tracks.csv --export tracks.txt --export tracks.json
tracky --version
```

`--tracker` defaults to `tracky` and takes a preset name or a path to a `.toml` or
`.json` config file from `Config.save`. The command line does not
support appearance yet, so it rejects a tracker that needs appearance vectors,
such as `deepocsort`, before loading the model. `--imgsz` sets the model input size, a whole
number of at least 32; without it, the model uses its own size. `--conf`
defaults to `0.1`; `--classes` keeps only the listed class IDs, `--no-trails` and
`--no-labels` turn off trails and labels, and `--device` passes a device to
Ultralytics. `--save` is optional; at least one of `--save` and `--export` is
required. Without `--save` nothing is drawn or encoded and skia is not needed.
The `--save` file must end in `.mp4`. Repeat `--export` for `.csv`, `.txt` or `.json` files;
exports use the detector's names, the frame times and the video's size after
rotation. A `.txt` MOT file cannot hold rotated boxes. The command
writes each output to a temporary file next to its target and renames it only when
the whole run succeeds, so a failure or Ctrl-C leaves no broken output. It refuses
to overwrite a file unless you pass `--force`, and no output may be the same file
as VIDEO or as another output. Progress goes to stderr only on a terminal, and
one short summary at the end gives the frames, objects seen, tracker name, time
and every saved path. Expected failures print one line on stderr and return exit
code 1 or 2.
