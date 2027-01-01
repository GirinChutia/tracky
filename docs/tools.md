# Tools

These modules calibrate, save, score, tune and explain tracks.

| I want to | Module |
|---|---|
| [Export tracks to CSV, MOT or COCO](#export-tracks-trackyexport) | `tracky.export` |
| [Score tracks against labels](#score-tracks-trackyeval) | `tracky.eval` |
| [Save detections and replay them](#cache-sequences-trackycache) | `tracky.cache` |
| [Search for better settings](#tune-settings-trackytune) | `tracky.tune` |
| [Calibrate score levels](#calibrate-score-levels-trackycalibrate) | `tracky.calibrate` |
| [Find out why an ID changed](#find-the-cause-of-id-switches-trackydebug) | `tracky.debug` |

To draw tracks or process a whole video, see [Command line](command-line.md).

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

## Score tracks: `tracky.eval`

`tracky.eval.evaluate(gt, pred, *, geometry="axis_aligned", iou_threshold=0.5)`
scores one sequence. `gt` and `pred` hold one `(ids, boxes)` pair per frame; a
`pred` frame may also be a `Tracks` object returned by `Tracker.update()`.
Axis-aligned boxes are `[N, 4]` (`x1, y1, x2, y2`) and oriented boxes are
`[N, 5]` (`cx, cy, w, h, angle`), selected with `geometry="oriented"`.
`iou_threshold` (default `0.5`) is the minimum IoU for CLEAR MOT and IDF1
matches; HOTA always uses its own 19 thresholds `0.05, 0.10, ..., 0.95`.
Malformed frames, ids, boxes, a bad threshold or different frame counts raise
`ValueError`.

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
0.7368 0.75 0.8571
9 0 3 0
```

`EvalResult` has these fields:

| Group | Fields |
|---|---|
| HOTA | `hota`, `deta`, `assa`, `loca` |
| CLEAR MOT | `mota`, `motp`, `idsw`, `fp`, `fn`, `tp`, `frag`, `mt`, `pt`, `ml` |
| ID | `idf1`, `idp`, `idr` |
| Counts | `gt_dets`, `pred_dets`, `gt_ids`, `pred_ids` |

`evaluate_sequences(sequences, *, geometry="axis_aligned", iou_threshold=0.5)`
combines several `(gt, pred)` pairs as TrackEval's combined summary does: it
sums the counts and weights HOTA association and localization by each
sequence's HOTA true positives. Each sequence must have matching ground-truth
and prediction frame counts, or `ValueError` is raised.

```python
combined = tracky.eval.evaluate_sequences([(gt, pred), (gt, pred)])
print(combined.tp, combined.gt_dets)
```

```text
18 24
```

`evaluate_mot(gt_path, pred_path, *, iou_threshold=0.5)` reads MOTChallenge text
files directly. Each row is `frame,id,x,y,w,h,conf,...`, with 1-based frames
and `[x, y, w, h]` boxes. For ground truth in the 8-column MOT format, it
applies TrackEval's pedestrian preprocessing: it ignores zero-marked and
non-pedestrian rows and removes tracker boxes matched to distractor classes. These
are MOT17's rules: MOT20 also has class 6 as a distractor, which counts as a false
positive here. A
missing file raises `FileNotFoundError`; malformed rows or a bad threshold
raise `ValueError`.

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

## Cache sequences: `tracky.cache`

`CacheWriter` collects frames, and `writer.save(path)` writes them to one NumPy
`.npz` file and returns a `SequenceCache`. `load_cache(path)` reads it back. The
file holds plain numeric arrays and strict JSON metadata. `load_cache` always
reads it with `allow_pickle=False` and checks every array, shape and offset. A
missing file raises `FileNotFoundError`; a corrupt file, bad metadata or an
unsupported format version raises `ValueError`.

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

| Member | Behavior |
|---|---|
| `CacheWriter(geometry="axis_aligned", fps=None, image_size=None, metadata=None)` | Collects frames for one sequence. `geometry` selects `[N, 6]` or `[N, 7]` detections; `metadata` must be JSON-serializable |
| `append(detections, *, timestamp=None, camera=None, embeddings=None, gt_ids=None, gt_boxes=None)` | Adds one frame. Timestamps, embeddings and ground truth are all-or-none across the sequence; a camera matrix is optional for each frame, and an empty frame may omit embeddings. A bad shape, dtype or value raises `ValueError` |
| `writer.save(path, compressed=False)` or `save_cache(cache, path, compressed=False)` | Writes the `.npz` file; `compressed=True` uses `np.savez_compressed` |
| `load_cache(path)` or `SequenceCache.load(path)` | Reads and validates a cache; missing files raise `FileNotFoundError`, invalid files raise `ValueError` |
| `cache[i]`, iteration, `len(cache)` | Gives `CachedFrame` objects with `detections`, `timestamp`, `camera`, `embeddings`, `gt_ids` and `gt_boxes`; negative indices work and an out-of-range index raises `IndexError` |
| `cache.replay(tracker)` | Calls `tracker.update` for every frame, passing cached timestamps, camera matrices and embeddings when present. Without cached timestamps it passes `timestamp=None`, so the tracker must have its own `fps`; a cache's stored `fps` is ignored, so create the tracker with that value. Passing cached timestamps to a tracker created with `fps` raises `ValueError` |
| `cache.ground_truth()` | Returns `(ids, boxes)` pairs ready for `tracky.eval.evaluate`; raises `ValueError` when the cache has no ground truth |
| Properties | `geometry`, `fps`, `image_size`, `embedding_dim`, `has_timestamps`, `has_cameras`, `has_embeddings`, `has_gt`, `metadata`, `tags` |

`replay` runs the ordinary `Tracker.update` path once per cached frame; the cache file stores one raw NumPy array per field and loads without pickle.

## Export tracks: `tracky.export`

`TrackWriter(path, *, format=None, names=None, image_size=None, video=None,
overwrite=False)` writes one frame per `append(tracks, time=...)` call, in order,
including frames with no tracks. The first frame is number 1 in all three
formats. Every track the tracker returned is written, including tentative and
lost tracks. `names` maps class IDs to names, or lists the names in order from
class ID 0.

| Action | Behavior |
|---|---|
| Construction | `format` is `"csv"`, `"mot"` or `"coco"`; `None` picks it from the suffix `.csv`, `.txt` or `.json`. COCO requires `image_size`. An existing `path` raises `FileExistsError` unless `overwrite=True`; a directory path raises `IsADirectoryError`; bad arguments or an unknown suffix raise `ValueError` |
| `append(tracks, *, time=None)` | Writes the next frame. `time` is in seconds, given on every frame or on none, finite and strictly increasing. A refused append changes nothing and error messages give the frame number. Raises `ValueError` for a bad frame, box, time, geometry or a closed writer; MOT refuses rotated boxes |
| `close()` and `discard()` | `close` finishes the file and renames the temporary file to `path`; `discard` deletes the temporary file without writing `path`. A `with` block closes on normal exit and discards when an exception leaves the block. `close` raises `FileExistsError` if `path` appeared while writing with `overwrite=False`, and `OSError` for file errors |

| Format | Suffix | Boxes | What it writes |
|---|---|---|---|
| CSV | `.csv` | axis-aligned and rotated | A header row and one row per track: `frame,time_s,track_id,class_id,class_name,score`, then `x1,y1,x2,y2` or `cx,cy,w,h,angle`, then `state`. `time_s` and `class_name` are empty when unknown. Names starting with `=`, `+`, `-`, `@`, tab or carriage return get a leading apostrophe so spreadsheets do not read them as formulas. |
| MOT | `.txt` | axis-aligned only | No header. `frame,id,left,top,width,height,score,-1,-1,-1`, the MOTChallenge result format. Rotated boxes are refused. The file reads back through `tracky.eval.evaluate_mot` with a perfect score against itself. |
| COCO | `.json` | axis-aligned and rotated | One JSON object with `videos` (one entry from `video`, a name or dict), `images` (every frame, including empty ones), `annotations` (IDs from 1) and `categories`. `image_size` is required. Category IDs are the class IDs unchanged, including 0, and classes without a name are called `class 7`. Rotated boxes keep `area = w * h`, an upright `bbox` around the four corners and a `segmentation` polygon of the four corners, with the width axis `(cos a, -sin a)`. |

The writer writes each box number as the shortest float32 decimal that reads back as
the same float32 value, without scientific notation in CSV or MOT. COCO output is
strict UTF-8 JSON with no `NaN` or `Infinity`. CSV and MOT write each frame during
`append`; COCO keeps the image and annotation records in memory until `close`.

```python
from pathlib import Path

import tracky
from tracky.export import TrackWriter

with TrackWriter("tracks.csv", names={0: "person"}) as writer:
    replay = tracky.Tracker("bytetrack", fps=30)
    for frame in range(3):
        det = [[100 + 5 * frame, 50, 140 + 5 * frame, 130, 0.9, 0]]
        writer.append(replay.update(det), time=frame / 30)
print(Path("tracks.csv").read_text(encoding="utf-8").splitlines()[0])
```

```text
frame,time_s,track_id,class_id,class_name,score,x1,y1,x2,y2,state
```

On the command line, repeat `--export` to write the same files:

```sh
tracky run video.mp4 --model yolo26n.pt --export tracks.csv --export tracks.txt --export tracks.json
```

## Tune settings: `tracky.tune`

`tune(base, sequences, space, ...)` searches config fields. `base` is a `Config`
or a preset name; extra keywords pass preset options. `sequences` takes one
`SequenceCache` or a list, and each needs ground truth and a time source: either
timestamps or `fps`. In `space`, each entry is a list of values, a `Choice`, an
`IntRange`, or a `FloatRange`.

With only discrete entries and no `trials`, `tune` evaluates the whole grid in
deterministic order. With `trials=N`, it draws `N` random candidates using `seed`, so a run can be
repeated. A `FloatRange` requires `trials`. Invalid candidates are skipped and
still count toward `N`; if none is valid, `tune` raises `ValueError`. Each trial is
timed with `time.perf_counter` while replaying every frame through `Tracker` and
scored with `tracky.eval.evaluate_sequences` against each cache's ground truth.
Without an explicit `fps`, cached timestamps are used when present; otherwise the
cache's stored `fps` is used.

Field paths are dotted, with `[index]` for lists: `scores.strong`,
`stages[0].min_similarity`, `stages[0].similarity[0].buffer`,
`motion.position_noise`, `appearance.keep`, `per_class.2.max_unseen_s` or
`per_class[2].max_unseen_s`. `apply_overrides(config, params)` applies the same
paths directly and returns a new validated `Config`; an unknown or invalid path
raises `ConfigError`. Each trial replays and evaluates every frame, so tuning time
scales with the number of trials times the total frame count.

```python
# Rebuild the sample cache so this section runs on its own.
import numpy as np
import tracky
from tracky.cache import CacheWriter
from tracky.tune import FloatRange, IntRange, apply_overrides, tune

gt = []
dets = []
for f in range(12):
    box = [60.0 + 4.0 * f, 100.0, 100.0 + 4.0 * f, 180.0]
    gt.append((np.array([1], dtype=np.int64), np.array([box], dtype=np.float32)))
    rows = [[*box, 0.9, 0]] if f not in (5, 6) else []
    if f == 9:
        rows.append([500.0, 400.0, 540.0, 480.0, 0.8, 0])
    dets.append(np.array(rows, dtype=np.float32).reshape(-1, 6))
writer = CacheWriter(fps=30, image_size=(640, 480), metadata={"video": "clip"})
for frame_index, det in enumerate(dets):
    writer.append(det, gt_ids=gt[frame_index][0], gt_boxes=gt[frame_index][1])
loaded = writer.save("tune-clip.npz")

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

`TuneResult` has these fields:

| Field | Meaning |
|---|---|
| `best` | the selected `Trial`, within `max_ms_per_frame` when a budget is given |
| `trials` | every valid `Trial` in search order |
| `pareto` | the non-dominated trials, sorted by ascending `ms_per_frame` |
| `metric` | the metric name that was maximized |
| `config` | `best.config`, the best `Config` |
| `save(path)` | writes the best config as a `.toml` or `.json` file that `Config.load(path)` returns equal to `config` |

Each `Trial` has `params`, `config`, `metrics` (an `EvalResult`), `ms_per_frame` and
`objective`. `metric` is one of `"hota"`, `"mota"`, `"idf1"`, `"deta"` or `"assa"`,
default `"hota"`. `max_ms_per_frame` must be finite and at least 0; it limits `best`
to trials within that time per frame and raises `ValueError` when no trial meets the
budget.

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

## Calibrate score levels: `tracky.calibrate`

`tracky.calibrate(sample, *, invalid="raise")` suggests `ScoreLevels` from an
unlabeled sample of detector scores. `sample` is one `[N]` score array, one
`[N, 6]` detection array (column 4 is the score), or an iterable of those, one per
frame; empty frames are skipped. Oriented `[N, 7]` arrays are not accepted; pass
the score column or a `[N, 6]` array. Bad shapes or non-numeric values raise
`ValueError`. A score outside 0 to 1 or non-finite raises `ValueError` with
`invalid="raise"` and is ignored with `invalid="drop"`; an unknown `invalid` value
raises `ConfigError`, and a sample with no valid scores raises `ValueError`.
[Calibration details](config.md#calibration-details) has the exact thresholds and
clamping.

## Find the cause of ID switches: `tracky.debug`

`trace(config_or_preset, sequence, *, ground_truth=None, iou_threshold=0.5,
fps=None, image_size=None, invalid="raise", on_bad_time="raise",
**preset_options)` replays a sequence through a tracker that returns tentative,
confirmed and lost tracks, and records every event. `sequence` is a
`SequenceCache` or an iterable of detection frames. If you omit `ground_truth`,
`trace` uses the ground truth in the cache when it has any. When `ground_truth` is
given it must have one entry per frame, or `ValueError` is raised. The trace is
built from the returned tracks in Python and NumPy, so the normal
`Tracker.update()` path is unchanged.

Timing follows this priority: an explicit `fps` wins and ignores cached
timestamps; otherwise a cache with timestamps passes them to the tracker;
otherwise the cache's stored `fps` is used; otherwise the trace uses one second per
frame. `iou_threshold` is the minimum IoU for CLEAR MOT matching, 0 to 1. A cache's
`image_size` is used when `image_size` is omitted. Bad options or malformed input
raise `ConfigError` or `ValueError`. Tracing builds Python event objects for every
frame, runs slower than plain `Tracker.update`, and keeps one `FrameTrace` per frame
in memory.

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

| Member | Fields and behavior |
|---|---|
| `Trace` | `frames` (one `FrameTrace` per frame), `switches` (every `IdSwitch` in frame order), `total_matches`, `total_misses`, `total_starts`, `total_recoveries`, `total_removals` |
| `Trace.summary(max_switches=10)` | Returns a short report of counts and concrete switches |
| `Trace.switches_by_reason()` | Counts switches per reason in a fixed order |
| `Trace.to_dict()` | Returns plain dicts, lists, numbers, strings and booleans |
| `Trace.to_json()` | Returns `json.dumps(trace.to_dict(), allow_nan=False)` |
| `FrameTrace` | `frame`, `timestamp`, `matches`, `misses`, `removals`, `switches` |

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
