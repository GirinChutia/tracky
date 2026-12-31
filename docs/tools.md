# Tools

tracky ships four tools around the tracker:

| Module | What it does |
|---|---|
| `tracky.eval` | HOTA, CLEAR MOT and IDF1 scores |
| `tracky.cache` | Saves a sequence and replays it through any tracker |
| `tracky.tune` | Searches config fields for accuracy against speed |
| `tracky.debug` | Traces every match, miss, removal and ID switch |

The Python examples run in order, as one program.

```python
import json
from pathlib import Path

import numpy as np
import tracky
from tracky.cache import CacheWriter, load_cache
from tracky.debug import trace
from tracky.tune import FloatRange, IntRange, apply_overrides, tune
```

## Evaluating: `tracky.eval`

`tracky.eval.evaluate(gt, pred)` scores one sequence. Each frame is an
`(ids, boxes)` pair; a `pred` frame may also be a `Tracks` object returned by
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
does: counts are summed, and HOTA association and localisation are weighted by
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
boxes. Ground truth in the 8-column MOT format follows TrackEval's pedestrian
preprocessing: zero-marked and non-pedestrian rows are ignored, and tracker
boxes matched to distractor classes are removed.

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
The file holds plain numeric arrays and strict JSON metadata. It is always read
with `allow_pickle=False`, and every array, shape and offset is checked.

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

- `CacheWriter(geometry=..., fps=..., image_size=..., metadata=...)` takes
  `append(detections, timestamp=..., camera=..., embeddings=..., gt_ids=...,
  gt_boxes=...)` for each frame.
- Timestamps, embeddings and ground truth are all-or-none across a sequence:
  once a frame supplies one, the other frames must too (an empty frame may omit
  embeddings). A camera matrix is optional per frame.
- `loaded[i]`, or a loop over `loaded`, gives a `CachedFrame` with `detections`,
  `timestamp`, `camera`, `embeddings`, `gt_ids` and `gt_boxes`.
- `loaded.replay(tracker)` calls `tracker.update` for every frame, passing
  timestamps, camera matrices and embeddings when present.
  `loaded.ground_truth()` returns `(ids, boxes)` pairs ready for
  `tracky.eval.evaluate`.
- `save_cache(cache, path)` and `SequenceCache.load(path)` do the same as the
  methods; `compressed=True` writes with `np.savez_compressed`.

## Tuning: `tracky.tune`

`tune(base, sequences, space, ...)` searches config fields. `base` is a `Config`
or a preset name, with preset options as extra keywords. `sequences` is one
`SequenceCache` or a list of them; each needs ground truth and a time source
(timestamps or `fps`). A space entry is a plain list of values, a `Choice`, an
`IntRange`, or a `FloatRange`.

With only discrete entries and no `trials`, `tune` evaluates the whole grid in
deterministic order. With `trials=N`, or any `FloatRange`, it draws `N`
deterministic random candidates from `seed` (`trials` counts draws, not valid
trials). Invalid candidates are skipped; if none is valid, `tune` raises
`ValueError`.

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
order), `pareto` (the non-dominated trials, sorted by ascending time per frame),
`metric`, `.config` (the best `Config`) and `.save(path)`. Each `Trial` has
`params`, `config`, `metrics` (an `EvalResult`), `ms_per_frame` and `objective`.
`metric` is one of `"hota"`, `"mota"`, `"idf1"`, `"deta"` or `"assa"`, default
`"hota"`. `max_ms_per_frame` sets a speed budget for the selected best trial.

`tuned.save(path)` writes an ordinary `Config` TOML or JSON file, the same as
`Config.save`, so `Config.load(path)` reads it back equal.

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
For a cache with ground truth, the cached ground truth is used when
`ground_truth` is omitted. The trace is built from the returned tracks in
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
  `Trace.switches_by_reason()` counts switches per reason, in canonical order.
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
