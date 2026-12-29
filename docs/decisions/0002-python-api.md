# 0002: Config and Python API for v0.1

Status: accepted 2026-12-29, M2.

Every example and message below ran against a throwaway Python mock-up. The motion
noise defaults were set later; see [motion noise](../motion-noise.md).

## Using it

```python
import numpy as np
import tracky

tracker = tracky.Tracker("bytetrack", fps=30, max_unseen_s=2.0)

dets = np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32)  # x1 y1 x2 y2 score class
tracks = tracker.update(dets)

tracks.ids        # [M]    int64
tracks.boxes      # [M, 4] float32, x1 y1 x2 y2
for track in tracks:
    print(track.id, track.box, track.score)
```

**Options of a preset** are ordinary keyword arguments. `Tracker("bytetrack", ...)`
is short for calling the preset function, which returns a config:

```python
config = tracky.presets.bytetrack(max_unseen_s=2.0)
tracker = tracky.Tracker(config, fps=30)
```

**Your own pipeline** uses the same types that the presets are made of:

```python
config = tracky.Config(
    scores=tracky.ScoreLevels(strong=0.6, weak=0.1),
    stages=[
        tracky.Match(dets="strong", similarity=tracky.IoU(buffer=0.1) * tracky.Score()),
        tracky.Match(dets="weak", tracks=("confirmed",), min_similarity=0.5),
    ],
    lifecycle=tracky.Lifecycle(confirm_hits=2, max_unseen_s=1.0),
)
tracker = tracky.Tracker(config)
tracks = tracker.update(dets, timestamp=12.5)
```

**Saving** always writes every value, so a file keeps its meaning if defaults change.
The format follows the suffix, `.toml` or `.json`:

```python
config.save("tracker.toml")
same = tracky.Config.load("tracker.toml")
assert same == config
```

`tracker.explain()` returns the full pipeline as text and marks what you changed:

```text
lifecycle
  confirm_hits          1
  max_unseen_s          2.0    (you; bytetrack uses 1.0)
  max_tracks            1000
```

## Config

All types are immutable and keyword-only, and check their values when created.

| Type | Field | Default | Meaning |
|---|---|---|---|
| `Config` | `stages` | required | list of `Match`, run in order |
| | `scores`, `motion`, `lifecycle` | defaults below | |
| | `same_class` | `True` | a track only matches detections of its own class |
| `ScoreLevels` | `strong` | 0.6 | above this, a detection is strong |
| | `weak` | 0.1 | above this, it is weak; at or below, it is ignored |
| | `new_track` | same as `strong` | an unmatched strong detection above this starts a track |
| `Match` | `dets` | `"strong"` | `"strong"`, `"weak"` or `"any"` |
| | `tracks` | all three states | any of `"tentative"`, `"confirmed"`, `"lost"` |
| | `similarity` | `IoU()` | `IoU(buffer=0.0)`, alone or multiplied by `Score()`; exactly one `IoU` is needed |
| | `min_similarity` | 0.2 | a pair must be above this |
| `Lifecycle` | `confirm_hits` | 1 | matches in a row, counting the first, before a track is confirmed |
| | `max_unseen_s` | 1.0 | a lost track is removed after this long; 0 removes it at its first miss |
| | `max_tracks` | 1000 | fixed memory limit |
| `ConstantVelocity` | `position_noise` | 0.35 | how far the position drifts in one second |
| | `velocity_noise` | 0.75 | how much the speed changes in one second |
| | `detection_noise` | 0.05 | error of a detected box |
| | `start_position_noise`, `start_velocity_noise` | 0.05, 1.0 | uncertainty of a new track |

- Every limit means "above", never "equal to".
- Motion noise is a standard deviation in box sizes: width for `x` and `w`, height for
  `y` and `h`. The same config therefore works at any resolution.
- `ScoreLevels` is the only part tied to a detector. `calibrate()` in v0.2 will return
  one.

## Presets

They follow the papers. Where a paper gives no value, the choice is ours and
goes into `PROVENANCE.md`.

| | `sort` | `bytetrack` |
|---|---|---|
| Stages | strong | strong, then weak |
| Score levels | one, 0.5 (ours) | strong 0.6 (paper), weak 0.1 (ours) |
| Minimum IoU | 0.3 (ours) | 0.2 in both stages (paper) |
| New track | any unmatched detection (paper) | any unmatched strong detection (paper) |
| Confirmation | 2 matches (a probation is in the paper, its length is ours) | none (paper) |
| Unseen tracks | removed at the first miss (paper) | kept 1 s (paper: 30 frames) |
| Motion | ours | ours |

Two differences from the papers apply to both. The motion model tracks width and height
instead of SORT's area and fixed aspect ratio. Pairs below the minimum IoU are left out
before matching instead of being rejected afterwards, so a bad pair cannot take the
place of a good one.

These values differ from the ByteTrack authors' released settings, which we have not
used. If the accuracy step shows that other values work better, we change the
defaults and record why.

## Input

- `update(dets, timestamp=None)` with `[N, 6]`, or
  `update(boxes=..., scores=..., class_ids=...)`. `class_ids` defaults to 0.
- A detection is invalid if a value is not finite, its width or height is not positive,
  a coordinate is beyond 1,000,000 px, its score is outside 0 to 1, or its class is not a
  whole number. Invalid detections raise an error, or are dropped and counted with
  `invalid="drop"`.
- Contiguous `float32` is the fast path. Other number types and strides are converted.
- **Time:** set `fps` once, or pass `timestamp` in seconds on every call. Doing both, or
  neither, is an error. With `fps`, call `update` for every frame, including empty ones.
- `Tracker` also takes `invalid="raise" | "drop"`, `on_bad_time="raise" | "skip"` and
  `include=("tentative", "lost")`. These affect input and output, not tracking, so they
  are not part of the config.

## Output

`Tracks` has one array per field and owns them. Later updates never change it. It holds
the confirmed tracks matched in this frame, plus the states named in `include`.

| Field | Type | In a loop | Meaning |
|---|---|---|---|
| `ids` | `int64` | `id` | from 1, never reused by the same tracker |
| `boxes` | `float32 [M, 4]` | `box` | filtered box |
| `scores`, `class_ids` | `float32`, `int32` | `score`, `class_id` | from the latest matched detection |
| `det_index` | `int32` | `det_index` | row in this frame's input, or -1 |
| `states` | `uint8` | `state` | 0 tentative, 1 confirmed, 2 lost; a name in a loop |
| `age_s`, `unseen_s` | `float32` | same | seconds since the start and since the last match |

`tracker.stats` counts frames, skipped frames, invalid and ignored boxes, and tracks
started, evicted and refused. `tracker.reset()` forgets all tracks and time, for a new
video, but ids continue.

## What happens in a frame

1. Check the input and the time. A rejected frame changes nothing.
2. Move every track forward by the elapsed time. After a very long gap a prediction can
   stop being usable (not finite, or beyond 1,000,000 px). Such a track is removed.
3. Sort detections into strong, weak and ignored.
4. Run the stages in order. Each sees only the tracks and detections that earlier stages
   left over, with track states as they were when the frame began. It picks the
   one-to-one matching with the highest total similarity.
5. Correct matched tracks. A lost track that is matched becomes confirmed again.
6. A tentative track without a match is removed. A confirmed one becomes lost. A lost
   track is removed once it is unseen for more than `max_unseen_s`.
7. Start tracks from the strong detections left over. If storage is full, the
   longest-unseen lost track makes room. If none is lost, the new track is refused and
   counted.

## Errors

A bad config raises `ConfigError`, which is a `ValueError`. Bad input raises
`ValueError`. Messages name the field and what is allowed:

```text
ConfigError: unknown option 'max_age' for preset 'bytetrack'. Allowed: strong_score, weak_score, new_track_score, min_iou, confirm_hits, max_unseen_s, same_class
ConfigError: ScoreLevels.strong must be between 0 and 1, got 1.5
ConfigError: Config.scores can give weak detections, but no stage matches weak detections. Add Match(dets='weak') or set ScoreLevels.weak equal to strong and strong_per_tenfold to 0
ValueError: dets[0] is not a valid box: [5.0, 5.0, 1.0, 9.0]. Use Tracker(..., invalid='drop') to ignore such boxes
```

## Changes from the plan

| Plan | Here | Why |
|---|---|---|
| `lost_after_s` | `max_unseen_s` | a track is lost at its first miss; this is when it is removed. It matches the output `unseen_s` |
| `tracks.box`, `tracks.id` | `tracks.boxes`, `tracks.ids` | plural for arrays, singular inside a loop, same as the input names |
| `tracks="recent"` | `tracks=("confirmed",)` | one vocabulary: the states also used in the output |
| second ByteTrack stage at 0.5, recent tracks only | 0.2, all remaining tracks | that is what the paper says |
| no class rule | `same_class=True` | the plan did not say what happens between classes |

## Not in v0.1

Custom blocks, per-class settings, class groups, `reconfigure()`, `calibrate()` and
saved state come in v0.2. Until then these names raise an error. `camera=` and
`embeddings=` are reserved for `update()`.
