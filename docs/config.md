# Configuration

The [quickstart](quickstart.md) covers input and output. This guide covers the
settings that decide how tracks are made, matched and removed.

The Python examples run in order, as one program.

```python
import dataclasses

import numpy as np
import tracky
```

## How a frame is processed

1. The tracker checks your input and the time. A rejected frame changes nothing.
2. It predicts where each track is now, assuming it keeps moving and resizing at
   the same speed.
3. It sorts detections by score into **strong**, **weak** and **ignored**.
4. It runs the **match stages** in order. A stage compares predicted boxes with
   detections and picks pairs, one detection per track, so that the total
   similarity is as high as possible. The next stage only sees what is left over.
5. Matched tracks move towards their detections.
6. Unmatched tracks change state (see below).
7. Strong detections that are still unmatched start new tracks.

The usual similarity is **IoU** (intersection over union): the area two boxes
share, divided by the area they cover together. 1 means the same box, 0 means no
overlap.

A track is in one of three states:

| State | Meaning | If not matched |
|---|---|---|
| tentative | new, not yet matched `confirm_hits` times in a row | removed |
| confirmed | matched in the latest frame | becomes lost |
| lost | confirmed before, not matched now | removed once unseen for more than `max_unseen_s` |

A lost track that is matched again becomes confirmed, with the same id. By
default, results hold only confirmed tracks.

## Which setting to change

Change one thing at a time and compare on your own video. These changes were
tried on small made-up scenes, not on real video, so treat them as things to
try.

Options such as `min_iou` are passed to a preset:
`tracky.Tracker("bytetrack", fps=30, min_iou=0.4)`. Settings written with a class
name, such as `IoU` or `ConstantVelocity`, need
[your own config](#compose-your-own-stages).

| Symptom | Try | Why it helps | Cost or limit |
|---|---|---|---|
| Ids swap between objects in a crowd | Match confirmed tracks first, then the rest ([example](#confirmed-tracks-first)) | A track that has been missing for a while can no longer take the box of a track seen in the last frame | No gain where detected boxes were very steady |
| Ids swap in a crowd, and boxes are accurate | Raise `min_iou` to 0.3 or 0.4 | Pairs that overlap only a little are refused | No gain when boxes are noisy; fast objects lose ids more easily |
| Ids swap, and hidden objects get lower scores | Multiply the first stage's similarity by `Score()` | Between two similar overlaps, the higher score wins | Small gain; none if scores do not drop |
| Ids are lost after an object is hidden | Raise `max_unseen_s` | The track is still there when the object returns | A new object nearby is more likely to get the old id |
| Ids are lost when an object stops while hidden | Give lost tracks their own stage with `IoU(buffer=0.5)` to `IoU(buffer=1.0)` ([example](#wider-search-for-lost-tracks)) | The prediction kept moving; larger boxes can still overlap the object | Does not cover long gaps or fast objects; slightly more swaps in very crowded scenes |
| Fast objects get a new id in every frame | Lower `min_iou`, for example to 0.05, or set `IoU(buffer=0.5)` | A new track does not know its speed yet, so its first match needs the old and new box to overlap enough | A buffer also works when the boxes do not touch; both allow more wrong matches |
| Ids are lost after the camera drops frames | Pass `timestamp` instead of `fps` | With `fps` the tracker cannot know that frames are missing | None |
| `sort` gives a new id after every missed detection | Set `max_unseen_s` above 0, or use `bytetrack` | `sort` removes a track at its first miss | As for `max_unseen_s` above |
| A new object takes the id of one that left | Lower `max_unseen_s` | The old track is removed before the new object appears | Ids are lost after shorter hiding |
| Ids are lost when scores drop, for example behind glass | Lower `weak_score` | Very low scores then still keep a track going | More false detections can attach to tracks |
| False tracks appear briefly | Set `confirm_hits=3` | A detection must be matched in three frames in a row | Tracks appear two frames later |
| False tracks come from medium scores | Raise `new_track_score`, for example to 0.8 | Those detections can no longer start a track | Real objects with low scores start late or never |
| Tracks start late | Lower `strong_score` (in `sort`, `min_score`) or `new_track_score`, or `confirm_hits` | A track starts at a lower score, or is confirmed sooner | More false tracks |
| You want to see tracks before they are confirmed | `include=("tentative",)` on the tracker | They are returned at once | Some of them will vanish |
| One object has two ids because its class label flickers | Set `same_class=False` | A track can then match a detection of another class | `class_id` in the results still flickers; take the most frequent value yourself |
| Boxes jitter | Raise `ConstantVelocity.detection_noise`, for example to 0.15 | The tracker trusts its prediction more | Boxes overshoot more when an object stops or turns |
| Boxes vanish for a frame or two | `include=("lost",)` on the tracker | The predicted box is returned while the object is missing | It is a guess, with `det_index` -1 |
| Some objects never get a track in busy scenes | If `stats.tracks_refused` is above 0, raise `Lifecycle.max_tracks` | There is room for more tracks | More memory |

## Presets

```python
config = tracky.presets.bytetrack(max_unseen_s=2.0)
tracker = tracky.Tracker(config, fps=30)
```

`tracky.Tracker("bytetrack", fps=30, max_unseen_s=2.0)` does the same.

`sort` follows Bewley et al., "Simple Online and Realtime Tracking", 2016.
`bytetrack` follows Zhang et al., "ByteTrack: Multi-Object Tracking by
Associating Every Detection Box", 2022.

`sort` options:

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.5 | 0 to 1 | ours |
| `min_iou` | 0.3 | 0 to below 1 | ours |
| `confirm_hits` | 2 | 1 to 1,000,000 | the paper has a trial period; its length is ours |
| `max_unseen_s` | 0.0 (removed at first miss) | 0 or more, seconds | paper |
| `same_class` | `True` | `True`, `False` | ours |

One stage on IoU. Any unmatched detection above `min_score` starts a track, as in
the paper.

`bytetrack` options:

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | paper |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | same as `strong_score` | `strong_score` to 1 | paper: any unmatched strong detection starts a track |
| `min_iou` | 0.2 | 0 to below 1 | paper, both stages |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | paper |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `same_class` | `True` | `True`, `False` | ours |

Two stages: strong detections first, then weak ones against the tracks left over.

In both presets the motion settings are [ours](motion-noise.md). Two further things
differ from the papers. The motion model tracks width and height, where the SORT
paper tracks area and a fixed aspect ratio. Pairs below the minimum IoU are left
out before matching, not rejected afterwards. The defaults are also not the
settings released by the ByteTrack authors.

## Compose your own stages

A preset is only a `Config`. You can build one from the same parts.

```python
config = tracky.Config(
    scores=tracky.ScoreLevels(strong=0.6, weak=0.1),
    stages=[
        tracky.Match(dets="strong", similarity=tracky.IoU(buffer=0.1) * tracky.Score()),
        tracky.Match(dets="weak", tracks=("confirmed",), min_similarity=0.5),
    ],
    lifecycle=tracky.Lifecycle(confirm_hits=2, max_unseen_s=1.0),
)
tracker = tracky.Tracker(config, fps=30)
```

Configs cannot be changed after creation. Use `dataclasses.replace` to make a
changed copy.

### Confirmed tracks first

```python
base = tracky.presets.bytetrack()
confirmed_first = dataclasses.replace(
    base,
    stages=[
        tracky.Match(dets="strong", tracks=("confirmed",)),
        tracky.Match(dets="strong", tracks=("tentative", "lost")),
        tracky.Match(dets="weak"),
    ],
)
```

### Wider search for lost tracks

```python
wide_for_lost = dataclasses.replace(
    base,
    stages=[
        tracky.Match(dets="strong", tracks=("tentative", "confirmed")),
        tracky.Match(dets="strong", tracks=("lost",), similarity=tracky.IoU(buffer=0.5)),
        tracky.Match(dets="weak"),
    ],
)
```

Here is the difference it makes. An object moves right, is hidden for half a
second, and reappears where it was hidden:

```python
def ids_used(config):
    tracker = tracky.Tracker(config, fps=30)
    ids = set()
    for frame in range(60):
        x = 100 + 3 * min(frame, 29)
        box = [[x, 50, x + 40, 130, 0.9, 0]] if not 30 <= frame < 45 else []
        ids.update(tracker.update(box).ids.tolist())
    return sorted(ids)


print(ids_used(base))
print(ids_used(wide_for_lost))
```

```text
[1, 2]
[1]
```

## Every setting

All types take keyword arguments and check them when created. A wrong value raises
`tracky.ConfigError`, which is a `ValueError`. All limits mean "above", never
"equal to".

### `Config`

| Field | Range | Default | Effect |
|---|---|---|---|
| `stages` | at least one `Match` | required | match stages, run in order |
| `scores` | `ScoreLevels` | `ScoreLevels()` | which scores are strong, weak or ignored |
| `motion` | `ConstantVelocity` | `ConstantVelocity()` | how tracks move between frames |
| `lifecycle` | `Lifecycle` | `Lifecycle()` | when tracks are confirmed and removed |
| `same_class` | `True`, `False` | `True` | a track only matches detections of its own class |

If `scores.weak` is below `scores.strong`, at least one stage must take weak
detections. A stage must also be able to find tracks: `tentative` exists only if
`confirm_hits` is above 1, and `lost` only if `max_unseen_s` is above 0.

### `ScoreLevels`

These depend on your detector. Detectors differ in how high their scores are.

| Field | Unit and range | Default | Effect |
|---|---|---|---|
| `strong` | score, 0 to 1 | 0.6 | above this a detection is strong |
| `weak` | score, 0 to `strong` | 0.1 | above this, and not strong, it is weak; at or below, it is ignored |
| `new_track` | score, `strong` to 1 | same as `strong` | an unmatched strong detection above this starts a track |

Weak detections can keep a track going but never start one.

### `Match`

| Field | Range | Default | Effect |
|---|---|---|---|
| `dets` | `"strong"`, `"weak"`, `"any"` | `"strong"` | which detections the stage takes; `"any"` is strong and weak |
| `tracks` | any of `"tentative"`, `"confirmed"`, `"lost"` | all three | which tracks, by their state when the frame began |
| `similarity` | `IoU()`, alone or multiplied by `Score()` | `IoU()` | how a track and a detection are compared, 0 to 1 |
| `min_similarity` | 0 to below 1 | 0.2 | a pair must be above this to match |

| Term | Field | Unit and range | Default | Effect |
|---|---|---|---|---|
| `IoU` | `buffer` | fraction of box width or height, 0 to 100 | 0.0 | grows each side of both boxes before comparing, so near misses still overlap |
| `Score` | none | | | multiplies by the detection's score |

Each similarity needs exactly one `IoU`. `min_similarity` applies to the final
product, so with `Score()` a low score also makes a pair harder to match.

### `Lifecycle`

| Field | Unit and range | Default | Effect |
|---|---|---|---|
| `confirm_hits` | matches in a row, 1 to 1,000,000 | 1 | how often a new track must be matched, counting its first detection, to be confirmed |
| `max_unseen_s` | seconds, 0 or more | 1.0 | a lost track is removed once unseen for longer; 0 removes it at its first miss |
| `max_tracks` | tracks, 1 to 1,000,000 | 1000 | the most tracks held at once; when full, the longest unseen lost track makes room, or the new track is refused |

### `ConstantVelocity`

The motion model assumes that boxes keep moving and resizing at a constant speed.
The values are in **box sizes**: a fraction of the box's width for horizontal
values and of its height for vertical ones. So the same config works at any image
resolution. The defaults suit both fixed and moving
cameras. For a camera that never moves, [other values](motion-noise.md) work better.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `position_noise` | box sizes per second of drift, 0 to 1,000,000 | 0.35 | positions can wander more, so tracks follow detections more closely |
| `velocity_noise` | box sizes per second, change in one second, 0 to 1,000,000 | 0.75 | speed can change more, so tracks react faster to turns |
| `detection_noise` | box sizes, 0.000001 to 1,000,000 | 0.05 | detected boxes are trusted less, so output is smoother and reacts more slowly |
| `start_position_noise` | box sizes, 0.000001 to 1,000,000 | 0.05 | a new track is less sure of where it is |
| `start_velocity_noise` | box sizes per second, 0 to 1,000,000 | 1.0 | a new track is less sure of its speed, so it takes it from the first matches more readily |

### `Tracker` options

These change input and output, not tracking, so they are not saved in a config.

| Option | Range | Default | Effect |
|---|---|---|---|
| `fps` | frames per second, above 0 | none | sets the time of each frame; without it, pass `timestamp` to every `update` |
| `invalid` | `"raise"`, `"drop"` | `"raise"` | what to do with an invalid detection |
| `on_bad_time` | `"raise"`, `"skip"` | `"raise"` | what to do with a timestamp that does not advance |
| `include` | `"tentative"`, `"lost"` | empty | states returned besides confirmed |

## Save and load

`save` writes every value, so a file keeps its meaning if a default changes later.
The file name must end in `.toml` or `.json`.

```python
config.save("tracker.toml")
same = tracky.Config.load("tracker.toml")
print(same == config)
```

```text
True
```

`to_dict` and `Config.from_dict` do the same with a dictionary. Loading is strict:
a missing or unknown field is an error.

## See what a tracker does: `explain()`

`explain()` returns every setting as text. If you made the tracker from a preset
name, it marks what you changed. Here is one part of it:

```python
tracker = tracky.Tracker("bytetrack", fps=30, max_unseen_s=2.0)
text = tracker.explain()
print(text[text.index("lifecycle") : text.index("classes")].rstrip())
```

```text
lifecycle
  confirm_hits          1
  max_unseen_s          2.0    (you; bytetrack uses 1.0)
  max_tracks            1000
```

If you pass a `Config` object, even one from `tracky.presets`, it is shown as
`custom config` with no marks.

`tracker.config` is the `Config` in use.

## Coming in v0.2

Not available yet:

- your own similarity and filter blocks, in Python or Rust
- per-class settings and class groups
- `reconfigure()`, to change settings while tracking
- `calibrate()`, to work out score levels for your detector
- saving and loading the state of a running tracker
- more presets: `ocsort`, `cbiou`, `sfsort`
- a pool for many camera streams
