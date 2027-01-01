# Configuration

This is the reference for every setting, and for building your own tracker. If you use a preset, you
probably don't need this page: see [Choose and tune a tracker](choose-a-tracker.md) and
[Presets](presets.md).

- [How a frame is processed](#how-a-frame-is-processed)
- [See the settings of a tracker](#see-the-settings-of-a-tracker-explain)
- [Build your own tracker](#build-your-own-tracker)
- [Every setting](#every-setting): [`Config`](#config), [`ScoreLevels`](#scorelevels),
  [`Match`](#match), [`Direction`](#direction), [`Confidence`](#confidence), [`Shape`](#shape),
  [`Mahalanobis`](#mahalanobis), [`AppearanceMemory`](#appearancememory),
  [`AppearanceFloor`](#appearancefloor), [`AppearanceBonus`](#appearancebonus),
  [`Lifecycle`](#lifecycle), [motion models](#motion-models), [`Tracker` options](#tracker-options)
- [Different settings for each class](#different-settings-for-each-class)
- [Save and load](#save-and-load)
- [Tracker state format](#tracker-state-format) and [calibration details](#calibration-details)

Each Python example includes the imports and setup it needs.

```python
import dataclasses

import numpy as np
import tracky
```

## How a frame is processed

1. The tracker checks your input and the time. A rejected frame changes nothing.
2. The [motion model](#motion-models) predicts where each track is now. By default a
   track keeps moving and resizing at the same speed.
3. The tracker sorts detections by score into **strong**, **weak** and **ignored**. If
   you pass an embedder, it then chooses which strong detections need an embedding (see
   [Selective ReID](reid.md#let-tracky-call-your-model)).
4. It runs the **match stages** in order. A stage compares the tracks' boxes with
   detections and picks pairs, one detection per track, so that the total
   similarity is as high as possible. The next stage only sees what is left over.
5. Matched tracks move toward their detections, and unmatched tracks change state as the
   next table shows.
6. Strong detections that are still unmatched start new tracks.

The usual similarity is **IoU** (intersection over union): the area two boxes
share, divided by the area they cover together. 1 means the same box, and 0 means
the boxes do not overlap.

A track is in one of three states:

| State | Meaning | If not matched |
|---|---|---|
| tentative | new, not yet matched `confirm_hits` times in a row | removed |
| confirmed | matched in the latest frame | becomes lost |
| lost | confirmed before, not matched now | removed once unseen for more than `max_unseen_s` |

A lost track that is matched again becomes confirmed, with the same ID. By
default, results hold only confirmed tracks.

## See the settings of a tracker: `explain()`

`explain()` returns every setting as text. If you made the tracker from a preset
name, it marks what you changed. Here is one part of it:

```python
import tracky

tracker = tracky.Tracker("bytetrack", fps=30, max_unseen_s=2.0)
text = tracker.explain()
print(text[text.index("lifecycle") : text.index("classes")].rstrip())
```

```text
lifecycle
  confirm_hits          2
  max_unseen_s          2.0    (you; bytetrack uses 1.0)
  new_track_max_iou     0.5
  max_tracks            1000
```

If you pass a `Config` object, even one from `tracky.presets`, it is shown as
`custom config` with no marks. Per-class overrides appear after `stages` as
`per_class[<id>]`, showing only the fields that are set, each marked
`(class override; global <value>)`. `class_groups` is shown under `classes` only when it
is nonempty.

```python
import tracky

override_config = tracky.Config(
    stages=[tracky.Match(dets="any")],
    scores=tracky.ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
    per_class={2: tracky.ClassOverride(max_unseen_s=3.0)},
)
text = tracky.Tracker(override_config).explain()
print(text.split("per_class[2]", 1)[1].split("\n\n", 1)[0].strip())
```

```text
max_unseen_s          3.0    (class override; global 1.0)
```

`tracker.config` is the `Config` in use.

## Build your own tracker

A preset is only a `Config`. You can build one from the same parts.

```python
import tracky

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

You can't change a config after you create it. Use `dataclasses.replace` to make a
changed copy.

### Match confirmed tracks first

A track that has been missing for a while then can't take the box of a track seen in the last frame:

```python
import dataclasses

import tracky

base = tracky.presets.bytetrack()
confirmed_first = dataclasses.replace(
    base,
    stages=[
        tracky.Match(dets="strong", tracks=("confirmed",)),
        tracky.Match(dets="strong", tracks=("tentative", "lost")),
        tracky.Match(dets="weak", tracks=("tentative", "confirmed"), min_similarity=0.5),
    ],
)
```

### Search wider for lost tracks

Lost tracks get a stage of their own, with larger boxes. In this example, an object
moves right, is hidden for half a second, and reappears where it was hidden:

```python
import dataclasses

import tracky

base = tracky.presets.bytetrack()
wide_for_lost = dataclasses.replace(
    base,
    stages=[
        tracky.Match(dets="strong", tracks=("tentative", "confirmed")),
        tracky.Match(dets="strong", tracks=("lost",), similarity=tracky.IoU(buffer=0.5)),
        tracky.Match(dets="weak", tracks=("tentative", "confirmed"), min_similarity=0.5),
    ],
)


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

`ocsort` covers this case in another way: its second stage looks where the track
was last seen.

```python
import tracky

tracker = tracky.Tracker("ocsort", fps=30)
ids = set()
for frame in range(60):
    x = 100 + 3 * min(frame, 29)
    box = [[x, 50, x + 40, 130, 0.9, 0]] if not 30 <= frame < 45 else []
    ids.update(tracker.update(box).ids.tolist())
print(sorted(ids))
```

```text
[1]
```

### Parts of different presets

You can combine the parts of different presets. This keeps `bytetrack`'s lifecycle
settings and changes only its motion model and edge expiry:

```python
import dataclasses

import tracky

base = tracky.presets.bytetrack()
mixed = dataclasses.replace(
    base,
    motion=tracky.AverageVelocity(steps=3),
    lifecycle=dataclasses.replace(base.lifecycle, edge_margin=0.1, edge_unseen_s=0.5),
)
tracker = tracky.Tracker(mixed, fps=30, image_size=(1920, 1080))
```

### Custom similarity blocks

`tracky.Custom(fn)` multiplies a stage's similarity by factors from your own Python
function. Multiply it with `IoU()`, `BBSI()` or `Appearance()`, optionally with `Score()`;
`HeightOverlap()` is valid only with `IoU()` or `BBSI()`. A bare `Custom` is an error, and
`HeightOverlap()` cannot combine with `Appearance()`. The function is called at most once
per stage and frame, only when the stage has candidate pairs, never once per pair. Those
pairs are the stage's selected tracks and detections that already pass the base similarity
and the stage minimum.

```python
import numpy as np
import tracky


def same_lane(tracks, dets, pairs):
    track_x = (tracks.boxes[pairs[:, 0], 0] + tracks.boxes[pairs[:, 0], 2]) / 2
    det_x = (dets.boxes[pairs[:, 1], 0] + dets.boxes[pairs[:, 1], 2]) / 2
    return ((track_x < 100) == (det_x < 100)).astype(np.float32)


custom_config = tracky.Config(
    stages=[
        tracky.Match(dets="any", similarity=tracky.IoU() * tracky.Custom(same_lane)),
    ],
)
custom_tracker = tracky.Tracker(custom_config, fps=30)
custom_tracker.update([[20, 0, 40, 20, 0.9, 0]])
custom_tracker.update([[21, 0, 41, 20, 0.9, 0]])
```

The arguments are the stage's selected rows: `tracks` has `ids` (int64), `boxes` (float32
`[T, 4]` x1, y1, x2, y2, or `[T, 5]` cx, cy, w, h, angle with `geometry="oriented"`),
`scores` (float32), `class_ids` (int32) and `states` (uint8: 0 tentative, 1 confirmed,
2 lost); `dets` has `boxes` (float32, the same shape for its rows), `scores` (float32)
and `class_ids` (int32). `tracks.boxes` are the stage's track boxes: predicted, or last
seen with `IoU(track_box="last_seen")`. `pairs` is int32 `[K, 2]`: column 0 is a row
into `tracks` and column 1 a column into `dets`.

The return value must convert to a 1D float32 array of length `K`, finite and in `[0, 1]`.
Each factor multiplies its pair's similarity; 0 removes the pair, and the final value
still has to pass `min_similarity`. If the callback raises or returns a bad shape or
value, the frame is rejected with that error (`ValueError` for a bad result), and the
tracks, timestamp and stats stay as before, so the frame can be retried.

A config with `Custom` cannot be saved: `Config.to_dict()`, `Config.save()`,
`Tracker.to_state()` and `Tracker.save_state()` raise `ConfigError` ("Config with
Custom(...) cannot be saved to dict/TOML/JSON"). `explain()` shows `Custom(name)`, or the
callback's `repr` if it has no name. `reconfigure()` can switch callbacks or remove them
live.

In Rust, implement `tracky_engine::CustomFactor` and pass it to
`Engine::update_with_custom`, or to `Engine::update_with_embedder_and_custom` with selective
ReID. Its `evaluate` receives the stage and factor indices, the `CustomTracks`,
`CustomDetections` and `CustomPairs` views, and fills `out` with one factor per pair. A
missing hook raises `Error::CustomMissing`; a hook error or bad factor fails the frame and
leaves the engine unchanged.

## Every setting

All types take keyword arguments and check them when created. A wrong value raises
`tracky.ConfigError`, which is a `ValueError`. Where a value must be "above" a limit, a value equal to the limit
does not pass.

### `Config`

| Field | Range | Default | Effect |
|---|---|---|---|
| `stages` | at least one `Match` | required | match stages, run in order |
| `scores` | `ScoreLevels` | `ScoreLevels()` | which scores are strong, weak or ignored |
| `motion` | `ConstantVelocity`, `AverageVelocity`, `Stationary` | `ConstantVelocity()` | [how tracks move between frames](#motion-models) |
| `lifecycle` | `Lifecycle` | `Lifecycle()` | when tracks are confirmed and removed |
| `same_class` | `True`, `False` | `True` | a track only matches detections of its own class |
| `geometry` | `"axis_aligned"`, `"oriented"` | `"axis_aligned"` | box layout: `[x1, y1, x2, y2]` or `[cx, cy, w, h, angle]`; cannot change in `reconfigure()` |
| `appearance` | `AppearanceMemory` | `AppearanceMemory()` | how tracks keep their appearance; used by stages with an `Appearance` similarity or that prefer `AppearanceFloor` or `AppearanceBonus`, and other configs must leave it alone |
| `per_class` | mapping or pairs of `(class_id, ClassOverride)` | `()` | settings that one class changes from the global ones; see [Per-class settings and class groups](#different-settings-for-each-class) |
| `class_groups` | groups of at least two class IDs, no class in two groups | `()` | classes that may share a track with `same_class=True`; see [Per-class settings and class groups](#different-settings-for-each-class) |

If `scores.weak` is below `scores.strong`, or `scores.strong_per_tenfold` is above 0,
at least one stage must take weak detections. A stage must also be able to find tracks: `tentative` exists only if
`confirm_hits` is above 1, `lost` only if `max_unseen_s` is above 0, or
`edge_margin` and `edge_unseen_s` both are, or `reentry_unseen_s` is above 0, and
`reentry` only if `reentry_unseen_s` is above 0.

### `ScoreLevels`

Set these to suit your detector, because detectors report scores on different scales.

| Field | Unit and range | Default | Effect |
|---|---|---|---|
| `strong` | score, 0 to 1 | 0.6 | above this a detection is strong |
| `weak` | score, 0 to `strong` | 0.1 | above this, and not strong, it is weak; at or below, it is ignored |
| `new_track` | score, 0 to 1; at least `strong` unless `strong_per_tenfold` or `new_track_per_tenfold` is nonzero | same as `strong` | an unmatched strong detection above this starts a track |
| `strong_per_tenfold` | score, -1 to 1 | 0.0 (off) | added to `strong` for every tenfold increase in objects |
| `new_track_per_tenfold` | score, -1 to 1 | 0.0 (off) | the same for `new_track` |

The `..._per_tenfold` values help when one set of levels does not suit both empty
and crowded frames. Tracky counts objects as the detections above `weak` in the
frame: 1 object adds nothing, 10 add the value once and 100 add it twice. The
adjusted `strong` stays from `weak` to 1, and the adjusted `new_track` from the
adjusted `strong` to 1. A `new_track` below `strong` is allowed only when at least
one of the two `..._per_tenfold` values is nonzero; otherwise creating the config
raises `ConfigError`. The same rule applies to a class's `new_track_score` override.

Weak detections can keep a track going but never start one.

### `Match`

| Field | Range | Default | Effect |
|---|---|---|---|
| `dets` | `"strong"`, `"weak"`, `"any"` | `"strong"` | which detections the stage takes; `"any"` is strong and weak |
| `tracks` | any of `"tentative"`, `"confirmed"`, `"lost"`, `"reentry"` | all four | which tracks, by their state when the frame began. `"reentry"` is a lost track flagged away at a border while the camera panned |
| `similarity` | exactly one of `IoU()`, `BBSI()` or `Appearance()`, optionally multiplied by `Score()` and/or `Custom(fn)`; `HeightOverlap()` is allowed only with `IoU()` or `BBSI()` | `IoU()` | how a track and a detection are compared, 0 to 1 |
| `min_similarity` | at least 0 (at least 1/3 with `BBSI`) and below 1 | 0.2 | a pair must be above this to match |
| `min_similarity_per_tenfold` | -1 to 1 | 0.0 (off) | added to `min_similarity` for every tenfold increase in objects, staying in its range |
| `prefer` | up to one each of `Direction`, `Confidence`, `Shape`, `Mahalanobis`, `AppearanceFloor`, `AppearanceBonus` | `()` | which allowed pairs to prefer, by their direction, confidence, shape, motion or appearance; the last two not with `Appearance()` |

| Term | Field | Unit and range | Default | Effect |
|---|---|---|---|---|
| `IoU` | `buffer` | fraction of box width or height, 0 to 100 | 0.0 | grows each side of both boxes before comparing, so near misses still overlap |
| | `track_box` | `"predicted"`, `"last_seen"` | `"predicted"` | compare with where the motion model puts the track, or with its latest matched detection |
| `BBSI` | none | | | IoU that also compares widths, heights and centers; formula under the table |
| `HeightOverlap` | none | | | multiplies by the vertical overlap along `y`: intersection over union, 0 to 1 |
| `Appearance` | none | | | cosine of the track's memory and the detection's embedding, clamped to 0 to 1; no spatial gate |
| `Score` | none | | | multiplies by the detection's score |
| `Custom` | `fn` | callable | required | calls `fn(tracks, dets, pairs)` once per stage and frame and multiplies by its factors in 0 to 1; see [Custom similarity blocks](#custom-similarity-blocks) |

`HeightOverlap` is HIoU: the length of the boxes' intersection along `y` divided by the
length of their union along `y`, 0 when they do not overlap vertically. `IoU() *
HeightOverlap()` multiplies IoU by it; `Score()` can be multiplied in too, in any order
(the product keeps the measure first, then `HeightOverlap`, then `Score`). `HeightOverlap` only lowers
a similarity, so `min_similarity` applies to the final product. It uses the same track box
as the spatial measure, so `IoU(track_box="last_seen") * HeightOverlap()` compares the
last-seen box. It cannot be combined with `Appearance`, which has no boxes, and a product
can hold only one `HeightOverlap`; either raises `ConfigError`.

`track_box="last_seen"` helps when an object stopped or turned while it was
hidden and the prediction went elsewhere. It does not follow an object that kept
moving, so use it in a later stage.

`BBSI` separates boxes that have about the same overlap but differ in shape or
center. For two boxes, `BBSI = (IoU-d / (cw + ch) + sw + sh) / 3`, where `d` is
`|cx_a-cx_b| + |cy_a-cy_b|`, `cw` and `ch` are the width and height of the box
enclosing both boxes, `sw = ow / (ow + |w_a-w_b|)`, `sh = oh / (oh + |h_a-h_b|)`,
and `ow` and `oh` are the width and height of their intersection. With oriented boxes,
`ow` and `oh` come from the intersection polygon's bounds and `cw` and `ch` from the
enclosing axis-aligned box. Boxes that do not overlap never match, and
`min_similarity` must be at least 1/3.

`Appearance` compares the track's [appearance memory](#appearancememory) with the detection's
embedding, both scaled to length 1: `max(0, clamp(dot(a, b), -1, 1))`. A pair must be strictly
above `min_similarity`; a missing vector on either side, a zero row or a track without a memory,
never matches. `same_class` still applies. `Appearance` does not fade, and cannot be used with
`AppearanceFloor` or `AppearanceBonus` in `prefer`. `Appearance() * Score()` multiplies the
cosine by the detection's score. See [Appearance](reid.md#matching-rules).

Each similarity needs exactly one `IoU`, `BBSI` or `Appearance`. `min_similarity` applies to
the final product, so with `Score()` a low score, or with `HeightOverlap()` a low vertical
overlap, also makes a pair harder to match. A `Custom` term must be multiplied with one of
those measures; it cannot be used alone.

### `Direction`

Given as `Match(prefer=[tracky.Direction()])`. It only lowers the value of pairs that
`min_similarity` already allows. Any angle above 0
lowers a pair, and a larger angle lowers it more: each counts
`max(similarity-per_radian * angle, similarity / 1000)`, where `angle`, 0 to pi, is
between the way the track was heading and the way to the detection. With an angle of 0 it
changes nothing.
A track matched only once has no direction, and neither does one that moved less than
`min_shift`; they count as if the angle were 0.

On our made-up crowds the direction did not help in total. Turning it off gave 3,119 ID
switches against 3,125 with the default, and no more in any single test setting. `direction_weight=0` in
`ocsort` (or no `prefer`) turns it off, so compare the two on your own video.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `per_radian` | similarity per radian, 0 to 10 | 0.2 | direction counts for more against overlap |
| `steps` | matches, 1 to 30 | 3 | directions span more matches, so they are less noisy and follow turns later |
| `min_shift` | sizes of the track's latest box, 0 to 100 | 1 | a shorter movement of the track or of the pair has no direction; 0 counts every movement, as the paper does |

### `Confidence`

Given as `Match(prefer=[tracky.Confidence()])`. It never allows a pair that
`min_similarity` refuses. Each allowed pair's value is lowered by
`weight * abs(track_score-det_score)`, but never below a thousandth of it, where `track_score` is the score of the
track's latest matched detection and `det_score` is the detection's score. Equal scores
change nothing. From Hybrid-SORT's confidence cue (TCM,
Yang et al., AAAI 2024).

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `weight` | similarity, 0 to 1 | 0.2 | a closer score match counts for more; 0 turns it off |

### `Shape`

Given as `Match(prefer=[tracky.Shape()])`. It never changes which pairs are allowed. Each
allowed pair has a cue of `weight * exp(-(dw + dh))`, where
`dw = abs(track_width-det_width) / max(track_width, det_width)` and `dh` is the same for
heights; either is 0 when the larger size is not above 0. The pair's value is
lowered by what its cue lacks to the largest cue among the allowed pairs of its track and of its
detection, but never below a thousandth of it. It uses the stage's track box:
the predicted box, or the last-seen box with `IoU(track_box="last_seen")`. From
BoostTrack++'s shape similarity cue.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `weight` | similarity, 0 to 10 | 0.25 | the size of the boxes counts for more; 0 turns it off |

### `Mahalanobis`

Given as `Match(prefer=[tracky.Mahalanobis()])`. It never changes which pairs are allowed.
It needs [`ConstantVelocity`](#constantvelocity) motion, which keeps each coordinate's
position variance; with `AverageVelocity` or `Stationary`, creating the config raises
`ConfigError`. Each allowed pair has a cue of `weight * exp(-d2 / 9.4877)`, which lowers the pair as
in [`Shape`](#shape), where `d2` is
the squared diagonal Mahalanobis distance in `(cx, cy, w, h)`:

```text
d2 = sum over k in (cx, cy, w, h) of (track_k-det_k)^2 / (p_k + r * size_k^2)
```

`p_k` is the predicted position variance of coordinate `k`, `r` is the filter's
measurement noise variance per squared box size, and `size_k` is the track's width for
`cx` and `w`, or its height for `cy` and `h`. The constant 9.4877 is the 95% gate of a
chi-squared distribution with 4 degrees of freedom. From BoostTrack++'s
motion-uncertainty cue. The diagonal variance is ours, matching our per-coordinate
filter, and 9.4877 scales the falloff instead of rejecting pairs, so the stage's minimum
still decides which pairs may match.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `weight` | similarity, 0 to 10 | 0.25 | the distance to the predicted box counts for more; 0 turns it off |

### `AppearanceMemory`

Given as `Config(appearance=tracky.AppearanceMemory(keep=0.9))`. Used by stages with an
`Appearance` similarity and by stages that prefer an appearance floor or bonus.

| Field | Range | Default | Effect |
|---|---|---|---|
| `keep` | 0 to 1 | 0.9 | weight of the old memory against a new embedding; the paper's value for BoT-SORT |
| `by_score` | `True`, `False` | `False` | if `True`, a strong detection's score sets the weight: the old memory keeps all of it at the strong level and `keep` at score 1. Deep OC-SORT uses this with `keep=0.95` |
| `refresh_s` | seconds, finite and 0 or more | 1.0 | how long a stored appearance stays fresh for selective ReID: a strong detection overlapping one non-lost track is embedded again when `now-last_embedded > refresh_s`, and 0 embeds every selected frame; see [Which boxes it embeds](reid.md#which-boxes-it-embeds). Saved in config schema 4 |

### `AppearanceFloor`

Given as `Match(prefer=[tracky.AppearanceFloor()])`. It never changes which pairs are allowed.

| Field | Range | Default | Effect |
|---|---|---|---|
| `max_distance` | 0 to 2 | 0.25 | a pair counts for appearance if its cosine distance `1-c` is below this |
| `min_iou` | 0 to below 1 | 0.5 | and if its similarity before fading is above this |

A pair that qualifies counts at least `1-(1-c) / 2`, so a very similar appearance can make
a modest overlap win. Both values are BoT-SORT's (its Eqs. 12 and 13). When fading is on,
`min_iou` is compared with the similarity before fading, and the floor still raises the faded
value; the minimum similarity still decides which pairs are allowed.

### `AppearanceBonus`

Given as `Match(prefer=[tracky.AppearanceBonus()])`. It never changes which pairs are allowed.

| Field | Range | Default | Effect |
|---|---|---|---|
| `weight` | 0 to 10 | 0.75 | the constant part of the bonus |
| `boost` | 0 to 2 | 0.5 | the largest gap in appearance that counts |

Each pair has a bonus of `(weight + (zt + zd) / 2) * max(c, 0)`, where `c` is the cosine. `zt` is the gap between the track's best and
second best cosine over the detections, at most `boost`: how clearly one detection stands out for the track. `zt`
counts for every pair of the track, not only the best one. `zd` is the same for the detection over
the tracks. Both values are Deep OC-SORT's (section 3.4, for its MOT benchmark settings). The `max(c, 0)`
is ours: Deep OC-SORT's Eq. 6 has no `max`.

A pair's value is lowered by what its bonus lacks to the largest bonus among the allowed pairs of its
track and of its detection, but never below a thousandth of it. Looks that do not tell the pairs apart
change nothing, and two weak pairs cannot beat a strong one by collecting two bonuses. A pair without
an embedding keeps its value.

### `Lifecycle`

| Field | Unit and range | Default | Effect |
|---|---|---|---|
| `confirm_hits` | matches in a row, 1 to 1,000,000 | 1 | how often a new track must be matched, counting its first detection, to be confirmed |
| `max_unseen_s` | seconds, 0 or more | 1.0 | a lost track is removed once unseen for longer; 0 removes it at its first miss |
| `new_track_max_iou` | IoU, above 0 to 1 | 1.0 (off) | an unmatched strong detection that would start a track is suppressed when its box overlaps a non-lost track more than this; 1 turns suppression off |
| `max_tracks` | tracks, 1 to 1,000,000 | 1000 | the most tracks held at once; when full, the longest unseen lost track makes room, or the new track is refused |
| `edge_margin` | fraction of the image, 0 to below 0.5 | 0.0 (off) | width of the border in which `edge_unseen_s` applies |
| `edge_unseen_s` | seconds, 0 or more | 1.0 | used instead of `max_unseen_s` for a track lost near the edge |
| `fade_s` | seconds, 0 or more | 0.0 (off) | a lost track's spatial similarities are multiplied by `exp(-unseen / fade_s)`, where `unseen` is the time since its last match; `Appearance` stages do not fade; needs `max_unseen_s` above 0 |
| `fade_to` | 0 to 1 | 0.5 | the lowest factor of that multiplication; 1 turns fading off. Only with `fade_s` above 0; the `tracky` preset refuses another value when `fade_s=0`. See [`tracky`](presets.md#tracky) |
| `reentry_unseen_s` | seconds, finite and 0 or more | 0.0 (off) | a lost track flagged away at a border during a camera pan expires after this instead of `max_unseen_s` / `edge_unseen_s`; 0 turns border re-entry off. Needs `image_size`, and `camera=` in `update`, to act |
| `reentry_margin` | fraction of the image, at least 0 and below 0.5 | 0.0 | width of the border a lost box must cross to be flagged away; 0 means the box edge crosses outside the image |
| `reentry_min_pan` | box heights per second, finite and 0 or more | 0.35 | camera pan speed above which a border loss is flagged away |
| `reentry_pan_tau_s` | seconds, finite and above 0 | 3.0 | time constant of the pan speed's exponential moving average (EMA) |

The time limits also apply across a gap between two calls, for example when a stream stalls. A lost
track that would have been removed by empty frames during the gap is removed before the next frame is
matched. A track that missed no frame is removed if the gap is longer than its limit, than 1 second,
and than 10 times the average time between its matches, so a slow camera keeps its tracks.

The edge settings help when a new object takes the ID of one that just left the
picture: set `edge_unseen_s` below `max_unseen_s`. A lost track is near the edge
if the center of its last detection is within `edge_margin` of the width from the
left or right side, or of the height from the top or bottom. An object hidden near
the edge is also forgotten sooner. With `edge_margin` above 0, `Tracker` needs
`image_size`.

Border re-entry runs only when `reentry_unseen_s` is above 0, `image_size` is known and `update` gets
`camera=`. Boxes alone cannot tell a pan from objects that all move the same way past a fixed camera.
The pan is the shift of the image centre, so a zoom or a roll about the centre does not count.
A lost track whose box crosses the `reentry_margin` border while the camera pans at least
`reentry_min_pan` box heights per second is flagged away. Stages with `tracks=("reentry",)`
can match it; while the track is within `max_unseen_s`, stages that take `"lost"` tracks
can also match it. The pan speed is smoothed with time constant `reentry_pan_tau_s`, and
the away state and smoothed pan speed are saved in tracker state. Without `image_size`,
`Tracker` does not raise: border re-entry stays off and `Tracker.explain()` notes
`border re-entry: off (pass image_size to enable)`.

`new_track_max_iou` is Track-Aware Initialization from TrackTrack. When it is below 1,
unmatched strong detections that would start a track (those above the new-track level)
are taken from highest score down, breaking ties by input order. A candidate is suppressed
when its box overlaps any post-update non-lost (`tentative` or `confirmed`) track by more
than `new_track_max_iou`; with `same_class` on, only tracks of the candidate's class count.
A new track made from a candidate is itself non-lost, so it also suppresses later
lower-score candidates in the same frame. `lost` tracks never suppress a new track.

### Motion models

| Model | Between matches a track | Choose it when |
|---|---|---|
| `ConstantVelocity` | follows a Kalman filter | detected boxes are noisy and need smoothing |
| `AverageVelocity` | keeps the average speed of its latest matches | the motion should follow the latest detections directly, with no noise settings |
| `Stationary` | stays at its latest detection | objects move little between frames, or their motion cannot be predicted |

With `AverageVelocity` and `Stationary`, a matched track's box is the detected box
itself, without smoothing.

### `ConstantVelocity`

This model assumes that boxes keep moving and resizing at a constant speed.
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
| `noise_by_score` | `True`, `False` | `False` | if `True`, each matched detection's measurement variance is multiplied by `max(noise_score_scale * (1-score), noise_score_floor)` (NSA Kalman, from GIAOTracker and StrongSORT) |
| `noise_score_scale` | above 0 and finite | 2.5 | multiplier of `1-score` when `noise_by_score=True`; ours |
| `noise_score_floor` | above 0 and finite | 0.25 | lowest multiplier of the measurement variance when `noise_by_score=True`; ours. The floor keeps detections with score 1 from getting no smoothing |
| `freeze_lost_size` | `True`, `False` | `False` | if `True`, a track missed on the previous frame keeps its width and height velocities at 0 while lost, so its box stops resizing |

`noise_by_score` scales the measurement noise the same way for axis-aligned and oriented boxes. Both
`noise_score_scale` and `noise_score_floor` are still validated when the switch is off.
With `freeze_lost_size=False` nothing extra runs per frame.

`replay_gaps` is `True` or `False` (the default). When a track is found again
after missed frames, its speed may have drifted far from the object's true motion.
With `replay_gaps`, the filter goes back to the last detection and is corrected
along a straight line to the new one, one step per missed frame. This helps the
prediction after an object was hidden. It assumes the object moved in a straight
line meanwhile, and it costs extra work each time a track is found again.

### `AverageVelocity`

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `steps` | matches, 1 to 30 | 5 | the speed is steadier, and follows changes later |

A track with fewer matches uses those it has; one matched once stands still.

### `Stationary`

It has no settings.

### `Tracker` options

These are `Tracker` options, not `Config` fields. They are stored in tracker state, not in
a saved config; `fps` and `image_size` still affect timing and lifecycle behavior.

| Option | Range | Default | Effect |
|---|---|---|---|
| `fps` | frames per second, above 0 | none | sets the time of each frame; without it, pass `timestamp` to every `update` |
| `invalid` | `"raise"`, `"drop"` | `"raise"` | what to do with an invalid detection |
| `on_bad_time` | `"raise"`, `"skip"` | `"raise"` | what to do with a timestamp that does not advance |
| `include` | `"tentative"`, `"lost"` | empty | states returned besides confirmed |
| `image_size` | `(width, height)` in pixels, both above 0 | none | needed if `edge_margin` is above 0, as in `sfsort`; border re-entry (`reentry_unseen_s` above 0) stays off without it and is noted by `explain()` |

`update(dets=None, timestamp=None, *, boxes=None, scores=None, class_ids=None, camera=None,
embeddings=None, image=None, embedder=None)` accepts either `dets` or `boxes` with `scores`
and `class_ids`. Pass either `fps` to `Tracker` or `timestamp` to every `update`, never both
and never neither; a missing or conflicting time base raises `ValueError`. It takes either
`embeddings`, one row per detection (see [Appearance](reid.md#matching-rules)), or `image`
and `embedder` (see [Selective ReID](reid.md#let-tracky-call-your-model)).
`Tracker("tracky", reid=True)` needs one of those two. Do not write to input arrays until
`update` returns.

## Different settings for each class

`Config.per_class` maps a class ID to a `ClassOverride`, or to a dict of its fields.
Fields left as `None` (or out of the dict) inherit the global setting; at least one field
must be set. The ranges and checks are the same as the global settings:

| `ClassOverride` field | Overrides |
|---|---|
| `strong_score`, `weak_score`, `new_track_score` | score levels for that class |
| `confirm_hits` | matches before a track of that class is confirmed |
| `max_unseen_s`, `edge_unseen_s` | seconds a lost track of that class stays |
| `fade_s`, `fade_to` | fading of a lost track of that class |
| `new_track_max_iou` | new-track suppression overlap for that class |

Other settings, such as `max_tracks`, `edge_margin` and the `reentry_*` settings, are
global. Detections are split
into strong, weak and ignored using their own class's levels. A track uses the override
of its current class for confirmation, removal, fading and new-track suppression; a new
track starts with its detection's class, and a match updates it to the detection's class.
The config checks that the stages can use any weak detections, tentative or lost tracks
that the overrides can produce.

```python
grouped = tracky.Config(
    stages=[tracky.Match(dets="any")],
    same_class=True,
    per_class={1: tracky.ClassOverride(max_unseen_s=2.0)},
    class_groups=[[1, 2]],
)
grouped_tracker = tracky.Tracker(grouped, fps=30)
```

`Config.class_groups` lists groups of class IDs that may share a track while
`same_class=True`. Classes in one group match each other like one class, and also count
as one class for `new_track_max_iou` suppression. A matched track takes the detection's
class ID, so its output `class_id` and per-class overrides switch to that class. Each
group needs at least two class IDs, no class may appear in two groups, and groups and
their classes are stored sorted. `class_groups` requires `same_class=True`; with
`same_class=False` every class already matches every other, so grouping raises
`ConfigError`.

## Save and load

`save` writes every value, so a file keeps its meaning if a default changes later.
The file name must end in `.toml` or `.json`.

```python
import tracky

config = tracky.presets.bytetrack()
config.save("tracker.toml")
same = tracky.Config.load("tracker.toml")
print(same == config)
```

```text
True
```

`to_dict` and `Config.from_dict` do the same with a dictionary. Loading the current
schema is strict: a missing or unknown field raises `ConfigError`.

Files from older versions still load. tracky fills missing fields with the values below
and saves them in the current format, schema 4. A file with a newer schema raises
`ConfigError`. Schema 4 did not change its number when the S2 fields were added, so a
schema 4 file written before those fields existed also uses these defaults.

| Missing in | Field | Loads as |
|---|---|---|
| Schema 3 and older | `appearance.refresh_s` | 1.0 |
| Schema 2 and older | `geometry` | `"axis_aligned"` |
| Schema 1 | `per_class`, `class_groups` | empty |
| Schema 4 files without the S2 fields | `noise_by_score`, `noise_score_scale`, `noise_score_floor` | `False`, 2.5, 0.25 |
| Schema 4 files without the S2 fields | `freeze_lost_size` | `False` |
| Schema 4 files without the S2 fields | `reentry_unseen_s`, `reentry_margin`, `reentry_min_pan`, `reentry_pan_tau_s` | 0.0, 0.0, 0.35, 3.0 |

## Tracker state format

[Save and restore a running tracker](deployment.md#save-and-restore-a-running-tracker) shows how to
use `save_state` and `load_state`. This section describes the file.

The file is little-endian without padding, and has these parts in order:

| Part | Type |
|---|---|
| Magic `TRKYSTAT` | 8 bytes |
| Format version, currently 2 | `u32` |
| Length of the metadata | `u32` |
| Metadata: config, preset name, preset options and tracker options (`fps`, `invalid`, `on_bad_time`, `include`, `image_size`) | UTF-8 JSON |
| Length of the state | `u32` |
| Native state: tracks and their histories and flags, stats, time, frame counter, kept camera matrix and smoothed pan speed | bytes |
| CRC-32 of the metadata and the state | `u32` |

A damaged, shortened or extended file raises `ValueError`, and so does another format version,
including version 1. Metadata with missing, duplicate or unknown keys raises `ConfigError`. The
config inside follows the same rules for older schemas as a [config file](#save-and-load). You can't
restore an upright-box state into a tracker for rotated boxes.

## Calibration details

`tracky.calibrate(sample, *, invalid="raise"|"drop")` suggests `ScoreLevels` from an
unlabeled sample of detector scores. `sample` can be one `[N]` score array, one `[N, 6]`
detection array (column 4 is the score), or any iterable of those, one per frame; empty
frames are skipped. Oriented `[N, 7]` detection arrays are not accepted; pass the score
column or a `[N, 6]` array instead.

`levels` has `0 <= weak <= strong <= new_track <= 1`. It splits the scores with Otsu's
method over a 100-bin histogram of 0 to 1 (the mean of tied best split bins), rounds to
two decimals, and clamps:

- `strong`: the split clamped to 0.2 through 0.85. If the scores have a spread of at most
  0.001 or no split, 80% of the median (0 if all scores are 0, otherwise clamped to 0.05
  through 0.85).
- `weak`: the 15th percentile of positive scores not above `strong`, clamped to 0.05
  through `strong`; when there are none, 0.1 capped at `strong`.
- `new_track`: `strong + 0.1`, capped at 0.95 and at the highest sample score, never
  below `strong`.

`invalid="raise"` (the default) raises `ValueError` on a score that is not finite or is
outside 0 to 1; `invalid="drop"` ignores it. Any other mode raises `ConfigError`. Bad
shapes or non-numeric values raise `ValueError`, as does a sample with no valid scores.
The result is an ordinary `ScoreLevels`, so it saves, loads and works with `Config` and
`reconfigure()`.
