# 0003: `ocsort`, `cbiou` and `sfsort`

Status: accepted 2026-12-29.

Three more published trackers that need only boxes. Each is a config of the one
engine. This page lists the building blocks they add, the exact rules, and our
choices where a paper is silent. Sources are the papers alone:

- OC-SORT: Cao et al., "Observation-Centric SORT", CVPR 2023 (arXiv 2203.14360)
- C-BIoU: Yang et al., WACV 2023 (arXiv 2211.14317)
- SFSORT: Morsali et al., "SFSORT: Scene Features-based Simple Online Real-Time
  Tracker", 2024 (arXiv 2404.07553)

## New building blocks

| Where | New | Default | Used by |
|---|---|---|---|
| `Config.motion` | `AverageVelocity(steps=5)` | | `cbiou` |
| | `Stationary()` | | `sfsort` |
| `ConstantVelocity` | `replay_gaps` | `False` | `ocsort` |
| `IoU` | `track_box="predicted" \| "last_seen"` | `"predicted"` | `ocsort` |
| `Match.similarity` | `BBSI()`, instead of `IoU` | | `sfsort` |
| `Match` | `prefer=[Direction(per_radian=0.2, steps=3, min_shift=1.0)]` | `()` | `ocsort` |
| | `min_similarity_per_tenfold` | 0.0 | `sfsort` |
| `ScoreLevels` | `strong_per_tenfold`, `new_track_per_tenfold` | 0.0 | `sfsort` |
| `Lifecycle` | `edge_margin`, `edge_unseen_s` | 0.0, 1.0 | `sfsort` |
| `Tracker` | `image_size=(width, height)` | `None` | `sfsort` |

Every default means "off". A config that does not use a block gives the same output
as before and pays nothing per frame. In particular the engine only stores past
observations if the plan needs them.

## Rules

**Observations.** An observation is a matched detection's box exactly as given, with
its frame time. A track's first detection counts. `o[0]` is the latest, `o[1]` the one
before, and so on; `c` is how many the track has. Misses add none.

**`AverageVelocity(steps)`**, `steps` a count from 1 to 30. After each match the track's
centre and size are those of the detection. Its velocity, for each of centre x, centre
y, width and height, is `(o[0] - o[k]) / (time of o[0] - time of o[k])` with
`k = min(steps, c - 1)`, and 0 if `k` is 0. Between matches it moves at that velocity.
Sizes stop at the smallest size, as in the Kalman filter.

**`Stationary()`**: the track's box is its latest detection until the next match.

**`replay_gaps`.** Applies to a track matched after `m >= 1` frames without a match
(only frames that were tracked count, not skipped ones). Its filter returns to its state
right after `o[0]` was applied. Let `n = min(m, 1000)` and
`dt = (time - time of o[0]) / (n + 1)`. For `i` in `1..n`: predict by `dt`, then correct
with the centre and size at fraction `i / (n + 1)` of the straight line from `o[0]` to
the new detection. Then predict by `dt` and correct with the new detection. Sizes scale
the noise as in normal frames. Matching has already happened with the usual prediction.
If any of the 20 numbers of the replayed state (the filter's state and covariance of
`cx, cy, w, h`) is not finite as float32, which can happen over very long time gaps, the track keeps
its ordinary prediction, and the new detection is applied as an ordinary correction.

**`IoU(track_box="last_seen")`** compares detections with `o[0]` instead of the predicted
box. `buffer` works as before.

**`BBSI()`** compares a track's predicted box `a` with a detection `b`. With `ow`, `oh`
the width and height of their intersection and `cw`, `ch` those of the smallest box
around both:

```text
sw    = ow / (ow + |wa - wb|)
sh    = oh / (oh + |ha - hb|)
sc    = (|cxa - cxb| + |cya - cyb|) / (cw + ch)
value = (IoU - sc + sh + sw) / 3
```

Only boxes that overlap are compared. This loses nothing, because without overlap the
value is at most 1/3, and with `BBSI` a stage's `min_similarity` must be at least 1/3.
Equation 5 of the paper swaps the names of width and height; the text below it says what
is meant.

A `Match` needs exactly one `IoU` or one `BBSI`. `Score` can multiply either.

**`Match.prefer`** changes which of the allowed pairs are chosen, never which pairs are
allowed: `min_similarity` applies to the similarity alone. At most one `Direction`. In the
assignment each allowed pair counts with `max(similarity - per_radian * angle,
similarity / 1000)`, so a direction only ever lowers a pair, and with `angle` 0 the
choice is the same as without `prefer`. The floor keeps every allowed pair above 0, so
it can still be matched when nothing better is free. `angle`, 0 to pi, is between two
directions of box centres:

- the track's: from `o[min(steps, c - 1)]` to `o[0]`
- the pair's: from `o[min(steps - 1, c - 1)]` to the detection

If the track has one observation, either direction has length 0, or either is shorter
than `min_shift`, `angle` is 0. A length is in sizes of the track's latest box: x divided
by its width, y by its height, then Euclidean length. `per_radian` is 0 to 10, `steps` a
count from 1 to 30 and `min_shift` 0 to 100, where 0 gives the paper's rule.

**`..._per_tenfold`** values, each -1 to 1, are added for every tenfold increase in the
number of objects. With `n` the detections of this frame above `weak` (at least 1) and
`d = log10(n)`:

```text
strong         = clamp(strong + strong_per_tenfold * d,                 weak, 1)
new_track      = clamp(new_track + new_track_per_tenfold * d,           strong, 1)
min_similarity = clamp(min_similarity + min_similarity_per_tenfold * d, low, 1 - 2^-24)
```

`strong` in the second line is the result of the first. `low` is 0, or 1/3 with `BBSI`.
They are computed in `f64` from the `f32` settings and rounded to `f32`. If either score
step is not 0, `new_track` may be set below `strong`.

**`edge_margin`**, a fraction of the image from 0 to below 0.5. A lost track is near the
edge if the centre of `o[0]` is less than `edge_margin * width` from the left or right
side, or less than `edge_margin * height` from the top or bottom. Such a track is
removed once unseen for longer than `edge_unseen_s` instead of `max_unseen_s`, by the same rules
(0 removes it at its first miss). With a margin above 0, `Tracker` needs `image_size` and
raises `ConfigError` without it.

## Presets

| | `ocsort` | `cbiou` | `sfsort` |
|---|---|---|---|
| Score levels | one, 0.6 (paper) | one, 0.6 (ours) | strong 0.82 - 0.10 d, weak 0.30 (paper) |
| New track above | the same | the same | 0.70 + 0.10 d (paper) |
| Stage 1 | `IoU` 0.3 with `Direction` 0.2, 3 steps (paper), minimum shift 1 (ours) | `IoU(buffer=0.3)` (the paper's example, Fig. 4), minimum 0.3 (ours) | `BBSI` 0.50 + 0.05 d (paper) |
| Stage 2 | `IoU(track_box="last_seen")` 0.3 (paper) | `IoU(buffer=0.5)` (the paper's example, Fig. 4), minimum 0.3 (ours) | weak detections, `IoU` 0.9 (paper) |
| Motion | Kalman filter with `replay_gaps` (paper), our noise | `AverageVelocity(steps=5)` (paper: 2 to 5) | `Stationary` (paper) |
| Confirmation | none (ours) | none (ours) | none (paper) |
| Unseen tracks | 1 s (ours) | 1 s (ours) | 1 s, or 0.7 s in the outer 10% (paper) |

## Choices where the papers are unclear

| Paper | Question | Choice |
|---|---|---|
| OC-SORT | Which past observation does the pair's direction start from? | The one that makes it span the same number of steps as the track's. The paper shows that a longer span has less noise |
| | Direction of a track with one observation | no penalty |
| | The paper matches as many pairs as it can at the lowest cost, then drops those below the IoU limit | pairs below the limit are left out first, as in our other presets |
| | Times in the virtual path | equal steps over the real elapsed time, one per missed frame |
| C-BIoU | Average motion before a track has `n` steps | the steps it has |
| | Frames missed within the averaged steps | divide by real time, not by the number of steps |
| | Score level, minimum IoU, `max_age` | not given, so ours |
| SFSORT | `CTH`, the score that counts as an object | the weak level |
| | Where a lost track is | the centre of its last box |
| | The first two cost limits | cost at most `c` is `min_similarity = 1 - c` |

Track removal happens after matching, as in the other presets, so a track can be found
again in the very frame in which it would expire.

## One departure from a paper

The departures from the paper are `Direction.min_shift`, with default 1 box size in
`ocsort`, and the floor in the rule above. The penalty form, `similarity - per_radian
* angle`, is the paper's: its Eq. 8 is negative IoU plus lambda times the angle.

Taken exactly, the paper's direction is noise for a track
whose box moves less than the detector's jitter over its `steps` matches. A person who
stands still or walks slowly then has a random direction, and their ids switch. With
`min_shift`, a track or pair that moves less than that many box sizes has no direction,
and its angle is 0. The floor keeps every pair above 0, so a direction only lowers a
pair, and with no direction the matching does not change.

The default was chosen with `python -m benchmarks.direction_shift`: 60 objects over 300
frames, in 12 settings of speed and jitter, 8 seeds each, as made-up crowds. Total ID
switches over all of them:

| `min_shift` | ID switches |
|---|---|
| no direction (`prefer=()`) | 3,119 |
| 0, the paper's rule | 10,038 |
| 0.05 | 7,635 |
| 0.1 | 4,469 |
| 0.15 | 3,615 |
| 0.2 | 3,372 |
| 0.3 | 3,226 |
| 0.5 | 3,230 |
| 1, the default | 3,125 |

The rule was fixed before the last run: keep 0.3 unless its total is more than 2% above
the best other value. The total for 0.3 was 3,226, which is 3.2% above the best other
value, 1 (3,125). So the default is 1.

The result is not what we hoped for. In total, turning the direction off gave fewer ID
switches than any setting, and the best setting, 1, gave 3,125 against 3,119. Cell by cell,
turning it off was never worse than the default: the two differ only at speed 3, by 2 and 4 switches.
Some other settings did better than no direction in single cells, but none in total. The
crowds are made up, so check the choice on your own video, comparing it with
`direction_weight=0`.

## Native interface

`_core._Engine` takes these new or changed keyword arguments:

```python
strong_per_tenfold: float
new_track_per_tenfold: float
motion: tuple[int, list[float]]
# 0 ConstantVelocity: [position, velocity, detection, start position, start velocity noise]
# 1 AverageVelocity: [steps]
# 2 Stationary: []
replay_gaps: bool                       # only with motion 0
stages: list[tuple[
    int,                                # detection bits
    int,                                # track state bits
    list[tuple[int, float]],            # terms: 0 IoU predicted (buffer), 1 Score (0.0),
                                        #        2 IoU last seen (buffer), 3 BBSI (0.0)
    float,                              # min_similarity
    float,                              # min_similarity_per_tenfold
    list[tuple[float, int, float]],     # prefer: (per_radian, steps, min_shift), at most one
]]
edge_margin: float
edge_unseen_s: float
image_size: tuple[float, float] | None = None
```

The rest, and what `update`, `reset` and `stats` return, stays as it is.

## Gate

1. The Rust engine and the Python reference agree on random configs with every new block.
2. `sort` and `bytetrack` give identical output and are not slower beyond noise.
3. The new presets meet the speed targets of the plan (3.2).
4. Scores on MOT17 are published as they come out. No setting is changed because of them.

## Next

`botsort` without appearance needs camera motion, and `botsort`, `deepocsort`,
`hybridsort`, `boosttrack` and `tracktrack` need appearance. They follow in that order,
as in the plan. `prefer` is where their extra costs will go.
