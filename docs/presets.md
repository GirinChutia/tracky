# Presets

This page lists the options of each preset. To pick one, see
[Choose a preset](choose-a-tracker.md#choose-a-preset).

| Preset | Paper |
|---|---|
| [`tracky`](#tracky) | Ours, not published |
| [`sort`](#sort-and-bytetrack) | Bewley et al., "Simple Online and Realtime Tracking", 2016 |
| [`bytetrack`](#sort-and-bytetrack) | Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", 2022 |
| [`ocsort`](#ocsort) | Cao et al., "Observation-Centric SORT", 2023 |
| [`deepocsort`](#deepocsort) | Maggiolino et al., "Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification", 2023 |
| [`cbiou`](#cbiou) | Yang et al., "Hard to Track Objects with Irregular Motions and Similar Appearances? Make It Easier by Buffering the Matching Space", 2023 |
| [`sfsort`](#sfsort) | Morsali et al., "SFSORT: Scene Features-based Simple Online Real-Time Tracker", 2024 |
| [`botsort`](#botsort) | Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022 |
| [`hybridsort`](#hybridsort) | Yang et al., "Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking", AAAI 2024 (arXiv 2308.00783) |
| [`boosttrack`](#boosttrack) | Stanojevic and Todorovic, "BoostTrack++: using tracklet information to detect more objects in multiple object tracking", Filomat 2025 (arXiv 2408.13003) |
| [`tracktrack`](#tracktrack) | Shim et al., "Focusing on Tracks for Online Multi-Object Tracking", CVPR 2025 |

The presets share one engine and do not copy every part of their papers. Each section lists the main
differences.

Pass options by name. These two lines make the same tracker:

```python
import tracky

tracker = tracky.Tracker("bytetrack", fps=30, max_unseen_s=2.0)
tracker = tracky.Tracker(tracky.presets.bytetrack(max_unseen_s=2.0), fps=30)
```

Every preset also accepts:

- [`camera=`](moving-cameras.md) in `update`, for a moving camera
- [`geometry="oriented"`](rotated-boxes.md), for rotated boxes

`tracky`, `botsort`, `hybridsort`, `boosttrack` and `tracktrack` can use appearance, and `deepocsort`
always uses appearance. They then need [embeddings](reid.md). Changing an `appearance_` option
while appearance is off raises `ConfigError`, because it would have no effect. The `tracky` preset
also allows `appearance_keep` and `appearance_refresh_s` when `reid=True`; its other `appearance_`
options still need `appearance=True`.

In the tables, "Source" says where a default comes from: the preset's paper, another paper, or us.
"Strong", "weak", "tentative" and "lost" are explained in
[How a frame is processed](config.md#how-a-frame-is-processed).

## `tracky`

This is our own method, not a published one. It compares boxes by overlap and height
(`IoU() * HeightOverlap()`) and predicts motion with a Kalman filter. Each frame goes through up to
five stages:

| Stage | Detections | Tracks | What it is for |
|---|---|---|---|
| 1 | Strong | Confirmed and lost | Most matches |
| 2 | Weak | Confirmed | Objects that are partly hidden |
| 3 | Strong, left over | Tentative | New objects |
| 4. Rescue | Strong, left over | Tentative and confirmed | Objects that moved too far: each side of the boxes grows by `rescue_buffer` |
| 5. Re-entry | Strong, left over | Lost at the image border during a camera pan | People who come back into view |

Stage 1 takes lost tracks only when `max_unseen_s` is above 0. With `reid=True`, a last stage
matches lost tracks by [looks alone](reid.md).

The stage similarities and minimums are:

| Stage | Similarity | `min_similarity` |
|---|---|---|
| 1 | `IoU() * HeightOverlap()` | `min_iou` |
| 2 | `IoU() * HeightOverlap()` | `weak_min_iou` |
| 3 | `IoU() * HeightOverlap()` | `tentative_min_iou` |
| 4 | `IoU(buffer=rescue_buffer) * HeightOverlap()` | `min_iou` |
| 5 | `IoU(buffer=0.3, track_box="last_seen") * HeightOverlap()` | 0.05 |

The motion is `ConstantVelocity(position_noise=0.25, noise_by_score=True, freeze_lost_size=True)`.
`noise_score_scale` and `noise_score_floor` keep their defaults of 2.5 and 0.25. Detections with a
low score move a track less, the size of a lost box stays fixed, and no new track starts on top of
a live one.

Stage 5 needs the size of your frames. Without `image_size=(width, height)`, it stays off and
everything else works:

```python
tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))
```

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | BoT-SORT |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | BoT-SORT |
| `min_iou` | 0.2 | 0 to below 1 | ours: first and rescue stages |
| `weak_min_iou` | 0.5 | 0 to below 1 | ours: weak stage |
| `tentative_min_iou` | 0.3 | 0 to below 1 | ours: tentative stage |
| `rescue_buffer` | 0.5 | 0 to 100, 0 turns the rescue stage off | ours, from C-BIoU |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.5 | 0 or more, seconds | ours |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization |
| `fade_s` | 0.0 | 0 or more, seconds | ours, from decision 0006; 0 turns fading off, and then `fade_to` must be left at its default |
| `fade_to` | 0.5 | 0 to 1 | ours, from decision 0006; only with `fade_s` above 0 |
| `reentry_unseen_s` | 8.0 | 0 or more, seconds | ours: how long a track lost at a border while the camera pans is kept for re-entry; 0 removes the re-entry stage. Needs `image_size` in `Tracker` and `camera=` in `update` to act |
| `reentry_margin` | 0.0 | at least 0 and below 0.5 | ours: fraction of image width and height that counts as the border; 0 means the box edge crosses the image edge |
| `reentry_min_pan` | 0.35 | 0 or more, box heights per second | ours: camera pan speed above which a border loss is flagged away |
| `reentry_pan_tau_s` | 3.0 | above 0, seconds | ours: time constant of the pan speed smoothing |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance`, `appearance_distance`, `appearance_min_iou` | `False`, 0.25, 0.5 | as in `botsort` | paper, as in `botsort`; used by the first and tentative stages |
| `appearance_keep` | 0.9 | 0 to 1 | paper: weight of a track's old embedding against a new one; also used by `reid=True` |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; allowed with `appearance=True` or `reid=True`; see [Selective ReID](reid.md#let-tracky-call-your-model) |
| `reid` | `False` | `True`, `False` | ours: find lost objects again by their looks alone, even in another place; adds a final `Appearance` stage for lost tracks to strong detections; needs `embeddings=` and `max_unseen_s` above 0 |
| `reid_min_similarity` | 0.75 | 0 to below 1 | ours: the cosine a re-identification pair must exceed; 0.75 is BoT-SORT's `1-0.25` cosine distance |

Setting `weak_score` equal to `strong_score` removes stage 2, `confirm_hits=1` removes stage 3,
`rescue_buffer=0` removes stage 4 and `reentry_unseen_s=0` removes stage 5. Some options depend on
others: `fade_to` needs `fade_s` above 0, `reid_min_similarity` needs `reid=True`, and `reid=True`
needs `max_unseen_s` above 0.

### Limits of `tracky`

- We chose the stages and values on the same MOT17, MOT20, DanceTrack and SportsMOT videos that we
  use as a [benchmark](benchmark.md), so expect smaller margins on other videos.
- With MOT17's public boxes, it scored 54.61 HOTA on SDP and 48.62 on FRCNN, close to `tracktrack`.
- Re-entry only acts when `camera=` shows that the camera pans faster than `reentry_min_pan`. Without that limit, keeping
  these tracks longer cost about 0.6 HOTA on MOT20 and 0.5 on MOT17.
- We have not measured the default of `reid_min_similarity` for re-identification. It comes from
  BoT-SORT's distance limit. The stage compares every lost track with every unmatched strong
  detection, so it gets slower with many of both.
- Fading is off by default. At 10 frames per second in crowds, it narrowly missed our acceptance
  threshold.

## `sort` and `bytetrack`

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
| `min_iou` | 0.2 | 0 to below 1 | paper, strong stage |
| `weak_min_iou` | 0.5 | 0 to below 1 | ours: the paper uses one threshold for both stages |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours: the paper has no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |

Two stages: strong detections first, then weak ones against the tentative and confirmed tracks left over. When `confirm_hits=1`, no tentative tracks exist, so the weak stage matches confirmed tracks only. Weak detections never revive lost tracks; this is ours, as the ByteTrack paper matches them against all remaining tracks. New tracks that overlap a live track by more than `new_track_max_iou` are suppressed.

In `sort`, `bytetrack` and `ocsort` the motion noise is [ours](motion-noise.md). These presets also
differ from the papers in other ways. The motion model tracks width and height, where the SORT
paper tracks area and a fixed aspect ratio. Pairs below the minimum IoU are left
out before matching, not rejected afterwards. The defaults are also not the
settings released by the ByteTrack authors.

## `botsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | paper |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | paper |
| `min_iou` | 0.2 | 0 to below 1 | paper, first stage |
| `weak_min_iou` | 0.5 | 0 to below 1 | ours: the paper uses one threshold for both stages |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours: the paper has no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | paper: the first stage prefers similar embeddings (3.3); needs `embeddings=` |
| `appearance_distance` | 0.25 | 0 to 2 | paper, Eq. 12: a pair counts for appearance below this cosine distance |
| `appearance_min_iou` | 0.5 | 0 to below 1 | paper, Eq. 13: and only above this similarity |
| `appearance_keep` | 0.9 | 0 to 1 | paper: the weight of a track's old embedding against a new one |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](reid.md#let-tracky-call-your-model) |

The `appearance_` options have no effect without `appearance=True`, so changing one from
its default without it is an error.

Two stages, as in `bytetrack`. The weak stage matches tentative and confirmed tracks; with
`confirm_hits=1` it matches confirmed tracks only. The motion noise is [ours](motion-noise.md). With
`appearance=True` the first stage also prefers pairs whose embeddings are similar, and
`update` then takes `embeddings=`. See [Appearance](reid.md#matching-rules).

The camera's motion is not a tracker option. Pass it to `update` as `camera=`, as described in
[Moving cameras](moving-cameras.md#moving-cameras), including the `size` option of `CameraMotion`.
Without `camera=`, `botsort` differs from `bytetrack` only in that a new track needs a score above
0.7 instead of 0.6.

## `ocsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | paper |
| `min_iou` | 0.3 | 0 to below 1 | paper, first two stages |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | paper |
| `direction_steps` | 3 | 1 to 30 | paper |
| `direction_min_shift` | 1 | 0 to 100, in box sizes; 0 gives the paper's rule | ours |
| `rescue_buffer` | 0.5 | 0 to 100, 0 turns the rescue stage off | ours, from C-BIoU |
| `rescue_min_iou` | 0.2 | 0 to below 1 | ours |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours: the paper's Algorithm 1 has no probation, but its KITTI experiments mention SORT's minimum hits |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |

The first stage compares predicted boxes and uses [`Direction`](config.md#direction). The
second compares the detections left over with where each track was
[last seen](config.md#match). A final rescue stage compares strong detections with tentative and confirmed tracks on boxes enlarged by `rescue_buffer`, as in C-BIoU; when `confirm_hits=1`, only confirmed tracks exist for that stage. The Kalman filter has [`replay_gaps`](config.md#constantvelocity)
on.

`direction_min_shift` is ours, not the paper's. With the default 1, the direction only counts for objects
that move a whole box size within `direction_steps` matches, so it rarely acts on people who walk. Raise it if people who stand still keep
changing ID. On made-up crowds, 0 gave about 3.2 times the ID switches of the default 1,
and `direction_weight=0` gave slightly fewer in total, so compare both on your own video
(see [`benchmarks.direction_shift`](../benchmarks/README.md)).

## `deepocsort`

`deepocsort` is `ocsort` with appearance. The first stage also gives a bonus to pairs whose embeddings
stand out, and each track's embedding is updated with a weight that depends on the score of the
detection (paper, 3.3 and 3.4). The second stage still uses boxes only, as in the paper, and the
final rescue stage of `ocsort` follows it. `update` needs `embeddings=`. See [Appearance](reid.md#matching-rules).

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | OC-SORT, which Deep OC-SORT builds on |
| `min_iou` | 0.3 | 0 to below 1 | OC-SORT, first two stages |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | OC-SORT |
| `direction_steps` | 3 | 1 to 30 | OC-SORT |
| `direction_min_shift` | 1.0 | 0 to 100 | ours, not OC-SORT's: 0 gives its rule |
| `appearance_weight` | 0.75 | 0 to 10 | paper, its settings for the MOT benchmarks |
| `appearance_boost` | 0.5 | 0 to 2 | paper |
| `appearance_keep` | 0.95 | 0 to 1 | paper: the weight of the old embedding, before the score adapts it |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](reid.md#let-tracky-call-your-model) |
| `rescue_buffer` | 0.5 | 0 to 100, 0 turns the rescue stage off | ours, from C-BIoU |
| `rescue_min_iou` | 0.2 | 0 to below 1 | ours |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |

## `cbiou`

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | ours |
| `buffers` | `(0.3, 0.5)` | two numbers from 0 to 100, the small one first | the paper's example values (Fig. 4); it tunes them per dataset |
| `min_iou` | 0.3 | 0 to below 1, both stages | ours |
| `motion_steps` | 5 | 1 to 30 | paper: 2 to 5 |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | ours: the paper does not name a probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `same_class` | `True` | `True`, `False` | ours |

Two stages on IoU of enlarged boxes, first with the small buffer and then with the
large one. Motion is [`AverageVelocity`](config.md#averagevelocity).

## `sfsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.82 | `weak_score` to 1 | paper |
| `weak_score` | 0.3 | 0 to `strong_score` | paper |
| `new_track_score` | 0.7 | 0 to 1; the level in use is never below the strong level; with `adapt_to_crowd=False`, values below `strong_score` are raised to it | paper |
| `min_similarity` | 0.5 | 1/3 to below 1, first stage | paper |
| `min_iou` | 0.9 | 0 to below 1, second stage | paper |
| `adapt_to_crowd` | `True` | `True`, `False` | paper |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | paper |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper |
| `edge_margin` | 0.1 | 0 to below 0.5, 0 turns it off | paper |
| `edge_unseen_s` | 0.7 | 0 or more, seconds | paper |
| `same_class` | `True` | `True`, `False` | ours |

The first stage matches strong detections with [`BBSI`](config.md#match), the second weak
ones with IoU. There is no motion model ([`Stationary`](config.md#stationary)).

With `adapt_to_crowd`, three limits change with the number of objects in the
frame. For every tenfold increase, `strong_score` goes down by 0.10,
`new_track_score` up by 0.10 and `min_similarity` up by 0.05. So with 10
detections a strong one is above 0.72, and a new track needs a score above 0.8.
The configured `new_track_score` may be below `strong_score`, because the level in use
is never below the strong one. With `adapt_to_crowd=False`, a `new_track_score` below
`strong_score` is raised to it.

`sfsort` treats tracks lost near the edge of the picture differently, so it needs
the size of your frames in pixels. Without it, you get a `ConfigError`. Pass
`image_size`, or set `edge_margin=0`.

```python
crowd = tracky.Tracker("sfsort", fps=30, image_size=(1920, 1080))
```

## `hybridsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | ours |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | ours |
| `min_iou` | 0.3 | 0 to below 1 | from `ocsort` |
| `weak_min_iou` | 0.5 | 0 to below 1 | ours: the weak stage's minimum |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours, 2; `ocsort` has no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | from `ocsort` |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | from `ocsort` |
| `direction_steps` | 3 | 1 to 30 | from `ocsort` |
| `confidence_weight` | 0.2 | 0 to 1, 0 turns it off | ours, from Hybrid-SORT's confidence cue |
| `rescue_buffer` | 0.5 | 0 to 100, 0 turns the rescue stage off | ours, from C-BIoU |
| `rescue_min_iou` | 0.2 | 0 to below 1 | ours |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | ours: the first stage prefers similar embeddings by Deep OC-SORT's bonus (3.4); needs `embeddings=` |
| `appearance_weight` | 0.75 | 0 to 10 | Deep OC-SORT, section 3.4 |
| `appearance_boost` | 0.5 | 0 to 2 | Deep OC-SORT, section 3.4 |
| `appearance_keep` | 0.95 | 0 to 1 | Deep OC-SORT, section 3.3: weight of the old embedding, before the score adapts it |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](reid.md#let-tracky-call-your-model) |

Strong detections are matched first on `IoU() * HeightOverlap()`, preferring direction
and [`Confidence`](config.md#confidence), then weak detections on the same product with
[`Confidence`](config.md#confidence) against tentative and confirmed tracks; with
`confirm_hits=1` only confirmed tracks exist, so the weak stage matches those. Then leftover strong
detections match
`IoU(track_box="last_seen") * HeightOverlap()`, and finally a rescue stage on
`IoU(buffer=rescue_buffer) * HeightOverlap()` for tentative and confirmed tracks. Motion is
[`ConstantVelocity`](config.md#constantvelocity) with `replay_gaps=True`. The direction uses the
default `min_shift` of 1 box size. Equal `weak_score` and `strong_score` means there is no
weak stage, and `rescue_buffer=0` removes the rescue stage. The `appearance_` options have
no effect without `appearance=True`, so changing one from its default without it is an error;
`appearance=True` uses Deep OC-SORT's bonus and score-weighted memory, not a separate
model, and `update` then needs `embeddings=`.

The preset simplifies two cues of the paper. Confidence is the score of the latest match, not a
predicted one, and direction uses the box centers over one interval, not the four corners over several.

## `boosttrack`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | ours |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | ours |
| `min_iou` | 0.25 | 0 to below 1 | ours |
| `buffer` | 0.15 | 0 to 100 | ours |
| `confirm_hits` | 3 | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `shape_weight` | 0.25 | 0 to 10, 0 turns it off | ours, from BoostTrack++'s shape similarity cue |
| `mahalanobis_weight` | 0.25 | 0 to 10, 0 turns it off | ours, from BoostTrack++'s motion-uncertainty cue |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | ours: the stage prefers similar embeddings by Deep OC-SORT's bonus (3.4); needs `embeddings=` |
| `appearance_weight` | 0.75 | 0 to 10 | Deep OC-SORT, section 3.4 |
| `appearance_boost` | 0.5 | 0 to 2 | Deep OC-SORT, section 3.4 |
| `appearance_keep` | 0.95 | 0 to 1 | Deep OC-SORT, section 3.3: weight of the old embedding, before the score adapts it |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](reid.md#let-tracky-call-your-model) |

One stage takes strong and weak detections (`dets="any"`) on `IoU(buffer=buffer)` with
minimum `min_iou`, preferring [`Shape`](config.md#shape) and [`Mahalanobis`](config.md#mahalanobis). Setting
either weight to 0 turns that cue off. Motion is [`ConstantVelocity`](config.md#constantvelocity)
without gap replay. With `appearance=True`, the stage also prefers pairs by
`AppearanceBonus`, and each track's memory is updated by the score of the detection
(`keep` 0.95); `update` then needs `embeddings=`. Without `appearance=True`, leave the other
`appearance_` options at their defaults.

The preset takes the shape and motion cues from BoostTrack++. It leaves out the paper's confidence boosts,
which decide there which weak detections may match, so weak detections match here without one.

## `tracktrack`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | ours |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | ours |
| `min_iou` | 0.2 | 0 to below 1 | ours |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | Track-Aware Initialization from the paper; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | ours: the confirmed and leftover stages prefer similar embeddings by BoT-SORT's floor (3.3); needs `embeddings=` |
| `appearance_distance` | 0.25 | 0 to 2 | BoT-SORT, Eq. 12 |
| `appearance_min_iou` | 0.5 | 0 to below 1 | BoT-SORT, Eq. 13 |
| `appearance_keep` | 0.9 | 0 to 1 | BoT-SORT: weight of a track's old embedding against a new one; only strong detections change it |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](reid.md#let-tracky-call-your-model) |

Confirmed tracks match strong detections first, then weak detections, then leftover strong
detections are offered to tentative and lost tracks (whichever exist: `confirm_hits` above 1
creates tentative tracks, and `max_unseen_s` above 0 keeps lost tracks). Every stage uses
`IoU() * HeightOverlap()` and [`ConstantVelocity`](config.md#constantvelocity) motion. New tracks
are suppressed by [`Lifecycle.new_track_max_iou`](config.md#lifecycle), as in TrackTrack's
Track-Aware Initialization. With `appearance=True`, the confirmed and leftover stages
prefer pairs by `AppearanceFloor`, and only strong detections change the memory (`keep` 0.9);
`update` then needs `embeddings=`. Without `appearance=True`, leave the other
`appearance_` options at their defaults.

Matching in stages is ours: the paper matches all tracks and detections jointly. The preset takes the
height-modulated overlap and Track-Aware Initialization from it.
