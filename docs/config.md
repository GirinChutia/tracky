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
2. The [motion model](#motion-models) says where each track is now. By default it
   keeps moving and resizing at the same speed.
3. It sorts detections by score into **strong**, **weak** and **ignored**.
4. It runs the **match stages** in order. A stage compares the tracks' boxes with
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

The table below is for `sort` and `bytetrack` and their settings. For the other
presets and what they add, see [Which preset](#which-preset).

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

| Preset | Paper |
|---|---|
| `sort` | Bewley et al., "Simple Online and Realtime Tracking", 2016 |
| `bytetrack` | Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", 2022 |
| `ocsort` | Cao et al., "Observation-Centric SORT", 2023 |
| `deepocsort` | Maggiolino et al., "Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification", 2023 |
| `cbiou` | Yang et al., "Hard to Track Objects with Irregular Motions and Similar Appearances? Make It Easier by Buffering the Matching Space", 2023 |
| `sfsort` | Morsali et al., "SFSORT: Scene Features-based Simple Online Real-Time Tracker", 2024 |
| `botsort` | Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022, with appearance as an option |
| `tracky` | Ours, not published: `botsort` with fading of lost tracks, see [decision 0006](decisions/0006-tracky-preset.md); `reid=True` adds appearance-only re-identification, see [decision 0007](decisions/0007-appearance-only-reid.md) |
| `hybridsort` | Yang et al., "Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking", AAAI 2024 (arXiv 2308.00783), with appearance as an option |
| `boosttrack` | Stanojevic and Todorovic, "BoostTrack++", MVA 2024 (arXiv 2408.13003), with appearance as an option |
| `tracktrack` | Shim et al., "Focusing on Tracks for Online Multi-Object Tracking", CVPR 2025 (arXiv 2411.15838), with appearance as an option |

By default they need only boxes, scores and classes; appearance (`botsort(appearance=True)`,
`deepocsort`, `hybridsort(appearance=True)`, `boosttrack(appearance=True)`,
`tracktrack(appearance=True)` and `tracky(reid=True)`) also needs `embeddings=`. `botsort` and
`tracky` also take the camera's motion as `camera=` in `update`; see
[Moving cameras](quickstart.md#moving-cameras).

### Which preset

This table says what each preset does differently. It does not say which one is
more accurate on your video, so compare them there.

| If | Consider | Because | Keep in mind |
|---|---|---|---|
| You have no particular tracker in mind, and your detector rarely misses an object | `tracky` | A track that lost its object no longer takes the detections of others so easily: 20 to 36% fewer id switches than `botsort` and `bytetrack` in our simulated tests, 22% fewer than `botsort` on MOT17 with camera motion and its better detector (16% without camera motion) | Ours, not a published method. With a detector that often misses objects it can be worse: on MOT17 with the weaker one, HOTA was 0.6 lower than `botsort` ([accuracy](accuracy.md#the-tracky-preset)) |
| Your detector often misses objects | `botsort` | Lost tracks keep their full weight, so they are found again more easily | More id switches in crowds |
| You want a published method | `bytetrack` | Weak detections can keep a track going | It has two score levels to suit to your detector |
| You want the fewest rules | `sort` | One stage, and a track is removed at its first miss | A missed detection gives a new id |
| Objects stop, turn or change speed while hidden | `ocsort` | It also looks where a track was last seen, and it corrects the track's speed when the track is found again | One score level: detections at or below `min_score` are ignored |
| The camera pans, zooms or turns | `botsort` with `camera=` | Tracks move with the camera before they are predicted | Without `camera=`, it is `bytetrack` with a higher bar for new tracks |
| Objects move irregularly, so predicted and detected boxes barely overlap | `cbiou` | Boxes are enlarged before comparing, a little first and then more | Larger boxes also overlap more wrong detections |
| The number of objects varies a lot, or you do not want a motion model | `sfsort` | Its score levels and first limit change with the number of objects | A track stays where it was last seen, so a hidden object that moves on may not be matched again |
| You want a published method with weak detections and vertical overlap | `hybridsort` | Strong and weak detections are matched on IoU times height overlap, with confidence and direction preferences | Optional appearance is Deep OC-SORT's bonus, not Hybrid-SORT's own appearance model |
| Detected box shapes vary, or predicted boxes are uncertain | `boosttrack` | `Shape` and `Mahalanobis` rank overlapping pairs in one stage over strong and weak detections | Optional appearance is Deep OC-SORT's bonus |
| New tracks should not start on top of objects already tracked | `tracktrack` | Confirmed tracks match first, and `new_track_max_iou` suppresses new tracks that overlap non-lost tracks | A low threshold can suppress a genuine new object beside an existing one |

### `sort` and `bytetrack`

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

In `sort`, `bytetrack` and `ocsort` the motion noise is [ours](motion-noise.md). Two further things
differ from the papers. The motion model tracks width and height, where the SORT
paper tracks area and a fixed aspect ratio. Pairs below the minimum IoU are left
out before matching, not rejected afterwards. The defaults are also not the
settings released by the ByteTrack authors.

### `botsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | paper |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | paper |
| `min_iou` | 0.2 | 0 to below 1, both stages | paper for the first stage, ours for the second |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | paper |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | paper: the first stage prefers similar embeddings (3.3); needs `embeddings=` |
| `appearance_distance` | 0.25 | 0 to 2 | paper, Eq. 12: a pair counts for appearance below this cosine distance |
| `appearance_min_iou` | 0.5 | 0 to below 1 | paper, Eq. 13: and only above this similarity |
| `appearance_keep` | 0.9 | 0 to 1 | paper: the weight of a track's old embedding against a new one |

The `appearance_` options have no effect without `appearance=True`, and passing one
with another value is an error.

Two stages, as in `bytetrack`. The motion noise is [ours](motion-noise.md). With
`appearance=True` the first stage also prefers pairs whose embeddings are similar, and
`update` then takes `embeddings=`. See [Appearance](#appearance).

The camera's motion is not a tracker option. Pass it to `update` as `camera=`, as described in
[Moving cameras](quickstart.md#moving-cameras). Without it, `botsort` is `bytetrack` with a
new track needing a score above 0.7 instead of 0.6, so the two differ only in new tracks.

`CameraMotion` has one option of its own, `size` (default 640): the longer side, in pixels,
that its images are shrunk to before they are measured. It takes 64 to 4096.

### `tracky`

Ours, not a published method: `botsort` with fading trust in lost tracks and optional
appearance-only re-identification. A lost track counts for less the longer it is unseen,
down to `fade_to`. Many id switches happen when a track that lost its person takes the
detection of someone who is still tracked, and this makes that less likely. The reasons
and the tests are in [decision 0006](decisions/0006-tracky-preset.md). With `reid=True`, a
final stage matches lost tracks to strong detections by their looks alone, even far from
the predicted box; see [decision 0007](decisions/0007-appearance-only-reid.md).

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | paper |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | paper |
| `min_iou` | 0.2 | 0 to below 1, both stages | paper for the first stage, ours for the second |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | paper; 3 is steadier, but drops 2 to 3% of the correct boxes in our tests |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `fade_s` | 1.0 | 0 or more, seconds | ours, from our tests; 0 gives `botsort`, and then `fade_to` must be left at its default |
| `fade_to` | 0.5 | 0 to 1 | ours, from our tests; only with `fade_s` above 0 |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance`, `appearance_distance`, `appearance_min_iou` | `False`, 0.25, 0.5 | as in `botsort` | paper, as in `botsort` |
| `appearance_keep` | 0.9 | 0 to 1 | paper: weight of a track's old embedding against a new one; also used by `reid=True` |
| `reid` | `False` | `True`, `False` | ours: find lost people again by their looks alone, even in another place; adds a final `Appearance` stage for lost tracks to strong detections; needs `embeddings=` and `max_unseen_s` above 0 |
| `reid_min_similarity` | 0.75 | 0 to below 1 | ours: the cosine a re-identification pair must exceed; 0.75 is BoT-SORT's `1 - 0.25` cosine distance |

The camera's motion is given to `update` as `camera=`, as with `botsort`.

`tracky(fade_s=0, fade_to=0.2)` is an error: with fading off `fade_to` has no effect, so
leave it at 0.5. `reid_min_similarity` needs `reid=True`, and `reid=True` needs
`max_unseen_s` above 0. `appearance_keep` may be set with `reid=True` alone;
`appearance_distance` and `appearance_min_iou` still need `appearance=True`.

#### Limits

- The tests used simulated detections: jitter, misses, partial, duplicate, merged and false
  boxes, on MEVA annotations and on made-up crowds. On MOT17, run once afterwards, it did better than
  `botsort` with the detector that misses few people and worse with the one that misses many:
  see [accuracy](accuracy.md#the-tracky-preset).
- At 10 frames per second on crowds, the rule was missed by 0.05 HOTA in the worst detector
  quality.
- With `max_unseen_s` of 3, people hidden for 2.5 s kept their id about half the time, against
  91 to 100% without fading. Keep `max_unseen_s` at its default unless you need longer.
- `new_track_score` of 0.7 instead of 0.6 costs 4 to 7% of the correct boxes in the simulation,
  and gives fewer false tracks.
- `reid=True` only sees unmatched lost tracks and unmatched strong detections, and is still
  bounded by `max_unseen_s` (`edge_unseen_s` near the edge) and by predictions that leave the
  usable coordinate range. It compares every such pair, so cost grows with lost tracks times
  strong detections times the embedding size. Its 0.75 default is BoT-SORT's cosine distance,
  not measured for re-identification.

### `ocsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | paper |
| `min_iou` | 0.3 | 0 to below 1 | paper, both stages |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | paper |
| `direction_steps` | 3 | 1 to 30 | paper |
| `direction_min_shift` | 1 | 0 to 100, in box sizes; 0 gives the paper's rule | ours |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | ours: the paper's Algorithm 1 has no probation, but its KITTI experiments mention SORT's minimum hits |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `same_class` | `True` | `True`, `False` | ours |

The first stage compares predicted boxes and uses [`Direction`](#direction). The
second compares the detections left over with where each track was
[last seen](#match). The Kalman filter has [`replay_gaps`](#constantvelocity)
on.

`direction_min_shift` is ours, not the paper's. Raise it if people who stand still keep
changing id. On made-up crowds, 0 gave about 3.2 times the id switches of the default 1,
and `direction_weight=0` gave slightly fewer in total, so compare both on your own video
(see [`benchmarks.direction_shift`](../benchmarks/README.md)).

### `deepocsort`

It is `ocsort` with appearance. The first stage also gives a bonus to pairs whose embeddings
stand out, and each track's embedding is updated with a weight that depends on the score of the
detection (paper, 3.3 and 3.4). The second stage still uses boxes only, as in the paper, and
`update` needs `embeddings=`. See [Appearance](#appearance).

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | OC-SORT, which Deep OC-SORT builds on |
| `min_iou` | 0.3 | 0 to below 1, both stages | OC-SORT |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | OC-SORT |
| `direction_steps` | 3 | 1 to 30 | OC-SORT |
| `direction_min_shift` | 1.0 | 0 to 100 | ours, not OC-SORT's: 0 gives its rule |
| `appearance_weight` | 0.75 | 0 to 10 | paper, its settings for the MOT benchmarks |
| `appearance_boost` | 0.5 | 0 to 2 | paper |
| `appearance_keep` | 0.95 | 0 to 1 | paper: the weight of the old embedding, before the score adapts it |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `same_class` | `True` | `True`, `False` | ours |

### `cbiou`

| Option | Default | Range | Source |
|---|---|---|---|
| `min_score` | 0.6 | 0 to 1 | ours |
| `buffers` | `(0.3, 0.5)` | two numbers from 0 to 100, the small one first | the paper's example values (Fig. 4); it tunes them per dataset |
| `min_iou` | 0.3 | 0 to below 1, both stages | ours |
| `motion_steps` | 5 | 1 to 30 | paper: 2 to 5 |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | ours: the paper names no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `same_class` | `True` | `True`, `False` | ours |

Two stages on IoU of enlarged boxes, first with the small buffer and then with the
large one. Motion is [`AverageVelocity`](#averagevelocity).

### `sfsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.82 | `weak_score` to 1 | paper |
| `weak_score` | 0.3 | 0 to `strong_score` | paper |
| `new_track_score` | 0.7 | 0 to 1; raised to `strong_score` if it is below it | paper |
| `min_similarity` | 0.5 | 1/3 to below 1, first stage | paper |
| `min_iou` | 0.9 | 0 to below 1, second stage | paper |
| `adapt_to_crowd` | `True` | `True`, `False` | paper |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | paper |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper |
| `edge_margin` | 0.1 | 0 to below 0.5, 0 turns it off | paper |
| `edge_unseen_s` | 0.7 | 0 or more, seconds | paper |
| `same_class` | `True` | `True`, `False` | ours |

The first stage matches strong detections with [`BBSI`](#match), the second weak
ones with IoU. There is no motion model ([`Stationary`](#stationary)).

With `adapt_to_crowd`, three limits change with the number of objects in the
frame. For every tenfold increase, `strong_score` goes down by 0.10,
`new_track_score` up by 0.10 and `min_similarity` up by 0.05. So with 10
detections a strong one is above 0.72, and a new track needs a score above 0.8.
That is why `new_track_score` may be below `strong_score` here: the level in use
is never below the strong one. With `adapt_to_crowd=False`, a `new_track_score` below
`strong_score` is raised to it, so the level in use is never below the strong one
there either.

`sfsort` treats tracks lost near the edge of the picture differently, so it needs
the size of your frames in pixels. Without it, you get a `ConfigError`. Pass
`image_size`, or set `edge_margin=0`.

```python
crowd = tracky.Tracker("sfsort", fps=30, image_size=(1920, 1080))
```

### `hybridsort`

| Option | Default | Range | Source |
|---|---|---|---|
| `strong_score` | 0.6 | `weak_score` to 1 | ours |
| `weak_score` | 0.1 | 0 to `strong_score` | ours |
| `new_track_score` | 0.7 | `strong_score` to 1 | ours |
| `min_iou` | 0.3 | 0 to below 1 | from `ocsort` |
| `confirm_hits` | 1 (no trial period) | 1 to 1,000,000 | from `ocsort`: no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | from `ocsort` |
| `direction_weight` | 0.2 | 0 to 10, 0 turns it off | from `ocsort` |
| `direction_steps` | 3 | 1 to 30 | from `ocsort` |
| `confidence_weight` | 0.2 | 0 to 1, 0 turns it off | ours, from Hybrid-SORT's confidence cue |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance` | `False` | `True`, `False` | ours: the first stage prefers similar embeddings by Deep OC-SORT's bonus (3.4); needs `embeddings=` |
| `appearance_weight` | 0.75 | 0 to 10 | Deep OC-SORT, section 3.4 |
| `appearance_boost` | 0.5 | 0 to 2 | Deep OC-SORT, section 3.4 |
| `appearance_keep` | 0.95 | 0 to 1 | Deep OC-SORT, section 3.3: weight of the old embedding, before the score adapts it |

Strong detections are matched first on `IoU() * HeightOverlap()`, preferring direction
and [`Confidence`](#confidence), then weak detections on the same product with
[`Confidence`](#confidence), then leftover strong detections with
`IoU(track_box="last_seen") * HeightOverlap()`. Motion is
[`ConstantVelocity`](#constantvelocity) with `replay_gaps=True`. The direction uses the
default `min_shift` of 1 box size. Equal `weak_score` and `strong_score` means there is no
weak stage. The `appearance_` options have no effect without `appearance=True`, and
passing one with another value is an error; `appearance=True` uses Deep OC-SORT's bonus
and score-weighted memory, not a separate model, and `update` then needs `embeddings=`.

### `boosttrack`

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

One stage takes strong and weak detections (`dets="any"`) on `IoU(buffer=buffer)` with
minimum `min_iou`, preferring [`Shape`](#shape) and [`Mahalanobis`](#mahalanobis). Setting
either weight to 0 turns that cue off. Motion is [`ConstantVelocity`](#constantvelocity)
without gap replay. With `appearance=True`, the stage also prefers pairs by
`AppearanceBonus`, and each track's memory is updated by the score of the detection
(`keep` 0.95); `update` then needs `embeddings=`, and the other `appearance_` options must
be left at their defaults unless `appearance=True` is set.

### `tracktrack`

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

Confirmed tracks match strong detections first, then weak detections, then leftover strong
detections are offered to tentative and lost tracks (whichever exist: `confirm_hits` above 1
creates tentative tracks, and `max_unseen_s` above 0 keeps lost tracks). Every stage uses
`IoU() * HeightOverlap()` and [`ConstantVelocity`](#constantvelocity) motion. New tracks
are suppressed by [`Lifecycle.new_track_max_iou`](#lifecycle), as in TrackTrack's
Track-Aware Initialization. With `appearance=True`, the confirmed and leftover stages
prefer pairs by `AppearanceFloor`, and only strong detections change the memory (`keep` 0.9);
`update` then needs `embeddings=`, and the other `appearance_` options must be left at
their defaults unless `appearance=True` is set.

## Appearance

Appearance helps where boxes alone cannot tell people apart: people who cross, or a hidden
person who reappears somewhere else. Pass one row of numbers for each detection, from any
model you choose, to `update(..., embeddings=...)`. [Appearance embeddings](reid.md) covers
`tracky.reid`, which makes crops and runs your own ONNX model with the `tracky[onnx]` extra;
no model weights are included. The [quickstart](quickstart.md#appearance) has examples.

There are two ways to use appearance:

- **Among overlapping boxes.** `AppearanceFloor` (BoT-SORT, `botsort(appearance=True)`) and
  `AppearanceBonus` (Deep OC-SORT, `deepocsort`) go in a stage's `prefer`. They only choose
  among the pairs whose boxes already overlap enough and never change which pairs may match.
  A hidden person who reappears somewhere else is not found. The rules are in
  [`docs/decisions/0005-appearance.md`](decisions/0005-appearance.md).
- **By looks alone.** `Appearance()` is a similarity with no spatial gate. It compares a
  track's memory with a detection's embedding wherever the boxes are, and `min_similarity`
  decides which pairs match. `tracky(reid=True)` adds a final stage that matches lost tracks
  to strong detections this way. The rules are in
  [`docs/decisions/0007-appearance-only-reid.md`](decisions/0007-appearance-only-reid.md).

A config with appearance does three things:

- It keeps one vector per track, its memory. Each strong detection that matches a track moves
  the memory towards its embedding: `keep` is the weight of the old memory, and the rest is the
  new embedding. Weak detections never change the memory. A row of zeros means "no embedding
  for this detection".
- A stage with `AppearanceFloor` or `AppearanceBonus` prefers some pairs. `AppearanceFloor`
  counts a pair with similar appearance at least as much as its spatial similarity.
  `AppearanceBonus` raises a pair whose appearance stands out among the others. Neither changes
  which pairs may match.
- A stage with `Appearance()` matches by the cosine of the track's memory and the detection's
  embedding alone: `max(0, clamp(dot(a, b), -1, 1))`. The result must be strictly above
  `min_similarity`. A pair where either side has no vector never matches. `same_class` still
  applies, and `Appearance() * Score()` works. An `Appearance` stage does not fade, and cannot
  use `AppearanceFloor` or `AppearanceBonus`.

Rules for the input. The embeddings have one row for each row of `dets`, in the same order, and
the same number of values in every call until `reset()`, from 1 to 8192. Each row is scaled to
length 1 inside tracky. A value that is not finite is an error that names `embeddings`, and nothing
changes then. A config with appearance (including `tracky(reid=True)`) needs embeddings in every
call with detections, and a config without it refuses them, so that a missing embedding never
passes silently. A frame without
detections takes `[0, D]` or an empty list, and nothing else. If you compute embeddings only for strong
detections, give the others rows of zeros: with the presets only detections above `strong_score` (0.6)
are read, so those rows are never used.

Cost. Without appearance nothing is computed or stored. The floor compares only the pairs that
overlap. The bonus needs every pair of the first stage, so its cost grows with the number of
tracks times the number of detections, times the number of values per embedding. An `Appearance`
stage compares every selected track with every selected detection; in `tracky(reid=True)` that is
every unmatched lost track with every unmatched strong detection. Computing the embeddings is
usually the largest cost, and it is not counted here.

Memory. Each track with a vector takes one of `D` numbers at 4 bytes: tracks x D x 4 bytes, so
32 KB per track at `D` 8192, and removing a track frees its memory for the next one. A frame copies
its embeddings, dets x D x 4 bytes, for the time of the call only.

What it gained on made-up crowds. `python -m benchmarks.appearance` plays crowds of 40 people
who cross and hide, for 300 frames, four crowds per noise level, with embeddings of 128 values
whose noise is 0.3, 0.7 or 1.5 times the length of the object's look. ID switches:

| ID switches | noise 0.3 | noise 0.7 | noise 1.5 | total |
|---|---|---|---|---|
| `botsort` | 248 | 248 | 248 | 744 |
| `botsort` with appearance | 242 | 242 | 248 | 732 |
| `ocsort` (`deepocsort` without appearance) | 258 | 258 | 258 | 774 |
| `deepocsort` | 237 | 241 | 241 | 719 |

On these crowds the gain is small: 2 % fewer switches for `botsort`, none at the highest noise,
and 7 % fewer for `deepocsort`. These are made-up crowds. Real video has not been measured, so
compare the two on your own video, counting ID switches with your own labels.

Time of one update with 512 values per embedding, the median of 20 updates, on an Apple silicon Mac
at a load of about 2. The embeddings are made before the time is taken:

| Preset | 100 boxes | 500 boxes |
|---|---|---|
| `botsort` without appearance | 0.006 to 0.007 ms | 0.032 ms |
| `botsort` with appearance | 0.039 ms | 0.19 ms |
| `deepocsort` | 0.38 ms | 8.3 ms |

Before the storage and the speed-up of the appearance steps, `botsort` with appearance took 0.07 ms
and 0.36 ms, and `deepocsort` 0.42 ms and 9.0 ms. Removing a track used to move the `D` numbers of every
later track. With 1,000 boxes and a full table, eviction took 31 ms at `D` 512 and 462 ms at `D` 8192,
now 2.2 ms and 4.8 ms. The cost of `deepocsort` is in the bonus, which compares every pair.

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

`ocsort` covers this case in another way: its second stage looks where the track
was last seen.

```python
print(ids_used(tracky.presets.ocsort()))
```

```text
[1]
```

### Parts of different presets

The parts that the presets are made of can be combined. This is `bytetrack` with
another motion model, and with less patience near the edge of the picture:

```python
mixed = dataclasses.replace(
    base,
    motion=tracky.AverageVelocity(steps=3),
    lifecycle=tracky.Lifecycle(edge_margin=0.1, edge_unseen_s=0.5),
)
tracker = tracky.Tracker(mixed, fps=30, image_size=(1920, 1080))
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
| `motion` | `ConstantVelocity`, `AverageVelocity`, `Stationary` | `ConstantVelocity()` | [how tracks move between frames](#motion-models) |
| `lifecycle` | `Lifecycle` | `Lifecycle()` | when tracks are confirmed and removed |
| `same_class` | `True`, `False` | `True` | a track only matches detections of its own class |
| `appearance` | `AppearanceMemory` | `AppearanceMemory()` | how tracks keep their appearance; used by stages with an `Appearance` similarity or that prefer `AppearanceFloor` or `AppearanceBonus`, and other configs must leave it alone |

If `scores.weak` is below `scores.strong`, or `scores.strong_per_tenfold` is above 0,
at least one stage must take weak detections. A stage must also be able to find tracks: `tentative` exists only if
`confirm_hits` is above 1, and `lost` only if `max_unseen_s` is above 0, or
`edge_margin` and `edge_unseen_s` both are.

### `ScoreLevels`

These depend on your detector. Detectors differ in how high their scores are.

| Field | Unit and range | Default | Effect |
|---|---|---|---|
| `strong` | score, 0 to 1 | 0.6 | above this a detection is strong |
| `weak` | score, 0 to `strong` | 0.1 | above this, and not strong, it is weak; at or below, it is ignored |
| `new_track` | score, `strong` to 1 (0 to 1 if a value below is not 0) | same as `strong` | an unmatched strong detection above this starts a track |
| `strong_per_tenfold` | score, -1 to 1 | 0.0 (off) | added to `strong` for every tenfold increase in objects |
| `new_track_per_tenfold` | score, -1 to 1 | 0.0 (off) | the same for `new_track` |

The `..._per_tenfold` values help when one set of levels does not suit both empty
and crowded frames. The number of objects is the number of detections above
`weak` in the frame. 1 object adds nothing, 10 add the value once and 100 add it
twice. The adjusted `strong` stays from `weak` to 1, and the adjusted `new_track`
from the adjusted `strong` to 1.

Weak detections can keep a track going but never start one.

### `Match`

| Field | Range | Default | Effect |
|---|---|---|---|
| `dets` | `"strong"`, `"weak"`, `"any"` | `"strong"` | which detections the stage takes; `"any"` is strong and weak |
| `tracks` | any of `"tentative"`, `"confirmed"`, `"lost"` | all three | which tracks, by their state when the frame began |
| `similarity` | `IoU()`, `BBSI()` or `Appearance()`, alone or multiplied by `HeightOverlap` and/or `Score()` | `IoU()` | how a track and a detection are compared, 0 to 1 |
| `min_similarity` | 0 (1/3 with `BBSI`) to below 1 | 0.2 | a pair must be above this to match |
| `min_similarity_per_tenfold` | -1 to 1 | 0.0 (off) | added to `min_similarity` for every tenfold increase in objects, staying in its range |
| `prefer` | up to one each of `Direction`, `Confidence`, `Shape`, `Mahalanobis`, `AppearanceFloor`, `AppearanceBonus` | `()` | which allowed pairs to prefer, by their direction, confidence, shape, motion or appearance; the last two not with `Appearance()` |

| Term | Field | Unit and range | Default | Effect |
|---|---|---|---|---|
| `IoU` | `buffer` | fraction of box width or height, 0 to 100 | 0.0 | grows each side of both boxes before comparing, so near misses still overlap |
| | `track_box` | `"predicted"`, `"last_seen"` | `"predicted"` | compare with where the motion model puts the track, or with its latest matched detection |
| `BBSI` | none | | | IoU that also compares widths, heights and centres |
| `HeightOverlap` | none | | | multiplies by the vertical overlap along `y`: intersection over union, 0 to 1 |
| `Appearance` | none | | | cosine of the track's memory and the detection's embedding, clamped to 0 to 1; no spatial gate |
| `Score` | none | | | multiplies by the detection's score |

`HeightOverlap` is HIoU: the length of the boxes' intersection along `y` divided by the
length of their union along `y`, 0 when they do not overlap vertically. `IoU() *
HeightOverlap()` multiplies IoU by it; `Score()` can be multiplied in too, in any order
(the product keeps the measure first, then `HeightOverlap`, then `Score`). It only lowers
a similarity, so `min_similarity` applies to the final product. It uses the same track box
as the spatial measure, so `IoU(track_box="last_seen") * HeightOverlap()` compares the
last-seen box. It cannot be combined with `Appearance`, which has no boxes, and a product
can hold only one `HeightOverlap`; either raises `ConfigError`.

`track_box="last_seen"` helps when an object stopped or turned while it was
hidden and the prediction went elsewhere. It does not follow an object that kept
moving, so it is used as a later stage.

`BBSI` separates boxes that have about the same overlap but differ in shape or
centre. Boxes that do not overlap never match, and `min_similarity` must be at
least 1/3.

`Appearance` compares the track's [appearance memory](#appearancememory) with the detection's
embedding, both scaled to length 1: `max(0, clamp(dot(a, b), -1, 1))`. A pair must be strictly
above `min_similarity`; a missing vector on either side, a zero row or a track without a memory,
never matches. `same_class` still applies. It does not fade, and cannot be used with
`AppearanceFloor` or `AppearanceBonus` in `prefer`. `Appearance() * Score()` multiplies the
cosine by the detection's score. See [Appearance](#appearance).

Each similarity needs exactly one `IoU`, `BBSI` or `Appearance`. `min_similarity` applies to
the final product, so with `Score()` a low score, or with `HeightOverlap()` a low vertical
overlap, also makes a pair harder to match.

### `Direction`

Given as `Match(prefer=[tracky.Direction()])`. It never allows a pair that
`min_similarity` refuses. It only lowers the value of allowed pairs. Any angle above 0
lowers a pair, and a larger angle lowers it more: each counts `max(similarity -
per_radian * angle, similarity / 1000)`, where `angle`, 0 to pi, is between the way the
track was heading and the way to the detection. With an angle of 0 it changes nothing.
A track matched only once has no direction, and neither does one that moved less than
`min_shift`; they count as if the angle were 0.

On our made-up crowds the direction did not help in total. Turning it off gave 3,119 ID
switches against 3,125 with the default, and no more in any cell. `direction_weight=0` in
`ocsort` (or no `prefer`) turns it off, so compare the two on your own video.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `per_radian` | similarity per radian, 0 to 10 | 0.2 | direction counts for more against overlap |
| `steps` | matches, 1 to 30 | 3 | directions span more matches, so they are less noisy and follow turns later |
| `min_shift` | sizes of the track's latest box, 0 to 100 | 1 | a shorter movement of the track or of the pair has no direction; 0 counts every movement, as the paper does |

### `Confidence`

Given as `Match(prefer=[tracky.Confidence()])`. It never allows a pair that
`min_similarity` refuses. Each allowed pair's value gains
`weight * (1 - abs(track_score - det_score))`, where `track_score` is the score of the
track's latest matched detection and `det_score` is the detection's score. A perfect score
match gains `weight`; a difference of 1 gains 0. From Hybrid-SORT's confidence cue (TCM,
Yang et al., AAAI 2024).

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `weight` | similarity, 0 to 1 | 0.2 | a closer score match counts for more; 0 turns it off |

### `Shape`

Given as `Match(prefer=[tracky.Shape()])`. It never changes which pairs are allowed. Each
allowed pair's value gains `weight * exp(-(dw + dh))`, where
`dw = abs(track_width - det_width) / max(track_width, det_width)` and `dh` is the same for
heights; either is 0 when the larger size is not above 0. The value lies between `exp(-2)`
and 1 and is 1 for boxes of the same width and height. It uses the stage's track box:
the predicted box, or the last-seen box with `IoU(track_box="last_seen")`. From
BoostTrack++'s shape similarity cue.

| Field | Unit and range | Default | A higher value means |
|---|---|---|---|
| `weight` | similarity, 0 to 10 | 0.25 | identical boxes add more; 0 turns it off |

### `Mahalanobis`

Given as `Match(prefer=[tracky.Mahalanobis()])`. It never changes which pairs are allowed.
It needs [`ConstantVelocity`](#constantvelocity) motion, which keeps each coordinate's
position variance; with `AverageVelocity` or `Stationary`, creating the config raises
`ConfigError`. Each allowed pair's value gains `weight * exp(-d2 / 9.4877)`, where `d2` is
the squared diagonal Mahalanobis distance in `(cx, cy, w, h)`:

```text
d2 = sum over k in (cx, cy, w, h) of (track_k - det_k)^2 / (p_k + r * size_k^2)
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
| `weight` | similarity, 0 to 10 | 0.25 | a detection near the predicted box adds more; 0 turns it off |

### `AppearanceMemory`

Given as `Config(appearance=tracky.AppearanceMemory(keep=0.9))`. Used by stages with an
`Appearance` similarity and by stages that prefer an appearance floor or bonus.

| Field | Range | Default | Effect |
|---|---|---|---|
| `keep` | 0 to 1 | 0.9 | weight of the old memory against a new embedding; the paper's value for BoT-SORT |
| `by_score` | `True`, `False` | `False` | if `True`, a strong detection's score sets the weight: the old memory keeps all of it at the strong level and `keep` at score 1. Deep OC-SORT uses this with `keep=0.95` |

### `AppearanceFloor`

Given as `Match(prefer=[tracky.AppearanceFloor()])`. It never changes which pairs are allowed.

| Field | Range | Default | Effect |
|---|---|---|---|
| `max_distance` | 0 to 2 | 0.25 | a pair counts for appearance if its cosine distance `1 - c` is below this |
| `min_iou` | 0 to below 1 | 0.5 | and if its similarity before fading is above this |

A pair that qualifies counts at least `1 - (1 - c) / 2`, so a very similar appearance can make
a modest overlap win. Both values are BoT-SORT's (its Eqs. 12 and 13). When fading is on,
`min_iou` is compared with the similarity before fading, and the floor still raises the faded
value; the minimum similarity still decides which pairs are allowed.

### `AppearanceBonus`

Given as `Match(prefer=[tracky.AppearanceBonus()])`. It never changes which pairs are allowed.

| Field | Range | Default | Effect |
|---|---|---|---|
| `weight` | 0 to 10 | 0.75 | the constant part of the bonus |
| `boost` | 0 to 2 | 0.5 | the largest gap in appearance that counts |

A pair grows by `(weight + (zt + zd) / 2) * max(c, 0)`. `zt` is the gap between the track's best and
second best cosine over the detections, at most `boost`: how clearly the track has one favourite. It
raises every pair of the track, not only the favourite pair. `zd` is the same for the detection over
the tracks. Both values are Deep OC-SORT's (section 3.4, for its MOT benchmark settings). The `max(c, 0)`
is ours: Deep OC-SORT's Eq. 6 has no `max`, and a negative cosine would lower an allowed pair.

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
| `fade_to` | 0 to 1 | 0.5 | the lowest factor of that multiplication; 1 turns fading off. Only with `fade_s` above 0; the `tracky` preset refuses another value when `fade_s=0`. See [`tracky`](#tracky) |

The edge settings help when a new object takes the id of one that just left the
picture: set `edge_unseen_s` below `max_unseen_s`. A lost track is near the edge
if the centre of its last detection is within `edge_margin` of the width from the
left or right side, or of the height from the top or bottom. An object hidden near
the edge is also forgotten sooner. With `edge_margin` above 0, `Tracker` needs
`image_size`.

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

`replay_gaps` is `True` or `False` (the default). When a track is found again
after missed frames, its speed may have drifted far from what the object did.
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

These change input and output, not tracking, so they are not saved in a config.

| Option | Range | Default | Effect |
|---|---|---|---|
| `fps` | frames per second, above 0 | none | sets the time of each frame; without it, pass `timestamp` to every `update` |
| `invalid` | `"raise"`, `"drop"` | `"raise"` | what to do with an invalid detection |
| `on_bad_time` | `"raise"`, `"skip"` | `"raise"` | what to do with a timestamp that does not advance |
| `include` | `"tentative"`, `"lost"` | empty | states returned besides confirmed |
| `image_size` | `(width, height)` in pixels, both above 0 | none | needed if `edge_margin` is above 0, as in `sfsort` |

`update(dets, ..., embeddings=None)` takes the embeddings of the appearance rules, one row per
detection, including for `tracky(reid=True)`. See [Appearance](#appearance).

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
- more presets, for example `deepocsort`
- a pool for many camera streams
