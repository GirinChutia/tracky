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
2. The [motion model](#motion-models) predicts where each track is now. By default a
   track keeps moving and resizing at the same speed.
3. The tracker sorts detections by score into **strong**, **weak** and **ignored**. If
   you pass an embedder, it then chooses which strong detections need an embedding (see
   [Selective ReID](#selective-reid)).
4. It runs the **match stages** in order. A stage compares the tracks' boxes with
   detections and picks pairs, one detection per track, so that the total
   similarity is as high as possible. The next stage only sees what is left over.
5. Matched tracks move toward their detections.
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

A lost track that is matched again becomes confirmed, with the same ID. By
default, results hold only confirmed tracks.

## Which setting to change

Change one thing at a time and compare on your own video. We tried these changes
on small made-up scenes, not on real video, so treat them as suggestions.

The table covers `sort`, `bytetrack` and their settings. For the other
presets and what they add, see [Which preset](#which-preset).

Options such as `min_iou` are passed to a preset:
`tracky.Tracker("bytetrack", fps=30, min_iou=0.4)`. Settings written with a class
name, such as `IoU` or `ConstantVelocity`, need
[your own config](#compose-your-own-stages).

| Symptom | Try | Why it helps | Cost or limit |
|---|---|---|---|
| IDs swap between objects in a crowd | Match confirmed tracks first, then the rest ([example](#confirmed-tracks-first)) | A track that has been missing for a while can no longer take the box of a track seen in the last frame | No gain where detected boxes were very steady |
| IDs swap in a crowd, and boxes are accurate | Raise `min_iou` to 0.3 or 0.4 | Pairs that overlap only a little are refused | No gain when boxes are noisy; fast objects lose IDs more easily |
| IDs swap, and hidden objects get lower scores | Multiply the first stage's similarity by `Score()` | Between two similar overlaps, the higher score wins | Small gain; none if scores do not drop |
| IDs are lost after an object is hidden | Raise `max_unseen_s` | The track is still there when the object returns | A new object nearby is more likely to get the old ID |
| IDs are lost when an object stops while hidden | Give lost tracks their own stage with `IoU(buffer=0.5)` to `IoU(buffer=1.0)` ([example](#wider-search-for-lost-tracks)) | The prediction kept moving; larger boxes can still overlap the object | Does not cover long gaps or fast objects; slightly more swaps in very crowded scenes |
| Fast objects get a new ID in every frame | Lower `min_iou`, for example to 0.05, or set `IoU(buffer=0.5)` | A new track does not know its speed yet, so its first match needs the old and new box to overlap enough | A buffer also works when the boxes do not touch; both allow more wrong matches |
| IDs are lost after the camera drops frames | Pass `timestamp` instead of `fps` | With `fps` the tracker cannot know that frames are missing | None |
| `sort` gives a new ID after every missed detection | Set `max_unseen_s` above 0, or use `bytetrack` | `sort` removes a track at its first miss | The same cost as raising `max_unseen_s` |
| A new object takes the ID of one that left | Lower `max_unseen_s` | The old track is removed before the new object appears | IDs are lost after shorter hiding |
| IDs are lost when scores drop, for example behind glass | Lower `weak_score` | Very low scores then still keep a track going | More false detections can attach to tracks |
| False tracks appear briefly | Set `confirm_hits=3` | A detection must be matched in three frames in a row | Tracks appear two frames later |
| False tracks come from medium scores | Raise `new_track_score`, for example to 0.8 | Those detections can no longer start a track | Real objects with low scores start late or never |
| Tracks start late | Lower `strong_score` (in `sort`, `min_score`) or `new_track_score`, or `confirm_hits` | A track starts at a lower score, or is confirmed sooner | More false tracks |
| You want to see tracks before they are confirmed | `include=("tentative",)` on the tracker | They are returned at once | Some of them will vanish |
| One object has two IDs because its class label flickers | Set `same_class=False` | A track can then match a detection of another class | `class_id` in the results still flickers; take the most frequent value yourself |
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
| `tracky` | Ours, not published: the S2 preset from [decision 0010](decisions/0010-tracky-preset-v2.md); `reid=True` adds appearance-only re-identification, see [decision 0007](decisions/0007-appearance-only-reid.md) |
| `hybridsort` | Yang et al., "Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking", AAAI 2024 (arXiv 2308.00783), with appearance as an option |
| `boosttrack` | Stanojevic and Todorovic, "BoostTrack++", MVA 2024 (arXiv 2408.13003), with appearance as an option |
| `tracktrack` | Shim et al., "Focusing on Tracks for Online Multi-Object Tracking", CVPR 2025 (arXiv 2411.15838), with appearance as an option |

The presets need only boxes, scores and classes, unless they use appearance: `deepocsort`
always does, and `botsort(appearance=True)`, `hybridsort(appearance=True)`,
`boosttrack(appearance=True)`, `tracktrack(appearance=True)`, `tracky(appearance=True)` and
`tracky(reid=True)` do when asked. Those also need `embeddings=`. Every preset takes the
camera's motion as `camera=` in `update` (see [Moving cameras](quickstart.md#moving-cameras)),
and `geometry="axis_aligned"` or `geometry="oriented"` (see [Oriented boxes](#oriented-boxes)).

### Which preset

This table says what each preset does differently. It does not say which one is
more accurate on your video, so compare them on that video.

| If | Consider | Because | Keep in mind |
|---|---|---|---|
| You have no particular tracker in mind | `tracky` | Five stages on `IoU() * HeightOverlap()`: confirmed and lost tracks on strong detections, weak detections only on confirmed tracks, tentative tracks last, an enlarged-box rescue stage and a camera-gated border re-entry stage; lost tracks are kept 1.5 s and new tracks are suppressed on top of live ones. Measurement noise scales with detection score, and lost boxes stop resizing. Its S2 layout was #1 on MOT20, DanceTrack and SportsMOT and #2 on MOT17 in our boxes benchmark ([decision 0010](decisions/0010-tracky-preset-v2.md)) | Ours, not a published method. We tuned the settings on the same benchmark data, so expect smaller margins on other videos; pass `image_size` to enable border re-entry |
| Your detector often misses objects | `botsort` | Lost tracks keep their full weight, so they are found again more easily | More ID switches in crowds |
| You want a published method | `bytetrack` | Weak detections can keep a track going | Adjust its two score levels for your detector |
| You want the fewest rules | `sort` | One stage, and a track is removed at its first miss | A missed detection gives a new ID |
| Objects stop, turn or change speed while hidden | `ocsort` | It also looks where a track was last seen, and it corrects the track's speed when the track is found again | One score level: detections at or below `min_score` are ignored |
| The camera pans, zooms or turns | `botsort` with `camera=` | Tracks move with the camera before they are predicted | Without `camera=`, it is `bytetrack` with a higher score needed to start a track |
| Objects move irregularly, so predicted and detected boxes barely overlap | `cbiou` | Boxes are enlarged before comparing, a little first and then more | Larger boxes also overlap more wrong detections |
| The number of objects varies a lot, or you do not want a motion model | `sfsort` | Its score levels and first-stage similarity limit change with the number of objects | A track stays where it was last seen, so a hidden object that moves on may not be matched again |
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
| `min_iou` | 0.2 | 0 to below 1 | paper, strong stage |
| `weak_min_iou` | 0.5 | 0 to below 1 | ours: the paper uses one threshold for both stages |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours: the paper has no probation |
| `max_unseen_s` | 1.0 | 0 or more, seconds | paper: 30 frames, which is 1 second at 30 frames per second |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
| `same_class` | `True` | `True`, `False` | ours |

Two stages: strong detections first, then weak ones against the tentative and confirmed tracks left over (confirmed only when `confirm_hits=1`). Weak detections never revive lost tracks. New tracks that overlap a live track by more than `new_track_max_iou` are suppressed.

In `sort`, `bytetrack` and `ocsort` the motion noise is [ours](motion-noise.md). These presets also
differ from the papers in other ways. The motion model tracks width and height, where the SORT
paper tracks area and a fixed aspect ratio. Pairs below the minimum IoU are left
out before matching, not rejected afterwards. The defaults are also not the
settings released by the ByteTrack authors.

### `botsort`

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
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](#selective-reid) |

The `appearance_` options have no effect without `appearance=True`, so changing one from
its default without it is an error.

Two stages, as in `bytetrack`, with the weak stage matching only tentative and confirmed tracks (confirmed only when `confirm_hits=1`). The motion noise is [ours](motion-noise.md). With
`appearance=True` the first stage also prefers pairs whose embeddings are similar, and
`update` then takes `embeddings=`. See [Appearance](#appearance).

The camera's motion is not a tracker option. Pass it to `update` as `camera=`, as described in
[Moving cameras](quickstart.md#moving-cameras). Without it, `botsort` differs from `bytetrack` only in
that a new track needs a score above 0.7 instead of 0.6.

`CameraMotion` has one option of its own, `size` (default 640): before measuring, it
shrinks each image until its longer side is at most this many pixels. It takes 64 to 4096.

### `tracky`

Ours, not a published method: the S2 preset with matching stages on
`IoU() * HeightOverlap()` and `ConstantVelocity` motion, plus optional fading and
appearance-only re-identification. Strong detections first match confirmed and lost
tracks; weak detections then match confirmed tracks; strong detections left over match
tentative tracks; a rescue stage matches tentative and confirmed tracks on boxes enlarged
by `rescue_buffer`; and when `reentry_unseen_s` is above 0, a re-entry stage matches
*away* tracks (lost at an image border while the camera panned) on their last-seen box enlarged by 0.3 at minimum similarity 0.05.
Measurement noise is scaled by detection score (`noise_by_score=True`,
`noise_score_scale=2.5`, `noise_score_floor=0.25`) and lost width and height stop
resizing (`freeze_lost_size=True`); the motion has `position_noise=0.25`. New tracks are
suppressed when they overlap a live track too much, and lost tracks are kept for 1.5
seconds unless they are flagged away at a border while the camera pans. The design and
evidence are in [decision 0010](decisions/0010-tracky-preset-v2.md), which replaces
[decision 0006](decisions/0006-tracky-preset.md). With `reid=True`, a final stage matches
lost tracks to strong detections by their looks alone, even far from the predicted box;
see [decision 0007](decisions/0007-appearance-only-reid.md).

The border re-entry stage is enabled only when `image_size=(width, height)` is passed to
`Tracker`; without it the stage is present in the config but stays inactive, and
`Tracker("tracky")` still works. `Tracker.explain()` then adds
`border re-entry: off (pass image_size to enable)`.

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
| `reentry_unseen_s` | 8.0 | 0 or more, seconds | ours: how long a track lost at a border while the camera pans is kept for re-entry; 0 removes the re-entry stage. Needs `image_size` in `Tracker` to act |
| `reentry_margin` | 0.0 | at least 0 and below 0.5 | ours: fraction of image width and height that counts as the border; 0 means the box edge crosses the image edge |
| `reentry_min_pan` | 0.35 | 0 or more, box heights per second | ours: camera pan speed above which a border loss is flagged away |
| `reentry_pan_tau_s` | 3.0 | above 0, seconds | ours: time constant of the pan speed smoothing |
| `same_class` | `True` | `True`, `False` | ours |
| `appearance`, `appearance_distance`, `appearance_min_iou` | `False`, 0.25, 0.5 | as in `botsort` | paper, as in `botsort`; used by the first and tentative stages |
| `appearance_keep` | 0.9 | 0 to 1 | paper: weight of a track's old embedding against a new one; also used by `reid=True` |
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; allowed with `appearance=True` or `reid=True`; see [Selective ReID](#selective-reid) |
| `reid` | `False` | `True`, `False` | ours: find lost people again by their looks alone, even in another place; adds a final `Appearance` stage for lost tracks to strong detections; needs `embeddings=` and `max_unseen_s` above 0 |
| `reid_min_similarity` | 0.75 | 0 to below 1 | ours: the cosine a re-identification pair must exceed; 0.75 is BoT-SORT's `1 - 0.25` cosine distance |

Which stages exist depends on the lifecycle options. When `max_unseen_s` is 0, the first stage matches only confirmed tracks. When `confirm_hits` is 1, there is no tentative stage and the rescue stage matches only confirmed tracks. `weak_score` equal to `strong_score` removes the weak stage, and `rescue_buffer=0` removes the rescue stage.

The camera's motion is given to `update` as `camera=`, as with `botsort`.

`tracky(fade_s=0, fade_to=0.2)` is an error: with fading off `fade_to` has no effect, so
leave it at 0.5. `reid_min_similarity` needs `reid=True`, and `reid=True` needs
`max_unseen_s` above 0. `appearance_keep` and `appearance_refresh_s` may be set with
`reid=True` alone; `appearance_distance` and `appearance_min_iou` still need
`appearance=True`.

#### Limits

- The S2 layout and its values were chosen on the MOT17, MOT20, DanceTrack and SportsMOT
  boxes splits, so the margins are optimistic. In the diagnosis report S2 scored HOTA 61.45
  on MOT17 (#2), 71.53 on MOT20 (#1), 56.45 on DanceTrack (#1) and 80.93 on SportsMOT
  (#1) with the same settings on every dataset. In a paired bootstrap over
  sequences, only the lead on MOT20 was clearly above zero.
- The MOT17 score is too low, because boxes were cut off at the image edge. With that corrected
  every tracker scores higher and S2 is first; see [Detailed benchmark results](benchmark.md#correction-to-earlier-mot17-results).
  On public detections the preset scored 54.61 on SDP and 48.62
  on FRCNN, close to `tracktrack`, though those videos overlap the MOT17 half-val split.
- `confirm_hits=2` reports a new object one frame later than `confirm_hits=1`, and lost
  tracks are not faded by default (`fade_s=0`). Fading remains available as an option.
- Border re-entry needs `image_size` and a panning camera above `reentry_min_pan`; without
  either it stays off. Without the pan gate, keeping tracks lost at the border for longer cost about 0.6
  HOTA on MOT20 and 0.5 on MOT17 in the diagnosis.
- With fading on, the limits of [decision 0006](decisions/0006-tracky-preset.md) still
  apply: at 10 frames per second on crowds the preset missed that decision's acceptance rule by 0.05
  HOTA at the worst detector quality, and with `max_unseen_s=3` people hidden for 2.5 s kept their ID about
  half the time.
- `reid=True` only sees unmatched lost tracks and unmatched strong detections, and is still
  bounded by `max_unseen_s` (`edge_unseen_s` near the edge) and by predictions that leave the
  usable coordinate range. It compares every such pair, so cost grows with lost tracks times
  strong detections times the embedding size. Its 0.75 default comes from BoT-SORT's cosine
  distance and has not been measured for re-identification.

### `ocsort`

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

The first stage compares predicted boxes and uses [`Direction`](#direction). The
second compares the detections left over with where each track was
[last seen](#match). A final rescue stage compares strong detections with tentative and confirmed tracks (confirmed only when `confirm_hits=1`) on boxes enlarged by `rescue_buffer`, as in C-BIoU. The Kalman filter has [`replay_gaps`](#constantvelocity)
on.

`direction_min_shift` is ours, not the paper's. Raise it if people who stand still keep
changing ID. On made-up crowds, 0 gave about 3.2 times the ID switches of the default 1,
and `direction_weight=0` gave slightly fewer in total, so compare both on your own video
(see [`benchmarks.direction_shift`](../benchmarks/README.md)).

### `deepocsort`

`deepocsort` is `ocsort` with appearance. The first stage also gives a bonus to pairs whose embeddings
stand out, and each track's embedding is updated with a weight that depends on the score of the
detection (paper, 3.3 and 3.4). The second stage still uses boxes only, as in the paper, and the
final rescue stage of `ocsort` follows it. `update` needs `embeddings=`. See [Appearance](#appearance).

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
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](#selective-reid) |
| `rescue_buffer` | 0.5 | 0 to 100, 0 turns the rescue stage off | ours, from C-BIoU |
| `rescue_min_iou` | 0.2 | 0 to below 1 | ours |
| `confirm_hits` | 2 | 1 to 1,000,000 | ours |
| `max_unseen_s` | 1.0 | 0 or more, seconds | ours |
| `new_track_max_iou` | 0.5 | above 0 to 1, 1 turns suppression off | ours, from TrackTrack's Track-Aware Initialization; the 0.5 value is ours |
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
The configured `new_track_score` may be below `strong_score`, because the level in use
is never below the strong one. With `adapt_to_crowd=False`, a `new_track_score` below
`strong_score` is raised to it.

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
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](#selective-reid) |

Strong detections are matched first on `IoU() * HeightOverlap()`, preferring direction
and [`Confidence`](#confidence), then weak detections on the same product with
[`Confidence`](#confidence) against tentative and confirmed tracks (confirmed only when
`confirm_hits=1`), then leftover strong detections with
`IoU(track_box="last_seen") * HeightOverlap()`, and finally a rescue stage on
`IoU(buffer=rescue_buffer) * HeightOverlap()` for tentative and confirmed tracks. Motion is
[`ConstantVelocity`](#constantvelocity) with `replay_gaps=True`. The direction uses the
default `min_shift` of 1 box size. Equal `weak_score` and `strong_score` means there is no
weak stage, and `rescue_buffer=0` removes the rescue stage. The `appearance_` options have
no effect without `appearance=True`, so changing one from its default without it is an error;
`appearance=True` uses Deep OC-SORT's bonus and score-weighted memory, not a separate
model, and `update` then needs `embeddings=`.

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
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](#selective-reid) |

One stage takes strong and weak detections (`dets="any"`) on `IoU(buffer=buffer)` with
minimum `min_iou`, preferring [`Shape`](#shape) and [`Mahalanobis`](#mahalanobis). Setting
either weight to 0 turns that cue off. Motion is [`ConstantVelocity`](#constantvelocity)
without gap replay. With `appearance=True`, the stage also prefers pairs by
`AppearanceBonus`, and each track's memory is updated by the score of the detection
(`keep` 0.95); `update` then needs `embeddings=`. Without `appearance=True`, leave the other
`appearance_` options at their defaults.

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
| `appearance_refresh_s` | 1.0 | finite, 0 or more, seconds | ours: how long a stored appearance stays fresh for selective ReID; see [Selective ReID](#selective-reid) |

Confirmed tracks match strong detections first, then weak detections, then leftover strong
detections are offered to tentative and lost tracks (whichever exist: `confirm_hits` above 1
creates tentative tracks, and `max_unseen_s` above 0 keeps lost tracks). Every stage uses
`IoU() * HeightOverlap()` and [`ConstantVelocity`](#constantvelocity) motion. New tracks
are suppressed by [`Lifecycle.new_track_max_iou`](#lifecycle), as in TrackTrack's
Track-Aware Initialization. With `appearance=True`, the confirmed and leftover stages
prefer pairs by `AppearanceFloor`, and only strong detections change the memory (`keep` 0.9);
`update` then needs `embeddings=`. Without `appearance=True`, leave the other
`appearance_` options at their defaults.

## Oriented boxes

`Config.geometry` chooses the box layout: `"axis_aligned"` (the default) uses
`[x1, y1, x2, y2]`, and `"oriented"` uses `[cx, cy, w, h, angle]`. It is independent of
the preset: all eleven presets accept `geometry="oriented"` through `Tracker(...)` or
their `tracky.presets` function. See [decision 0008](decisions/0008-oriented-boxes.md)
for the geometry, overlap and angle filter, and how each block handles rotated boxes.

```python
rotated = tracky.Tracker("bytetrack", geometry="oriented", fps=30)
dets = np.array([[100, 50, 40, 20, 0.3, 0.9, 0]], dtype=np.float32)
rotated.update(dets)
tracks = rotated.update(dets)
print(tracks.boxes.shape)
```

```text
(1, 5)
```

| Geometry | `dets` | Separate arrays | `Tracks.boxes` |
|---|---|---|---|
| `"axis_aligned"` | `[N, 6]`: `x1, y1, x2, y2, score, class_id` | `boxes=[N, 4], scores=, class_ids=` | `float32 [M, 4]`: `x1, y1, x2, y2` |
| `"oriented"` | `[N, 7]`: `cx, cy, w, h, angle, score, class_id` | `boxes=[N, 5], scores=, class_ids=` | `float32 [M, 5]`: `cx, cy, w, h, angle` |

The angle is in radians, counter-clockwise as seen in the image, and normalized to
`[-pi/2, pi/2)`. A box turned by 180 degrees is the same box, and so is one turned by
90 degrees with `w` and `h` swapped. A wrong shape raises `ValueError` naming `[N, 7]`
or `[N, 5]`, and invalid oriented boxes follow the same `invalid="raise"|"drop"` rule as
other detections. All similarity and preference blocks work with oriented boxes, including
oriented `IoU`, `BBSI`, `HeightOverlap`, `Direction`, `Shape`, `Mahalanobis`,
`new_track_max_iou` and `Custom`; decision 0008 describes each one. `Config.geometry`
cannot be changed in `reconfigure()`; it needs a new tracker. Config files use schema 4,
which adds `appearance.refresh_s` to schema 3, the version that added `geometry`; schema 3, schema 2 and schema
1 files still load, as described under [Save and load](#save-and-load).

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
- **By looks alone.** `Appearance()` is a similarity that ignores where the boxes
  are. It compares a track's memory with a detection's embedding, and `min_similarity`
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

The embeddings have one row for each row of `dets`, in the same order, and
the same number of values in every call until `reset()`, from 1 to 8192. Each row is scaled to
length 1 inside tracky. A value that is not finite is an error that names `embeddings`, and nothing
changes then. A config with appearance (including `tracky(reid=True)`) needs embeddings in every
call with detections, and a config without it refuses them, so that a missing embedding never
passes silently. For a frame without
detections, pass `[0, D]` or an empty list. If you compute embeddings only for strong
detections, give the others rows of zeros: with the presets only detections above `strong_score` (0.6)
are read, so those rows are never used.

Cost. Without appearance nothing is computed or stored. The floor compares only the pairs that
overlap. The bonus needs every pair of the first stage, so its cost grows with the number of
tracks times the number of detections, times the number of values per embedding. An `Appearance`
stage compares every selected track with every selected detection; in `tracky(reid=True)` that is
every unmatched lost track with every unmatched strong detection. Computing the embeddings is
usually the largest cost, and it is not counted here.

Memory. Each track with a vector stores `D` numbers of 4 bytes each: tracks x D x 4 bytes in all,
or 32 KB per track at `D` 8192, and removing a track frees its memory for the next one. A frame copies
its embeddings, dets x D x 4 bytes, for the time of the call only.

### Selective ReID

Instead of computing an embedding for every strong detection yourself, pass the frame and your
embedder to `update`:

```python
from tracky import reid


def mean_colour(image, boxes):
    pixels = reid.crops(image, boxes)
    return pixels.mean(axis=(1, 2)).astype(np.float32) / 255


selective_frame = np.zeros((64, 64, 3), dtype=np.uint8)
selective_frame[8:56, 20:44] = (200, 30, 30)
selective_dets = np.array([[20, 8, 44, 56, 0.9, 0]], dtype=np.float32)
selective = tracky.Tracker("tracky", fps=30, reid=True)
selective_tracks = selective.update(
    selective_dets, image=selective_frame, embedder=mean_colour
)
print(selective.stats.embedder_calls, selective.stats.embedded_boxes)
```

```text
1 1
```

The tracker calls `embedder(image, boxes)` at most once per frame, passing `image`
unchanged and the boxes of only the selected detections as `float32 [K, 4]`
(`x1, y1, x2, y2`, in input order). It returns `[K, D]` embeddings. `StreamPool.submit(...)` and
`StreamPool.update(...)` accept `image=` and `embedder=` too. `image=` and `embedder=` must be
given together, cannot be combined with `embeddings=`, and need a config that uses appearance.
When nothing is selected, the embedder is not called.

Only strong detections are selected, after camera motion, prediction and score splitting. A
strong detection is embedded when:

1. it overlaps two or more tracks;
2. it overlaps one track that is `lost`, or that is overlapped by two or more kept detections,
   or that has no appearance memory yet, or whose memory is stale (`now - last_embedded >
   refresh_s`);
3. it overlaps no track, but its score is above the `new_track` level for its class, or an
   `Appearance` stage could match.

Weak and ignored detections are never embedded. With `geometry="oriented"`, overlap and the boxes
passed to the embedder use the tight cached axis-aligned bounding box `[x1, y1, x2, y2]`. The full
rule is in [decision 0009](decisions/0009-selective-reid.md).

`AppearanceMemory.refresh_s` is how long a stored appearance stays fresh. It defaults to `1.0`
second, must be finite and 0 or more, and is a strict limit: a uniquely overlapping
non-lost track is embedded again only when `now - last_embedded > refresh_s`. `0` embeds on every
selected frame. On presets that use appearance, set it with `appearance_refresh_s=`; on `tracky` it
is allowed with `appearance=True` or `reid=True`. `Stats.embedder_calls` counts calls to the
embedder and `Stats.embedded_boxes` counts boxes passed to it; both stay after `reset()` and are
saved in state.

If the embedder fails or returns bad output, the tracker rolls the whole frame back: tracks, time, stats and
last-embedded times stay as they were, and a Python exception from the embedder is raised
unchanged. With `embeddings=` or a motion-only tracker, the regular path is unchanged and
selective ReID adds no overhead. Configs are saved as schema 4, which adds
`appearance.refresh_s`; schema 3 and older files load with the default `1.0`. Saved state uses
`TRKYSTAT` format version 2; see [Save and load](#save-and-load).

`python -m benchmarks.selective_reid` measures an uncrowded and a crowded scene. With `refresh_s=1.0` and 128-number
embeddings, the uncrowded scene made 96.7% fewer embedder calls (5 against 150 calls; 30 against
900 boxes) with HOTA unchanged at 0.9609 on both `tracky(reid=True)` and
`botsort(appearance=True)`. In the crowded scene, reported separately, the tracker still called the embedder on every frame
(150 against 150) but embedded 7.15% fewer boxes (6,922 against 7,455), with HOTA unchanged
(0.7871 and 0.7852).

To measure what appearance gains, `python -m benchmarks.appearance` simulates crowds of 40 people
who cross and hide, for 300 frames, four crowds per noise level, with embeddings of 128 values
whose noise is 0.3, 0.7 or 1.5 times the length of the object's look. ID switches:

| ID switches | noise 0.3 | noise 0.7 | noise 1.5 | total |
|---|---|---|---|---|
| `botsort` | 248 | 248 | 248 | 744 |
| `botsort` with appearance | 242 | 242 | 248 | 732 |
| `ocsort` (`deepocsort` without appearance) | 258 | 258 | 258 | 774 |
| `deepocsort` | 237 | 241 | 241 | 719 |

On these crowds the gain is small: 2% fewer switches for `botsort`, none at the highest noise,
and 7% fewer for `deepocsort`. We have not measured real video, so
compare the two on your own video, counting ID switches with your own labels.

Time of one update with 512 values per embedding (the median of 20 updates, on an Apple silicon
Mac at a system load of about 2), not counting the time to compute the embeddings:

| Preset | 100 boxes | 500 boxes |
|---|---|---|
| `botsort` without appearance | 0.006 to 0.007 ms | 0.032 ms |
| `botsort` with appearance | 0.039 ms | 0.19 ms |
| `deepocsort` | 0.38 ms | 8.3 ms |

Before we made appearance storage and matching faster, `botsort` with appearance took 0.07 ms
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

In this example, an object moves right, is hidden for half a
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

You can combine the parts of different presets. This is `bytetrack` with another
motion model that also drops lost tracks sooner near the edge of the picture:

```python
mixed = dataclasses.replace(
    base,
    motion=tracky.AverageVelocity(steps=3),
    lifecycle=tracky.Lifecycle(edge_margin=0.1, edge_unseen_s=0.5),
)
tracker = tracky.Tracker(mixed, fps=30, image_size=(1920, 1080))
```

### Custom similarity blocks

`tracky.Custom(fn)` multiplies a stage's similarity by factors from your own Python
function. It must be multiplied with `IoU()`, `BBSI()` or `Appearance()`, optionally with
`HeightOverlap()` and/or `Score()`; a bare `Custom` is an error. The function is called at
most once per stage and frame, only when the stage has candidate pairs, never once per
pair. Those pairs are the stage's selected tracks and detections that already pass the
base similarity and the stage minimum.

```python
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
| `per_class` | mapping or pairs of `(class_id, ClassOverride)` | `()` | settings that one class changes from the global ones; see [Per-class settings and class groups](#per-class-settings-and-class-groups) |
| `class_groups` | groups of at least two class IDs, no class in two groups | `()` | classes that may share a track with `same_class=True`; see [Per-class settings and class groups](#per-class-settings-and-class-groups) |

If `scores.weak` is below `scores.strong`, or `scores.strong_per_tenfold` is above 0,
at least one stage must take weak detections. A stage must also be able to find tracks: `tentative` exists only if
`confirm_hits` is above 1, `lost` only if `max_unseen_s` is above 0, or
`edge_margin` and `edge_unseen_s` both are, or `reentry_unseen_s` is above 0, and
`reentry` only if `reentry_unseen_s` is above 0.

### `ScoreLevels`

Set these to suit your detector, because detectors differ in how high their scores are.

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
| `tracks` | any of `"tentative"`, `"confirmed"`, `"lost"`, `"reentry"` | all four | which tracks, by their state when the frame began. `"reentry"` is a lost track flagged away at a border while the camera panned |
| `similarity` | `IoU()`, `BBSI()` or `Appearance()`, alone or multiplied by `HeightOverlap`, `Score()` and/or `Custom(fn)` | `IoU()` | how a track and a detection are compared, 0 to 1 |
| `min_similarity` | 0 (1/3 with `BBSI`) to below 1 | 0.2 | a pair must be above this to match |
| `min_similarity_per_tenfold` | -1 to 1 | 0.0 (off) | added to `min_similarity` for every tenfold increase in objects, staying in its range |
| `prefer` | up to one each of `Direction`, `Confidence`, `Shape`, `Mahalanobis`, `AppearanceFloor`, `AppearanceBonus` | `()` | which allowed pairs to prefer, by their direction, confidence, shape, motion or appearance; the last two not with `Appearance()` |

| Term | Field | Unit and range | Default | Effect |
|---|---|---|---|---|
| `IoU` | `buffer` | fraction of box width or height, 0 to 100 | 0.0 | grows each side of both boxes before comparing, so near misses still overlap |
| | `track_box` | `"predicted"`, `"last_seen"` | `"predicted"` | compare with where the motion model puts the track, or with its latest matched detection |
| `BBSI` | none | | | IoU that also compares widths, heights and centers |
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
center. Boxes that do not overlap never match, and `min_similarity` must be at
least 1/3.

`Appearance` compares the track's [appearance memory](#appearancememory) with the detection's
embedding, both scaled to length 1: `max(0, clamp(dot(a, b), -1, 1))`. A pair must be strictly
above `min_similarity`; a missing vector on either side, a zero row or a track without a memory,
never matches. `same_class` still applies. `Appearance` does not fade, and cannot be used with
`AppearanceFloor` or `AppearanceBonus` in `prefer`. `Appearance() * Score()` multiplies the
cosine by the detection's score. See [Appearance](#appearance).

Each similarity needs exactly one `IoU`, `BBSI` or `Appearance`. `min_similarity` applies to
the final product, so with `Score()` a low score, or with `HeightOverlap()` a low vertical
overlap, also makes a pair harder to match. A `Custom` term must be multiplied with one of
those measures; it cannot be used alone.

### `Direction`

Given as `Match(prefer=[tracky.Direction()])`. It only lowers the value of pairs that
`min_similarity` already allows. Any angle above 0
lowers a pair, and a larger angle lowers it more: each counts `max(similarity -
per_radian * angle, similarity / 1000)`, where `angle`, 0 to pi, is between the way the
track was heading and the way to the detection. With an angle of 0 it changes nothing.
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
| `refresh_s` | seconds, finite and 0 or more | 1.0 | how long a stored appearance stays fresh for selective ReID: a strong detection overlapping one non-lost track is embedded again when `now - last_embedded > refresh_s`; 0 embeds every selected frame. Saved in config schema 4 |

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
second best cosine over the detections, at most `boost`: how clearly one detection stands out for the track. `zt`
raises every pair of the track, not only the best one. `zd` is the same for the detection over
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
| `reentry_unseen_s` | seconds, finite and 0 or more | 0.0 (off) | a lost track flagged away at a border during a camera pan expires after this instead of `max_unseen_s` / `edge_unseen_s`; 0 turns border re-entry off. Needs `image_size` to act |
| `reentry_margin` | fraction of the image, at least 0 and below 0.5 | 0.0 | width of the border a lost box must cross to be flagged away; 0 means the box edge crosses outside the image |
| `reentry_min_pan` | box heights per second, finite and 0 or more | 0.35 | camera pan speed above which a border loss is flagged away |
| `reentry_pan_tau_s` | seconds, finite and above 0 | 3.0 | time constant of the pan speed's exponential moving average (EMA) |

The edge settings help when a new object takes the ID of one that just left the
picture: set `edge_unseen_s` below `max_unseen_s`. A lost track is near the edge
if the center of its last detection is within `edge_margin` of the width from the
left or right side, or of the height from the top or bottom. An object hidden near
the edge is also forgotten sooner. With `edge_margin` above 0, `Tracker` needs
`image_size`.

Border re-entry runs only when `reentry_unseen_s` is above 0 and `image_size` is known.
Each frame it estimates the camera pan speed in box heights per second: from the camera
translation divided by the median matched box height and the frame time when `camera=`
is given, or from the median `(vx / h, vy / h)` of matched tracks with more than one hit
(0 with fewer than 3 such tracks). The speed is smoothed by an EMA with time constant
`reentry_pan_tau_s`. A lost track whose box crosses the `reentry_margin` border is flagged
away when the smoothed speed is at least `reentry_min_pan`; it then keeps bit 8
(`"reentry"`) and, while within `max_unseen_s`, bit 4 (`"lost"`) in stage filters. The
`away` flags and the smoothed pan are saved in tracker state. Without `image_size`,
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
| `noise_by_score` | `True`, `False` | `False` | if `True`, each matched detection's measurement variance is multiplied by `max(noise_score_scale * (1 - score), noise_score_floor)` (NSA Kalman, from GIAOTracker and StrongSORT) |
| `noise_score_scale` | above 0 and finite | 2.5 | multiplier of `1 - score` when `noise_by_score=True`; ours |
| `noise_score_floor` | above 0 and finite | 0.25 | lowest multiplier of the measurement variance when `noise_by_score=True`; ours. The floor keeps detections with score 1 from getting no smoothing |
| `freeze_lost_size` | `True`, `False` | `False` | if `True`, a track missed on the previous frame keeps its width and height velocities at 0 while lost, so its box stops resizing |

`noise_by_score` scales the measurement noise the same way for axis-aligned and oriented boxes. Both
`noise_score_scale` and `noise_score_floor` are still validated when the switch is off.
With `freeze_lost_size=False` nothing extra runs per frame.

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
| `image_size` | `(width, height)` in pixels, both above 0 | none | needed if `edge_margin` is above 0, as in `sfsort`; border re-entry (`reentry_unseen_s` above 0) stays off without it and is noted by `explain()` |

`update(dets, ..., embeddings=None, image=None, embedder=None)` takes either
`embeddings`, one row per detection (see [Appearance](#appearance)), or `image` and
`embedder` (see [Selective ReID](#selective-reid)). `tracky(reid=True)` needs one of the
two. Do not write to input arrays until `update` returns.

## Per-class settings and class groups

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
config.save("tracker.toml")
same = tracky.Config.load("tracker.toml")
print(same == config)
```

```text
True
```

`to_dict` and `Config.from_dict` do the same with a dictionary. Loading is strict:
a missing or unknown field is an error, except for fields added after schema 4 was first
written. Tables have `schema: 4`, which adds `appearance.refresh_s` to schema 3. A schema
3 table has no `refresh_s`; it loads with `1.0`. A schema 2 table also has no `geometry`;
it loads with `"axis_aligned"`. A schema 1 table also lacks `per_class` and `class_groups`;
it loads with both empty and with `"axis_aligned"`. Schema 1 to 4 files without the
score-noise, frozen-size or border re-entry fields load with their defaults
(`noise_by_score=False`, `noise_score_scale=2.5`, `noise_score_floor=0.25`,
`freeze_lost_size=False`, `reentry_unseen_s=0.0`, `reentry_margin=0.0`,
`reentry_min_pan=0.35`, `reentry_pan_tau_s=3.0`). Older tables are written back as schema
4. A schema newer than 4 raises `ConfigError`.

## Save and load tracker state

`to_state()` returns the tracker's config, options, stats and live tracks as bytes.
`from_state(data)` restores them, accepting `bytes`, `bytearray` or `memoryview`.
`save_state(path)` and `load_state(path)` read and write those bytes as a file.

```python
saved_tracker = tracky.Tracker("bytetrack", fps=30)
saved_tracker.update([[100, 50, 140, 130, 0.9, 0]])
data = saved_tracker.to_state()
restored = tracky.Tracker.from_state(data)
restored.save_state("tracker.state")
loaded = tracky.Tracker.load_state("tracker.state")
print(loaded.to_state() == data)
```

```text
True
```

A restored tracker behaves exactly like the original: later `update` calls return
byte-identical `Tracks` fields and the same `stats`, and `to_state()` matches.
This holds mid-stream for every preset, with appearance, camera matrices, skipped
frames, `reset()` and `reconfigure()`, because the state includes the config, preset
name and options, tracker options (`fps`, `invalid`, `on_bad_time`, `include`,
`image_size`), statistics, time, camera history, the smoothed pan speed and away flags of
border re-entry, appearance memory and track history.

The container is little-endian with no padding: the 8-byte magic `TRKYSTAT`, a `u32`
format version (currently 2), a `u32` metadata length, UTF-8 strict JSON metadata, a
`u32` state length, the native state bytes, and a `u32` CRC-32 over the metadata followed
by the state. Format version 2 stores each track's last embedded time and the
`embedder_calls` / `embedded_boxes` counters; a version 1 state raises `ValueError`.
Bad magic, an unknown version, truncation, trailing bytes and a CRC mismatch raise
`ValueError`. The metadata is strict JSON with every config and option field checked;
duplicate, missing or unknown keys and non-finite numbers raise `ConfigError`. Metadata
whose config is schema 3 or older loads with `refresh_s=1.0` and any older defaults; older
metadata without `geometry` restores as axis-aligned, and an axis-aligned state cannot be
restored into an oriented tracker. Schema 4 metadata without the P2 fields loads with
their defaults. The native state also stores each track's `away` flag and the smoothed
pan speed, so border re-entry resumes bit-identically. tracky does not use pickle, and the JSON holds
no code.

A config with `Custom` cannot be saved to dict, TOML, JSON or tracker state. `to_state()`
and `save_state()` raise `ConfigError`, as do `Config.to_dict()` and `Config.save()`.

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

## Changing a live tracker: `reconfigure()`

`Tracker.reconfigure(config=None, *, fps=..., invalid=..., on_bad_time=..., include=..., image_size=..., **options)`
changes the config or tracker options between frames and keeps every existing track.
`config` may be a new `Config`, a preset name, or `None` to keep the current config and
change options.

```python
live = tracky.Tracker("bytetrack", fps=30)
live.update([[100, 50, 140, 130, 0.9, 0]])
live.reconfigure("tracky", max_unseen_s=2.0)
live.reconfigure(include=("lost",))
live.reconfigure(min_iou=0.25)
```

Tracker options are the same as for `Tracker`; `image_size=None` clears it, which is
refused while `edge_margin` is above 0. Passing `fps` raises `ConfigError`, even with the
same value: create a new tracker instead. With a preset name, `options` are that preset's
options and replace its defaults; with `config=None` and preset options, the options merge
with the tracker's previous preset options. Passing options with a `Config` is an error;
change a `Config` with `dataclasses.replace(tracker.config, ...)`. `reconfigure()` with no
arguments does nothing. Existing tracks and stats stay, and the change applies from the
next `update`; use `reset()` only when you want to forget the tracks.

Validation and compilation run before anything changes. If a value is invalid or the
change cannot keep the live tracks, `reconfigure()` raises `ConfigError` and the config,
options, tracks, stats and `to_state()` bytes are unchanged.

| Change | Live? |
|---|---|
| `fps` | No: cannot be changed; create a new tracker |
| `Config.geometry` | No: needs a new tracker; axis-aligned and oriented tracks store different state |
| Motion type (`ConstantVelocity`, `AverageVelocity`, `Stationary`) | No: needs a new tracker |
| `replay_gaps` from `False` to `True` while tracks exist | No: needs a new tracker; `True` to `False` is live, and turning it on with no tracks is live |
| `max_tracks` below the number of live tracks | No: needs a new tracker; raising it, or lowering it to at least the live count, is live |
| Growing history past evicted observations (for example higher `Direction.steps` or `AverageVelocity.steps`) | No: needs a new tracker; shrinking, or growing before anything was evicted, is live |
| Turning on a last-seen stage (such as border re-entry's) while tracks exist | Live: existing tracks seed their history from their current box, so `bytetrack` can switch to `tracky` while tracking |
| Everything else: scores, stages and similarities, `per_class`, `class_groups`, `same_class`, `lifecycle`, `reentry_*`, score-scaled noise, frozen lost sizes, other motion settings, appearance (including switching it on or off), presets, and `invalid`, `on_bad_time`, `include`, `image_size` | Live and atomic |

Switching appearance on or off live keeps the appearance memory; switching `Custom`
callbacks live is allowed, though a tracker with `Custom` cannot be saved.

## Calibrating score levels: `calibrate()`

`tracky.calibrate(sample, *, invalid="raise"|"drop")` suggests `ScoreLevels` from an
unlabeled sample of detector scores. `sample` can be one `[N]` score array, one `[N, 6]`
detection array (column 4 is the score), or any iterable of those, one per frame; empty
frames are skipped.

```python
scores = np.concatenate([np.full(100, 0.15), np.full(50, 0.85)])
levels = tracky.calibrate(scores)
print(levels.weak, levels.strong, levels.new_track)
```

```text
0.15 0.51 0.61
```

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

## Many camera streams: `StreamPool`

`tracky.StreamPool(config=None, *, workers=None, fps=None, invalid="raise", on_bad_time="raise", include=(), image_size=None, **options)`
tracks independent camera streams on a shared pool of worker threads. `config` is the
default `Config` or preset name, or `None` if every stream gets its own. `workers`
defaults to `os.cpu_count() or 1` and must be at least 1. The other options are the same
as for `Tracker` and apply to every stream; preset `**options` need a preset name.

```python
with tracky.StreamPool("bytetrack", workers=2, fps=30) as pool:
    pool.add("cam-0")
    pool.add("cam-1", "botsort", max_unseen_s=2.0)
    pending = [
        pool.submit("cam-0", [[20, 30, 60, 90, 0.9, 0]]),
        pool.submit("cam-1", [[200, 30, 240, 90, 0.9, 0]]),
    ]
    for future in pool.as_completed(pending):
        tracks = future.result()
```

Streams:

- `add(stream_id, config=None, **overrides)` adds a stream with a `Config`, preset name,
  `Tracker`, or the pool's default config. `overrides` are preset options, merged with the
  pool's default options when `config` is omitted; they cannot be given with a `Tracker`.
  Duplicate IDs or a missing default config raise `ValueError`.
- `remove(stream_id)` waits for that stream's queued frames to finish, removes it and
  returns its `Tracker`; `tracker(stream_id)` returns it without removing it.
- `streams` is the sorted tuple of stream IDs; `len(pool)` and `stream_id in pool` work too.

Frames:

- `submit(stream_id, dets=None, *, boxes=None, scores=None, class_ids=None, timestamp=None, camera=None, embeddings=None, image=None, embedder=None)`
  queues a frame and returns at once with a `concurrent.futures.Future` whose `result()`
  is its `Tracks`. The arguments are the same as for `Tracker.update`, including
  `image=` and `embedder=` for selective ReID. Do not change input arrays until the
  future is done.
- `update(...)` has the same arguments, submits and waits for the result.
- `as_completed(futures)` works like `concurrent.futures.as_completed`.
- An error in one frame is raised by its future (or `update` call) and does not break the
  stream or pool; later frames continue.
- Frames of one stream run in submission order, one at a time; frames of different
  streams run concurrently on the workers. A slow camera or callback never holds up
  another stream, and each stream's output is bit-identical to a standalone `Tracker`
  for any number of workers.

Use the pool as a context manager or call `close(wait=True)`. After closing, `add`,
`submit` and `update` raise `RuntimeError`; `wait=False` lets queued frames keep running
on the workers. The Rust `tracky_engine::StreamPool` has the same design using only
`std`: `new(workers)`, `add_stream`, `remove_stream`, `submit` returning a `Ticket`
(`wait`, `try_wait`), `has_stream` and `stream_ids`.
