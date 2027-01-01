# 0010: The `tracky` preset, second design (S1, then S2)

Status: accepted 2026-12-31. Supersedes [0006](0006-tracky-preset.md) for the `tracky`
preset; the fading rule from 0006 remains available as an option.

**Correction, 2026-12-31:** the MOT17 scores in this record are too low for every tracker, because the
detections were cut off at the image edge. On 2027-01-01 we also corrected the
detector's input, which changed all scores and ranks. This record keeps the old numbers, because the
decision was made with them. See
[Detailed benchmark results](../benchmark.md#corrections-to-earlier-results).

## Background

Decision 0006 made `tracky` equal to `botsort` plus fading trust in lost tracks, chosen
on simulated detections. A later diagnosis on MOT17, MOT20, DanceTrack and SportsMOT
with YOLOX-X detections in boxes mode showed that this preset had a larger weakness: the
weak stage let weak detections revive lost tracks at IoU 0.2, pulling those tracks onto
the wrong people, and a new track could start on top of an object already being tracked.
The old `tracky` scored HOTA 57.57 / 68.55 / 51.30 / 74.98 on MOT17 / MOT20 /
DanceTrack / SportsMOT.

The replacement design is called S1. It changes only the preset's config. S2 adds three
opt-in engine features on top of S1: score-scaled measurement noise, frozen box sizes
while lost, and camera-gated border re-entry.

## Decision

The `tracky` preset is now S2:

```python
similarity = IoU() * HeightOverlap()
Config(
    scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
    stages=[
        Match(dets="strong", tracks=("confirmed", "lost"),
              similarity=similarity, min_similarity=0.2),
        Match(dets="weak", tracks=("confirmed",),
              similarity=similarity, min_similarity=0.5),
        Match(dets="strong", tracks=("tentative",),
              similarity=similarity, min_similarity=0.3),
        Match(dets="strong", tracks=("tentative", "confirmed"),
              similarity=IoU(buffer=0.5) * HeightOverlap(), min_similarity=0.2),
        Match(dets="strong", tracks=("reentry",),
              similarity=IoU(buffer=0.3, track_box="last_seen") * HeightOverlap(),
              min_similarity=0.05),
    ],
    motion=ConstantVelocity(
        position_noise=0.25,
        noise_by_score=True,
        noise_score_scale=2.5,
        noise_score_floor=0.25,
        freeze_lost_size=True,
    ),
    lifecycle=Lifecycle(
        confirm_hits=2,
        max_unseen_s=1.5,
        new_track_max_iou=0.5,
        reentry_unseen_s=8.0,
        reentry_margin=0.0,
        reentry_min_pan=0.35,
        reentry_pan_tau_s=3.0,
    ),
)
```

The first stage drops the `lost` track state when `max_unseen_s` is 0. When
`confirm_hits` is 1 the tentative stage is omitted and the rescue stage takes only
confirmed tracks. `rescue_buffer=0` omits the rescue stage, `weak_score` equal to
`strong_score` omits the weak stage, and `reentry_unseen_s=0.0` omits the re-entry stage.
`fade_s` defaults to 0.0 (fading off), with `fade_to` 0.5; setting `fade_s` above 0
restores the fading rule of decision 0006. Appearance and appearance-only
re-identification remain optional, with `reid=False` by default.

### P2 engine additions

1. **Score-scaled measurement noise** (`ConstantVelocity.noise_by_score`, default
   `False`; `noise_score_scale=2.5`, `noise_score_floor=0.25`, both finite and above 0).
   For each matched detection, the Kalman correction uses
   `r_scale = max(noise_score_scale * (1 - score), noise_score_floor)`. This is the NSA
   Kalman idea (GIAOTracker, also used by StrongSORT); the factor and floor are ours.
   The floor keeps a detector that reports score 1.0 from losing all smoothing: on
   public detections, SDP scored 52.87 without the floor and 54.61 with it and the 1.5 s
   lost memory. When off, `r_scale` stays 1.0 and nothing extra is computed. The same
   path applies to axis-aligned and oriented boxes.
2. **Frozen box size while lost** (`ConstantVelocity.freeze_lost_size`, default
   `False`). Immediately before `Tracks::predict`, every track whose
   `last_seen[i] < previous_time` (missed on the previous frame) has `w.vel` and
   `h.vel` set to 0. When off, the loop is skipped entirely. It applies to both
   geometries.
3. **Camera-gated border re-entry** (`Lifecycle.reentry_unseen_s=0.0`,
   `reentry_margin=0.0`, `reentry_min_pan=0.35`, `reentry_pan_tau_s=3.0`, and the stage
   filter literal `"reentry"`, bit 8). It runs only when `reentry_unseen_s > 0` and
   `image_size` is given; without `image_size`, `Tracker("tracky")` still works, the
   feature is off, and `Tracker.explain()` notes
   `border re-entry: off (pass image_size to enable)`.
   - Pan speed is in box heights per second. If a `camera` affine matrix was supplied
     on the frame, it is `hypot(tx, ty) / (median_matched_height * dt)` when `dt > 0`
     and at least one matched track has positive height. Otherwise it is the `hypot` of
     the median `cx.vel / h` and the median `cy.vel / h` over matched tracks with
     `hits > 1`; with fewer than 3 such tracks it is 0.
   - The speed is smoothed by an EMA:
     `f = exp(-min(dt, 1.0) / reentry_pan_tau_s)`, `pan = f * pan + (1 - f) * speed`.
   - After matching, a matched track clears its `away` flag. An unmatched track that is
     `Lost`, not yet away, with `pan >= reentry_min_pan`, whose box `[x1, y1, x2, y2]`
     (the axis-aligned bounding box of a rotated box) crosses the border
     (`x1 < margin * width || x2 > width - margin * width || y1 < margin * height ||
     y2 > height - margin * height`) is flagged `away = 1`. With margin 0 this means the
     box edge crosses outside the image.
   - An away track has bit 8 (`"reentry"`) in stage filters, and also bit 4 (`"lost"`)
     while `time - last_seen <= max_unseen_s + TIME_MARGIN`, so earlier stages can still
     match it normally. After `max_unseen_s`, only `"reentry"` stages see it. It expires
     after `reentry_unseen_s` instead of `max_unseen_s` / `edge_unseen_s`.
   - The pan buffers are preallocated `Vec<f32>`s on `Engine` and reused, so there are no
     per-frame allocations after warm-up. `away` per track and the `pan` scalar are saved
     in tracker state and restored bit-identically.

### Sources of the blocks

- **Weak stage: BYTE** (Zhang et al., ECCV 2022). Strong detections are matched first,
  then weak ones against tracks left over. Ours: only confirmed tracks take weak
  detections, and the weak-stage minimum is 0.5.
- **Height overlap: Hybrid-SORT** (Yang et al., AAAI 2024). Both spatial stages use
  `IoU() * HeightOverlap()`, so a box that barely overlaps vertically is not matched.
- **Start suppression and tentative-last staging: TrackTrack** (Shim et al., CVPR 2025).
  New tracks overlapping a non-lost track by more than `new_track_max_iou` are
  suppressed (Track-Aware Initialization), and tentative tracks are offered detections
  only after confirmed tracks. Ours: the 0.5 threshold.
- **Enlarged rescue stage: C-BIoU** (Yang et al., WACV 2023). A final stage grows both
  boxes by a buffer before computing overlap. Ours: buffer 0.5, multiplied by
  `HeightOverlap()`, and the 0.5 value.
- **Score-scaled measurement noise: NSA Kalman** (GIAOTracker, Du et al., 2021; also
  StrongSORT, Du et al., IEEE TMM 2023). Ours: scale 2.5, floor 0.25 and the decision to
  apply the floor.
- **Frozen size while lost and camera-gated border re-entry: ours**, designed from the
  diagnosis report's P2 findings (border losses during pans in SportsMOT, and size
  velocity changing while lost).

## Evidence

With YOLOX-X detections in boxes mode, the same settings on every dataset, HOTA was:

| Config | MOT17 | MOT20 | DanceTrack | SportsMOT |
|---|---:|---:|---:|---:|
| Old `tracky` | 57.57 | 68.55 | 51.30 | 74.98 |
| S1 | 60.75 (#2) | 71.67 (#1) | 56.00 (#1) | 77.23 (#4) |
| **S2** | **61.45 (#2)** | **71.53 (#1)** | **56.45 (#1)** | **80.93 (#1)** |

The strongest other package scored 62.01 / 71.35 / 54.78 / 80.51. Full S2 metrics:
HOTA 61.45 / 71.53 / 56.45 / 80.93, DetA 58.70 / 73.18 / 78.17 / 91.26, AssA 64.98 /
70.13 / 40.99 / 71.80, MOTA 61.97 / 88.36 / 90.14 / 98.38, IDF1 71.87 / 86.43 / 56.71 /
83.79, IDSW 210 / 838 / 1,785 / 520 on MOT17 / MOT20 / DanceTrack / SportsMOT.

Removing one P2 addition from an S2-like config changed HOTA by (MOT17 / MOT20 /
DanceTrack / SportsMOT):

| Removed | MOT17 | MOT20 | DanceTrack | SportsMOT |
|---|---:|---:|---:|---:|
| Score-scaled noise | -0.24 | +0.07 | +0.04 | -2.24 |
| Camera-gated re-entry | +0.27 | +0.15 | -0.06 | -2.60 |
| Frozen size while lost | -0.11 | -0.10 | -0.24 | -0.18 |

The camera gate is what makes re-entry general: without it, keeping border losses longer
loses about 0.6 HOTA on MOT20 and 0.5 on MOT17, because there a person entering at the
same border is usually someone else. When `camera=` is given, reading the pan from the
matrix instead of only from track velocities avoids the prototype's regression on S2 +
camera on SportsMOT (81.22 against 82.11).

Ablations started from `botsort` and changed one thing at a time (HOTA change on MOT17 /
MOT20 / DanceTrack / SportsMOT):

| Change | MOT17 | MOT20 | DanceTrack | SportsMOT |
|---|---:|---:|---:|---:|
| Weak detections cannot revive lost tracks | +1.73 | +1.25 | +1.21 | -0.07 |
| Weak-stage minimum 0.2 to 0.5 | +1.50 | +1.59 | +0.88 | -0.05 |
| `HeightOverlap` in both stages | +2.00 | +1.05 | +2.25 | +0.05 |
| `new_track_max_iou` 0.5 | +0.36 | +0.13 | +2.63 | +0.49 |
| `confirm_hits` 2 | +0.26 | -0.08 | +0.84 | +0.01 |

The weak stage was the main fault. On SportsMOT, new tracks with zero velocity were
often not matched and were restarted on the next frame; the enlarged rescue stage cut
`ocsort` from 4,527 switches to 1,161 and `hybridsort` from 4,566 to 775. Tentative
tracks were also being removed before the trace could name the event, which is why
`tracky.debug` now reports `tentative_removed`.

Camera motion and an appearance floor are optional inputs. Appearance-only `reid=True`
lowered HOTA in the diagnosis (59.84 at 0.75), so it stays off by default.

## Limits

- S1 and S2's values were chosen on the same four benchmark splits, so the margins are
  optimistic. Paired bootstrap over sequences cleared zero only for MOT20; DanceTrack and
  SportsMOT leads were not statistically separated, and on MOT17 S2 is still second.
- On public detections, which were not used for the initial tuning, S1 scored 55.05 on SDP
  and 48.69 on FRCNN, and S2 scored 54.61 and 48.62; those videos overlap the MOT17
  half-val split. The floor and the 1.5 s memory were added after seeing SDP, so SDP is no
  longer untouched data.
- The layout matters more than the exact values: 270 random settings of the S1/S2 layout
  averaged 56.06 on DanceTrack, above the old #1.
- Reporting behavior changes: `confirm_hits=2` reports a new object one frame later, and
  fading is off by default (`fade_s=0.0`) instead of on at 1.0.
- Border re-entry only acts with `image_size` and a panning camera above
  `reentry_min_pan`; without either it stays off. On a fixed camera it does nothing.
- `per_class` can still override `max_unseen_s`; the border re-entry duration and pan
  gate are global settings.
- The limits of fading in [0006](0006-tracky-preset.md) still apply when `fade_s` is
  above 0.
