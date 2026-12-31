# 0010: The `tracky` preset, second design (S1)

Status: accepted 2026-12-31. Supersedes [0006](0006-tracky-preset.md) for the `tracky`
preset; the fading rule from 0006 remains available as an option.

## Background

Decision 0006 made `tracky` equal to `botsort` plus fading trust in lost tracks, chosen
on simulated detections. A later diagnosis on MOT17, MOT20, DanceTrack and SportsMOT
with YOLOX-X detections in boxes mode showed that this preset had a larger weakness: the
weak stage let weak detections revive lost tracks at IoU 0.2, pulling those tracks onto
the wrong people, and a new track could start on top of an object already being tracked.
The old `tracky` scored HOTA 57.57 / 68.55 / 51.30 / 74.98 on MOT17 / MOT20 /
DanceTrack / SportsMOT.

The replacement design is called S1. It changes only the preset's config; no engine
change is needed. A second design, S2, adds engine work and is left for later.

## Decision

The `tracky` preset is now:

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
    ],
    motion=ConstantVelocity(),
    lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.5, new_track_max_iou=0.5),
)
```

The first stage drops the `lost` track state when `max_unseen_s` is 0. When
`confirm_hits` is 1 the tentative stage is omitted and the rescue stage takes only
confirmed tracks. `rescue_buffer=0` omits the rescue stage, and `weak_score` equal to
`strong_score` omits the weak stage. `fade_s` defaults to 0.0 (fading off), with
`fade_to` 0.5; setting `fade_s` above 0 restores the fading rule of decision 0006.
Appearance and appearance-only re-identification remain optional, with `reid=False` by
default.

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

## Evidence

The S1 layout scored HOTA 60.75 on MOT17 (#2), 71.67 on MOT20 (#1), 56.00 on
DanceTrack (#1) and 77.23 on SportsMOT (#4) with the same settings on every dataset,
against 62.01 / 71.35 / 54.78 / 80.51 for the strongest other package. The old `tracky`
was 57.57 / 68.55 / 51.30 / 74.98, and `tracktrack` was 60.16 / 70.56 / 54.67 / 75.65.

Ablations started from `botsort` and changed one thing at a time (HOTA change
on MOT17 / MOT20 / DanceTrack / SportsMOT):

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

- S1's values were chosen on the same four benchmark splits, so the margins are
  optimistic. Paired bootstrap over sequences cleared zero only for MOT20; DanceTrack and
  SportsMOT leads were not statistically separated, and on MOT17 the old #1 is still
  ahead.
- On public detections, which were not used for the initial tuning, S1 scored 55.05 on
  SDP and 48.69 on FRCNN, above `tracktrack` and the best competitor in `docs/accuracy.md`;
  those videos overlap the MOT17 half-val split.
- The layout matters more than the exact values: 270 random settings of the S1/S2 layout
  averaged 56.06 on DanceTrack, above the old #1.
- Reporting behavior changes: `confirm_hits=2` reports a new object one frame later, and
  fading is off by default (`fade_s=0.0`) instead of on at 1.0.
- The limits of fading in [0006](0006-tracky-preset.md) still apply when `fade_s` is
  above 0.
