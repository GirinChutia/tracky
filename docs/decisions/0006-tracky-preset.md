# 0006: The `tracky` preset

Superseded for the `tracky` preset by [0010](0010-tracky-preset-v2.md); the fading rule remains an option.

Status: accepted 2026-12-29.

The other presets follow their papers. `tracky` is our own: what works best in our own tests.
It starts as `botsort` with one new rule.

## Fading trust in lost tracks

Many id switches happen when a track that lost its own person takes the detection of someone
who is still being tracked. So a lost track counts for less the longer it is unseen, but never
less than half:

    similarity = similarity * max(exp(-unseen_s / fade_s), fade_to)

- For tracks that are lost when the frame begins, in every spatial stage (`IoU` or `BBSI`) and with every such
  similarity. `Appearance` stages do not fade: an appearance vector does not drift while the person is unseen; see
  [0007](0007-appearance-only-reid.md). `unseen_s` is the time of this frame minus the time of the track's last match.
- Applied after `Score` and before the minimum similarity, the class check and `prefer`.
- `Lifecycle.fade_s`, seconds, 0 or more, default 0 (off). `Lifecycle.fade_to`, 0 to 1, default 0.5.
- With a minimum of 0.2 and `fade_to` 0.5 a long-lost track still needs an IoU above 0.4. A
  config whose minimum divided by `fade_to` reaches 1 can never revive such tracks by overlap; that is allowed and documented.
- Off costs nothing. On, it is one factor per lost track.

## Preset

`tracky(strong_score=0.6, weak_score=0.1, new_track_score=0.7, min_iou=0.2, confirm_hits=1, max_unseen_s=1.0,
fade_s=1.0, fade_to=0.5, same_class=True)`, the appearance options of `botsort`, and `reid=False`,
`reid_min_similarity=0.75` from [0007](0007-appearance-only-reid.md).

New objects are reported at once. `confirm_hits=3` waits for three matches: ids are a little steadier, but 2 to 3% of the correct boxes are lost.

## Evidence

Simulated detector (jitter, misses, partial, duplicate, merged and false boxes) on MEVA annotations and on
made-up crowds. Rule fixed beforehand: at least 5% fewer id switches, higher IDF1, HOTA not more than 0.1 lower in any of three
detector qualities. The form was chosen after seeing the first data, so it was confirmed once on MEVA files and crowds not used before:

| | id switches | IDF1 | HOTA |
|---|---:|---:|---:|
| `botsort`, MEVA | -34.9% | +0.6 | +0.5 |
| `botsort`, crowds | -19.9% | +0.8 | +0.8 |
| `bytetrack`, MEVA | -36.2% | +1.2 | +1.0 |
| `bytetrack`, crowds | -22.2% | +1.4 | +1.0 |

Tried and dropped: no new track on top of another (worse on MEVA), confirmed tracks before lost ones (much worse), fading speed (no gain),
a higher minimum IoU (worse), a stronger fade down to 0 (more gain, but people hidden for 0.9 s lost their id).

## Limits

- Everything above uses simulated detections. The cause (lost tracks taking detections) was found on MOT17 failures; the rule and its values were not.
- MOT17, run once afterwards with camera motion, against `botsort`: with SDP detections 22% fewer id switches and HOTA +0.2; with FRCNN, which
  misses many more people, 7% fewer and HOTA -0.6. By the rule above it passes with SDP and fails with FRCNN. Nothing was changed because of it.
- So the preset suits detectors that rarely miss an object. Telling "missed for a moment" from "gone" is open.
- At 10 frames per second on crowds the result fell short of the acceptance threshold by 0.05 HOTA at the lowest detector quality.
- With `max_unseen_s=3`, people hidden for 2.5 s kept their id about half the time, against 91 to 100% without fading.
- `new_track_score` 0.7 instead of 0.6 costs 4 to 7% of the correct boxes in the simulation, and gives fewer false tracks.
