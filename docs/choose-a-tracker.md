# Choose and tune a tracker

Start with the `tracky` preset and its default settings. Change something only when you see a
problem in your own video.

- [Choose a preset](#choose-a-preset)
- [Fix a tracking problem](#fix-a-tracking-problem)
- [Set the score levels for your detector](#set-the-score-levels-for-your-detector)
- [Measure a change](#measure-a-change)

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", fps=30)
longer_memory = tracky.Tracker("tracky", fps=30, max_unseen_s=3.0)
```

Pass a preset's options as keywords, as in the last line. [Presets](presets.md) lists the options of
each preset.

## Choose a preset

`tracky` is our own method. In our [benchmark](benchmark.md) it has the highest HOTA on MOT17 and
DanceTrack, and places second on SportsMOT and third on MOT20. We chose its settings on those
datasets, so expect smaller margins on other videos.

Choose another preset if you need a published method or your video has a particular problem:

| If | Try | Why | Keep in mind |
|---|---|---|---|
| You want a well-known published method | `bytetrack` | It uses weak detections to keep a track going | Set `strong_score`, `weak_score`, and `new_track_score` for your detector |
| You want the fewest rules | `sort` | It has one matching stage | Each missed detection gives a new ID |
| Medium-score false boxes start new tracks | `botsort` | It needs a score above 0.7 to start a new track, against 0.6 for `bytetrack` | Real objects with scores near 0.6 start later or never |
| Objects stop, turn or change speed while hidden | `ocsort` | It also looks where a track was last seen | It ignores detections at or below `min_score` |
| Predicted and detected boxes barely overlap | `cbiou` | It enlarges boxes before comparing them | Larger boxes also overlap more wrong detections |
| You do not want a motion model | `sfsort` | A track stays where it was last seen | It needs `image_size` (or `edge_margin=0`) and has MOT20 HOTA 29.55 against 73.79 for `tracky`, so dense crowds are a poor fit |
| You want direction and confidence as extra cues | `hybridsort` | It compares overlap, height, direction, and score | It is slightly slower than `bytetrack` |
| Box shapes vary, or predictions are uncertain | `boosttrack` | It also compares box shape and distance from the prediction | It reports an object the third time it sees it |
| New tracks start on top of objects you already track | `tracktrack` | It matches confirmed tracks first, and blocks new tracks that overlap them | It can block a new object right beside another one |

`deepocsort` is `ocsort` with appearance, and always needs [embeddings](reid.md).

If the camera moves, pass [`camera=`](moving-cameras.md). Every preset accepts it.

## Fix a tracking problem

Change one setting at a time and compare the result on your own video. We tried these changes on
small synthetic scenes, so treat them as starting points rather than measured guarantees.

Options written in lowercase, such as `min_iou`, go to the preset:
`tracky.Tracker("bytetrack", fps=30, min_iou=0.4)`. Settings written with a class name, such as
`IoU` or `ConstantVelocity`, need [your own config](config.md#build-your-own-tracker). We tested
the changes with `sort` and `bytetrack`; other presets share most of the same options, listed in
[Presets](presets.md). Each preset accepts only the options in its own table.

### IDs swap between objects

| When | Try | Cost or limit |
|---|---|---|
| In a crowd | Match confirmed tracks first, then the rest ([example](config.md#match-confirmed-tracks-first)) | No gain if the detected boxes are already steady |
| In a crowd, with accurate boxes | Raise `min_iou` to 0.3 or 0.4 | Fast objects lose IDs more often |
| When hidden objects get lower scores | Multiply the first stage's similarity by `Score()` | Small gain; none if the scores do not drop |
| When a new object takes the ID of one that left | Lower `max_unseen_s` | IDs are lost after shorter gaps |

If people cross and boxes alone cannot tell them apart, try [matching by appearance](reid.md).

### One object gets several IDs

| When | Try | Cost or limit |
|---|---|---|
| After it was hidden | Raise `max_unseen_s` | A new object nearby is more likely to get the old ID |
| After it stopped while hidden | Give lost tracks a stage of their own with larger boxes ([example](config.md#search-wider-for-lost-tracks)) | Does not help after long gaps or with fast objects |
| In every frame, because it moves fast | Lower `min_iou` to 0.05, or set `IoU(buffer=0.5)` | More wrong matches |
| After the camera dropped frames | Pass `timestamp` instead of `fps` | None |
| After each missed detection, with `sort` | Set `max_unseen_s` above 0, or use `bytetrack` | A new object nearby is more likely to get the old ID |
| When its score drops, for example behind glass | Lower `weak_score` | More false detections can attach to tracks |
| When its class label flickers | Set `same_class=False` | `class_id` still flickers; take the most frequent value |
| When the camera moves | Pass [`camera=`](moving-cameras.md) | About 0.7 ms for a 1080p frame on an Apple M5 |

### Tracks are false, late or missing

| When | Try | Cost or limit |
|---|---|---|
| False tracks appear briefly | Set `confirm_hits=3` | Every track appears one frame later than with the usual 2 |
| False tracks come from medium scores | Raise `new_track_score`, for example to 0.8 | Real objects with low scores start late or never |
| Tracks start late | Lower `new_track_score`, `strong_score`, or `confirm_hits` | More false tracks |
| You want to see tracks before they are confirmed | Set `include=("tentative",)` | Some of them vanish |
| Objects get no track in busy scenes | If `stats.tracks_refused` is above 0, raise `Lifecycle.max_tracks` in a config (see [`Lifecycle`](config.md#lifecycle)) | More memory |

### Boxes jitter or vanish

| When | Try | Cost or limit |
|---|---|---|
| Boxes jitter | Raise `ConstantVelocity.detection_noise`, for example to 0.15 | Boxes overshoot more when an object stops or turns |
| Boxes vanish for a frame or two | Set `include=("lost",)` | The box is a prediction, and its `det_index` is -1 |

## Set the score levels for your detector

Most presets use 0.6 as the strong level. `sort` uses 0.5; `sfsort` uses 0.82; `ocsort`,
`deepocsort`, and `cbiou` set both strong and weak through `min_score` (0.6), and use no weak
detections. Detectors differ in how high their scores are, so `tracky.calibrate` suggests levels
from a sample of your detector's scores. It does not need labels:

```python
scores = np.concatenate([np.full(100, 0.15), np.full(50, 0.85)])
levels = tracky.calibrate(scores)
print(levels.weak, levels.strong, levels.new_track)
```

```text
0.15 0.51 0.61
```

Use a sample that covers the scenes you expect. `calibrate` fits the score distribution and does
not check tracking accuracy. Pass the values to a preset:

```python
tracker = tracky.Tracker(
    "tracky",
    fps=30,
    weak_score=levels.weak,
    strong_score=levels.strong,
    new_track_score=levels.new_track,
)
```

[Calibration details](config.md#calibration-details) explains how it finds them.

## Measure a change

Watching a video shows the large problems. To compare two settings, you need numbers, and for that
you need a few labeled videos of your own:

1. Save the detections and labels once with [`tracky.cache`](tools.md#cache-sequences-trackycache),
   so you do not run the detector again.
2. Score each setting on the labeled frames with [`tracky.eval`](tools.md#score-tracks-trackyeval),
   which reports HOTA, CLEAR MOT, and ID scores.
3. Find the cause of each ID switch with [`tracky.debug`](tools.md#find-the-cause-of-id-switches-trackydebug),
   which replays the sequence and records the event behind each switch.
4. Search many settings at once with [`tracky.tune`](tools.md#tune-settings-trackytune), which ranks
   trials by a metric you choose and can enforce a per-frame time budget.

Keep some videos out of the search, and use them only for the final check. Otherwise the search
overstates accuracy on video it has not seen.
