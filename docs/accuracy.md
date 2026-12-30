# Accuracy

Results of tracky's presets at their default settings on MOT17, a public benchmark
of pedestrian videos.

**Read this first.** These are the seven *training* videos of MOT17, scored on our
machine, with the detections that come with the dataset. Most published MOT17
results use the hidden test videos, a stronger detector, or both. Do not compare
them with this table.

| Tracker | Detections | HOTA | DetA | AssA | MOTA | IDF1 | ID switches |
|---|---|---:|---:|---:|---:|---:|---:|
| `botsort` | SDP | 53.8 | 55.2 | 52.8 | 63.9 | 63.4 | 1,256 |
| `botsort` | FRCNN | 48.0 | 45.5 | 50.9 | 49.4 | 54.8 | 927 |
| `bytetrack` | SDP | 53.8 | 55.3 | 52.5 | 63.9 | 63.2 | 1,310 |
| `bytetrack` | FRCNN | 48.0 | 45.5 | 50.9 | 49.3 | 54.8 | 936 |
| `cbiou` | SDP | 51.6 | 53.5 | 50.0 | 63.4 | 62.3 | 1,196 |
| `cbiou` | FRCNN | 46.2 | 44.9 | 47.8 | 49.4 | 52.7 | 703 |
| `ocsort` | SDP | 53.8 | 54.8 | 53.0 | 63.4 | 63.6 | 1,452 |
| `ocsort` | FRCNN | 47.3 | 45.1 | 49.8 | 49.2 | 54.2 | 967 |
| `sfsort` | SDP | 51.4 | 53.5 | 49.5 | 63.2 | 61.5 | 1,265 |
| `sfsort` | FRCNN | 46.9 | 44.8 | 49.2 | 49.3 | 53.2 | 764 |
| `sort` | SDP | 47.9 | 54.1 | 42.6 | 61.7 | 53.9 | 1,870 |
| `sort` | FRCNN | 45.2 | 44.7 | 45.9 | 48.7 | 51.2 | 865 |
| `tracky` | SDP | 54.2 | 55.3 | 53.3 | 64.1 | 64.0 | 1,058 |
| `tracky` | FRCNN | 47.8 | 45.4 | 50.6 | 49.5 | 54.7 | 844 |

Higher is better, except for ID switches. HOTA weighs finding objects (DetA) and
keeping their ids (AssA) equally. The third set of MOT17 detections, DPM, is left
out: its scores are not between 0 and 1, which tracky requires.

## Moving cameras

These are the same videos, with `CameraMotion()` at its default settings on every frame,
given the boxes of all detections of that frame. The settings were fixed before the run,
and it was run once. Each camera row is the tracker of its name with `camera=`:

| Tracker | Detections | HOTA | DetA | AssA | MOTA | IDF1 | ID switches |
|---|---|---:|---:|---:|---:|---:|---:|
| `botsort` | SDP | 53.8 | 55.2 | 52.8 | 63.9 | 63.4 | 1,256 |
| `botsort` + camera | SDP | 55.2 | 55.2 | 55.3 | 64.2 | 66.0 | 979 |
| `bytetrack` + camera | SDP | 55.0 | 55.3 | 54.8 | 64.2 | 65.6 | 1,094 |
| `ocsort` + camera | SDP | 54.9 | 54.8 | 55.2 | 63.7 | 65.6 | 1,105 |
| `tracky` + camera | SDP | 55.4 | 55.4 | 55.5 | 64.4 | 66.1 | 765 |
| `botsort` | FRCNN | 48.0 | 45.5 | 50.9 | 49.4 | 54.8 | 927 |
| `botsort` + camera | FRCNN | 49.2 | 45.5 | 53.4 | 49.7 | 56.8 | 595 |
| `bytetrack` + camera | FRCNN | 49.1 | 45.5 | 53.1 | 49.7 | 56.6 | 625 |
| `ocsort` + camera | FRCNN | 48.9 | 45.2 | 53.0 | 49.5 | 56.4 | 600 |
| `tracky` + camera | FRCNN | 48.6 | 45.5 | 52.2 | 49.8 | 56.2 | 554 |

The gain comes from the four videos with a moving camera, MOT17-05, -10, -11 and -13. HOTA
of `botsort` with SDP went from 52.0 to 51.9 on -05, from 40.8 to 51.4 on -10, from 57.8 to 58.0
on -11 and from 47.9 to 50.2 on -13. With FRCNN it went from 45.9 to 46.4, from 39.8 to 43.7,
from 54.7 to 55.6 and from 43.6 to 50.0. The three videos from fixed cameras, -02, -04 and -09,
change by at most 0.1.

The measurement gave up in at most 11 of the 837 frames of one video. It needs the MOT17
images, not only the labels: [`benchmarks/camera_accuracy.py`](../benchmarks/camera_accuracy.py)
reads them.

## The `tracky` preset

`tracky` was run once, with settings chosen on simulated detections beforehand
([decision 0006](decisions/0006-tracky-preset.md)). With camera motion and SDP it switches
ids 22% less often than `botsort`, at a slightly higher HOTA. With FRCNN it is 7% less often,
but HOTA is 0.6 lower. FRCNN misses more people, so tracks are unseen more often, and a track that
has faded is harder to find again. Nothing was changed because of these scores.

MOT17 did play a part before: we found the cause of the id switches by looking at where
`botsort` fails on these videos. The remedy and its values were then chosen without them.

## MOT17 and the defaults

No setting was fitted to MOT17. The motion settings were
[chosen on other videos](motion-noise.md). But MOT17 was not unseen either, and the
first results changed what we did next.

`bytetrack` was scored three times:

| HOTA of `bytetrack` | SDP | FRCNN |
|---|---:|---:|
| 1. Placeholder settings | 53.5 | 48.0 |
| 2. Chosen on fixed cameras | 53.2 | 45.5 |
| 3. Chosen on fixed and moving cameras: the defaults | 53.8 | 48.0 |

The second settings were better on most videos from fixed cameras and much worse on
those from moving ones (HOTA 32.7 instead of 40.9 on MOT17-10 with SDP). The videos
used for the choice had only fixed cameras, so we added camera motion to them and
chose again. Without camera motion, moving cameras were the weak spot of `bytetrack`: with
SDP, 874 of its 1,310 ID switches are in the four videos from moving cameras, which show
fewer people than the other three. The [moving cameras](#moving-cameras) section has the
results with camera motion.

The defaults score about the same as the placeholders. What changed is that there
is now a reason for them.

`ocsort` was scored three times too. The first version used the paper's direction rule
as we read it, with a flat bonus per pair. That bonus was our mistake. It gave SDP 50.2
(2,392 ID switches) and FRCNN 47.1 (1,011). With `min_shift` 0.3, still with the bonus, it gave SDP 53.5
(1,422) and FRCNN 47.3 (979). The shipped version, a pure penalty with `min_shift` 1.0,
gives SDP 53.8 (1,452) and FRCNN 47.3 (967).

The first MOT17 result is what made us look for the problem. The cause was found, and
the value chosen, on made-up crowds
([`benchmarks/direction_shift.py`](../benchmarks/direction_shift.py)), by a rule fixed
beforehand. See [ADR 0003](decisions/0003-motion-trackers.md).

`cbiou` and `sfsort` were scored once, at the settings of their papers and our fixed
choices, and nothing was changed after it.

## Reproduce

Download the [MOT17 labels](https://motchallenge.net/data/MOT17/) and follow
"Accuracy" in [`benchmarks/README.md`](../benchmarks/README.md). The camera rows need the
MOT17 images too:

```sh
python -m benchmarks.camera_accuracy IMAGES/train MOT17/train results --detector SDP
.venv-eval/bin/python -m benchmarks.accuracy score MOT17/train results --detector SDP \
    --tracker botsort --tracker botsort+camera --tracker bytetrack+camera --tracker ocsort+camera \
    --tracker tracky+camera
```

MOT17 is licensed for non-commercial use, and none of its data is in this repository.

## Sources

- MOT17: Milan et al., "MOT16: A Benchmark for Multi-Object Tracking", 2016.
- HOTA: Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object
  Tracking", IJCV 2020. Scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval),
  commit `12c8791`.
