# Accuracy

Results of tracky's presets at their default settings on MOT17, a public benchmark
of pedestrian videos.

**Read this first.** These are the seven *training* videos of MOT17, scored on our
machine, with the detections that come with the dataset. Most published MOT17
results use the hidden test videos, a stronger detector, or both. Do not compare
them with this table.

| Tracker | Detections | HOTA | DetA | AssA | MOTA | IDF1 | ID switches |
|---|---|---:|---:|---:|---:|---:|---:|
| `bytetrack` | SDP | 53.8 | 55.3 | 52.5 | 63.9 | 63.2 | 1,310 |
| `bytetrack` | FRCNN | 48.0 | 45.5 | 50.9 | 49.3 | 54.8 | 936 |
| `sort` | SDP | 47.9 | 54.1 | 42.6 | 61.7 | 53.9 | 1,870 |
| `sort` | FRCNN | 45.2 | 44.7 | 45.9 | 48.7 | 51.2 | 865 |

Higher is better, except for ID switches. HOTA weighs finding objects (DetA) and
keeping their ids (AssA) equally. The third set of MOT17 detections, DPM, is left
out: its scores are not between 0 and 1, which tracky requires.

## MOT17 and the defaults

No setting was fitted to MOT17. The motion settings were
[chosen on other videos](motion-noise.md). But MOT17 was not unseen either. It was
scored three times, and the second result changed what we did next:

| HOTA of `bytetrack` | SDP | FRCNN |
|---|---:|---:|
| 1. Placeholder settings | 53.5 | 48.0 |
| 2. Chosen on fixed cameras | 53.2 | 45.5 |
| 3. Chosen on fixed and moving cameras: the defaults | 53.8 | 48.0 |

The second settings were better on most videos from fixed cameras and much worse on
those from moving ones (HOTA 32.7 instead of 40.9 on MOT17-10 with SDP). The videos
used for the choice had only fixed cameras, so we added camera motion to them and
chose again.

The defaults score about the same as the placeholders. What changed is that there
is now a reason for them.

## Reproduce

Download the [MOT17 labels](https://motchallenge.net/data/MOT17/) and follow
"Accuracy" in [`benchmarks/README.md`](../benchmarks/README.md). MOT17 is licensed
for non-commercial use, and none of its data is in this repository.

## Sources

- MOT17: Milan et al., "MOT16: A Benchmark for Multi-Object Tracking", 2016.
- HOTA: Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object
  Tracking", IJCV 2020. Scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval),
  commit `12c8791`.
