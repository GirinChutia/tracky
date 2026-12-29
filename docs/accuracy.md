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
| `cbiou` | SDP | 51.6 | 53.5 | 50.0 | 63.4 | 62.3 | 1,196 |
| `cbiou` | FRCNN | 46.2 | 44.9 | 47.8 | 49.4 | 52.7 | 703 |
| `ocsort` | SDP | 53.8 | 54.8 | 53.0 | 63.4 | 63.6 | 1,452 |
| `ocsort` | FRCNN | 47.3 | 45.1 | 49.8 | 49.2 | 54.2 | 967 |
| `sfsort` | SDP | 51.4 | 53.5 | 49.5 | 63.2 | 61.5 | 1,265 |
| `sfsort` | FRCNN | 46.9 | 44.8 | 49.2 | 49.3 | 53.2 | 764 |
| `sort` | SDP | 47.9 | 54.1 | 42.6 | 61.7 | 53.9 | 1,870 |
| `sort` | FRCNN | 45.2 | 44.7 | 45.9 | 48.7 | 51.2 | 865 |

Higher is better, except for ID switches. HOTA weighs finding objects (DetA) and
keeping their ids (AssA) equally. The third set of MOT17 detections, DPM, is left
out: its scores are not between 0 and 1, which tracky requires.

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
chose again. Moving cameras are still the weak spot: with SDP, 874 of the 1,310 ID
switches of `bytetrack` are in the four videos from moving cameras, which show fewer
people than the other three.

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
"Accuracy" in [`benchmarks/README.md`](../benchmarks/README.md). MOT17 is licensed
for non-commercial use, and none of its data is in this repository.

## Sources

- MOT17: Milan et al., "MOT16: A Benchmark for Multi-Object Tracking", 2016.
- HOTA: Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object
  Tracking", IJCV 2020. Scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval),
  commit `12c8791`.
