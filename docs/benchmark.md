# Detailed benchmark results

We ran tracky's 11 presets and 14 trackers from three other packages on the same boxes, with the
same scoring tool, on one computer. This page has all the results, the method and its limits. The
[benchmark guide](../benchmarks/README.md#reproduce-the-readme-results) explains how to repeat it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-latency-dark.svg">
  <img alt="Accuracy (HOTA) against time per frame for tracky's default preset and 14 other trackers on MOT17, SportsMOT, MOT20 and DanceTrack." src="assets/accuracy-latency-light.svg">
</picture>

## Limits of this benchmark

This benchmark covers one narrow case: boxes only, default settings, and people. Keep these limits
in mind when you compare trackers:

- We made tracky and chose its default settings on these four datasets. We did not tune the other
  trackers for them, which favors tracky.
- Matching by appearance and camera motion are off for every tracker. Several of the other trackers
  are designed to use them. BoxMOT, for example, publishes higher MOT17 scores than the ones here.
- The differences in accuracy between the best trackers are small. See
  [How certain the differences are](#how-certain-the-differences-are).
- The SportsMOT detector was trained on the training and validation videos, so scores on SportsMOT
  are too high for every tracker.
- We measured times on one computer. We have not tested vehicles, animals or other processors.

The other packages are [BoxMOT](https://github.com/mikel-brostrom/boxmot) 26.0.0,
[Roboflow trackers](https://github.com/roboflow/trackers) 2.7.1 and
[supervision](https://github.com/roboflow/supervision) 0.30.0. We used them only through their public
Python interfaces. If we set one up wrongly,
[open an issue](https://github.com/GirinChutia/tracky/issues) and we will correct it.

## Datasets

| Dataset | Part used | Videos | Frames |
|---|---|---:|---:|
| MOT17 | ablation | 7 | 2,652 |
| SportsMOT | val | 45 | 26,970 |
| MOT20 | ablation | 4 | 4,464 |
| DanceTrack | val | 25 | 25,508 |

"Ablation" is the second half of each training video, as in the ByteTrack paper and BoxMOT. The
detector was trained on the first half.

## Results

The best value in each column is bold.

### HOTA (higher is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **66.16** | **80.93** | **71.54** | **56.45** |
| tracky `hybridsort` | 65.57 | 77.56 | 71.32 | 54.32 |
| Roboflow BoT-SORT | 64.48 | 76.53 | 71.35 | 54.66 |
| Roboflow C-BIoU | 64.60 | 77.99 | 69.99 | 53.77 |
| tracky `tracktrack` | 64.72 | 75.66 | 70.57 | 54.67 |
| tracky `ocsort` | 64.00 | 76.98 | 69.41 | 54.39 |
| tracky `botsort` | 64.17 | 75.19 | 71.00 | 54.23 |
| tracky `bytetrack` | 64.00 | 75.16 | 70.87 | 53.96 |
| BoxMOT BoT-SORT | 64.71 | 72.36 | 71.22 | 54.23 |
| BoxMOT OC-SORT | 64.54 | 75.16 | 69.86 | 51.33 |
| Roboflow OC-SORT | 64.28 | 75.45 | 69.62 | 51.25 |
| tracky `deepocsort` | 62.41 | 76.93 | 68.18 | 53.04 |
| BoxMOT Deep OC-SORT | 64.12 | 75.34 | 69.64 | 49.52 |
| supervision ByteTrack | 63.06 | 76.27 | 70.06 | 49.01 |
| BoxMOT OccluBoost | 65.99 | 69.29 | 71.19 | 51.89 |
| tracky `cbiou` | 63.69 | 77.63 | 68.44 | 48.38 |
| BoxMOT BoostTrack | 64.89 | 71.30 | 71.02 | 50.59 |
| BoxMOT HybridSORT | 58.65 | 80.51 | 61.97 | 54.78 |
| tracky `sfsort` | 64.54 | 74.96 | 59.22 | 50.15 |
| BoxMOT ByteTrack | 63.89 | 67.83 | 69.86 | 46.38 |
| Roboflow ByteTrack | 59.01 | 76.93 | 63.44 | 48.32 |
| BoxMOT SFSORT | 60.62 | 74.45 | 66.91 | 45.44 |
| tracky `boosttrack` | 59.26 | 74.42 | 65.49 | 45.43 |
| tracky `sort` | 59.95 | 70.11 | 65.11 | 44.03 |
| Roboflow SORT | 52.06 | 73.46 | 62.16 | 41.82 |

### IDF1 (higher is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **78.01** | 83.79 | **86.43** | 56.71 |
| tracky `hybridsort` | 77.42 | 79.70 | 86.11 | 53.16 |
| Roboflow BoT-SORT | 75.77 | 76.18 | 85.84 | 54.17 |
| Roboflow C-BIoU | 76.24 | 77.92 | 84.06 | 54.22 |
| tracky `tracktrack` | 76.03 | 76.72 | 84.76 | 54.34 |
| tracky `ocsort` | 74.92 | 78.95 | 83.57 | 54.55 |
| tracky `botsort` | 75.19 | 76.50 | 85.57 | 54.36 |
| tracky `bytetrack` | 74.86 | 76.44 | 85.31 | 53.80 |
| BoxMOT BoT-SORT | 75.69 | 74.64 | 85.70 | 54.80 |
| BoxMOT OC-SORT | 75.86 | 74.60 | 84.59 | 50.16 |
| Roboflow OC-SORT | 75.56 | 74.99 | 84.15 | 49.44 |
| tracky `deepocsort` | 73.22 | 78.90 | 81.81 | 52.94 |
| BoxMOT Deep OC-SORT | 74.87 | 74.79 | 83.65 | 47.37 |
| supervision ByteTrack | 73.22 | 75.81 | 83.45 | 46.97 |
| BoxMOT OccluBoost | 77.62 | 70.27 | 85.67 | 52.55 |
| tracky `cbiou` | 73.97 | 76.96 | 81.90 | 44.38 |
| BoxMOT BoostTrack | 76.57 | 72.65 | 86.19 | 49.75 |
| BoxMOT HybridSORT | 65.42 | **83.83** | 71.80 | **57.14** |
| tracky `sfsort` | 75.91 | 73.64 | 71.22 | 47.50 |
| BoxMOT ByteTrack | 75.49 | 76.81 | 84.76 | 51.24 |
| Roboflow ByteTrack | 68.55 | 77.09 | 76.61 | 46.27 |
| BoxMOT SFSORT | 66.80 | 71.51 | 77.52 | 38.37 |
| tracky `boosttrack` | 68.59 | 75.49 | 77.62 | 41.81 |
| tracky `sort` | 65.55 | 68.08 | 74.06 | 36.35 |
| Roboflow SORT | 56.91 | 71.77 | 72.65 | 35.56 |

### ID switches (lower is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **220** | **520** | **831** | 1,785 |
| tracky `hybridsort` | 227 | 775 | 854 | 1,860 |
| Roboflow BoT-SORT | 297 | 1,131 | 954 | 2,126 |
| Roboflow C-BIoU | 269 | 772 | 1,122 | 2,383 |
| tracky `tracktrack` | 225 | 1,352 | 904 | **1,673** |
| tracky `ocsort` | 345 | 931 | 1,189 | 2,229 |
| tracky `botsort` | 266 | 1,560 | 888 | 2,074 |
| tracky `bytetrack` | 296 | 1,568 | 976 | 2,149 |
| BoxMOT BoT-SORT | 261 | 960 | 972 | 2,104 |
| BoxMOT OC-SORT | 254 | 1,172 | 1,019 | 2,463 |
| Roboflow OC-SORT | 262 | 1,139 | 1,064 | 2,433 |
| tracky `deepocsort` | 361 | 936 | 1,387 | 2,373 |
| BoxMOT Deep OC-SORT | 306 | 1,197 | 1,195 | 2,832 |
| supervision ByteTrack | 499 | 1,383 | 1,589 | 3,175 |
| BoxMOT OccluBoost | 304 | 1,727 | 975 | 2,317 |
| tracky `cbiou` | 383 | 760 | 1,624 | 3,392 |
| BoxMOT BoostTrack | 243 | 1,172 | 926 | 2,100 |
| BoxMOT HybridSORT | 693 | 709 | 2,209 | 3,459 |
| tracky `sfsort` | 297 | 2,430 | 986 | 3,126 |
| BoxMOT ByteTrack | 285 | 964 | 1,048 | 2,368 |
| Roboflow ByteTrack | 483 | 827 | 2,161 | 3,026 |
| BoxMOT SFSORT | 567 | 1,546 | 2,123 | 3,625 |
| tracky `boosttrack` | 570 | 1,236 | 2,485 | 4,249 |
| tracky `sort` | 779 | 2,231 | 3,590 | 4,050 |
| Roboflow SORT | 1,046 | 1,236 | 3,200 | 4,703 |

### Median time per frame in µs (lower is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | 3.8 | 3.0 | 25.3 | 2.2 |
| tracky `hybridsort` | 4.0 | 3.2 | 29.5 | 2.4 |
| Roboflow BoT-SORT | 374.2 | 291.3 | 3,765.1 | 226.4 |
| Roboflow C-BIoU | 375.5 | 289.3 | 3,745.4 | 225.8 |
| tracky `tracktrack` | 3.3 | 2.6 | 23.1 | 2.0 |
| tracky `ocsort` | 3.4 | 3.0 | 24.8 | 2.2 |
| tracky `botsort` | 3.2 | 2.5 | 23.0 | 2.0 |
| tracky `bytetrack` | 3.1 | **2.5** | 21.7 | 2.0 |
| BoxMOT BoT-SORT | 505.8 | 366.3 | 3,042.6 | 345.5 |
| BoxMOT OC-SORT | 746.0 | 509.9 | 6,052.9 | 460.8 |
| Roboflow OC-SORT | 334.6 | 240.9 | 3,157.8 | 206.2 |
| tracky `deepocsort` | 9.5 | 7.4 | 296.3 | 5.2 |
| BoxMOT Deep OC-SORT | 835.2 | 547.9 | 6,851.8 | 503.0 |
| supervision ByteTrack | 518.1 | 388.0 | 4,997.5 | 354.0 |
| BoxMOT OccluBoost | 941.0 | 682.6 | 8,115.5 | 592.5 |
| tracky `cbiou` | 3.1 | 2.5 | 25.8 | 2.0 |
| BoxMOT BoostTrack | 789.5 | 592.1 | 6,639.3 | 541.0 |
| BoxMOT HybridSORT | 1,309.8 | 866.8 | 13,425.4 | 783.6 |
| tracky `sfsort` | 3.1 | 2.6 | 22.8 | 2.1 |
| BoxMOT ByteTrack | 545.5 | 358.5 | 3,401.1 | 353.2 |
| Roboflow ByteTrack | 245.4 | 150.8 | 1,769.4 | 156.6 |
| BoxMOT SFSORT | 186.2 | 151.7 | 945.5 | 143.4 |
| tracky `boosttrack` | 4.0 | 2.9 | 34.5 | 2.5 |
| tracky `sort` | **2.8** | 2.5 | **19.1** | **1.9** |
| Roboflow SORT | 312.1 | 147.8 | 2,099.5 | 144.4 |


## How certain the differences are

This table compares tracky's default preset with the tracker from another package that has the
highest HOTA on each dataset:

| Dataset | Compared with | Difference in HOTA | Likely range | Videos where tracky scores higher |
|---|---|---:|---:|---:|
| MOT17 | BoxMOT OccluBoost | +0.17 | −0.74 to +2.33 | 6 of 7 |
| SportsMOT | BoxMOT HybridSORT | +0.42 | −1.86 to +2.66 | 26 of 45 |
| MOT20 | Roboflow BoT-SORT | +0.18 | +0.07 to +0.42 | 4 of 4 |
| DanceTrack | BoxMOT HybridSORT | +1.67 | −1.21 to +4.39 | 16 of 25 |

The likely range is a 95% interval from a paired bootstrap: we drew a random set of videos, with
repeats, 10,000 times and recalculated the difference for each set. On MOT17, SportsMOT and DanceTrack
the range includes 0, so these results do not show which tracker is more accurate. On MOT20 the
range is above 0, but it rests on only four videos.

## Method

- The boxes come from YOLOX-X at 800 x 1440, with a minimum score of 0.01 and non-maximum
  suppression at 0.7. Boxes are
  cut off at the image edge, except on MOT17, where the labels continue past it.
- The scores come from TrackEval commit `12c8791`. `tracky.eval` agrees with it to within 0.006 points
  on every tracker and dataset. TrackEval reads boxes rounded to two decimals.
- We measured times on one thread of an Apple M5, plugged in. The first 30 frames of each video are not
  timed. Each number is the middle of three runs; tracky's own time varied by up to 48% between
  them on MOT17, where a frame takes 3 to 5 µs.
- tracky `deepocsort` needs appearance vectors. We gave it constant ones, so appearance has no effect.
- [`benchmarks/results.json`](benchmarks/results.json) has every number, with versions.

## Correction to earlier MOT17 results

Until 2026-12-31 our documents gave tracky 61.45 HOTA and BoxMOT OccluBoost 62.01 on MOT17 with these
boxes. Every tracker's score was too low: our detector script cut boxes off at the image
edge, but 17% of MOT17's labels continue past it. We also used one extra frame per video. The
results with the public MOT17 boxes in [Accuracy](accuracy.md) are not affected.
