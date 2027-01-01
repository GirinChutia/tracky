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
- Matching by appearance and camera motion are off for every tracker. BoxMOT, for example,
  publishes higher MOT17 scores when those features are enabled.
- The differences in accuracy between the best trackers are small. See
  [How certain the differences are](#how-certain-the-differences-are).
- The SportsMOT detector was trained on the training and validation videos, so scores on SportsMOT
  are too high for every tracker.
- We measured times on one computer. We have not tested vehicles, animals, or other processors.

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

On the same boxes, `tracky` runs 138× to 334× faster than the highest-HOTA external tracker on
each dataset (2.88 vs 765.73 µs on MOT17, 2.58 vs 820.08 µs on SportsMOT, 19.04 vs 2,622.23 µs on
MOT20, and 2.08 vs 695.58 µs on DanceTrack). Against the fastest external tracker on each dataset, it
is 43× to 55× faster.

### HOTA (higher is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **68.20** | 79.37 | 73.81 | **61.50** |
| tracky `hybridsort` | 67.14 | 78.27 | 73.57 | 60.27 |
| Roboflow BoT-SORT | 67.97 | 77.24 | 73.77 | 58.07 |
| tracky `tracktrack` | 67.28 | 76.15 | 72.78 | 60.50 |
| Roboflow C-BIoU | 67.53 | 78.61 | 73.11 | 56.68 |
| tracky `cbiou` | 67.60 | 79.38 | 72.25 | 55.55 |
| tracky `botsort` | 67.73 | 75.48 | 73.46 | 57.33 |
| tracky `bytetrack` | 67.22 | 75.46 | 73.54 | 57.34 |
| tracky `ocsort` | 66.57 | 76.95 | 72.25 | 57.52 |
| BoxMOT OC-SORT | 66.47 | 76.49 | 72.34 | 56.60 |
| supervision ByteTrack | 66.58 | 76.00 | 73.70 | 55.38 |
| Roboflow OC-SORT | 66.17 | 76.25 | 72.05 | 56.97 |
| BoxMOT BoT-SORT | 67.48 | 73.29 | **74.03** | 56.57 |
| tracky `deepocsort` | 66.57 | 76.95 | 72.25 | 57.52 |
| BoxMOT Deep OC-SORT | 66.25 | 76.49 | 72.77 | 55.06 |
| BoxMOT HybridSORT | 61.01 | **82.63** | 67.10 | 59.62 |
| Roboflow ByteTrack | 63.13 | 78.85 | 68.38 | 57.18 |
| BoxMOT OccluBoost | 68.05 | 70.70 | 73.92 | 54.85 |
| tracky `boosttrack` | 66.27 | 74.77 | 71.90 | 54.33 |
| BoxMOT BoostTrack | 66.80 | 72.21 | 73.45 | 52.97 |
| BoxMOT SFSORT | 62.59 | 75.73 | 69.13 | 51.19 |
| BoxMOT ByteTrack | 67.68 | 67.89 | 72.77 | 49.74 |
| Roboflow SORT | 57.77 | 75.76 | 69.26 | 52.80 |
| tracky `sort` | 61.95 | 71.47 | 67.86 | 49.24 |
| tracky `sfsort` | 65.67 | 75.57 | 29.55 | 55.55 |

### IDF1 (higher is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **80.22** | 79.52 | **88.71** | 62.07 |
| tracky `hybridsort` | 78.63 | 80.04 | 88.25 | 60.72 |
| Roboflow BoT-SORT | 79.47 | 76.55 | 88.22 | 58.79 |
| tracky `tracktrack` | 78.66 | 77.22 | 87.15 | 60.84 |
| Roboflow C-BIoU | 78.98 | 78.57 | 87.55 | 57.55 |
| tracky `cbiou` | 78.74 | 78.88 | 86.27 | 54.03 |
| tracky `botsort` | 79.96 | 76.43 | 88.11 | 58.57 |
| tracky `bytetrack` | 78.64 | 76.41 | 88.03 | 58.42 |
| tracky `ocsort` | 77.94 | 78.60 | 86.65 | 58.34 |
| BoxMOT OC-SORT | 77.91 | 75.71 | 87.06 | 57.11 |
| supervision ByteTrack | 77.13 | 75.20 | 87.67 | 54.45 |
| Roboflow OC-SORT | 77.73 | 75.30 | 86.60 | 57.71 |
| BoxMOT BoT-SORT | 78.68 | 75.29 | 88.55 | 57.70 |
| tracky `deepocsort` | 77.94 | 78.60 | 86.65 | 58.34 |
| BoxMOT Deep OC-SORT | 77.64 | 75.67 | 87.31 | 55.02 |
| BoxMOT HybridSORT | 68.22 | **86.17** | 77.44 | **62.32** |
| Roboflow ByteTrack | 73.30 | 78.70 | 81.75 | 57.98 |
| BoxMOT OccluBoost | 80.09 | 72.10 | 88.69 | 56.58 |
| tracky `boosttrack` | 77.29 | 75.94 | 85.60 | 54.24 |
| BoxMOT BoostTrack | 78.24 | 73.63 | 88.41 | 53.62 |
| BoxMOT SFSORT | 69.06 | 72.84 | 79.92 | 45.36 |
| BoxMOT ByteTrack | 79.17 | 76.91 | 87.94 | 56.17 |
| Roboflow SORT | 63.56 | 74.19 | 81.90 | 48.10 |
| tracky `sort` | 67.69 | 69.55 | 77.06 | 42.74 |
| tracky `sfsort` | 76.98 | 74.15 | 25.72 | 54.44 |

### ID switches (lower is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | **172** | 655 | 601 | **1,235** |
| tracky `hybridsort` | 201 | 746 | 634 | 1,249 |
| Roboflow BoT-SORT | 199 | 1,105 | 659 | 1,452 |
| tracky `tracktrack` | 181 | 1,301 | 685 | 1,255 |
| Roboflow C-BIoU | 192 | 711 | 750 | 1,535 |
| tracky `cbiou` | 285 | 621 | 992 | 1,976 |
| tracky `botsort` | 244 | 1,497 | 639 | 1,427 |
| tracky `bytetrack` | 265 | 1,501 | 673 | 1,451 |
| tracky `ocsort` | 269 | 933 | 790 | 1,545 |
| BoxMOT OC-SORT | 228 | 1,094 | 626 | 1,470 |
| supervision ByteTrack | 430 | 1,306 | 994 | 2,053 |
| Roboflow OC-SORT | 224 | 1,067 | 679 | 1,430 |
| BoxMOT BoT-SORT | 193 | 938 | 658 | 1,438 |
| tracky `deepocsort` | 269 | 933 | 790 | 1,545 |
| BoxMOT Deep OC-SORT | 258 | 1,079 | 737 | 1,611 |
| BoxMOT HybridSORT | 529 | **577** | 1,442 | 2,015 |
| Roboflow ByteTrack | 411 | 719 | 1,594 | 1,839 |
| BoxMOT OccluBoost | 202 | 1,583 | 657 | 1,489 |
| tracky `boosttrack` | 364 | 1,106 | 1,179 | 2,191 |
| BoxMOT BoostTrack | 205 | 1,133 | 583 | 1,515 |
| BoxMOT SFSORT | 502 | 1,426 | 1,627 | 2,629 |
| BoxMOT ByteTrack | 197 | 920 | 725 | 1,696 |
| Roboflow SORT | 938 | 1,025 | 2,085 | 2,708 |
| tracky `sort` | 700 | 2,145 | 3,002 | 3,108 |
| tracky `sfsort` | 207 | 2,215 | **318** | 1,935 |

### Median time per frame in µs (lower is better)

| Tracker | MOT17 | SportsMOT | MOT20 | DanceTrack |
|---|---:|---:|---:|---:|
| tracky `tracky` | 2.9 | 2.6 | 19.0 | 2.1 |
| tracky `hybridsort` | 3.1 | 2.8 | 21.8 | 2.2 |
| Roboflow BoT-SORT | 333.6 | 287.0 | 3,583.5 | 212.8 |
| tracky `tracktrack` | 2.5 | 2.2 | 16.9 | 1.9 |
| Roboflow C-BIoU | 338.2 | 284.7 | 3,573.0 | 212.2 |
| tracky `cbiou` | 2.4 | **2.2** | 19.3 | 1.8 |
| tracky `botsort` | 2.4 | 2.2 | 17.2 | 1.9 |
| tracky `bytetrack` | 2.5 | **2.2** | 16.2 | **1.8** |
| tracky `ocsort` | 2.7 | 2.6 | 18.5 | 2.1 |
| BoxMOT OC-SORT | 623.7 | 495.7 | 5,214.1 | 431.2 |
| supervision ByteTrack | 442.6 | 340.7 | 4,230.3 | 281.7 |
| Roboflow OC-SORT | 276.5 | 237.1 | 2,655.3 | 172.5 |
| BoxMOT BoT-SORT | 441.4 | 354.3 | 2,622.2 | 323.4 |
| tracky `deepocsort` | 7.3 | 6.2 | 213.2 | 4.7 |
| BoxMOT Deep OC-SORT | 703.3 | 529.6 | 5,750.3 | 460.5 |
| BoxMOT HybridSORT | 1,075.1 | 820.1 | 11,492.0 | 695.6 |
| Roboflow ByteTrack | 206.0 | 139.0 | 1,491.9 | 114.9 |
| BoxMOT OccluBoost | 765.7 | 664.6 | 6,881.4 | 551.9 |
| tracky `boosttrack` | 2.9 | 2.5 | 23.7 | 2.2 |
| BoxMOT BoostTrack | 659.1 | 562.1 | 5,465.5 | 493.1 |
| BoxMOT SFSORT | 159.1 | 148.3 | 812.2 | 140.9 |
| BoxMOT ByteTrack | 472.9 | 343.7 | 2,916.3 | 320.1 |
| Roboflow SORT | 217.7 | 137.3 | 1,579.4 | 114.1 |
| tracky `sort` | **2.2** | **2.2** | 14.7 | 1.8 |
| tracky `sfsort` | 2.2 | 2.3 | **7.5** | 1.9 |


## How certain the differences are

This table compares tracky's default preset with the tracker from another package that has the
highest HOTA on each dataset:

| Dataset | Compared with | Difference in HOTA | 95% bootstrap interval | Videos where tracky scores higher |
|---|---|---:|---:|---:|
| MOT17 | BoxMOT OccluBoost | +0.15 | −0.97 to +2.30 | 5 of 7 |
| SportsMOT | BoxMOT HybridSORT | −3.26 | −4.98 to −1.23 | 10 of 45 |
| MOT20 | BoxMOT BoT-SORT | −0.22 | −0.80 to −0.06 | 0 of 4 |
| DanceTrack | BoxMOT HybridSORT | +1.88 | +0.20 to +3.35 | 16 of 25 |

The 95% bootstrap interval comes from a paired bootstrap: we drew a random set of videos, with
repeats, 10,000 times and recalculated the difference for each set. If the interval includes 0, the
result does not show which tracker is more accurate.

- On DanceTrack, tracky is ahead of the best tracker from another package, and the interval is above 0.
- On MOT20, BoxMOT BoT-SORT is more accurate, by a small margin. It scores higher on all four videos,
  and BoxMOT OccluBoost also has a higher score than tracky.
- On SportsMOT, BoxMOT HybridSORT is more accurate. The camera pans a lot there, and this benchmark runs
  without camera motion. With `camera=`, `tracky` scores 80.72 HOTA, at about 2 ms per frame.
- On MOT17 the interval includes 0.

tracky's own `sfsort` preset scores 29.55 HOTA on MOT20. Following its paper, it raises the score
that a detection needs to start a track as the number of objects grows. In MOT20's crowds that limit is
above most of this detector's scores, so the preset misses most people.

## Method

- The boxes come from YOLOX-X at 800 x 1440, with a minimum score of 0.01 and non-maximum
  suppression at 0.7. Boxes are
  cut off at the image edge, except on MOT17, where the labels continue past it.
- The scores come from TrackEval commit `12c8791`. `tracky.eval` agrees with it to within 0.005 points
  on every tracker and dataset. TrackEval reads boxes rounded to two decimals.
- We measured times on one thread of an Apple M5, plugged in. The first 30 frames of each video are not
  timed. Each number is the median of three runs; tracky's own time varied by up to 14% between
  them. We repeated the three MOT17 runs, because the first ones started while the computer was busy
  and differed by up to 52%.
- The detector gets images normalized with ImageNet's mean and standard deviation, as in its training.
- tracky `deepocsort` needs appearance vectors. We gave it constant ones, so appearance has no effect.
- [`benchmarks/results.json`](benchmarks/results.json) has every number, with versions.

## Corrections to earlier results

On 2027-01-02 we fixed three causes of wrong IDs and scored tracky's presets again. This changed `tracky`,
`hybridsort`, `deepocsort` and `boosttrack`. `tracky` fell from 81.75 to 79.37 HOTA on SportsMOT, because it
no longer guesses camera motion from the boxes: on a fixed camera, that guess could give a new person an
old ID. The times are from before the fixes. In a direct comparison on MOT20, `boosttrack` became
roughly 5% to 10% slower and the others did not change beyond noise.

On 2027-01-01 we fixed the input of the detector and ran everything again. Until then the script did
not normalize the images as in the detector's training, and it used a wrong constant in the network's
normalization layers. Every tracker got the same boxes, but they were less accurate than they should
have been. With the fix, most scores rose, and tracky lost first place on SportsMOT and MOT20. We also
now score MOT20 with TrackEval's MOT20 rules.

Until 2026-12-31 our documents gave tracky 61.45 HOTA and BoxMOT OccluBoost 62.01 on MOT17 with these
boxes. Every tracker's score was too low: our detector script cut boxes off at the image
edge, but 17% of MOT17's labels continue past it. We also used one extra frame per video. The
results with the public MOT17 boxes in [Accuracy](accuracy.md) are not affected.
