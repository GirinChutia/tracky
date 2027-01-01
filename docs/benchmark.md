# Detailed benchmark results

tracky's 11 presets and 14 trackers from other packages, on the same boxes, scored with the same tool on one
computer. To repeat it, see the [benchmark guide](../benchmarks/README.md#reproduce-the-readme-results).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-latency-dark.svg">
  <img alt="Accuracy (HOTA) against time per frame for tracky's default preset and 14 other trackers on MOT17, SportsMOT, MOT20 and DanceTrack." src="assets/accuracy-latency-light.svg">
</picture>

## Results

Boxes only, with default settings: no appearance and no camera motion. The best value in each column is
bold.

On each dataset, `tracky` is 138 to 334 times faster than the most accurate tracker from another package, and
43 to 55 times faster than the fastest one.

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
| tracky `tracktrack` | 2.5 | **2.2** | 16.9 | 1.9 |
| Roboflow C-BIoU | 338.2 | 284.7 | 3,573.0 | 212.2 |
| tracky `cbiou` | 2.4 | **2.2** | 19.3 | **1.8** |
| tracky `botsort` | 2.4 | **2.2** | 17.2 | 1.9 |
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
| tracky `sort` | **2.2** | **2.2** | 14.7 | **1.8** |
| tracky `sfsort` | **2.2** | 2.3 | **7.5** | 1.9 |

`sfsort` scores low on MOT20 because, as in its paper, it needs a higher score to start a track when there
are more objects. In these crowds, most detections score below that limit.

## How certain the differences are

`tracky` against the most accurate tracker from another package on each dataset:

| Dataset | Compared with | Difference in HOTA | 95% bootstrap interval | Videos where tracky scores higher |
|---|---|---:|---:|---:|
| MOT17 | BoxMOT OccluBoost | +0.15 | −0.97 to +2.30 | 5 of 7 |
| SportsMOT | BoxMOT HybridSORT | −3.26 | −4.98 to −1.23 | 10 of 45 |
| MOT20 | BoxMOT BoT-SORT | −0.22 | −0.80 to −0.06 | 0 of 4 |
| DanceTrack | BoxMOT HybridSORT | +1.88 | +0.20 to +3.35 | 16 of 25 |

The interval comes from drawing the videos at random 10,000 times, with repeats. If it includes 0, as on
MOT17, the result does not show which tracker is more accurate.

On SportsMOT the camera pans a lot. With [`camera=`](moving-cameras.md), `tracky` scores 80.72 there, for
about 1 ms more per frame.

## Limits

- We chose the defaults of `tracky` on these four datasets and did not tune the other trackers, which favors
  `tracky`.
- Other trackers can score higher with appearance and camera motion, which are off here.
- The SportsMOT detector was trained on these videos, so every score on SportsMOT is too high.
- All four datasets show people, and we measured times on one computer.

## Method

| Dataset | Part used | Videos | Frames |
|---|---|---:|---:|
| MOT17 | ablation | 7 | 2,652 |
| SportsMOT | val | 45 | 26,970 |
| MOT20 | ablation | 4 | 4,464 |
| DanceTrack | val | 25 | 25,508 |

- **Datasets:** "ablation" is the second half of each training video. The detector was trained on the first
  half.
- **Boxes:** YOLOX-X at 800 x 1440, with a minimum score of 0.01 and non-maximum suppression at 0.7. Boxes are
  cut off at the image edge, except on MOT17, where the labels continue past it.
- **Scores:** TrackEval commit `12c8791`. `tracky.eval` agrees to within 0.005 points.
- **Times:** one thread of an Apple M5, plugged in, without the detector and the first 30 frames of each video.
  Each number is the median of three runs. The times of tracky's presets are from just before the latest
  tracking fixes; since then `boosttrack` is roughly 5% to 10% slower, and the others we checked are
  unchanged.
- **Packages:** [BoxMOT](https://github.com/mikel-brostrom/boxmot) 26.0.0,
  [Roboflow trackers](https://github.com/roboflow/trackers) 2.7.1 and
  [supervision](https://github.com/roboflow/supervision) 0.30.0, through their public Python interfaces. If we
  set one up wrongly, [open an issue](https://github.com/GirinChutia/tracky/issues).
- **`deepocsort`** needs appearance vectors. We gave it constant ones, so it scores the same as `ocsort`.
- **Every number**, with versions, is in [`benchmarks/results.json`](benchmarks/results.json).
