# Accuracy

<!-- BENCH-XREF: YOLOX-X and CameraMotion headline numbers synced with README.md and docs/STATUS.md -->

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

## Comparison with other packages (MOT17-train, 2026-12-30)

All runs are on the seven MOT17 training videos (`MOT17-02`, `-04`, `-05`, `-09`, `-10`,
`-11`, `-13`), with 5,316 frames per detector, run once each at default settings. The
detections are the ones that come with the dataset (SDP and FRCNN); DPM is left out because
its scores are not between 0 and 1. Scores were computed with `tracky.eval.evaluate_mot` per
video and combined with `tracky.eval.evaluate_sequences`. All 94 tracker x profile x detector
combined entries were cross-checked with TrackEval (commit `12c8791`): the maximum absolute
difference was `2.84e-14` for HOTA, DetA and AssA, and 0 for MOTA, IDF1, IDSW, FP and FN.

**Packages and versions**

- `tracky 0.1.0` (Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1), all 11 presets.
- `boxmot 26.0.0` (AGPL-3.0; NumPy 2.6.0, SciPy 1.18.1, OpenCV 4.11.0.86): ByteTrack,
  OC-SORT, BoT-SORT, SFSORT, HybridSort, DeepOcSort, BoostTrack and OccluBoost, with
  appearance off (`use_embeddings=False`). Box-only runs use `use_cmc=False`; camera runs use
  `use_cmc=True` with each config's default CMC method (`sof` or `ecc`). SFSORT has no camera
  switch.
- `trackers` (Roboflow) `2.7.1` (Apache-2.0; supervision 0.34.3, NumPy 2.6.0, SciPy 1.18.1,
  OpenCV 5.1.0.95): SORTTracker, ByteTrackTracker, OCSORTTracker, BoTSORTTracker and
  CBIoUTracker. Camera runs for BoTSORTTracker and OCSORTTracker (`enable_cmc=True`); the other
  three have no camera switch.
- `supervision 0.30.0` (MIT; NumPy 2.6.0, SciPy 1.18.1, OpenCV 5.1.0.95): ByteTrack. No
  camera switch.
- `norfair 2.3.0` (BSD-3-Clause; NumPy 1.26.4, SciPy 1.17.1): IoU tracker. No camera switch.
- `similari-trackers-rs 0.26.12` (Apache-2.0; NumPy 2.6.0): SORT. No camera switch.

Ultralytics was not run: its documentation only documents tracking through `model.track()` with
a YOLO model, not plain detections.

**Conditions**

- Timings are single-threaded on an Apple M5, with the single-thread environment variables set
  before NumPy was imported. The first 30 frames of each sequence were excluded as warm-up.
  The median is over all per-frame `update()` times across the seven sequences (5,106 timed
  frames per tracker per detector/profile). Image decoding is excluded for every package.
- Camera runs decode every image once with OpenCV 4.11 (BGR) and share the pixels across
  packages. `tracky`'s `CameraMotion()` is given the detection boxes (`boxes=dets[:, :4]`) and
  estimates motion once per frame for all 11 presets; its time is added to each preset's
  per-frame time. BoxMOT and Roboflow take the whole frame in their `update`.
- `tracky-deepocsort` needs embeddings by construction. MOT17 `det.txt` has none, so it was run
  with constant 128-D `ones` embeddings: every pair has the same cosine, so the appearance bonus
  is zero. Treat it as Deep OC-SORT's box-only behaviour, not a real appearance benchmark.
- Detection scores are not all 1 (SDP 0.40 to 1.0, FRCNN 0.05 to 1.0), so each package's own
  score threshold changes which detections it uses.
- MOT17 is licensed for non-commercial use, and none of its data is in this repository.

Higher is better, except for ID switches. Times are median milliseconds per frame.

### Box-only (no camera motion), SDP

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| `boxmot-occluboost` | 54.76 | 55.03 | 54.64 | 64.09 | 65.64 | 790 | 0.8340 |
| `boxmot-botsort` | 54.76 | 54.47 | 55.19 | 63.68 | 65.62 | 714 | 0.4004 |
| `tracky-tracktrack` | 54.31 | 54.70 | 54.07 | 63.75 | 64.40 | 769 | 0.0024 |
| `tracky-tracky` | 54.21 | 55.31 | 53.33 | 64.08 | 64.00 | 1,058 | 0.0025 |
| `tracky-hybridsort` | 53.97 | 55.28 | 52.87 | 63.82 | 63.93 | 1,420 | 0.0033 |
| `boxmot-bytetrack` | 53.94 | 54.82 | 53.24 | 64.07 | 64.24 | 747 | 0.4060 |
| `tracky-botsort` | 53.84 | 55.16 | 52.76 | 63.92 | 63.40 | 1,256 | 0.0024 |
| `tracky-ocsort` | 53.82 | 54.82 | 53.02 | 63.37 | 63.56 | 1,452 | 0.0028 |
| `tracky-bytetrack` | 53.79 | 55.27 | 52.55 | 63.94 | 63.22 | 1,310 | 0.0023 |
| `tracky-deepocsort` | 53.53 | 54.82 | 52.46 | 63.35 | 63.06 | 1,465 | 0.0078 |
| `trackers-botsort` | 53.20 | 53.53 | 53.02 | 63.68 | 65.28 | 856 | 0.3405 |
| `boxmot-boosttrack` | 53.19 | 52.18 | 54.32 | 60.78 | 63.79 | 632 | 0.6370 |
| `tracky-boosttrack` | 52.83 | 54.15 | 51.72 | 63.28 | 63.18 | 1,075 | 0.0025 |
| `supervision-bytetrack` | 52.76 | 53.91 | 51.78 | 63.84 | 63.72 | 1,101 | 0.4201 |
| `trackers-cbiou` | 52.54 | 53.62 | 51.62 | 63.77 | 64.03 | 821 | 0.3280 |
| `trackers-bytetrack` | 52.25 | 53.72 | 50.98 | 63.62 | 63.57 | 982 | 0.1695 |
| `norfair-iou` | 51.78 | 51.82 | 51.88 | 60.12 | 60.92 | 477 | 0.4021 |
| `tracky-cbiou` | 51.65 | 53.55 | 49.98 | 63.43 | 62.26 | 1,196 | 0.0023 |
| `tracky-sfsort` | 51.38 | 53.49 | 49.51 | 63.19 | 61.54 | 1,265 | 0.0024 |
| `boxmot-ocsort` | 51.32 | 50.56 | 52.20 | 59.86 | 62.59 | 725 | 0.6345 |
| `trackers-sort` | 51.29 | 53.50 | 49.32 | 63.09 | 61.62 | 1,000 | 0.1652 |
| `trackers-ocsort` | 51.02 | 50.63 | 51.54 | 59.82 | 61.96 | 741 | 0.3122 |
| `boxmot-deepocsort` | 50.45 | 51.07 | 49.97 | 60.18 | 61.35 | 819 | 0.7511 |
| `similari-sort` | 49.13 | 55.54 | 43.75 | 62.54 | 54.23 | 2,504 | 0.1758 |
| `tracky-sort` | 47.93 | 54.12 | 42.61 | 61.72 | 53.92 | 1,870 | 0.0020 |
| `boxmot-sfsort` | 47.42 | 54.15 | 41.70 | 62.50 | 54.22 | 2,410 | 0.1408 |
| `boxmot-hybridsort` | 41.94 | 53.98 | 32.71 | 63.25 | 46.96 | 1,715 | 1.2349 |

### Box-only (no camera motion), FRCNN

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| `boxmot-occluboost` | 48.51 | 44.98 | 52.55 | 49.45 | 56.56 | 586 | 0.7235 |
| `boxmot-botsort` | 48.23 | 44.64 | 52.36 | 49.24 | 56.11 | 508 | 0.3688 |
| `supervision-bytetrack` | 48.10 | 45.07 | 51.56 | 49.35 | 55.38 | 713 | 0.3933 |
| `trackers-botsort` | 48.04 | 44.82 | 51.71 | 49.30 | 55.31 | 629 | 0.2950 |
| `tracky-tracktrack` | 48.03 | 44.92 | 51.61 | 49.30 | 55.31 | 578 | 0.0022 |
| `tracky-bytetrack` | 47.99 | 45.49 | 50.91 | 49.35 | 54.79 | 936 | 0.0021 |
| `tracky-botsort` | 47.95 | 45.47 | 50.86 | 49.39 | 54.75 | 927 | 0.0022 |
| `tracky-hybridsort` | 47.92 | 45.56 | 50.68 | 49.37 | 54.99 | 974 | 0.0029 |
| `tracky-tracky` | 47.82 | 45.45 | 50.58 | 49.48 | 54.69 | 844 | 0.0022 |
| `boxmot-boosttrack` | 47.34 | 43.77 | 51.41 | 48.35 | 54.96 | 427 | 0.5742 |
| `tracky-ocsort` | 47.27 | 45.12 | 49.78 | 49.19 | 54.15 | 967 | 0.0025 |
| `tracky-deepocsort` | 47.27 | 45.13 | 49.76 | 49.18 | 54.15 | 969 | 0.0068 |
| `tracky-boosttrack` | 47.23 | 44.71 | 50.14 | 48.94 | 54.29 | 620 | 0.0023 |
| `trackers-bytetrack` | 47.14 | 45.14 | 49.45 | 49.29 | 53.63 | 688 | 0.1562 |
| `trackers-cbiou` | 47.14 | 44.88 | 49.70 | 49.51 | 54.00 | 492 | 0.2905 |
| `boxmot-bytetrack` | 47.05 | 44.31 | 50.20 | 49.54 | 54.40 | 558 | 0.3754 |
| `trackers-ocsort` | 47.05 | 43.50 | 51.06 | 47.89 | 54.58 | 437 | 0.2536 |
| `trackers-sort` | 47.03 | 45.00 | 49.37 | 48.72 | 53.77 | 739 | 0.1503 |
| `boxmot-ocsort` | 46.99 | 43.54 | 50.88 | 47.95 | 54.46 | 446 | 0.5049 |
| `boxmot-deepocsort` | 46.97 | 43.70 | 50.67 | 48.06 | 54.40 | 463 | 0.5790 |
| `tracky-sfsort` | 46.89 | 44.83 | 49.24 | 49.33 | 53.18 | 764 | 0.0022 |
| `tracky-cbiou` | 46.22 | 44.86 | 47.79 | 49.38 | 52.66 | 703 | 0.0021 |
| `boxmot-sfsort` | 45.63 | 45.40 | 46.08 | 49.41 | 51.46 | 929 | 0.1336 |
| `tracky-sort` | 45.18 | 44.67 | 45.92 | 48.71 | 51.16 | 865 | 0.0020 |
| `norfair-iou` | 44.74 | 42.46 | 47.37 | 46.85 | 51.57 | 410 | 0.4686 |
| `similari-sort` | 43.28 | 45.01 | 41.97 | 48.27 | 48.26 | 1,725 | 0.1510 |
| `boxmot-hybridsort` | 42.45 | 45.02 | 40.23 | 49.39 | 44.59 | 721 | 0.9517 |

### With camera motion, SDP

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| `boxmot-occluboost` | 56.57 | 55.35 | 57.92 | 64.57 | 68.39 | 590 | 1.2284 |
| `boxmot-botsort` | 56.11 | 55.03 | 57.32 | 64.32 | 67.59 | 581 | 0.8414 |
| `tracky-hybridsort` | 55.60 | 55.37 | 55.99 | 64.27 | 66.48 | 961 | 0.7354 |
| `tracky-ocsort` | 55.37 | 54.90 | 55.99 | 63.74 | 66.02 | 1,091 | 0.7344 |
| `tracky-tracky` | 55.34 | 55.44 | 55.40 | 64.40 | 65.96 | 764 | 0.7333 |
| `tracky-tracktrack` | 55.33 | 54.92 | 55.89 | 64.10 | 65.96 | 585 | 0.7334 |
| `tracky-botsort` | 55.09 | 55.21 | 55.13 | 64.18 | 65.76 | 989 | 0.7336 |
| `tracky-deepocsort` | 55.09 | 54.94 | 55.39 | 63.75 | 65.35 | 1,079 | 0.7467 |
| `tracky-bytetrack` | 54.87 | 55.33 | 54.58 | 64.10 | 65.32 | 1,128 | 0.7332 |
| `boxmot-bytetrack` | 54.75 | 54.78 | 54.88 | 64.37 | 65.69 | 633 | 0.8818 |
| `trackers-botsort` | 54.34 | 53.64 | 55.17 | 63.94 | 66.90 | 711 | 5.5337 |
| `boxmot-boosttrack` | 54.08 | 52.47 | 55.82 | 61.11 | 65.14 | 502 | 1.0448 |
| `tracky-boosttrack` | 53.86 | 54.20 | 53.67 | 63.58 | 64.88 | 911 | 0.7349 |
| `boxmot-ocsort` | 52.79 | 50.72 | 55.05 | 60.15 | 65.07 | 576 | 2.7351 |
| `trackers-ocsort` | 52.59 | 50.64 | 54.71 | 60.14 | 64.92 | 584 | 5.5581 |
| `tracky-sfsort` | 52.38 | 53.50 | 51.42 | 63.28 | 63.00 | 1,164 | 0.7340 |
| `boxmot-deepocsort` | 51.96 | 51.08 | 52.97 | 60.48 | 63.68 | 624 | 2.8549 |
| `tracky-cbiou` | 51.45 | 53.54 | 49.61 | 63.47 | 62.28 | 1,157 | 0.7341 |
| `tracky-sort` | 48.77 | 54.34 | 43.92 | 62.21 | 55.02 | 1,584 | 0.7328 |
| `boxmot-hybridsort` | 43.40 | 53.85 | 35.08 | 63.21 | 48.38 | 1,752 | 5.8551 |

### With camera motion, FRCNN

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | median ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| `boxmot-occluboost` | 49.46 | 45.19 | 54.35 | 49.77 | 57.95 | 467 | 1.1154 |
| `boxmot-botsort` | 49.31 | 45.20 | 54.03 | 49.83 | 57.20 | 409 | 0.8042 |
| `tracky-botsort` | 49.28 | 45.47 | 53.66 | 49.70 | 56.97 | 602 | 0.7395 |
| `tracky-bytetrack` | 49.27 | 45.49 | 53.61 | 49.64 | 56.93 | 629 | 0.7392 |
| `tracky-hybridsort` | 49.18 | 45.63 | 53.25 | 49.81 | 56.76 | 580 | 0.7408 |
| `tracky-tracktrack` | 48.70 | 45.10 | 52.81 | 49.64 | 56.04 | 453 | 0.7395 |
| `trackers-botsort` | 48.63 | 44.95 | 52.81 | 49.59 | 56.17 | 496 | 5.5201 |
| `tracky-tracky` | 48.58 | 45.50 | 52.11 | 49.81 | 56.13 | 547 | 0.7393 |
| `tracky-ocsort` | 48.58 | 45.18 | 52.45 | 49.53 | 56.21 | 612 | 0.7400 |
| `tracky-deepocsort` | 48.54 | 45.18 | 52.38 | 49.53 | 56.18 | 616 | 0.7492 |
| `tracky-boosttrack` | 48.21 | 44.82 | 52.09 | 49.10 | 55.71 | 532 | 0.7410 |
| `boxmot-ocsort` | 48.14 | 43.67 | 53.22 | 48.25 | 55.99 | 346 | 2.3164 |
| `trackers-ocsort` | 48.06 | 43.55 | 53.20 | 48.11 | 56.00 | 360 | 5.5097 |
| `boxmot-deepocsort` | 48.05 | 43.79 | 52.90 | 48.32 | 55.92 | 360 | 2.3919 |
| `boxmot-boosttrack` | 47.93 | 43.84 | 52.60 | 48.50 | 55.85 | 376 | 0.9519 |
| `tracky-sfsort` | 47.67 | 44.81 | 50.89 | 49.53 | 54.79 | 534 | 0.7397 |
| `boxmot-bytetrack` | 47.52 | 44.10 | 51.45 | 49.80 | 55.64 | 440 | 0.8354 |
| `tracky-cbiou` | 46.78 | 44.90 | 48.93 | 49.42 | 53.39 | 653 | 0.7399 |
| `tracky-sort` | 45.66 | 44.88 | 46.66 | 49.03 | 51.68 | 727 | 0.7390 |
| `boxmot-hybridsort` | 42.52 | 45.03 | 40.35 | 49.41 | 44.49 | 705 | 4.4540 |

### `tracky.debug.trace` ID-switch root causes

Traced with `tracky.debug.trace` over all seven MOT17-train videos. Ground truth is the
pedestrian rows (`conf=1`, `class=1`). Camera traces used a `SequenceCache` with `CameraMotion`
matrices on every frame.

Trace totals can differ from the scored ID switches because `trace` includes tentative and lost
tracks and does not apply the distractor-removal preprocessing that `tracky.eval` and TrackEval
apply to predictions. Presets with `confirm_hits > 1` (`tracktrack` 2, `boosttrack` 3)
therefore have larger trace totals than scored ID switches; `tracky` and `hybridsort` use
`confirm_hits = 1`.

| Detections | Camera | Preset | Total switches | `track_removed_before_reappear` | `stolen_by_lost_track` | `stolen_by_active_track` | `missed_and_new_track` | other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SDP | off | `tracky` | 1,059 | 113 | 258 | 386 | 299 | 3 |
| SDP | off | `hybridsort` | 1,419 | 105 | 503 | 330 | 478 | 3 |
| SDP | off | `boosttrack` | 1,367 | 271 | 564 | 330 | 197 | 5 |
| SDP | off | `tracktrack` | 1,200 | 361 | 103 | 349 | 358 | 29 |
| FRCNN | off | `tracky` | 845 | 138 | 144 | 309 | 252 | 2 |
| FRCNN | off | `hybridsort` | 975 | 135 | 215 | 275 | 349 | 1 |
| FRCNN | off | `boosttrack` | 780 | 174 | 185 | 252 | 155 | 14 |
| FRCNN | off | `tracktrack` | 780 | 196 | 50 | 255 | 227 | 52 |
| SDP | on | `tracky` | 765 | 110 | 219 | 268 | 166 | 2 |
| SDP | on | `hybridsort` | 960 | 105 | 464 | 234 | 156 | 1 |
| SDP | on | `boosttrack` | 1,169 | 276 | 498 | 269 | 126 | 0 |
| SDP | on | `tracktrack` | 917 | 328 | 96 | 266 | 225 | 2 |
| FRCNN | on | `tracky` | 548 | 139 | 106 | 216 | 86 | 1 |
| FRCNN | on | `hybridsort` | 581 | 129 | 182 | 182 | 87 | 1 |
| FRCNN | on | `boosttrack` | 617 | 168 | 176 | 202 | 71 | 0 |
| FRCNN | on | `tracktrack` | 543 | 192 | 49 | 193 | 109 | 0 |

What the trace causes say:

- `tracky` on SDP without camera is dominated by `stolen_by_active_track` (386, 36.5%), then
  `missed_and_new_track` (299, 28.2%) and `stolen_by_lost_track` (258, 24.4%);
  `track_removed_before_reappear` is only 113 (10.7%). With camera,
  `stolen_by_lost_track` falls from 258 to 219 and `missed_and_new_track` from 299 to 166. On
  FRCNN `stolen_by_lost_track` falls from 144 to 106 and `missed_and_new_track` from 252 to 86,
  while `stolen_by_active_track` remains the largest cause.
- `hybridsort` has the most `stolen_by_lost_track` (503 on SDP, 215 on FRCNN) of the four.
  Camera cuts FRCNN `stolen_by_lost_track` to 182 and SDP `missed_and_new_track` from 478 to
  156.
- `boosttrack` has heavy `stolen_by_lost_track` (564 on SDP, 185 on FRCNN) and
  `track_removed_before_reappear` (271 on SDP, 174 on FRCNN). Camera reduces
  `stolen_by_lost_track` on SDP to 498, but leaves removals high.
- `tracktrack` has far fewer `stolen_by_lost_track` switches (103 on SDP, 50 on FRCNN without
  camera) but the most `track_removed_before_reappear` (361 on SDP, 196 on FRCNN). Its
  `new_track_max_iou` suppression plus `confirm_hits=2` means tracks disappear before a valid
  new track is born, so the remaining switches are mostly tracks removed before the object
  reappears.

### Key takeaways

1. **The best tracky preset without camera is `tracktrack`.** On SDP it gets HOTA 54.31 (DetA
   54.70, AssA 54.07, MOTA 63.75, IDF1 64.40, 769 ID switches), against 54.21 (IDF1 64.00,
   1,058 switches) for `tracky`: +0.10 HOTA and 289 fewer switches. On FRCNN it gets 48.03
   (DetA 44.92, AssA 51.61, MOTA 49.30, IDF1 55.31, 578 switches), against 47.82 (IDF1 54.69,
   844 switches): +0.21 HOTA and 266 fewer switches.
2. **`hybridsort` is close on HOTA but noisy on identity, and `boosttrack` is not an accuracy
   win at its defaults.** Box-only SDP: `hybridsort` 53.97 HOTA with 1,420 switches;
   `boosttrack` 52.83 with 1,075. Box-only FRCNN: `hybridsort` 47.92 with 974 switches;
   `boosttrack` 47.23 with 620. The extra Shape/Mahalanobis stages of `boosttrack` and the
   weak-cue stage of `hybridsort` do not beat the simpler `tracktrack` and `tracky` configs on
   this data.
3. **With camera motion every tracky preset improves, but rankings shift.** On SDP the best
   tracky preset is `tracky-hybridsort` at 55.60 (961 switches), then `tracky-ocsort` 55.37,
   `tracky-tracky` 55.34 (764 switches) and `tracky-tracktrack` 55.33 (585 switches, the lowest
   among the top presets). On FRCNN the best are `tracky-botsort` 49.28, `tracky-bytetrack`
   49.27, `tracky-hybridsort` 49.18, `tracky-tracktrack` 48.70 (453 switches, the lowest of
   tracky's presets) and `tracky-tracky` 48.58 (547 switches). Camera compensation cuts
   `tracky`'s switches from 1,058 to 764 on SDP and from 844 to 547 on FRCNN; `tracktrack` goes
   from 769 to 585 and from 578 to 453.
4. **Against other packages, tracky is competitive but not the top HOTA.** Box-only SDP is led
   by `boxmot-occluboost` and `boxmot-botsort` at 54.76, with `tracky-tracktrack` third at
   54.31. Box-only FRCNN is led by `boxmot-occluboost` 48.51, then `boxmot-botsort` 48.23,
   `supervision-bytetrack` 48.10, `trackers-botsort` 48.04 and `tracky-tracktrack` 48.03. With
   camera, `boxmot-occluboost` and `boxmot-botsort` lead both detectors (56.57 and 56.11 on
   SDP; 49.46 and 49.31 on FRCNN); the best tracky preset is third on both (`tracky-hybridsort`
   55.60 on SDP, `tracky-botsort` 49.28 on FRCNN). `tracky-tracktrack` beats every non-boxmot
   competitor except `trackers-botsort` and `supervision-bytetrack` by a small margin on FRCNN,
   and beats all Roboflow, supervision, norfair and similari trackers on SDP.
5. **Speed is where tracky wins decisively.** Box-only, tracky presets run at 0.0020 to 0.0078
   ms/frame (median; `deepocsort` is the slowest because of the constant embedding array),
   against 0.1336 ms/frame for the fastest competitor (`boxmot-sfsort`) and 0.15 to 1.23
   ms/frame for the other boxmot, Roboflow, supervision, norfair and similari trackers: about
   50 to 600 times faster in the box-only path. With camera, tracky presets total 0.733 to
   0.749 ms/frame (camera estimation dominates; the tracker update itself is still about 0.003
   ms), against 0.80 to 5.86 ms/frame for boxmot and about 5.5 ms/frame for Roboflow BoT-SORT
   and OC-SORT: still about 1 to 8 times faster end to end. The camera estimate costs about
   0.73 ms/frame on this machine (1920 x 1080 images resized inside `CameraMotion`), now about
   99% of tracky's per-frame camera time.
6. **Trace says the remaining `tracky` errors are mostly association conflicts, not removals.**
   The two largest causes are `stolen_by_active_track` and `missed_and_new_track`; camera
   compensation reduces the missed/new share sharply (SDP 299 to 166, FRCNN 252 to 86). For
   `tracktrack`, `track_removed_before_reappear` is the distinctive cost of its aggressive
   new-track suppression (361 on SDP without camera), the tradeoff for its much lower
   `stolen_by_lost_track` count (103 against 258 for `tracky`).

The scripts and raw results of this comparison are in `/tmp/tracky-bench-results/` on the machine
that ran it, not in this repository yet.

## Four-dataset YOLOX-X comparison (MOT17, MOT20, DanceTrack, SportsMOT)

All four standard multi-object tracking benchmarks were evaluated in a single sequential session
with `python -m benchmarks.compare` (`--mode boxes`, default settings, single thread on an Apple
M5, `tracky` release build) using shared Apache-2.0 YOLOX-X detections (`Lekim89/yolox`:
`yolox_x_MOT17_ablation.pt`, `yolox_x_MOT20_ablation.pt`, `yolox_x_dancetrack.pt`,
`yolox_x_sportsmot.pt`; 800×1440, `score >= 0.01`, NMS 0.7) across 25 trackers (11 `tracky` 0.1.0
presets and 14 trackers from three other packages: `boxmot` 26.0.0, Roboflow `trackers` 2.7.1,
and `supervision` 0.30.0).

One single default config — the upgraded five-stage `tracky` preset ([decision 0010](decisions/0010-tracky-preset-v2.md)) —
has the highest HOTA on **MOT20 `half-val`**, **DanceTrack `val`**, and **SportsMOT `val`**, and
ranks second on **MOT17 `half-val`**, running 43× to 67× faster than the fastest other tracker
(187× to 373× faster than the highest-HOTA other tracker) in the same session:

| Dataset (split, frames) | Best other tracker | `tracky` preset (S2) | Delta HOTA | `tracky` IDSW | `tracky` FPS (median / p99) |
|---|---|---:|---:|---:|---:|
| **MOT20** (`half-val`, 4,467) | `trackers-botsort` (`71.35`, 275 FPS) | **71.53** | +0.18 | **838** | 51,504 (19.4 / 28.9 µs) |
| **DanceTrack** (`val`, 25,508) | `boxmot-hybridsort` (`54.78`, 1,370 FPS) | **56.45** | +1.67 | 1,785 | 510,725 (2.0 / 4.0 µs) |
| **SportsMOT** (`val`, 26,970) | `boxmot-hybridsort` (`80.51`, 1,234 FPS) | **80.93** | +0.42 | **520** | 369,276 (2.7 / 4.5 µs) |
| **MOT17** (`half-val`, 2,659) | `boxmot-occluboost` (**62.01**, 1,179 FPS) | 61.45 | −0.56 | **210** | 338,066 (3.0 / 7.1 µs) |

Full metrics for `tracky` (S2) across all four YOLOX-X splits (same single session; Pareto SVGs
in `docs/assets/pareto-{light,dark}.svg` are generated from these runs via
`python -m benchmarks.render_pareto`):

| Dataset | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FPS | median ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MOT17 `half-val`** | 61.45 | 58.70 | 64.98 | 61.97 | 71.87 | 210 | 338,066 | 0.0030 | 0.0071 |
| **MOT20 `half-val`** | 71.53 | 73.18 | 70.13 | 88.36 | 86.43 | 838 | 51,504 | 0.0194 | 0.0289 |
| **DanceTrack `val`** | 56.45 | 78.17 | 40.99 | 90.14 | 56.71 | 1,785 | 510,725 | 0.0020 | 0.0040 |
| **SportsMOT `val`** | 80.93 | 91.26 | 71.80 | 98.38 | 83.79 | 520 | 369,276 | 0.0027 | 0.0045 |

**Honest caveats:**
- The S2 preset defaults were chosen after diagnosing errors on these four validation splits, and the MOT20 (`+0.18`) and SportsMOT (`+0.42`) margins over the per-dataset #1 competitor are thin; confirmation on unseen test splits is still needed before making public leaderboard claims.
- On MOT17 `half-val`, ~`0.40` of `boxmot-occluboost`'s `0.56` margin comes from a pedestrian-only filter that suppresses boxes with `width/height > 1.6`, which we deliberately do not include in a general-purpose preset.
- On MOT17 `half-val` with YOLOX-X detections and `CameraMotion` (`--mode camera`), `tracky` (S2) reaches **62.19 HOTA**, **66.44 AssA**, **73.86 IDF1**, and **159 IDSW** at **1,387 FPS** (`0.721 ms/frame` median).
- Real-model ReID (`osnet_x0_25.onnx`, MIT) was also verified on MOT17-SDP `half-val`: on `tracky-hybridsort`, full appearance raised HOTA from `56.20` (boxes) to `58.19` (`69.80` IDF1, `74.3 FPS` on M5 CPU), and Selective ReID matched `58.19` HOTA with `0.00` loss. On MOT17 `half-val` YOLOX-X, `appearance=True` lifted `tracky-tracktrack` from `60.16` to `61.04` and `tracky-botsort` from `59.35` to `60.51`.

## The `tracky` preset

This section describes the first `tracky` preset, from [decision 0006](decisions/0006-tracky-preset.md).
It was replaced by the four-stage S1 design and then the five-stage S2 design in
[decision 0010](decisions/0010-tracky-preset-v2.md).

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
