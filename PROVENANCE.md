# Provenance

tracky is written from scratch and licensed `MIT OR Apache-2.0`. This file
records where each algorithm comes from.

## Rules

These apply to everyone, including coding agents.

1. Work from papers and `docs/PLAN.md`. Do not open, copy or translate source
   code from other trackers, whatever its licence. BoxMOT is AGPL, so this
   matters most there.
2. Add a row below for each algorithm: the paper, the equations used, and every
   choice made where the paper is unclear.
3. Coding agents can reproduce code they saw in training. Run a code-similarity
   scan before each release and rewrite anything it flags.
4. No OccluBoost. It was found only in BoxMOT, with no paper of its own. We
   design our own occlusion handling from the building blocks.
5. Never commit or ship benchmark data. MOT17 is non-commercial, and so are
   DanceTrack's videos. Check the terms of every dataset and any ReID weights
   before use.

## What we write and what we depend on

We write geometry, filters, gating, assignment, camera motion, all trackers,
metrics, the state format and the thread pool.

| Dependency | Licence | Why |
|---|---|---|
| PyO3, maturin | MIT OR Apache-2.0 | Python bindings and wheels |
| `numpy` crate | BSD-2-Clause | array access; its notice ships in wheels |
| NumPy | BSD-3-Clause | the only Python runtime dependency |

Optional extras, such as an ONNX Runtime embedder, never load with the base
package. We do not write a neural-network runtime.

## Algorithms

| Algorithm | Paper | Equations used | Choices where the paper is unclear | Reference implementation |
|---|---|---|---|---|
| Box overlap (IoU), with buffer | Jaccard 1912; buffered IoU: Yang et al., "Hard to Track Objects with Irregular Motions and Similar Appearances?", WACV 2023 | intersection / union; each side grown by `buffer` times the box's own width or height | keep a pair only if IoU is strictly above the threshold, compared in `f32` | `tests/reference/geometry.py` |
| Sorted gating | sort and sweep: Ericson, *Real-Time Collision Detection*, 2005, 7.5 | sort by left edge, bound windows by the running maximum of right edges | window bounds from a table of equal cells; boxes over 4 times the mean width are checked against every track; the switch between methods is measured | all-pairs search in the same file, bit for bit |
| Per-coordinate Kalman filter | Kalman 1960; continuous white-noise model: Bar-Shalom, Li and Kirubarajan, *Estimation with Applications to Tracking and Navigation*, 2001 | the 8x8 filter splits into four 2-state filters; process noise is the exact integral over `dt` | noise scales with box width (x) or height (y); velocity variance is held at its exact lower bound `p_vv * r / (p_pp + r)`, which keeps the covariance valid in `f32`; sizes stop at 0.01 px | `tests/reference/kalman.py` |
| Sparse assignment | Kuhn 1955; Dijkstra 1959; Jonker and Volgenant 1987; Ahuja, Magnanti and Orlin, *Network Flows*, 1993 | successive shortest augmenting paths with column prices | staying unmatched is worth 0; greedy start at price 0; `f64` prices; ties go to the first free column in row order | `tests/reference/assignment.py` |
| `sort` preset | Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016 (arXiv 1602.00763) | one IoU matching stage; unmatched detections start tracks; unmatched tracks are removed after `T_Lost = 1` frame | the paper gives no numbers for the minimum IoU (0.3), the score limit (0.5) or the length of the probation (2 matches), so these are ours | `tests/reference/tracker.py` |
| `bytetrack` preset | Zhang et al., "ByteTrack", ECCV 2022 (arXiv 2110.06864v3) | Algorithm 1: strong detections against all tracks, then weak ones against all tracks left; score limit 0.6; minimum IoU 0.2; lost tracks kept 30 frames | 30 frames become 1 second; weak level 0.1 is ours; values from the authors' code were not used | `tests/reference/tracker.py` |
| Average velocity (C-BIoU motion) | Yang et al., WACV 2023 (arXiv 2211.14317) | centre and size move at the average velocity of the latest `steps` matches, `(o[0] - o[k]) / (time of o[0] - time of o[k])` with `k = min(steps, c - 1)`; sizes stop at the smallest size | the steps a track has before it has `steps`; missed frames are divided out by real time, not by the number of steps | `tests/reference/tracker.py` (`average_velocity`) |
| Gap replay (ORU, `replay_gaps`) | Cao et al., "Observation-Centric SORT", CVPR 2023 (arXiv 2203.14360) | the filter returns to its state after `o[0]`, runs over the missed frames on the straight line from `o[0]` to the new detection, then corrects with the new detection; `n = min(m, 1000)` steps | only tracked frames count; over absurd gaps, if any of the 20 replayed numbers is not finite as float32, the track keeps its ordinary prediction (ours) | `tests/reference/tracker.py` (`replay_gap`) |
| BBSI (`sfsort`) | Morsali et al., "SFSORT", 2024 (arXiv 2404.07553) | `(IoU - sc + sh + sw) / 3`, with `sw`, `sh` and `sc` as in the design page | the paper's equation 5 swaps the names of width and height; the text below it is followed; only overlapping boxes are compared | `tests/reference/geometry.py` (`bbsi_matrix`) |
| Direction penalty (`prefer`) | Cao et al., "Observation-Centric SORT", CVPR 2023 (arXiv 2203.14360) | Eq. 8, negative IoU plus lambda times the angle, here as each allowed pair counting `similarity - per_radian * angle`; `angle` is between the track's direction and the direction to the detection | ours: `min_shift`, default 1 box size, where 0 is the paper's rule; the floor `max(..., similarity / 1000)` keeps allowed pairs above 0, and at least the smallest positive `f32`. A flat bonus per pair had let weak pairs beat a strong one with no direction, so the direction only lowers a pair | `tests/reference/tracker.py` (`direction_angle`, `adjusted`) |
| `ocsort` preset | Cao et al., "Observation-Centric SORT", CVPR 2023 (arXiv 2203.14360) | stage 1: IoU of predicted boxes at 0.3 with the direction penalty (0.2 per radian, 3 steps); stage 2: IoU with the last seen box at 0.3; Kalman filter with gap replay; score 0.6 | ours: `min_shift` 1, the floor, `confirm_hits` 1 (the paper's Algorithm 1 has no probation, though its KITTI experiments mention SORT's minimum hits), 1 s unseen, `same_class`, and the motion noise in [`docs/motion-noise.md`](docs/motion-noise.md) | `tests/reference/tracker.py` |
| `cbiou` preset | Yang et al., "Hard to Track Objects with Irregular Motions and Similar Appearances?", WACV 2023 (arXiv 2211.14317) | two IoU stages on boxes enlarged by 0.3 and then 0.5 of their size; average velocity over 5 steps | the buffers are the paper's example values (its Fig. 4), which it tunes per dataset; minimum IoU 0.3, score 0.6, 1 s unseen and `confirm_hits` 1 (no probation named in the paper) are ours | `tests/reference/tracker.py` |
| `sfsort` preset | Morsali et al., "SFSORT: Scene Features-based Simple Online Real-Time Tracker", 2024 (arXiv 2404.07553) | strong detections on BBSI at 0.50 + 0.05 d; weak ones on IoU 0.9; strong 0.82 - 0.10 d, weak 0.30, new track 0.70 + 0.10 d; no motion model; edge margin 0.1 with 0.7 s unseen | the weak level is the `CTH`; a lost track stays at the centre of its last box; cost `c` is `min_similarity = 1 - c`; without crowd adaptation, a new track score below strong is raised to strong (ours) | `tests/reference/tracker.py` |
| `botsort` preset | Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022 (arXiv 2206.14651), with its appearance floor as an option | two stages as in `bytetrack`; score levels 0.6 (paper), 0.1 (ours) and new track 0.7 (paper); minimum IoU 0.2 in the first stage (paper) and in the second (ours); 1 second kept (the paper's 30 frames at 30 frames per second) | the second stage's minimum IoU; the weak level; motion noise as ours | `tests/reference/tracker.py` |
| `tracky` preset and fading of lost tracks (`Lifecycle.fade_s`, `fade_to`) | none: ours. The rule and its tests are in `docs/decisions/0006-tracky-preset.md`; the preset is `botsort` with the rule | a lost track's similarities are multiplied by `max(exp(-unseen_s / fade_s), fade_to)`, after `Score` and before the minimum, the class check and `prefer`; defaults 1 second and 0.5 | the values were chosen on simulated detections, as the decision records; `tests/reference/tracker.py` |
| Appearance floor (`AppearanceFloor`, `botsort(appearance=True)`) | Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022 (arXiv 2206.14651), Eqs. 12 and 13 | a pair whose cosine distance `1 - c` is below 0.25 and whose similarity is above 0.5 counts at least `1 - (1 - c) / 2` | the paper's values; the floor is applied to the pair's similarity before any direction, and only to allowed pairs, so the minimum still decides which pairs are allowed (ours) | `tests/reference/tracker.py` (`adjusted`), `crates/core/src/appearance.rs` (`add_floor`) |
| Appearance memory (`AppearanceMemory`) | Aharon et al., BoT-SORT, 3.3 (weight 0.9, strong detections only); Maggiolino et al., "Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification", 2023 (arXiv 2302.11813), 3.3 (weight adapted by score, 0.95) | `e = normalized(a * e + (1 - a) * f)`; `a = keep`, or `a = keep + (1 - keep) * (1 - (score - strong) / (1 - strong))` with `by_score` | a new track takes its detection's embedding; a zero row is no embedding; a mix shorter than 0.1 keeps the memory (ours: such a mix comes from nearly opposite looks, so its direction is mostly rounding noise, and each such step can multiply earlier rounding by up to 1 / length); the strong level is the one in use in this frame | `tests/reference/tracker.py` (`remember`), `crates/core/src/appearance.rs` (`mix`) |
| Appearance bonus (`AppearanceBonus`, `deepocsort`) | Maggiolino et al., "Deep OC-SORT", 2023 (arXiv 2302.11813), 3.4 | a pair grows by `(weight + (zt + zd) / 2) * max(c, 0)` with `zt`, `zd` the gaps between the best and second best cosine, at most `boost` | the paper's values for its MOT benchmark settings, weight 0.75, boost 0.5; the gaps are over every pair of the stage, not only the allowed ones, and a single candidate gets the whole boost (ours); `max(c, 0)` is a departure: Eq. 6 has no `max`, so a negative cosine would lower an allowed pair, and `prefer` must never forbid one (ours); the second stage keeps boxes only, as the paper | `tests/reference/tracker.py` (`bonus`), `crates/core/src/appearance.rs` (`add_bonus`) |
| `deepocsort` preset | Maggiolino et al., "Deep OC-SORT", 2023 (arXiv 2302.11813); minimum score, minimum IoU and direction weight from Cao et al., OC-SORT, 2023 (arXiv 2203.14360), not from Deep OC-SORT | `ocsort` with the bonus in its first stage and the memory by score with keep 0.95 | the `ocsort` choices of the table above (ours) | `tests/reference/tracker.py` |
| Crop resize (`tracky.reid.crops`) | none: the triangle (bilinear) filter is written from its definition, with the radius widened to the scale when shrinking, as in standard resampling texts | pixel `i` covers `[i, i + 1)`, so a box `[x1, x2)` is `x2 - x1` pixels wide; each output pixel is sampled at the centre of its share of the box; weights from a triangle of radius `max(1, scale)`, normalised to sum to 1; input past the edge counts as the edge pixel; rounding to nearest, half up | `tests/reference/reid.py` |
| Camera motion (moving tracks with `camera=`) | the matrix is applied as in the BoT-SORT paper, which applies it after the prediction; we apply it before, which gives the same position | the matrix moves the filter state, the observed boxes and the replay state. Widths and heights scale with the stretch of their column of the matrix, not its row, and the covariance a turn creates between x and y is dropped, since the filter keeps them apart. Matrices of skipped frames multiply in `f64`; a product outside the limits is refused | `tests/reference/tracker.py`, `moved_state` and `moved_box` |
| Corners (`CameraMotion`) | Shi and Tomasi, "Good Features to Track", CVPR 1994 | the smaller eigenvalue of the summed gradient products over a 7 x 7 window, `(gxx + gyy) / 2 - sqrt(((gxx - gyy) / 2)^2 + gxy^2)` | a 16 x 10 grid (160 corners), the best corner of each cell, at least 1 % of the best in the image; 10 pixels from the border; boxes grown by 4 shrunk pixels, since a corner's window and gradient reach 4 pixels (all ours) | `tests/reference/camera.py` (`corner_score`, `gradients`) |
| Pyramidal optical flow (`CameraMotion`) | Lucas and Kanade, "An Iterative Image Registration Technique with an Application to Stereo Vision", 1981; pyramids as in Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker", 2000 | a step solves `G d = b` over a 15 x 15 window, with bilinear samples; coarse to fine, each level starting from twice the shift above; levels from the `[1 4 6 4 1] / 16` blur, half size | at most 10 steps a level; stop below 0.1 px on coarse levels and 0.03 px on the finest; windows masked past the image edge on coarse levels, at least half real; refused if the window is not inside at full size, if the smaller eigenvalue is below 1, or if the mean difference is above 20 grey levels; colour as `(c0 + 2 c1 + c2) / 4`; four levels where the shorter side allows, then up to 6 while the longer side is above 100 px (all ours) | `tests/reference/camera.py` (`shrink`, `pyramid_level`, `gradients`); the tracking step has no plain version and is checked on synthetic warps in `tests/unit/test_camera_motion.py` |
| Robust fit of a similarity (`CameraMotion`) | Fischler and Bolles, "Random Sample Consensus", 1981 | a similarity `a + ib` with a shift, from two corners per round; least squares in closed form on the agreeing corners | 200 rounds at most, stopping when 99 % sure, with the chance of a round taken as the squared share of agreeing corners; agreement within 1 px; refitted twice; a fit is kept with at least 12 followed, 10 agreeing and 30 % agreeing corners (ours); four numbers instead of the six of an affine fit (ours) | `tests/reference/camera.py` (`least_squares`, solved as one general least-squares problem); the rounds are checked on synthetic warps |

The `sort`, `bytetrack`, `ocsort` and `botsort` presets use our motion model, with width
and height instead of SORT's area and fixed aspect ratio. In every preset, pairs below a
stage's minimum are left out before matching instead of rejected afterwards. Matching
within one class is ours too. The values above were checked against the text of the papers.

The papers and books for the core algorithms are cited from general knowledge of the
methods. No source code of other trackers or solvers was consulted.

## Similarity scans

`tools/similarity.py` compares our code with that of other projects, without anyone
reading theirs.

| Version | Compared with | Result |
|---|---|---|
| 0.1.0 | 34 trackers, assignment solvers and filter libraries from PyPI, crates.io and GitHub, 2026-12-29 | 14 short stretches, the longest 74 tokens: the overlap formula, corner and centre conversions, argument parsing, imports and lists of array slices. Nothing to rewrite. As a check, the scan found 155 tokens in a row between two projects known to share code. |
