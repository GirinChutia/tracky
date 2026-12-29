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

Both presets use our motion model, with width and height instead of SORT's area and
fixed aspect ratio, and leave out pairs below the minimum IoU before matching instead
of rejecting them afterwards. Matching within one class is ours too. The values
above were checked against the text of both papers.

The papers and books for the core algorithms are cited from general knowledge of the
methods. No source code of other trackers or solvers was consulted.

## Similarity scans

`tools/similarity.py` compares our code with that of other projects, without anyone
reading theirs.

| Version | Compared with | Result |
|---|---|---|
| 0.1.0 | 34 trackers, assignment solvers and filter libraries from PyPI, crates.io and GitHub, 2026-12-29 | 14 short stretches, the longest 74 tokens: the overlap formula, corner and centre conversions, argument parsing, imports and lists of array slices. Nothing to rewrite. As a check, the scan found 155 tokens in a row between two projects known to share code. |
