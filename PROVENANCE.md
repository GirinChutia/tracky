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
