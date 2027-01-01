# tracky: Execution Plan v2

> **Historical document:** This is the original execution plan and architecture specification.
> For current status and benchmark results, see [`STATUS.md`](STATUS.md) and
> [`benchmark.md`](benchmark.md); for design rationale, see [`decisions/`](decisions/).

Name: `tracky` (unregistered on PyPI and crates.io on 2026-12-28). License: `MIT OR Apache-2.0`.
Stack: Rust core with a Python API (PyO3 and maturin). The v0.1 API is fixed in
[`decisions/0002-python-api.md`](decisions/0002-python-api.md).

## 1. Goal

Build an object tracking package with a configurable design and low per-frame processing time.

1. We decide scope on our own terms. What other packages include does not add or remove anything here. Other packages appear only in benchmarks, because speed claims have to be measured.
2. Everything is implemented from scratch under MIT OR Apache-2.0.
3. Every tracker is a configuration of one engine, not a separate class.
4. Unused features do not slow down the default path.

Out of scope: 3D tracking, radar/LiDAR, and sensor fusion. The package is a 2D image tracker for
axis-aligned and oriented boxes.

## 2. Architecture: one engine, many trackers

A tracker is a **pipeline described as data**. When it is created, the config is checked and compiled into a fixed native plan. Each frame then runs that plan.

```text
config (Python / TOML)  ->  validate  ->  compile once  ->  native plan  ->  update() per frame

frame plan:  predict -> camera motion -> split detections -> match stage 1..k -> correct -> lifecycle -> output
```

ByteTrack, OC-SORT, BoT-SORT and the rest are presets: named configs for this engine. Adding a tracker should mean adding a missing building block, then writing a config.

### 2.1 Building blocks

| Slot | Built-in choices | Custom version |
|---|---|---|
| Geometry | axis-aligned, oriented | Rust trait |
| Motion | constant velocity, confidence-scaled noise, observation-centric | Rust trait, or Python batch function |
| Similarity | IoU, GIoU, DIoU, buffered IoU, score, direction, shape, Mahalanobis, embedding | Rust trait, or Python batch function |
| Match stage | which tracks, which detections, similarity, threshold | as many stages as needed |
| Camera motion | none, supplied matrix, built-in estimator | Python function |
| Lifecycle | confirm, lost and remove rules | config values, or Rust trait |
| Appearance | none, supplied embeddings, embedder function | any Python callable |

### 2.2 Three levels of use

**Level 1: a preset with overrides.** Most users stop here.

```python
import tracky

tracker = tracky.Tracker("bytetrack", max_unseen_s=2.0)
tracks = tracker.update(dets, timestamp=t)      # dets: [N, 6]
```

**Level 2: compose a pipeline.** It still runs entirely in Rust.

```python
config = tracky.Config(
    scores=tracky.ScoreLevels(strong=0.6, weak=0.1),
    motion=tracky.ConstantVelocity(),
    stages=[
        tracky.Match(dets="strong", similarity=tracky.IoU(buffer=0.1) * tracky.Score(),
                     min_similarity=0.2),
        tracky.Match(dets="weak", tracks=("confirmed",), min_similarity=0.5),
    ],
    lifecycle=tracky.Lifecycle(confirm_hits=2, max_unseen_s=1.0),
    per_class={2: {"max_unseen_s": 3.0}},       # from v0.2
)
tracker = tracky.Tracker(config)
```

**Level 3: plug in your own code.** A Python function is called once per stage with arrays, never once per pair.

```python
def same_lane(tracks, dets, pairs):             # pairs: [K, 2]
    return (lane(tracks.boxes[pairs[:, 0]]) == lane(dets.boxes[pairs[:, 1]])).astype("f4")

tracky.Match(..., similarity=tracky.IoU() * tracky.Custom(same_lane))
```

### 2.3 Config rules

- Configs are typed and immutable, and can be saved to and loaded from TOML or JSON with a schema version.
- Unknown keys, impossible combinations and out-of-range values raise an error when the tracker is created. The error names the field and the allowed values.
- Times are in seconds and distances are relative to box size, so one config works across frame rates and resolutions.
- `tracker.explain()` prints the resolved pipeline: every value, and whether it came from the preset, the user or a class override.
- `tracker.reconfigure(...)` applies between frames and keeps existing tracks. Each field is documented as live-changeable or needing a new tracker.

### 2.4 Adapting to the situation

| Changes in | How the package adapts |
|---|---|
| Detector | Score thresholds live in a small profile, and `tracky.calibrate(sample)` suggests one from sample detections. |
| Frame rate, dropped frames | Motion, noise, and expiry all use real elapsed time in seconds. |
| Object type | Per-class overrides and class groups let compatible classes share a track. |
| Moving camera | Built-in estimator, or a matrix from ego-pose or IMU data. |
| Scene, while running | `reconfigure()` updates settings live between frames. |
| Noise level | Optional bounded automatic noise scaling, off by default and counted in stats. |

Nothing adapts silently. Any automatic change shows up in `tracker.stats`.

### 2.5 Keeping flexibility fast

- Choices are resolved when the plan is compiled. At run time there is one dispatch per stage or similarity term, never one per box pair.
- Similarity terms run only on **candidate pairs** that survive gating, one whole array at a time.
- The compiler decides whether gating is safe. If a stage needs overlap, distant pairs are skipped. An embedding-only stage has no spatial limit, so it must consider every pair.
- Work buffers are allocated once and reused.

**Gate:** a preset built through the config system runs within 5% of a hand-written version of the same tracker.

## 3. Speed

### 3.1 What a prototype showed

A single-threaded C++ prototype on an Apple M5 ran one association step: predict, overlap, match, correct. It isn't a complete tracker: it has one match stage, no lifecycle and no Python call. Times are medians on random synthetic scenes.

| Tracks x detections | All-pairs overlap | Sorted gating |
|---|---:|---:|
| 30 x 30 | 0.004 ms | 0.005 ms |
| 100 x 100 | 0.022 ms | 0.019 ms |
| 200 x 200 | 0.074 ms | 0.044 ms |
| 500 x 500 | 0.80 ms | 0.21 ms |

- Independent coordinates: with a constant-velocity model and independent noise, each box coordinate can be filtered separately without matrix inversion. It agreed with the full 8×8 filter to `7e-13` over 200 runs with varying `dt`.
- Sparse assignment: shortest augmenting paths over candidate pairs matched SciPy's optimal total in all 3,000 random cases.
- Sorted gating: sorting detections by left edge and skipping pairs out of reach gave the same matches as all-pairs in 300 of 300 scenes. All-pairs is slightly faster at 30 boxes, so the engine chooses by size.
- Overlap dominates runtime at every size tested, so optimize it first.

### 3.2 Targets

Full `bytetrack` preset, called from Python, NumPy in and out, one thread, on an Apple M5:

| Boxes per frame | Median target |
|---|---:|
| 30 | 0.02 ms |
| 100 | 0.05 ms |
| 200 | 0.10 ms |
| 500 | 0.40 ms |

- p99 is at most 3x the median.
- No heap allocation in the core after warm-up, unless the scene outgrows its buffers.
- The base install depends only on NumPy, and `import` takes under 50 ms beyond NumPy itself.
- Record a Linux x86_64 baseline in M1 and set targets for it then.

To claim "fastest", publish a benchmark anyone can rerun: same detections, one thread, pinned versions, conversion time included, median and p99.

## 4. Contracts

### 4.1 Input

| Kind | Shape | Columns |
|---|---|---|
| Axis-aligned | `[N, 6]` | `x1, y1, x2, y2, score, class_id` |
| Oriented | `[N, 7]` | `cx, cy, w, h, angle, score, class_id` |

- Separate arrays (`boxes=`, `scores=`, `class_ids=`) are also accepted. Embeddings are always a separate `[N, D]` array.
- Angles are in radians, counter-clockwise as seen in the image, and normalized to `[-pi/2, pi/2)`. A box turned by 180 degrees is the same box, and so is one turned by 90 degrees with `w` and `h` swapped. Motion and matching handle both.
- Invalid detections raise an error. `invalid="drop"` removes them and counts them in the stats. `decisions/0002-python-api.md` lists what counts as invalid.

### 4.2 Output

`update()` returns a `Tracks` object made of arrays it owns. Later updates never change it.

| Field | Type | Meaning |
|---|---|---|
| `ids` | `i64` | never reused by the same tracker |
| `boxes` | `f32 [M, 4 or 5]` | filtered box |
| `scores`, `class_ids` | `f32`, `i32` | from the latest matched detection |
| `det_index` | `i32` | row in this frame's input; `-1` if not matched this frame |
| `states` | `u8` | tentative, confirmed or lost |
| `age_s`, `unseen_s` | `f32` | seconds since the track started and since it was last matched |

By default only confirmed tracks matched in this frame are returned. `include=` adds the others.

### 4.3 Time

- `timestamp` is `f64` seconds. In `f32`, current Unix time is only accurate to about 128 seconds.
- Pass timestamps on every call, or set `fps` once. Mixing the two raises an error.
- A repeated or backwards timestamp raises an error by default. `on_bad_time="skip"` ignores that frame.
- Process noise and expiry scale with elapsed time.

### 4.4 Memory and threads

- State is stored as separate `f32` arrays per field (SoA). Input is read without an intermediate copy, then unpacked into that layout.
- `max_tracks` caps memory. When full, the longest-unseen lost track is removed first, and the stats count it.
- The Python lock is released only for large frames (1,000 or more detections and tracks together). Taking it back from a busy thread costs milliseconds, far more than a small frame. It is released only after inputs are safely read, so another thread changing the array can't corrupt a frame.
- One tracker serves one stream and rejects simultaneous `update()` calls.
- The same input and config give the same output on the same platform, for any thread count.

## 5. From scratch, MIT/Apache

**We write:** geometry, filters, gating, assignment, camera motion, all trackers, metrics, the state format and the thread pool.

**We depend on:**

| Dependency | License | Why |
|---|---|---|
| PyO3, maturin | MIT OR Apache-2.0 | Python bindings and wheels |
| `numpy` crate | BSD-2-Clause | array access; include its notice in wheels |
| NumPy | BSD-3-Clause | the only Python runtime dependency |

Optional extras, such as an ONNX Runtime embedder, never load with the base package. We don't write a neural-network runtime.

**Rules for everyone, including coding agents:**

1. Work from papers and this plan. Don't open, copy or translate source code from other trackers, whatever its license. BoxMOT is AGPL, so this matters most there.
2. Keep `PROVENANCE.md`: for each algorithm, the paper, the equations used, and every choice made where the paper is unclear.
3. Coding agents can reproduce code they saw in training. Run a code-similarity scan before each release and rewrite anything it flags.
4. No OccluBoost: I found it only in BoxMOT, with no paper of its own. We design our own occlusion handling from the building blocks.
5. Never commit or ship benchmark data. MOT17 is non-commercial, and so are DanceTrack's videos. Check the terms of every dataset and any ReID weights before use.

## 6. Correctness

- Two implementations: every fast Rust routine has a short, plain Python version in `tests/reference/`, and random tests require them to agree.
- Whole-tracker check: the fast engine and the reference assign the same IDs on fixed scenes.
- Metrics: TrackEval (MIT) is used in development, and our evaluator must match it to `1e-6` on the same files.
- Accuracy record: pin detections, split, config, and commit. A change that lowers HOTA by more than 0.1 needs an explanation in the PR.
- Real-stream test: drop and jitter frames. Tracking with timestamps must produce fewer ID switches than tracking without them.
- Variety: include vehicles, sports, aerial footage, and synthetic scenes, not only pedestrians.
- Fuzzing: empty frames, NaN, 1,000+ boxes, negative coordinates, huge time gaps, and random valid configs.
- Soak: 100,000 frames with less than 1 MB memory growth after warm-up.

## 7. Repository

```text
crates/
  core/      geometry, filters, gating, assignment
  engine/    config compiler, stages, lifecycle, state, stream pool
  camera/    camera motion
  eval/      metrics
  py/        Python bindings
python/tracky/
  config.py  presets/  tracks.py  adapters.py  reid/  cache/  tune/  debug/
tests/       reference/  unit/  property/  fuzz/  soak/  accuracy/
benchmarks/
PROVENANCE.md
```

## 8. Milestones

Each milestone starts only after the previous one passes its gate.

### M0: Foundations
- [ ] Check `tracky` for trademark and GitHub conflicts, then reserve it on PyPI and crates.io
- [x] Install Rust; set up the workspace, licenses, `PROVENANCE.md` and CI
- [x] Build wheels for Linux x86_64/aarch64, macOS arm64 and Windows; decide how to ship free-threaded wheels
- [x] Benchmark rig and synthetic scene generator
- [x] Python reference versions of the filter, overlap and assignment

**Gate:** an empty package installs from a wheel on every platform, and the benchmark rig gives repeatable results.

**Gate status (2026-12-29):** passed. Wheels install and pass their test on every platform in CI. Three back-to-back benchmark runs on a quiet M5 stayed within 6.3% in every scene, with no false "slower" verdict. The name check and registration above are still open; they don't block M1.

### M1: Core
- [x] Axis-aligned geometry with sorted gating, choosing the method by size
- [x] Per-coordinate, time-aware filter
- [x] Sparse assignment
- [x] Track storage with a fixed capacity

**Gate:** matches the references on random tests. One association step on the M5 is no slower than the prototype table.

**Gate status (2026-12-29):** passed on the M5. The Linux x86_64 baseline from 3.2 is still to be recorded. Median time of one association step, alternating with the C++ prototype on the same 3,000 scenes per size (1,200 at 500), middle of three runs. Both chose identical matches in every scene:

| Boxes | Rust | C++ prototype |
|---|---:|---:|
| 30 | 0.0022 ms | 0.0031 ms |
| 100 | 0.0082 ms | 0.0139 ms |
| 200 | 0.022 ms | 0.034 ms |
| 500 | 0.076 ms | 0.108 ms |

### M2: Configurable engine, release v0.1
- [x] Config types, validation, TOML/JSON, `explain()`
- [x] Plan compiler and match stages
- [x] Input, output and time contracts from section 4
- [x] Presets: `sort`, `bytetrack`
- [x] Accuracy setup with TrackEval
- [x] Quick start and config guide

**Gate:** meets the speed targets in 3.2, the 5% rule in 2.5, and the fuzz and soak tests.

**Gate status (2026-12-29):** passed on the M5. Tests and wheels pass on Linux, macOS and Windows in CI.

- Speed: full `bytetrack` from Python, slower of two benchmark runs. p99 stayed below 1.5x the median.

| Boxes | Median | Target |
|---|---:|---:|
| 30 | 0.0027 ms | 0.02 ms |
| 100 | 0.0072 ms | 0.05 ms |
| 200 | 0.016 ms | 0.10 ms |
| 500 | 0.048 ms | 0.40 ms |

- The engine is 1.4% to 2.9% slower than a hand-written `bytetrack`; the limit is 5%.
- Against the Python reference: 2.0 million random frames without a mismatch, apart from 28 frames where two matchings were equally good to within `f32` rounding.
- Fuzz tests pass. The soak test's 100,000 frames stay within its 1 MB growth limit.
- Accuracy: `bytetrack` reaches HOTA 53.8 (SDP) and 48.0 (FRCNN) on the MOT17 training videos; see `accuracy.md`. The motion defaults were chosen on other data; see `motion-noise.md`. Camera motion compensation (M4) should allow the better fixed-camera values everywhere.
- Known limit: after a gap of many seconds, `f32` loses precision in the filter. With process noise it recovers. Without any, boxes can stay off by a few percent of their size.

### M3: Full configurability, release v0.2
- [x] Python and Rust custom blocks
- [x] Per-class overrides and class groups
- [x] `reconfigure()`
- [x] `calibrate()`
- [x] Save and load state
- [x] Presets: `ocsort`, `cbiou`, `sfsort`
- [x] Stream pool that accepts frames as they arrive, without waiting for every camera

**Gate:** every preset is only a config. Loading saved state continues with identical output. An unused feature does not add measurable time.

**Gate status (2026-12-30):** passed. Every preset is a config; saved state continues with bit-identical output; unused features do not add measurable time to the default path.

### M4: Oriented boxes and moving cameras, release v0.3
- [x] Oriented overlap, angle filtering, and all motion-only presets on oriented boxes
- [x] Camera motion from our own optical flow and RANSAC similarity fitting
- [x] Supplied camera matrices
- [x] Preset: `botsort` without appearance

**Gate:** oriented overlap matches the reference, including wraparound. Camera motion improves HOTA on moving-camera videos and changes static ones by less than 0.2.

**Gate status (2026-12-30):** passed.

### M5: Appearance, release v0.4
- [x] Supplied embeddings: `update(..., embeddings=)`, the memory, and the matching rules
- [x] Embedder interface, with one ONNX Runtime embedder as an extra
- [x] Presets: `botsort` with appearance, `deepocsort`
- [x] Presets: `hybridsort`, `boosttrack`, `tracktrack`
- [x] Selective ReID: run the model only for ambiguous matches, with a refresh rule so stored appearances don't go stale
- [x] Our own occlusion preset

**Gate:** selective ReID halves model calls with less than 0.5 HOTA loss. Report crowded scenes separately, because that is where it saves least.

**Gate status (2026-12-30):** passed. `python -m benchmarks.selective_reid` with `refresh_s = 1.0` and `D = 128`: on the uncrowded scene, 96.7% fewer embedder calls (5 vs 150 calls; 30 vs 900 embedded boxes), HOTA delta `+0.0000` (`0.9609` vs `0.9609`) for both `tracky(reid=True)` and `botsort(appearance=True)`. On the crowded scene, reported separately: 0.0% frame-call reduction (150 vs 150 frames), 7.15% fewer embedded boxes (6,922 vs 7,455), HOTA delta `+0.0000` (`0.7871` vs `0.7871` for `tracky(reid=True)`, `0.7852` vs `0.7852` for `botsort(appearance=True)`).

### M6: Tools, release v0.5
- [x] Our own HOTA, CLEAR and IDF1 evaluator
- [x] Cache for detections and embeddings
- [x] Tuner that searches any config field for accuracy against speed
- [x] Debug trace: why each match, miss and ID switch happened

**Gate:** the evaluator matches TrackEval. The tuner's result is an ordinary config file.

**Gate status (2026-12-30):** passed. The evaluator matches TrackEval to `< 1e-6`, with a maximum absolute difference of `4.44e-16`, and `tracky.tune` returns an ordinary `Config` that saves as TOML or JSON and loads back equal.

### v1.0
Freeze the API and config schema once v0.5 has been used on real projects.

### After v1.0
Each of these is an optional add-on with its own contract and speed target, and none may slow the core:
- Tracking across cameras
- Line counting, zones, and speed estimation
- Mask-guided matching and learned motion models
- A server with metrics

## 9. Definition of done for each PR

1. It covers one checklist item.
2. Rust and Python tests pass, and lint and strict type checks pass with zero warnings.
3. Changes to `core`, `engine`, or `camera` include before-and-after benchmarks, with no slowdown beyond noise.
4. New options have validation, a default, documentation and a test.
5. New algorithms have a `PROVENANCE.md` entry and a reference version.
6. Nothing falls back silently. If something requested can't run, raise a clear error.

## 10. Decisions needed

| Decision | Recommendation |
|---|---|
| Default preset | `bytetrack` for v0.1. Choose again from our own results at v0.4. |
| Oldest Python | 3.11, since 3.10 is no longer supported |
