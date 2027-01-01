# Changelog

Until 1.0, a new minor version (0.x) may change names, settings and defaults. Such
changes are listed here.

## Unreleased

- tracky is now licensed under Apache-2.0 only. It was MIT OR Apache-2.0.
- The documentation has an index, `docs/README.md`, and new guides: choosing and tuning a tracker,
  presets, moving cameras, rotated boxes, the command line and using tracky in an application.
  `docs/config.md` is now only the reference.
- `tracky.export.TrackWriter` exports tracked frames to CSV, MOTChallenge and COCO files, including
  tentative and lost tracks, with temporary-file safety and shortest float32-exact numbers. CSV and
  COCO support rotated boxes. The command line adds repeatable `--export`; `--save` becomes
  optional when at least one export is given, and skia is not needed without `--save`.
- `tracky.draw.Drawer` draws boxes, labels and fading trails with skia-python, and
  `tracky run` tracks and draws a video with Ultralytics as an H.264 MP4 (`tracky[video]` extra).
  `--tracker` takes a preset name or a saved `.toml` or `.json` config file.
- `tracky.adapters.detections(result)` and `Tracker.update_from(result, ...)` accept
  Ultralytics, supervision, torchvision and Hugging Face results directly, for
  axis-aligned and oriented boxes.
- `tracky-engine` has `presets::tracky()`, the `Spec` of the default `tracky` preset, for Rust users.
- `benchmarks/reproduce.sh` repeats the README benchmark with one command: it downloads the videos,
  finds the boxes, runs 25 trackers, scores them with TrackEval and compares the result with
  `docs/benchmarks/results.json`.
- Corrected the MOT17 results with YOLOX-X boxes, which were too low for every tracker.
- MOT17 and MOT20 now use the same ablation split as BoxMOT.
- Corrected the benchmark again: the detector now gets normalized images, as in its training, and MOT20
  is scored with its own rules. Most scores rose for every package. The `tracky` preset is first on MOT17
  and DanceTrack, and third on SportsMOT and MOT20; before, it was first on all four.
- Fixed wrong IDs:
  - A track no longer comes back with its old ID after a gap between two calls that is longer than its
    limit, such as a stalled stream. Slow streams keep their tracks.
  - Border re-entry of the `tracky` preset now needs `camera=`. It used to guess the pan from the
    boxes, so on a fixed camera people walking the same way could give a new person an old ID. Without
    `camera=`, `tracky` scores 79.37 HOTA on SportsMOT instead of 81.75. A zoom or a roll about the image
    centre no longer counts as a pan.
  - `AppearanceBonus`, `Confidence`, `Shape` and `Mahalanobis` lower the pairs that fit less well instead
    of raising every pair. Two weak matches could beat a strong one and swap two IDs. This changes
    `deepocsort`, `hybridsort` and `boosttrack`.
- Fixed in tracking:
  - Arrays in column order or with unusual strides or alignment are read correctly everywhere. An
    `embedder` that returned a column-ordered array used to mix up the appearance of objects.
  - Lowering `max_tracks` on a running tracker with appearance no longer breaks saving and loading.
  - Rotated boxes: overlap is exact far from the origin, and tiny boxes there no longer crash.
  - `Custom` similarity works together with `embedder=`, also in Rust through
    `Engine::update_with_embedder_and_custom`.
  - An `OverflowError` from an embedder or a custom function is no longer reported as a bad timestamp.
- Fixed in `StreamPool`:
  - A stream can be removed from its own completion callback. A `remove()` or `close()` in a worker
    thread that could never finish raises `RuntimeError` instead of hanging.
  - Streams take turns, one frame each, so a busy stream cannot hold up the others.
  - In Rust, a panic in a worker fails only its stream, with `Error::WorkerPanicked`.
- Fixed in the tools:
  - `CacheWriter`, `evaluate` and `trace` copy their input, so one array can be reused for every frame.
  - A frame that `CacheWriter.append` rejects changes nothing.
  - `tune` uses the cache's `image_size`. Before, `sfsort` could not be tuned.
  - Evaluation needs far less memory with many ids: 43 MB instead of 4 GB for 5,000 ids.
  - Evaluation rejects boxes too large to have a finite area instead of hanging, and reads 64-bit ids
    in MOT files exactly.
- Input arrays must not be written to until `update` returns, or until the future is done for a pool.

## 0.5.0

Tools.

- `tracky.eval` (`crates/eval`): pure-Rust `f64` HOTA, CLEAR MOT and IDF1 for axis-aligned
  and oriented boxes, with multi-sequence aggregation and MOTChallenge text files. HOTA uses
  the 19 alpha thresholds `0.05, 0.10, ..., 0.95`; CLEAR MOT reports `MOTA`, `MOTP`,
  `IDSW`, `FP`, `FN`, `TP`, `Frag` and `MT`/`PT`/`ML`; IDF1 also reports `IDP` and
  `IDR`. Results match TrackEval to `< 1e-6` (maximum absolute difference `4.44e-16`).
- `tracky.cache`: `CacheWriter` and `SequenceCache` store detections, timestamps, camera
  matrices, embeddings and ground truth in one pickle-free NumPy `.npz` file
  (`allow_pickle=False`), with `replay(tracker)` and `ground_truth()`.
- `tracky.tune`: `Choice`, `FloatRange`, `IntRange`, `apply_overrides` and `tune` search any
  `Config` field by dotted or indexed path, with deterministic grid or random search, a
  Pareto frontier and an optional `max_ms_per_frame` budget. `TuneResult.save` writes the
  best result as an ordinary `Config` TOML or JSON file.
- `tracky.debug`: `trace` records matches, misses, recoveries, removals and CLEAR-matched
  ID switches with a root-cause reason (`track_removed_before_reappear`,
  `stolen_by_lost_track`, `stolen_by_active_track`, `missed_and_new_track`,
  `tentative_removed`, `other`), plus `summary()`, `switches_by_reason()`, `to_dict()`
  and `to_json()`. The normal `Tracker.update()` path is unchanged.
- Guide: `docs/tools.md` covers all four tools with runnable examples.
- `tracky` now uses the five-stage S2 layout: `IoU() * HeightOverlap()`, confirmed and
  lost tracks on strong detections, weak detections on confirmed tracks at 0.5,
  tentative tracks on strong detections at 0.3, an enlarged-box rescue stage at
  buffer 0.5, and camera-gated border re-entry on last-seen boxes at buffer 0.3 and
  minimum 0.05. It adds `weak_min_iou`, `tentative_min_iou`, `rescue_buffer`,
  `new_track_max_iou`, `confirm_hits=2`, `max_unseen_s=1.5`,
  `reentry_unseen_s=8.0`, `reentry_margin=0.0`, `reentry_min_pan=0.35`,
  `reentry_pan_tau_s=3.0`, and turns fading off by default (`fade_s=0.0`). The motion
  uses `position_noise=0.25`, score-scaled measurement noise
  (`noise_by_score=True`, `noise_score_scale=2.5`, `noise_score_floor=0.25`) and
  `freeze_lost_size=True`. See `docs/decisions/0010-tracky-preset-v2.md`.
- New opt-in `ConstantVelocity` fields `noise_by_score`, `noise_score_scale`,
  `noise_score_floor` and `freeze_lost_size`; new `Lifecycle` fields
  `reentry_unseen_s`, `reentry_margin`, `reentry_min_pan` and `reentry_pan_tau_s`; and
  the `"reentry"` track filter literal for `Match(tracks=...)` (bit 8). Border re-entry
  stays inactive without `image_size` and is noted by `Tracker.explain()`. Saved state
  persists each track's `away` flag and the smoothed `pan` speed; existing schema 1-4
  configs without the new keys load with defaults.
- Preset default fixes: `bytetrack` and `botsort` add `weak_min_iou=0.5`,
  `confirm_hits=2`, `new_track_max_iou=0.5` and restrict the weak stage to tentative and
  confirmed tracks; `ocsort`, `deepocsort` and `hybridsort` add the enlarged-box rescue
  stage (`rescue_buffer=0.5`, `rescue_min_iou=0.2`), `confirm_hits=2` and
  `new_track_max_iou=0.5`; `hybridsort` also gets `weak_min_iou=0.5`. All are optional and
  documented as ours.

## 0.4.0

Selective ReID.

- `Tracker.update(dets, image=frame, embedder=embedder)` and `StreamPool.submit(...,
  image=..., embedder=...)` / `update` call your embedder only for the strong detections
  selective ReID selects: ambiguous boxes (overlapping two or more tracks, or one
  overlapping track with two or more kept detections), boxes overlapping a lost track,
  unmatched boxes that can start a track or match an `Appearance` stage, and uniquely
  overlapping non-lost tracks with missing or stale memory. The embedder gets
  `float32 [K, 4]` boxes and returns `[K, D]`, with at most one call per frame. Oriented
  boxes use their tight cached AABB `[x1, y1, x2, y2]`. An error from the embedder rolls
  the whole frame back, and `embeddings=` and motion-only trackers take the unchanged path
  with no overhead.
- `AppearanceMemory.refresh_s` (default 1.0 second, finite and 0 or more) and
  `appearance_refresh_s` on the appearance presets (`botsort`, `tracky`, `deepocsort`,
  `hybridsort`, `boosttrack`, `tracktrack`). Stored appearances are refreshed when
  `now - last_embedded > refresh_s`. Configs use schema 4; schema 3 and older files load
  with the default. `Stats.embedder_calls` and `Stats.embedded_boxes` count embedder work,
  and saved tracker state uses `TRKYSTAT` format version 2. See
  `docs/decisions/0009-selective-reid.md`.

## 0.3.0

Oriented boxes.

- `Config.geometry` (`"axis_aligned"` by default, or `"oriented"`) and `geometry=` on all
  eleven presets. Oriented input is `[N, 7]` (`cx, cy, w, h, angle, score, class_id`) or
  `boxes=[N, 5], scores=, class_ids=`; `Tracks.boxes` is `float32 [M, 5]` with `cx, cy,
  w, h, angle`. Angles are in radians, counter-clockwise as seen in the image, normalized
  to `[-pi/2, pi/2)`. Configs use schema 3, which adds `geometry`; schema 2 and schema 1
  files still load with `geometry="axis_aligned"`.
- Exact oriented IoU by stack Sutherland-Hodgman polygon clipping with buffered AABB
  pre-gating, a continuous angle filter with 90°/180° alignment, and oriented `BBSI`,
  `HeightOverlap`, `Direction`, `Shape`, `Mahalanobis`, `new_track_max_iou` and `Custom`
  boxes. `Config.geometry` cannot change in `reconfigure()`: it needs a new tracker. See
  `docs/decisions/0008-oriented-boxes.md`.

## 0.2.0

Full configurability.

- Per-class overrides with `ClassOverride` and `Config.per_class`, and `Config.class_groups`
  for classes that may share a track while `same_class=True`. Configs use schema 2 and still
  load schema 1 files.
- `Tracker.reconfigure(...)` changes settings and tracker options between frames, keeping
  existing tracks, with atomic validation and a clear error when a change needs a new tracker.
- `tracky.calibrate(sample, invalid=...)` suggests `ScoreLevels` from detector scores with
  Otsu's method.
- Bit-identical tracker state with `to_state()` / `from_state()` and `save_state()` /
  `load_state()`, in a versioned `TRKYSTAT` container with strict metadata and a CRC-32.
- Custom similarity blocks: `tracky.Custom(fn)` in Python and the `CustomFactor` trait in
  Rust, called once per stage and frame with all candidate pairs. They cannot be saved to
  dict, TOML, JSON or tracker state.
- `tracky.StreamPool` tracks many camera streams on shared worker threads, with per-stream
  FIFO order and output identical for any number of workers. The Rust `tracky_engine::StreamPool`
  does the same using only `std`.

## 0.1.0

First release.

- `Tracker` with the eleven presets `sort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`,
  `botsort`, `deepocsort`, `tracky`, `hybridsort`, `boosttrack` and `tracktrack`, for
  `x1, y1, x2, y2` boxes (`[N, 6]`); oriented boxes (`[N, 7]`) were added in 0.3.0.
- `CameraMotion` measures how the camera moved between two images, from corners, pyramidal
  optical flow and a robust fit. Its `[2, 3]` matrix goes to `Tracker.update(..., camera=matrix)`,
  which works with every preset and moves the tracks before they are predicted. Without
  `camera=` nothing is computed.
- The `botsort` preset. Without `camera=` it is `bytetrack` with a higher score threshold for new tracks.
  With `appearance=True` its first stage also prefers pairs with similar embeddings.
- The `tracky` preset: `botsort` with fading of lost tracks, `Lifecycle.fade_s` and `fade_to`,
  and optional appearance-only re-identification with `reid=True`. It is ours, not a published
  method. See `docs/decisions/0006-tracky-preset.md`.
- Appearance: `update(..., embeddings=...)` takes one row of numbers per detection, from any
  model. Each track keeps a memory of its look, updated by strong detections. `AppearanceMemory`,
  `AppearanceFloor` and `AppearanceBonus` are the settings, and `botsort(appearance=True)` and
  the `deepocsort` preset use them.
- `Appearance()` similarity: a stage that matches tracks and detections by looks alone, with no
  box overlap. It does not fade, and cannot use `AppearanceFloor` or `AppearanceBonus`.
- `tracky(reid=True, reid_min_similarity=0.75)`: a final stage that finds lost people again by
  their looks alone, even in another place. It uses `appearance_keep`, needs `embeddings=` and
  `max_unseen_s` above 0, and defaults to off. See `docs/decisions/0007-appearance-only-reid.md`.
- `tracky.reid`: `crops` cuts boxes out of a frame, and `OnnxEmbedder` runs your own ONNX model
  on them (extra `tracky[onnx]`). No model weights are included.
- The `deepocsort` preset: `ocsort` with the appearance bonus and the score-weighted memory.
- The `hybridsort` preset: Hybrid-SORT's weak-cue association with `HeightOverlap` (HIoU)
  and the `Confidence` preference.
- The `boosttrack` preset: BoostTrack++ with `Shape` and `Mahalanobis` preferences in one
  stage over strong and weak detections.
- The `tracktrack` preset: TrackTrack's staged association, with
  `Lifecycle.new_track_max_iou` (Track-Aware Initialization) suppressing new tracks that
  overlap non-lost tracks.
- Trackers are configurations of one engine: change single settings, or put your own
  match stages together. Configurations can be saved as TOML or JSON.
- `explain()` shows every setting in use and where it came from.
- Time in seconds, from a fixed frame rate or a timestamp for each frame, so dropped
  frames are handled.
- Strict input checks, and `stats` that count what was dropped or skipped.
- Wheels for Linux, macOS on Apple silicon and Windows, also for free-threaded
  Python 3.14 and 3.15.

Known limits in 0.1.0: no oriented boxes; they were added in 0.3.0.
Appearance needs embeddings from a model you supply; `tracky.reid` includes crops and an ONNX embedder, but no weights. Camera motion is measured from the images only, so it needs texture. On a blank background,
such as a plain wall, empty sky or fog, a moving object can be taken for the camera, with `ok`
True. Without objects in view `ok` is False. Do not pass the matrix there.
