# Changelog

Until 1.0, a new minor version (0.x) may change names, settings and defaults. Such
changes are listed here.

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
  `x1, y1, x2, y2` boxes.
- `CameraMotion` measures how the camera moved between two images, from corners, pyramidal
  optical flow and a robust fit. Its `[2, 3]` matrix goes to `Tracker.update(..., camera=matrix)`,
  which works with every preset and moves the tracks before they are predicted. Without
  `camera=` nothing is computed.
- The `botsort` preset. Without `camera=` it is `bytetrack` with a higher bar for new tracks.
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

Known limits: no oriented boxes yet.
Appearance needs embeddings from a model you supply; `tracky.reid` includes crops and an ONNX embedder, but no weights. Camera motion is measured from the images only, so it needs texture. On a blank background,
such as a plain wall, empty sky or fog, a moving object can be taken for the camera, with `ok`
True. Without objects in view `ok` is False. Do not pass the matrix there.
