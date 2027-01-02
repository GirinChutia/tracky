# Changelog

Until 1.0, a new minor version (0.x) may change names, settings, and defaults.

## Unreleased

- `tracky run --classes` exits 2 when the model does not have one of the class IDs. It finished with
  no objects, or without that class, before.
- `tracky run` prints every run error on one line, also when Ultralytics or PyTorch gives a longer
  message, such as for a `--device` that does not exist.
- `tracky.cache.load_cache` and `SequenceCache.load` raise `ValueError` for an `.npy` file, not
  `TypeError`.

## 0.1.1

- `tracky run` no longer overwrites the input video when `--force` is given and the output path
  differs from it only in case, on file systems that ignore case. Two outputs in one folder whose
  names differ only in case are now rejected.
- `tracky.tune.tune` returns the first trial in search order when trials tie on the metric. It used
  the measured time before, so equal runs could give different results.
- `StreamPool.update` raises `RuntimeError` when called from a worker thread of the pool, such as in
  a completion callback. It could wait forever before.

## 0.1.0

First public release.

### Tracking engine and presets

- Compiled Rust tracking engine with a Python API (`tracky`) and a Rust crate (`tracky-engine`),
  licensed under Apache-2.0.
- Eleven presets on one engine: `tracky` (default), `sort`, `bytetrack`, `ocsort`, `cbiou`,
  `sfsort`, `botsort`, `deepocsort`, `hybridsort`, `boosttrack`, and `tracktrack`.
- Axis-aligned (`[N, 6]`) and oriented (`[N, 7]`, `geometry="oriented"`) bounding boxes, with
  exact polygon-clipping oriented IoU and continuous angle matching.
- Time in seconds from a fixed frame rate (`fps=`) or per-frame timestamps (`time=`), handling
  dropped frames and stalled streams.
- Composable configurations with per-class overrides (`ClassOverride`), class groups
  (`class_groups`), custom similarity factors (`Custom`), `explain()`, TOML/JSON serialization,
  and live `reconfigure()`.
- Bit-identical state snapshots (`to_state()` / `from_state()`, `save_state()` / `load_state()`)
  in a versioned, CRC-32 checked `TRKYSTAT` container.
- Multi-stream tracking with `StreamPool` on native worker threads without holding the Python GIL,
  with per-stream FIFO ordering.

### Camera motion and appearance (ReID)

- `CameraMotion` estimates `[2, 3]` affine camera transforms from frame images in pure Rust without
  OpenCV, usable with every preset via `camera=`.
- Appearance matching via user-supplied `embeddings=` or selective ReID (`image=` and `embedder=`),
  running the embedder only on boxes where appearance can change a match.
- `tracky.reid.crops` and `tracky.reid.OnnxEmbedder` (optional `tracky[onnx]` extra; no model
  weights bundled).

### Adapters, CLI, drawing, export, and tools

- Direct detector result adapters (`tracky.adapters.detections` and `Tracker.update_from`) for
  Ultralytics, supervision, torchvision, and Hugging Face.
- `tracky run` CLI and `tracky.draw.Drawer` for H.264 video rendering with boxes, labels, and trails
  (optional `tracky[video]` extra).
- `tracky.export.TrackWriter` for CSV, MOTChallenge, and COCO export (axis-aligned and oriented
  boxes).
- Evaluation, caching, tuning, and debugging tools: `tracky.eval` (pure-Rust `f64` HOTA, CLEAR MOT,
  and IDF1), `tracky.cache` (`.npz` sequence cache), `tracky.tune` (grid/random search with Pareto
  frontier and latency budget), `tracky.calibrate` (Otsu score calibration), and `tracky.debug.trace`
  (ID-switch root-cause analysis).

### Packaging

- Single runtime dependency (`numpy>=1.24`).
- Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64`),
  including free-threaded Python (`3.14t`, `3.15t`) and `abi3` for Python 3.11+.
