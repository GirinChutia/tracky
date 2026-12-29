# Changelog

Until 1.0, a new minor version (0.x) may change names, settings and defaults. Such
changes are listed here.

## 0.1.0

First release.

- `Tracker` with the `sort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort` and `botsort` presets,
  for `x1, y1, x2, y2` boxes.
- `CameraMotion` measures how the camera moved between two images, from corners, pyramidal
  optical flow and a robust fit. Its `[2, 3]` matrix goes to `Tracker.update(..., camera=matrix)`,
  which works with every preset and moves the tracks before they are predicted. Without
  `camera=` nothing is computed.
- The `botsort` preset, without appearance. Without `camera=` it is `bytetrack` with a
  higher bar for new tracks.
- Trackers are configurations of one engine: change single settings, or put your own
  match stages together. Configurations can be saved as TOML or JSON.
- `explain()` shows every setting in use and where it came from.
- Time in seconds, from a fixed frame rate or a timestamp for each frame, so dropped
  frames are handled.
- Strict input checks, and `stats` that count what was dropped or skipped.
- Wheels for Linux, macOS on Apple silicon and Windows, also for free-threaded
  Python 3.14 and 3.15.

Known limits: no custom Python blocks, settings per class, oriented boxes or appearance
matching yet. Camera motion is measured from the images only, so it needs texture. On a blank background,
such as a plain wall, empty sky or fog, a moving object can be taken for the camera, with `ok`
True. Without objects in view `ok` is False. Do not pass the matrix there.
