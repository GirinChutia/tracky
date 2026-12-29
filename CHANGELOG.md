# Changelog

Until 1.0, a new minor version (0.x) may change names, settings and defaults. Such
changes are listed here.

## 0.1.0

First release.

- `Tracker` with the `sort`, `bytetrack`, `ocsort`, `cbiou` and `sfsort` presets, for
  `x1, y1, x2, y2` boxes.
- Trackers are configurations of one engine: change single settings, or put your own
  match stages together. Configurations can be saved as TOML or JSON.
- `explain()` shows every setting in use and where it came from.
- Time in seconds, from a fixed frame rate or a timestamp for each frame, so dropped
  frames are handled.
- Strict input checks, and `stats` that count what was dropped or skipped.
- Wheels for Linux, macOS on Apple silicon and Windows, also for free-threaded
  Python 3.14 and 3.15.

Known limits: no custom Python blocks, settings per class, oriented boxes, camera
motion compensation or appearance matching yet.
