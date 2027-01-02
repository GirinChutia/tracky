# Use tracky in an application

- [Live video](#live-video)
- [Many cameras](#many-cameras-streampool)
- [Threads](#threads)
- [Save and restore a running tracker](#save-and-restore-a-running-tracker)
- [Change settings while tracking](#change-settings-while-tracking-reconfigure)

The Python examples run in order, as one program.

```python
import tracky
```

## Live video

A live camera can drop frames, so pass the time of each frame instead of `fps`. This example reads a
webcam with OpenCV and finds objects with Ultralytics:

```python
# Not run here: needs a camera, OpenCV and Ultralytics.
import time

import cv2
import tracky
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
tracker = tracky.Tracker("tracky")  # no fps: the loop passes the time
camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()
    if not ok:
        break
    now = time.monotonic()
    result = model(frame, conf=0.1, verbose=False)[0]
    tracks = tracker.update_from(result, timestamp=now)
    print(tracks.ids, tracks.boxes)
```

Take the time when you read the frame, not after the detector has run. Use `time.monotonic()`,
because the normal clock can jump back. Each timestamp must be later than the previous one. If
your frames can arrive twice or out of order, make the tracker with `on_bad_time="skip"`, and
watch `tracker.stats.skipped_frames`. A skipped frame returns an empty `Tracks`.

## Many cameras: `StreamPool`

A `StreamPool` tracks independent streams on a shared set of worker threads. Each stream has its own
tracker and IDs, and can have its own settings:

```python
import tracky

with tracky.StreamPool("tracky", workers=2, fps=30) as pool:
    pool.add("cam-0")
    pool.add("cam-1", "botsort", max_unseen_s=2.0)
    pending = [
        pool.submit("cam-0", [[20, 30, 60, 90, 0.9, 0]]),
        pool.submit("cam-1", [[200, 30, 240, 90, 0.9, 0]]),
    ]
    for future in pool.as_completed(pending):
        tracks = future.result()
```

- Frames of one stream run in the order you submit them, one at a time. Different streams run at the
  same time, so a slow one doesn't hold up the others.
- Each stream gives exactly the same output as a `Tracker` of its own, for any number of workers.
- An error in one frame appears in its future, and later frames continue on both the stream and the pool.
- Do not change input arrays until the future completes.
- Completion callbacks run on the worker thread of their stream and must not wait on other futures
  of the same pool.

| Call | What it does |
|---|---|
| `StreamPool(config=None, *, workers=None, ...)` | Makes the pool. `config` is the default `Config` or preset name. `workers` defaults to the number of processors. `fps`, `invalid`, `on_bad_time`, `include` and `image_size` match `Tracker` and apply to every stream. Extra keyword options are preset options and need a preset name as `config` |
| `add(stream_id, config=None, **overrides)` | Adds a stream with a `Config`, preset name, `Tracker` or the pool's default. `overrides` are preset options and need a preset name: they raise `ConfigError` with a `Config` and `ValueError` with a `Tracker` |
| `submit(stream_id, dets, ...)` | Queues a frame and returns a `concurrent.futures.Future` at once. Takes the same arguments as `Tracker.update`; `future.result()` returns its tracks or raises its error. A missing stream raises `KeyError`, and a closed pool raises `RuntimeError` |
| `update(stream_id, dets, ...)` | Submits a frame and waits for its tracks; the same errors as `submit` apply. From a worker thread, such as in a completion callback, it raises `RuntimeError`; use `submit` there |
| `as_completed(futures)` | Gives the futures in the order they finish |
| `tracker(stream_id)` | Returns the stream's `Tracker`; an unknown stream raises `KeyError` |
| `remove(stream_id)` | Waits for the stream's frames, removes it and returns its `Tracker`. An unknown stream raises `KeyError`. From a worker thread it never waits and raises `RuntimeError` when the stream is busy, unless it is this thread's own completion callback with no queued frames |
| `streams`, `len(pool)`, `stream_id in pool` | Show which streams the pool has |
| `close(wait=True)` | Stops accepting frames. `wait=True` waits for queued frames; `wait=False` returns at once and lets queued frames finish on the workers. A `with` block calls `close(wait=True)`. After `close`, `add`, `submit` and `update` raise `RuntimeError` |

`add` raises `ValueError` for a stream ID that is already in the pool, and for a stream without a
config when the pool has no default config. Calling `close(wait=True)` from a worker thread raises
`RuntimeError`, because waiting there would deadlock.

In Rust, `tracky_engine::StreamPool` has the same design: `new(workers)`, `add_stream`,
`remove_stream`, `submit` (which returns a `Ticket` with `wait` and `try_wait`), `has_stream` and
`stream_ids`.

## Threads

Different trackers can run in different threads. A tracker is single-writer: a second call made
while another thread is inside a tracker call raises `RuntimeError` immediately; it does not wait.
Use one tracker per stream or thread, lock a shared tracker yourself, or let `StreamPool` serialize
each stream.

## Save and restore a running tracker

Save a tracker's state to continue after a restart with the same tracks and IDs:

```python
import tracky

tracker = tracky.Tracker("tracky", fps=30)
tracker.update([[100, 50, 140, 130, 0.9, 0]])
tracker.save_state("tracker.state")

restored = tracky.Tracker.load_state("tracker.state")
print(restored.to_state() == tracker.to_state())
```

```text
True
```

`to_state()` and `from_state(data)` do the same with bytes instead of a file.

The state holds the config, the tracker options, the stats, the time, the frame counter and all
tracks, including their appearance and motion history. It also keeps the camera matrix from a
skipped frame and the smoothed pan speed. A restored tracker continues the stats and frame counter
and gives exactly the same results as the original tracker.

The next timestamp must exceed the saved time. `time.monotonic()` restarts near zero after a
reboot, so offset timestamps past the saved value or pass timestamps from another clock. If you
need to continue across restarts without managing that offset, save a tracker created with `fps`;
the state keeps its frame counter, and later calls continue from it.

A config with [`Custom`](config.md#custom-similarity-blocks) can't be saved, and raises `ConfigError`.
tracky does not use pickle, and state files hold only data. A damaged file raises `ValueError`. The
[state format](config.md#tracker-state-format) is described in the reference.

## Change settings while tracking: `reconfigure()`

`reconfigure` changes settings between two frames and keeps the tracks:

```python
import tracky

live = tracky.Tracker("bytetrack", fps=30)
live.update([[100, 50, 140, 130, 0.9, 0]])
live.reconfigure("tracky", max_unseen_s=2.0)  # another preset
live.reconfigure(include=("lost",))  # a tracker option
live.reconfigure(min_iou=0.25)  # an option of the current preset
```

The change applies from the next `update`. If a value isn't allowed, or the tracks can't be kept,
`reconfigure` raises `ConfigError` and changes nothing.

You can change almost every setting this way. These need a new tracker:

- `fps` and `geometry`
- the type of motion model
- `replay_gaps` from `False` to `True`, while there are tracks
- `max_tracks` to less than the number of tracks
- a longer history, such as higher `Direction.steps` or `AverageVelocity.steps`, after the tracker
  has dropped older positions

Passing options with a `Config` object is a `ConfigError`; change the object with
`dataclasses.replace(tracker.config, ...)`. With a preset name, the options you pass replace that
preset's defaults. Without one, tracky adds them to the options you gave before. `image_size=None`
clears the image size, unless `edge_margin` needs it.
