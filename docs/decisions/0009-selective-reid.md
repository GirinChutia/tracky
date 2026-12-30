# 0009: Selective re-identification

Status: accepted 2026-12-30.

Calling a ReID model for every strong detection in every frame spends most of its time
where the answer cannot change a match. A detection that overlaps one track, whose
appearance memory is fresh, has the same overlap whether or not it gets a new embedding.
Selective ReID lets the tracker call an embedder only for the detections where appearance
can help, and refreshes a track's stored appearance after a set time so it does not go
stale. The matching rules and scores do not change; only which detections get an
embedding changes.

## API

```python
tracker = tracky.Tracker("tracky", fps=30, reid=True)
tracks = tracker.update(dets, image=frame, embedder=embedder)
```

`Tracker.update` takes `image=` and `embedder=` together. `StreamPool.submit(...)` and
`StreamPool.update(...)` take the same two arguments. `embedder(image, boxes)` receives
`image` unchanged and `boxes` as a C-contiguous `float32` array `[K, 4]` with
`x1, y1, x2, y2` for only the selected detections, in input order. It returns `[K, D]`
embeddings, which are copied to `float32` and scaled to length 1 like any other
embeddings. The tracker calls it at most once per frame, with all selected boxes; when
nothing is selected it is not called at all. `tracky.reid.OnnxEmbedder` has this
signature, and any callable with it works.

`image=` and `embedder=` must be given together, cannot be combined with `embeddings=`,
and need a tracker whose config uses appearance. A wrong combination or a non-callable
embedder raises `ValueError` before the frame runs.

`AppearanceMemory.refresh_s` is a finite number of seconds, 0 or more, default `1.0`. A
track's memory stays fresh until `now - last_embedded > refresh_s`; equality is still
fresh. With `0`, every selected frame is embedded. The preset option is
`appearance_refresh_s`, with the same default and range, on the presets that use
appearance (on `tracky`, also with `reid=True` alone). A new track takes its detection's
embedding and sets `last_embedded` to the frame time. A mix that is refused because the
old and new looks are nearly opposite does not refresh `last_embedded`.

`Stats.embedder_calls` counts the calls made to the embedder, and `Stats.embedded_boxes`
counts the boxes passed to it. Both start at 0, are kept by `reset()` like the other
counters, and are saved in tracker state.

Configs are schema 4, which adds `appearance.refresh_s`. Schema 3, 2 and 1 files load
with `refresh_s=1.0` (and the older defaults for `geometry`, `per_class` and
`class_groups`) and are written back as schema 4; a newer schema raises `ConfigError`.
Saved tracker state uses `TRKYSTAT` format version 2, which stores each track's
`last_embedded` time and the two embedder counters; a version 1 state raises `ValueError`.

## Selection rule

Selection runs after camera motion and prediction, and after detections are split into
strong, weak and ignored. Overlaps are therefore between a detection's box and each
track's predicted box after camera motion. An overlap means a positive width and a
positive height of the intersection. Only strong detections are candidates: weak and
ignored detections are never embedded.

For each strong detection:

1. **It overlaps two or more tracks:** embed. The match is spatially ambiguous.
2. **It overlaps exactly one track:** embed if the track is `lost`, or the track overlaps
   two or more kept detections (a contested track; weak detections count in this overlap
   test, though only strong detections are embedded), or the track has no appearance
   memory yet, or `now - last_embedded > refresh_s` (its memory is stale).
3. **It overlaps no track:** embed if its score is above the `new_track` level for its
   class, or if an `Appearance` stage could match (a stage whose similarity is
   `Appearance`, which takes strong detections, and whose track states include at least
   one track state present in the frame).
4. **Otherwise:** do not embed. Without an embedder the detection has no vector; with
   one, it keeps the zero row that means "no embedding".

## Oriented boxes

With `geometry="oriented"`, overlap and the boxes passed to the embedder use each box's
tight cached axis-aligned bounding box `[x1, y1, x2, y2]`, computed from
`cx, cy, w, h, angle` as in [0008](0008-oriented-boxes.md). The embedder always receives
four corner-style values, even for oriented detections. A rotated box whose AABB overlaps
another box counts as overlapping, even when the polygons themselves do not.

## Errors, rollback and cost

The engine keeps a snapshot of its state before a frame that uses an embedder. If the
embedder raises, or returns a wrong shape, a width outside 1 to 8192, a changed width, a
wrong number of values or a non-finite value, the whole frame is rolled back: tracks,
time, stats, `last_embedded` and `to_state()` stay as before. A Python exception from the
embedder is raised unchanged. Input errors name the row of the original `dets` input,
even with `invalid="drop"`.

When `embeddings=` is passed, or when the tracker does not use appearance, the regular
path is unchanged: no snapshot and no selection work. The selective path reuses its
scratch buffers from frame to frame.

## M5 gate

`python -m benchmarks.selective_reid` runs the M5 gate on deterministic synthetic scenes
with `refresh_s = 1.0` (`appearance_refresh_s=1.0`) and embeddings of width 128. The
baseline computes an embedding for every strong detection of every frame and passes
`embeddings=`; the selective run passes `image=` and an embedder. HOTA is the
benchmark's own simple HOTA over IoU thresholds 0.05 to 0.95.

Uncrowded scene (6 objects, 150 frames):

| Preset | Full calls | Full boxes | Selective calls | Selective boxes | Call reduction | HOTA full | HOTA selective | HOTA delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tracky(reid=True)` | 150 | 900 | 5 | 30 | 96.7% | 0.9609 | 0.9609 | +0.0000 |
| `botsort(appearance=True)` | 150 | 900 | 5 | 30 | 96.7% | 0.9609 | 0.9609 | +0.0000 |

Crowded scene (60 objects, 150 frames), reported separately:

| Preset | Full calls | Full boxes | Selective calls | Selective boxes | Call reduction | HOTA full | HOTA selective | HOTA delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tracky(reid=True)` | 150 | 7,455 | 150 | 6,922 | 0.0% | 0.7871 | 0.7871 | +0.0000 |
| `botsort(appearance=True)` | 150 | 7,455 | 150 | 6,922 | 0.0% | 0.7852 | 0.7852 | +0.0000 |

In the uncrowded scene selective ReID made 96.7% fewer embedder calls (5 against 150; 30
against 900 embedded boxes) with no HOTA change on either preset. In the crowded scene
the ambiguous boxes still needed a call on every frame (150 against 150), but 7.15% fewer
boxes were embedded (6,922 against 7,455), again with no HOTA change. The gate (halve
model calls with less than 0.5 HOTA loss, reporting crowded scenes separately) passes.
