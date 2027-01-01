# 0008: Oriented boxes

Status: accepted 2026-12-30.

Some detectors, especially overhead and aerial ones, give a box with an angle. An
axis-aligned box cannot say which way it is turned. Oriented boxes add one geometry to
the one engine: every preset and block works on both, and the default stays as it was.

## `Config.geometry`

`Config.geometry` is `"axis_aligned"` (the default) or `"oriented"`. The geometry is independent
of the preset. All eleven presets (`sort`, `bytetrack`, `ocsort`, `cbiou`, `sfsort`,
`botsort`, `deepocsort`, `tracky`, `hybridsort`, `boosttrack` and `tracktrack`) accept
`geometry=`:

```python
tracker = tracky.Tracker("bytetrack", geometry="oriented", fps=30)
config = tracky.presets.tracky(geometry="oriented")
```

A preset's matching rules, options, motion, appearance, camera motion and lifecycle do
not change with the geometry. The default is still `"axis_aligned"`, so existing
configs and callers give the same output.

Configs are saved as schema 3, which adds `geometry`. A schema 2 file has no `geometry`
and loads with `"axis_aligned"`. A schema 1 file also lacks `per_class` and
`class_groups`: it loads with both empty and with `"axis_aligned"`. Older files are
written back as schema 3. A schema newer than 3 raises `ConfigError`. Saved tracker
state stores the same config, so an older state also loads as axis-aligned, and an
axis-aligned state cannot be restored into an oriented engine.

**Why `reconfigure()` needs a new tracker.** `Tracker.reconfigure()` refuses a change
of `Config.geometry` with a `ConfigError` naming `Config.geometry` (`Error::NeedsNewTracker`
in Rust, "the box geometry cannot change while tracking"). The two kinds of track
store different state: axis-aligned tracks have four coordinates (`cx, cy, w, h`),
while oriented tracks add a fifth, continuous angle coordinate, an angle in each
observation, and an angle in the replay snapshot. Their input and output widths also
differ. Existing tracks cannot be converted, so the geometry is fixed for the life of a
tracker. Validation runs before anything changes: the config, options, tracks, stats and
`to_state()` bytes stay as they were after the error.

## Input and output

| Geometry | `dets` shape | Columns |
|---|---|---|
| axis-aligned | `[N, 6]` | `x1, y1, x2, y2, score, class_id` |
| oriented | `[N, 7]` | `cx, cy, w, h, angle, score, class_id` |

Separate arrays also work. With `geometry="oriented"`, `boxes=` is `[N, 5]` with
`cx, cy, w, h, angle`, together with `scores=` and `class_ids=`. `N` can be 0, and an
empty list counts as no rows. A wrong shape raises `ValueError` naming `[N, 7]` or
`[N, 5]`.

The output is the same `Tracks` object. Its `boxes` array is `float32 [M, 5]` with
`cx, cy, w, h, angle`. The other fields do not change. A `Custom` callback also sees
its stage's track and detection boxes as `[T, 5]` and `[D, 5]` with those columns.

An oriented row is valid when `cx`, `cy`, `w`, `h` and `angle` are finite, `w > 0`,
`h > 0`, its axis-aligned bounds lie within ±1,000,000 pixels, the score is 0 to 1 and
the class is a whole number of at most 16,777,216 in magnitude. `invalid="drop"` drops
bad rows and counts them in `stats.invalid_boxes`.

**Angle convention.** The angle is in radians. A positive angle turns the box
counter-clockwise as seen in the image, whose `y` axis points down. The width axis is
`u = (cos a, -sin a)` and the height axis is `v = (sin a, cos a)`, so the corners are
`c ± (w / 2) u ± (h / 2) v`. Angles are normalized to `[-pi/2, pi/2)`:

```text
normalized = ((angle + pi/2) mod pi) - pi/2
```

The range reduction is in `f64`; if the cast back to `f32` reaches `pi/2`, the result
becomes `-pi/2` so the upper bound stays open. A box turned by 180 degrees is the same
box. A box turned by 90 degrees is the same box with `w` and `h` swapped. Input angles
are normalized when read; the filter keeps each track's angle continuous and unwrapped,
and the output normalizes it again.

## Oriented IoU and candidate gating

`oriented_iou(a, b)` takes two `[cx, cy, w, h, angle]` boxes. It cuts the four corners
of `a` against the four edges of `b` with Sutherland-Hodgman clipping
(`crates/core/src/oriented.rs`):

- Both polygons are convex quads, so their intersection has at most 8 vertices. Clipping
  uses two fixed stack buffers of `[[f32; 2]; 8]`, with no heap allocation per pair.
- Corners are computed in `f64` from the angle and stored as `f32`. Each edge of the
  clipping quad keeps the half-plane to its left, and the clip stops early below 3 points.
- The area comes from the shoelace formula, summed in `f64` and returned as `f32`.
  Touching or disjoint boxes give 0. The union is `area(a) + area(b) - intersection`,
  and IoU is `intersection / union` (0 if the union is not positive). Identical boxes
  give 1.

Each oriented box caches its axis-aligned bounding box:

```text
hx = 0.5 * (w * |cos a| + h * |sin a|)
hy = 0.5 * (w * |sin a| + h * |cos a|)
```

Candidates are pre-gated on those bounds before any polygon clipping. With `buffer`
`b`, both boxes are grown around the same centre to `w' = w * (1 + 2b)` and
`h' = h * (1 + 2b)`, and the IoU is computed on the grown boxes; the AABB pre-gate uses
the same growth. `Gating::AllPairs`, `Gating::Sorted` and `Gating::Auto` return
bit-identical candidates: the sorted sweep only skips pairs whose buffered AABBs cannot
meet. `Auto` chooses the sorted search by size: from 4,000 track-detection pairs, when
the mean reach fits the share limit (0.25 below 60,000 pairs, 0.8 from there). The
scratch arrays are reused from frame to frame, so a steady scene allocates nothing per
frame.

## Angle filtering and 90°/180° alignment

An oriented tracker adds a fifth `Coord` for the angle, next to `cx`, `cy`, `w` and
`h`. It uses the same constant-velocity model, with the box size fixed at `1.0`:
`predict_unit` and `correct_unit` scale process and measurement noise by 1 rather than
by the box's width or height. A new track starts at its normalized input angle with
zero angular velocity. The filter never wraps the angle: its state stays continuous,
and the canonical `[-pi/2, pi/2)` range is applied to input, stored history observations
and output. The axis-aligned motion models extend to the angle too: `AverageVelocity`
and `Stationary` update it from the observations, and `replay_gaps` replays a
five-coordinate snapshot.

Before a detection's width, height and angle go into a filter correction, they are
aligned to the track's continuous predicted angle `target`:

```text
k      = floor((target - a) / (pi/2) + 0.5)
a'     = a + k * pi/2
(w', h') = (h, w)    if k is odd
           (w, h)    otherwise
```

So the angle innovation lies in `[-pi/4, pi/4]`. A 90-degree detector flip (`k` odd)
swaps width and height to represent the same box without a velocity spike; a 180-degree
flip (`k` even) changes nothing after normalization. The same alignment is used by the
Kalman correction, gap replay, average velocity, `Shape` and `Mahalanobis`.

**Camera rotation.** A camera matrix `[[a, b, tx], [c, d, ty]]` already moves centres
and sizes as in [0004](0004-camera-motion.md). For oriented tracks it also adds the
visual rotation

```text
rot = atan2(b - c, a + d)
```

to the continuous angle position, to the stored observation angles, and to the replay
angle snapshots. It is applied before prediction, as the rest of the camera matrix is.
For example, `[[0, -1, 0], [1, 0, 0]]` is a visual rotation of `-pi/2`.

## Blocks on oriented boxes

| Block | Behavior on oriented boxes |
|---|---|
| `IoU` | Exact oriented IoU of the polygon corners. `buffer` grows both boxes to `w * (1 + 2b)`, `h * (1 + 2b)`. Works for predicted and `track_box="last_seen"` boxes. Candidates are gated on buffered AABBs. |
| `BBSI` | Candidates are overlapping oriented boxes (IoU > 0). `ow` and `oh` come from the intersection polygon's bounding box, `cw` and `ch` from the combined AABBs, `sc` from the AABB centres, and `sw` / `sh` from the oriented `w` and `h`: `(IoU - sc + sh + sw) / 3`. At angle 0 it is the axis-aligned `BBSI`; non-overlapping pairs give 0. |
| `HeightOverlap` | Vertical overlap of the cached axis-aligned bounding boxes: intersection along `y` over union along `y`, clamped to 0 to 1, multiplied into the pair value. It is the AABB's vertical overlap, not a projection onto a rotated axis. |
| `Direction` | Each displacement is rotated into the latest observation box's local frame by its negative angle before the `min_shift` length test, using that box's width and height. The angle between the two directions, the `per_radian` penalty and the floor `max(similarity - per_radian * angle, similarity / 1000)` are the same as on upright boxes. Observation angles move with camera rotation. |
| `Shape` | The detection's `(w, h, angle)` is aligned to the stage's track angle with the quarter-turn swap above, then scored with the same `weight * exp(-(dw + dh))`. |
| `Mahalanobis` | Five-coordinate diagonal distance over `(cx, cy, w, h, angle)`, with the detection aligned to the track's predicted angle. The angle variance is `p_angle + r` (unit box size); `cx` and `w` use the track width, `cy` and `h` the height. The 9.4877 gate and the need for `ConstantVelocity` are unchanged. |
| `Lifecycle.new_track_max_iou` | Uses exact oriented IoU between a candidate detection's oriented box and each non-lost track's post-update box, with the same class and `class_groups` checks. An AABB test would suppress a box rotated 90 degrees on top of a thin track, so the oriented test is used. |
| `Custom` | A Python callback receives `tracks.boxes` and `dets.boxes` as `float32` `[T, 5]` and `[D, 5]` (`cx, cy, w, h, angle`). In Rust, `CustomFactor` gets both the oriented view and the cached AABB view. Factors, validation and error handling are unchanged. |

`Score`, `Confidence`, `Appearance`, `AppearanceFloor`, `AppearanceBonus` and the
lifecycle rules (`confirm_hits`, `max_unseen_s`, `edge_margin`, `fade_s`, `fade_to`,
`max_tracks`) do not depend on the box representation and work as before. `StreamPool`
accepts oriented trackers and 7-column rows too.

## Limits

- An angle is in the image plane only; 3D orientation is out of scope. The canonical
  range leaves a 180-degree ambiguity, which is harmless because a box is symmetric
  under a half turn.
- `HeightOverlap` follows the axis-aligned bounds, so rotating a box changes its
  vertical overlap through its AABB, not through a projection onto a rotated axis.
- Changing `Config.geometry` needs a new tracker. Changing between presets or other
  settings follows the existing `reconfigure()` rules.
- Oriented overlap uses convex quadrilaterals and fixed-size stack buffers, one polygon
  pair at a time. The scratch buffers still grow with the number of tracks and
  detections after warm-up.
