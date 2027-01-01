# Match by appearance

Boxes alone cannot tell objects apart when they cross, or when one hides and reappears somewhere
else. A re-identification (ReID) model can help: it turns the image inside a box into a list of
numbers, an *embedding*, and gives similar numbers for the same object. tracky can use these
embeddings together with the boxes.

You supply the model, because tracky does not include or download any weights. Running the model
usually takes much longer than tracking. Try [the `tracky` preset](choose-a-tracker.md#choose-a-preset)
first, and add appearance if IDs still get mixed up.

- [Choose how to use appearance](#choose-how-to-use-appearance)
- [Let tracky call your model](#let-tracky-call-your-model)
- [Compute the embeddings yourself](#compute-the-embeddings-yourself)
- [Prepare a model](#prepare-a-model)
- [How much it helps](#how-much-it-helps) and [what it costs](#what-it-costs)
- [Matching rules](#matching-rules)

## Choose how to use appearance

| You want to | Use | How it works |
|---|---|---|
| Keep IDs when objects cross | `appearance=True` with `tracky`, `botsort`, `hybridsort`, `boosttrack`, or `tracktrack`; or the `deepocsort` preset | Chooses between boxes that already overlap a track |
| Find an object again in another place | `reid=True` with `tracky` | Also compares lost tracks with unmatched boxes by looks alone, anywhere in the picture |

With `reid=True`, tracky can only find an object again while it still keeps the lost track. The
default `max_unseen_s` is 1.5 seconds, so raise it for longer absences. `reid=True` requires
`max_unseen_s` above 0, because a track removed at its first miss has nothing to match later.

## Let tracky call your model

Pass the frame and your model to `update`. tracky then embeds only the boxes where appearance can
change the result, which it calls *selective ReID*:

```python
# Not run here: needs a model file that you supply.
import tracky
from tracky import reid

embedder = reid.OnnxEmbedder("model.onnx")
tracker = tracky.Tracker("tracky", fps=30, reid=True, max_unseen_s=5.0)
for frame in video:  # uint8 [height, width, 3], RGB
    dets = detect(frame)  # [N, 6]: x1, y1, x2, y2, score, class
    tracks = tracker.update(dets, image=frame, embedder=embedder)
```

Replace `video` and `detect` with your own code. `OnnxEmbedder` needs the `onnxruntime` package,
which comes with
`pip install "tracky[onnx] @ git+https://github.com/GirinChutia/tracky"`.

You can pass any callable that takes the image and boxes and returns one row for each box. This one
uses the average color of each box as a lighting-sensitive sanity check that exercises the loop
without a model; it does not separate objects reliably:

```python
import numpy as np
import tracky
from tracky import reid


def mean_color(image, boxes):
    pixels = reid.crops(image, boxes)
    return pixels.mean(axis=(1, 2)).astype(np.float32) / 255


frame = np.zeros((64, 64, 3), dtype=np.uint8)
frame[8:56, 20:44] = (200, 30, 30)
dets = np.array([[20, 8, 44, 56, 0.9, 0]], dtype=np.float32)

tracker = tracky.Tracker("tracky", fps=30, reid=True)
tracker.update(dets, image=frame, embedder=mean_color)
print(tracker.stats.embedder_calls, tracker.stats.embedded_boxes)
```

```text
1 1
```

tracky calls the function at most once for each frame, and not at all when no box needs an
embedding. It passes the image unchanged and a C-contiguous `float32 [K, 4]` array of `x1, y1, x2,
y2` boxes in input order. The function returns `[K, D]` finite numbers: `D` must stay the same for
every call until `reset()`, from 1 to 8,192, and tracky copies each row to `float32` and scales it
to length 1. A row of zeros marks a box without an embedding.

If the function raises, or returns a result with a bad shape, a wrong row count, a width outside 1
to 8,192, a changed width, or a non-finite value, tracky rolls back the whole frame and re-raises the
error. Tracks, time, stats, each track's last embedded time, and `to_state()` stay as they were, so
you can retry the frame. A bad result raises `ValueError`; a Python exception from your function
propagates unchanged.

### Which boxes it embeds

Only strong detections can be embedded. Most presets put the strong level at 0.6; `sort` uses 0.5
and `sfsort` 0.82. Selection runs after camera motion and prediction, so an overlap is between the
detection's box and each track's predicted box after camera motion. Overlap means positive width
and positive height of the intersection. The table lists the three conditions that select a strong
detection for embedding.

| Overlap | Embedded when |
|---|---|
| Two or more tracks | Always |
| Exactly one track | That track is lost, is overlapped by two or more kept detections (weak detections count in this overlap check), has no stored appearance yet, or has a stored appearance older than `appearance_refresh_s` |
| Zero tracks | Its score is above the new-track level for its class, or a stage with an `Appearance` similarity could match it and includes a track state present in the frame |

Otherwise the detection is not embedded. With an embedder it keeps a zero row, which marks a box
without an embedding. A stored appearance is stale when `now - last_embedded > appearance_refresh_s`;
the default is 1.0 second. Set `appearance_refresh_s=0` to embed every selected detection in every
frame. For oriented boxes, overlap and the boxes passed to the embedder use each box's axis-aligned
bounding box (AABB), not the rotated polygon; AABB overlap can differ from polygon overlap.
[Decision 0009](decisions/0009-selective-reid.md) has the exact rule.

## Compute the embeddings yourself

If you already have embeddings, pass one row for each detection, in the same order. The numbers here
are made up:

```python
tracker = tracky.Tracker("botsort", fps=30, appearance=True)
dets = np.array([[100, 50, 140, 130, 0.9, 0], [300, 50, 340, 130, 0.9, 0]], dtype=np.float32)
embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
tracker.update(dets, embeddings=embeddings)
print(tracker.update(dets, embeddings=embeddings).ids)
```

```text
[1 2]
```

With `reid=True`, an object keeps the ID after reappearing far away:

```python
tracker = tracky.Tracker("tracky", fps=30, reid=True)
look = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
here = np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32)
far = np.array([[500, 50, 540, 130, 0.9, 0]], dtype=np.float32)
nobody = np.zeros((0, 6), dtype=np.float32)

tracker.update(here, embeddings=look)
print(tracker.update(here, embeddings=look).ids)
print(tracker.update(nobody, embeddings=np.zeros((0, 3), dtype=np.float32)).ids)
print(tracker.update(far, embeddings=look).ids)
```

```text
[1]
[]
[1]
```

- Each row has 1 to 8,192 numbers, and the width must stay the same until `reset()`.
- tracky scales each row to length 1 for you.
- A row of zeros means "no embedding for this detection". The presets use appearance only for
  strong detections, so with a preset you can pass zero rows for weak and ignored detections.
- A tracker whose config uses appearance requires embeddings in every call that has detections.
  An empty frame accepts an empty list or a `[0, D]` array and does not need embeddings. A tracker
  without appearance rejects embeddings with `ValueError`.
- Pass either `embeddings=`, or both `image=` and `embedder=`, never both. `image` without
  `embedder`, or `embedder` without `image`, raises `ValueError`.

## Prepare a model

`reid.OnnxEmbedder` runs an ONNX model on the crops. The model must take one
`[N, 3, height, width]` float32 input, in RGB order on a 0 to 1 scale and normalized with `mean` and
`std`, and return one `[N, D]` float32 output. `OnnxEmbedder` refuses a model with several inputs or
outputs, with float16 inputs or outputs, or with an output that is not two-dimensional, such as
`[N, D, 1, 1]`. A fixed input height, width, or batch size must match `size` or the model's batch
rule.

| `OnnxEmbedder` option | Default | Set it if |
|---|---|---|
| `size` | `(256, 128)` | Your model was trained with another height and width |
| `bgr` | `False` | Your frames are BGR, as from OpenCV |
| `mean`, `std` | ImageNet's | Your model was trained with other values, on a 0 to 1 scale |
| `batch` | 32 | You want to run more or fewer crops at a time |
| `providers` | onnxruntime's default | You want to run on a GPU |

`size` is `(height, width)` with each side from 1 to 4096. `batch` is a whole number from 1 to
65,536. `mean` and `std` are three channel values, and every `std` value must be above 0.
`providers` is a sequence of execution provider names or `(name, options)` tuples, not a bare
string. A fixed batch size in the model overrides `batch`.

A fixed input size that differs from `size` raises `ValueError`. When the model accepts a dynamic
input shape, a wrong `size`, color order, or normalization does not raise; the embeddings are poor.
Compare one output with the original model on the same crop to check the preprocessing.

The weights and their training data keep their own licenses. Several public person ReID datasets
are research-only, and the same limit can follow trained weights; check before shipping a model.

### Export a model to ONNX

1. Load the trained weights and switch the model to inference mode.
2. Export it with a dummy input of your crop size, with opset 13 or later. The batch size can be
   fixed or variable.
3. Check the exported file with `onnx.checker.check_model` before loading it in tracky.
4. Run the original model and the exported model on the same input, then compare their outputs.

### Run on a GPU

Install the GPU build of onnxruntime, which is a different package from the one that comes with
`tracky[onnx]`, and pass its provider, for example
`providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`. If onnxruntime cannot use a provider
that you asked for, `OnnxEmbedder` raises an error instead of falling back to the CPU without
telling you.

Make one embedder in each process, because an onnxruntime session cannot be sent to another
process.

### Use the crops only

`reid.crops` cuts out the boxes for a model that you run another way:

```python
frame = np.zeros((1080, 1920, 3), np.uint8)
pixels = reid.crops(frame, np.array([[200, 100, 300, 500]], np.float32))
print(pixels.shape, pixels.dtype)
```

```text
(1, 256, 128, 3) uint8
```

`crops` takes an RGB `[height, width, 3]` uint8 image and `[N, 4]` boxes with `x2 >= x1` and
`y2 >= y1`. It does not accept oriented `[cx, cy, w, h, angle]` boxes; for rotated detections the
tracker passes each box's axis-aligned bounding box (AABB). The default `size` is `(256, 128)` in
`(height, width)` order, and the output has shape `[N, height, width, 3]` of uint8. If a box sticks
out of the frame, `crops` clips it and stretches the visible part to the full size. A box with no
pixel inside the image gives a black crop.

## How much it helps

We have only measured appearance on simulated crowds, not on real video, so compare both settings on
your own video before you rely on it.

`python -m benchmarks.appearance` simulates 40 people who cross and hide, with embeddings at three
levels of noise. The table lists ID switches for each tracker and noise level.

| Tracker | Noise 0.3 | Noise 0.7 | Noise 1.5 | Total |
|---|---:|---:|---:|---:|
| `botsort` | 248 | 248 | 248 | 744 |
| `botsort` with appearance | 242 | 242 | 248 | 732 |
| `deepocsort` without appearance (`ocsort`) | 258 | 258 | 258 | 774 |
| `deepocsort` | 237 | 241 | 241 | 719 |

The gain is small here: 2% fewer switches for `botsort` and 7% fewer for `deepocsort`.

## What it costs

Your model is usually the largest cost, so measure it on your own computer with the number of
objects you expect. Selective ReID reduces how often it runs. `python -m benchmarks.selective_reid`
compares it with embedding every strong detection on synthetic scenes, with the same HOTA in each
scene:

| Scene | Model calls | Boxes embedded |
|---|---|---|
| Uncrowded | 5 instead of 150 | 30 instead of 900 |
| Crowded | 150, the same | 6,922 instead of 7,455 |

`reid.crops` takes about 3 ms for 50 people in a 1080p frame, on one thread of an Apple M5.

The matching itself takes this long for each `update`, with 512 numbers in each embedding, on one
thread of an Apple M5 at these box counts. The times exclude image decode and model inference.

| Preset | 100 boxes | 500 boxes |
|---|---:|---:|
| `botsort` without appearance | 0.007 ms | 0.032 ms |
| `botsort` with appearance | 0.039 ms | 0.19 ms |
| `deepocsort` | 0.38 ms | 8.3 ms |

`deepocsort` is slower because it compares every track with every detection. Each track stores one
float32 embedding: 512 numbers take 2 KiB before overhead, so 500 tracks keep about 1 MiB of
vectors.

## Matching rules

tracky keeps one embedding for each track, its appearance memory. Each strong detection that matches
the track moves the memory toward its own embedding, and weak detections never change it. The
setting `keep` is the weight of the old memory; `by_score` lets the detection's score set that
weight instead, as Deep OC-SORT sets it.

| Block | Used by | What it does |
|---|---|---|
| [`AppearanceFloor`](config.md#appearancefloor) | `botsort`, `tracktrack`, `tracky` | Counts a pair that looks alike at least as much as its overlap |
| [`AppearanceBonus`](config.md#appearancebonus) | `deepocsort`, `hybridsort`, `boosttrack` | Raises a pair whose looks stand out among the others |
| [`Appearance`](config.md#match) | `tracky` with `reid=True` | Matches by looks alone, above `reid_min_similarity` (0.75) |

`AppearanceFloor` and `AppearanceBonus` only choose among pairs whose boxes already overlap enough.
`Appearance` has no spatial gate. Tracks and detections of different classes never match by looks
unless you set `same_class=False`; `same_class` applies to `Appearance` too.

The reasons behind these rules are in decisions [0005](decisions/0005-appearance.md),
[0007](decisions/0007-appearance-only-reid.md) and [0009](decisions/0009-selective-reid.md).
