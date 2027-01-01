# Appearance embeddings

A tracker that sees only boxes can lose an object that is hidden for a while, or mix up
two people when they cross. An *embedder* is a model that turns a crop (the part of the image inside a box)
into a list of numbers, an *embedding*, that describes how the object looks. Crops that show the same person get similar
embeddings. `botsort(appearance=True)` and `deepocsort` use them only to choose among
boxes that already overlap a track; they do not find a hidden person again somewhere
else. To do that, use `tracky(reid=True)`, which adds a stage that compares lost tracks
with strong detections by looks alone, wherever their boxes are.

Use this guide to keep IDs when people cross, or to find a lost person again elsewhere
with `tracky(reid=True)`. It covers `tracky.reid`, which turns crops into embeddings;
passing them to `Tracker.update(..., embeddings=...)`; and letting the tracker call your
embedder only when it needs an embedding (selective re-identification, or ReID). [Configuration](config.md#appearance)
covers what the tracker does with them, and the reasons are in
[the appearance decision](decisions/0005-appearance.md),
[the re-identification decision](decisions/0007-appearance-only-reid.md) and
[the selective ReID decision](decisions/0009-selective-reid.md).

tracky does not include or download model weights, so you supply the model.

## Crops

`reid.crops(image, boxes, size)` cuts each box out of the frame and resizes it to
`size`, which is `(height, width)`. The default is 256 by 128, a common crop size for
person re-identification models.

```python
import numpy as np
from tracky import reid

frame = np.zeros((1080, 1920, 3), np.uint8)
dets = np.array([[200, 100, 300, 500, 0.9, 0]], np.float32)
pixels = reid.crops(frame, dets[:, :4])  # uint8 [N, 256, 128, 3]
print(pixels.shape)
```

```text
(1, 256, 128, 3)
```

`frame` is `uint8` `[height, width, 3]` in RGB order. tracky clips a box that
sticks out of the frame and resizes the visible part to the crop's size, so a person who
is partly outside the frame appears stretched. A box with no pixel inside the frame gives
a black crop.

## Embeddings

`reid.OnnxEmbedder` runs an ONNX model on the crops:

```python
# Not run here: needs a model file that you supply.
embedder = reid.OnnxEmbedder("model.onnx", size=(256, 128))
embeddings = embedder(frame, dets[:, :4])  # float32 [N, D]
```

It needs the `onnxruntime` package, which is an extra: `pip install "tracky[onnx] @ git+https://github.com/GirinChutia/tracky"`.
`import tracky` does not load it.

The model takes `[N, 3, height, width]` float32 crops, scaled to 0 to 1 and then
normalized with a mean and a standard deviation for each channel. It returns
`[N, D]`. You do not need to scale the output, because the tracker scales each row to
length 1.

The embedder checks the model when it is created. It refuses a model with more
than one input or output, a model whose fixed crop size differs from `size`, and an
output that is not `[N, D]`. If the model fixes its batch size, the embedder pads the
last batch and discards the extra rows. Otherwise it runs `batch` crops at a time.

## The whole loop

The detector finds the boxes. Make crops only for strong detections, because the tracker uses embeddings
from strong detections. Give the other rows zeros: the
tracker reads a row of zeros as "no embedding for this detection".

```python
# Not run here: needs a model file that you supply.
import numpy as np
from tracky import Tracker, reid

embedder = reid.OnnxEmbedder("model.onnx")
tracker = Tracker("botsort", fps=30, appearance=True)

for frame in video:  # uint8 [height, width, 3], RGB
    dets = detect(frame)  # [N, 6]: x1, y1, x2, y2, score, class
    strong = dets[:, 4] > 0.6  # the tracker's strong_score
    found = embedder(frame, dets[strong, :4])  # [S, D]
    embeddings = np.zeros((len(dets), found.shape[1]), np.float32)
    embeddings[strong] = found
    tracks = tracker.update(dets, embeddings=embeddings)
```

`detect` and `video` stand for your own code. `found.shape[1]` is `D` even when no
detection is strong, because the embedder knows `D` from the model.

For re-identification, use `Tracker("tracky", fps=30, reid=True)` instead. It adds a
final stage matching lost tracks to strong detections by `Appearance` similarity, with
no overlap needed. The same `embeddings=` loop applies, and `reid_min_similarity`
(default 0.75) sets the cosine similarity a match must exceed.

## Selective ReID

Instead of embedding every strong detection yourself, you can pass the frame and your
embedder to `Tracker.update`:

```python
# Not run here: needs a model file that you supply.
embedder = reid.OnnxEmbedder("model.onnx")
tracker = Tracker("tracky", fps=30, reid=True)
for frame in video:
    dets = detect(frame)
    tracks = tracker.update(dets, image=frame, embedder=embedder)
```

`embedder(image, boxes)` receives the image unchanged and a `float32 [K, 4]` array of
`x1, y1, x2, y2` boxes for only the detections the tracker selected, in input order. It
returns `[K, D]` embeddings, which the tracker scales to length 1 as usual. Do not pass
`embeddings=` in the same call: `image=` and `embedder=` are used together and replace
`embeddings=`. The same two arguments work in `StreamPool.submit(...)` and
`StreamPool.update(...)`. Do not write to the input arrays until `update` returns, or
until the pool's returned future is done. Pass an `OnnxEmbedder` or any callable with
the same signature.

Only strong detections can be embedded. The tracker checks them after camera motion,
prediction and the score split, and embeds a detection when one of these is true:

- It overlaps two or more tracks.
- It overlaps exactly one track, and that track is lost, is overlapped by two or more kept
  detections, or has a memory that is missing or stale. Weak detections count in this
  overlap test but are never embedded.
- It overlaps no track, and either its score is above `new_track` or an `Appearance` stage
  could match it.

With `geometry="oriented"`, overlap and the boxes passed to the embedder use the
axis-aligned box `[x1, y1, x2, y2]` around each rotated box. The exact rule is in
[decision 0009](decisions/0009-selective-reid.md).

`AppearanceMemory.refresh_s` decides when a stored appearance is stale. It defaults to
`1.0` second: a strong detection that overlaps one uncontested, non-lost track is embedded again only
when `now - last_embedded > refresh_s`. `0` embeds on every selected frame. It is a config
field, and on presets that use appearance the option is `appearance_refresh_s=`, for example
`Tracker("tracky", fps=30, reid=True, appearance_refresh_s=0.5)`; on `tracky` it also
works with `reid=True` alone. Configs use schema 4, and schema 3 and older files load
with the default `1.0`; see [Configuration](config.md#save-and-load).

`tracker.stats.embedder_calls` is the number of times the embedder was called and
`tracker.stats.embedded_boxes` is the number of boxes it embedded. Both keep counting after
`reset()` and are included in saved state (`TRKYSTAT` format version 2). When no
detections are selected the embedder is not called. If the embedder raises or returns
something invalid, the whole frame is rolled back and the original error is raised.

With `refresh_s=1.0` and 128-number embeddings, `python -m benchmarks.selective_reid` on
its uncrowded scene made 96.7% fewer embedder calls than embedding every strong detection
(5 calls and 30 boxes against 150 calls and 900 boxes), with HOTA unchanged at 0.9609 on
both `tracky(reid=True)` and `botsort(appearance=True)`. On the crowded scene, reported
separately, it made 0.0% fewer calls (150 against 150) but embedded 7.15% fewer boxes
(6,922 against 7,455), also with HOTA unchanged (0.7871 and 0.7852); see
[decision 0009](decisions/0009-selective-reid.md) for both tables.

## A stand-in embedder

To test the loop without a model, use any function that returns one row per crop.
This one uses the mean color of each crop. It is not a ReID model and will not tell
people apart well, because a person's color changes with the light.

```python
import numpy as np
from tracky import reid

def stand_in(image, boxes):
    pixels = reid.crops(image, boxes)
    return pixels.mean(axis=(1, 2)).astype(np.float32) / 255  # [N, 3]

frame = np.zeros((1080, 1920, 3), np.uint8)
frame[100:500, 200:300] = (200, 30, 30)
print(stand_in(frame, np.array([[200, 100, 300, 500]])).shape)
```

```text
(1, 3)
```

## Exporting a model to ONNX

Deep learning frameworks can export a trained model to ONNX, usually with a function
such as `export`. The steps are:

1. Load the trained weights and switch the model to inference mode, so that
   dropout and batch statistics are fixed.
2. Export with a dummy input of the crop shape you will use. Use opset 13 or later.
3. Check the file with the `onnx` package (`onnx.checker.check_model`).
4. Run it once in onnxruntime on a random crop and compare the output with the
   framework's output on the same input. A mismatch usually means a wrong input order
   or normalization.

`OnnxEmbedder` handles both a fixed and a variable batch size, so the export can use either.

## What to check before you use a model

- **Input size.** Use the height and width the model was trained with. Many person
  models take 256 by 128, but check the model's documentation. A mismatch gives
  poor embeddings and, for a fixed size, an error when the embedder is created.
- **Color order.** Most models expect RGB. Frames from OpenCV are BGR, so pass
  `bgr=True`.
- **Mean and standard deviation.** The default is ImageNet's, on a 0 to 1 scale. If your model
  was trained with other values, pass those, or its embeddings will be inaccurate.
- **Output size.** `D` is the length of each embedding. The embedder reads it from
  the model when you create it, or after one run.
- **Licenses.** The weights and the data they were trained on have their own licenses.
  Check both before you use the model, and check whether the license allows your use,
  such as commercial use or redistribution. The license of the code that produced the
  weights does not necessarily cover the weights. Several public person ReID datasets
  are licensed for research only, and weights trained on them can have the same limit.

## Cost

`reid.crops` takes about 3 ms for 50 people from a 1080p frame, on one thread of an
Apple M5 on a quiet machine. At a system load of about 3 it took 4.7 ms.
To measure it, run `python -m benchmarks.crops`. Running the model usually takes longer
than making the crops, and that time grows with the crop size and the model's size. Time `embedder(frame, boxes)` on
your own hardware, with the number of strong detections you expect per frame.

Pass only the strong detections to the embedder. Each crop costs a model run, so a
crowd of weak detections can cost more than the tracker.

## Running on a GPU

The embedder passes `providers` to onnxruntime. For a GPU, install the GPU build of onnxruntime
(a different package from the CPU one, which the extra installs), and pass its
provider, for example `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`.
If onnxruntime does not use a provider you asked for, the embedder raises a `ValueError`
that lists the available ones, so a typing mistake or a missing package does not silently
move the model to the CPU. A run that fails also raises instead of falling back to the CPU.

## Model requirements

The embedder accepts one input and one output, both float32. Float16 inputs or outputs,
several inputs or outputs, and an output of shape `[N, D, 1, 1]` are refused. Export
only the embedding, as `[N, D]`, with the crops as the single input.

## One embedder per process

An embedder holds an onnxruntime session, which cannot be pickled. Create one in each
process, for example in each worker of a multiprocessing pool, rather than sending one
to another process.
