# Appearance embeddings

Boxes alone lose an object when it is hidden for a while, or when two people cross
and their boxes meet. An *embedder* gives each crop a list of numbers, an embedding,
that describes how the object looks. Crops that show the same person get similar
embeddings. `botsort(appearance=True)` and `deepocsort` use them only to choose among
boxes that already overlap a track; they do not find a hidden person again somewhere
else. For that, `tracky(reid=True)` adds a stage that compares lost tracks with strong
detections by looks alone, wherever their boxes are.

This guide is for you if you have a detector and want the ids to survive people
crossing, or to find a lost person again elsewhere with `tracky(reid=True)`. It covers
`tracky.reid`, which turns crops into embeddings, passing them to
`Tracker.update(..., embeddings=...)`, and letting the tracker call your embedder only
when it needs an embedding (selective ReID). [Configuration](config.md#appearance)
covers what the tracker does with them, and the reasons are in
[the appearance decision](decisions/0005-appearance.md),
[the re-identification decision](decisions/0007-appearance-only-reid.md) and
[the selective ReID decision](decisions/0009-selective-reid.md).

tracky ships no model weights and downloads none. You bring a model.

## Crops

`reid.crops(image, boxes, size)` cuts each box out of the frame and resizes it to
`size`, which is `(height, width)`. The default is 256 by 128, a common size for
people.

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

`frame` is `uint8` `[height, width, 3]` in RGB order. A box that sticks out of the
frame is clipped first, so its visible part fills the crop. A person who is partly
outside the frame is therefore stretched to the full crop: the visible part is resized
to the crop's size, and the crop is distorted. A box with no pixel inside gives a black
crop.

## Embeddings

`reid.OnnxEmbedder` runs an ONNX model on the crops:

```python
# Not run here: needs a model file that you supply.
embedder = reid.OnnxEmbedder("model.onnx", size=(256, 128))
embeddings = embedder(frame, dets[:, :4])  # float32 [N, D]
```

It needs the `onnxruntime` package, which is an extra: `pip install "tracky[onnx]"`.
`import tracky` does not load it.

The model takes `[N, 3, height, width]` float32 crops, scaled to 0 to 1 and then
normalised with a mean and a standard deviation for each channel. It returns
`[N, D]`. The output is not scaled. The tracker scales each row to length 1, so you
do not need to.

The embedder checks the model when it is created. It refuses a model with more
than one input or output, a model whose fixed crop size differs from `size`, and an
output that is not `[N, D]`. If the model fixes its batch size, the embedder pads the
last batch and cuts the result. Otherwise it runs `batch` crops at a time.

## The whole loop

The detector finds the boxes. Make crops only for strong detections, since weak ones
are usually noise and not worth the model's time. Give the other rows zeros: the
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
(default 0.75) sets the cosine a match must exceed.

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
`StreamPool.update(...)`. Input arrays must not be written to until `update` returns, or
until the pool's returned future is done. `OnnxEmbedder` has this signature, or you can pass
any callable with it.

Only strong detections are selected, after camera motion, prediction and the score
split. A detection is embedded when it is spatially ambiguous (it overlaps two or more
tracks, or its one overlapping track is overlapped by two or more kept detections; weak
detections count in that overlap test but are never embedded), overlaps a lost track,
overlaps no track but is above `new_track` or an `Appearance` stage could match, or
overlaps one non-lost track whose memory is missing or stale. With
`geometry="oriented"`, overlap and the boxes passed to the embedder use the tight cached
axis-aligned bounding box `[x1, y1, x2, y2]`. The exact rule is in
[decision 0009](decisions/0009-selective-reid.md).

`AppearanceMemory.refresh_s` decides when a stored appearance is stale. It defaults to
`1.0` second: with one overlapping track, a strong detection is embedded again only when
`now - last_embedded > refresh_s`. `0` embeds on every selected frame. It is a config
field, and on presets that use appearance it is `appearance_refresh_s=`, for example
`Tracker("tracky", fps=30, reid=True, appearance_refresh_s=0.5)`; on `tracky` it also
works with `reid=True` alone. Configs use schema 4, and schema 3 and older files load
with the default `1.0`; see [Configuration](config.md#save-and-load).

`tracker.stats.embedder_calls` is the number of times the embedder was called and
`tracker.stats.embedded_boxes` is the number of boxes it embedded. Both stay after
`reset()` and are included in saved state (`TRKYSTAT` format version 2). When no
detections are selected the embedder is not called. If the embedder raises or returns
something invalid, the whole frame is rolled back and the original error is raised.

With `refresh_s=1.0` and 128-number embeddings, `python -m benchmarks.selective_reid` on
its uncrowded scene made 96.7% fewer embedder calls than embedding every strong detection
(5 calls and 30 boxes against 150 calls and 900 boxes), with HOTA unchanged at 0.9609 on
both `tracky(reid=True)` and `botsort(appearance=True)`. On the crowded scene, reported
separately, it reported 0.0% fewer frame calls (150 against 150) but 7.15% fewer boxes
(6,922 against 7,455), also with HOTA unchanged (0.7871 and 0.7852); see
[decision 0009](decisions/0009-selective-reid.md) for both tables.

## A stand-in embedder

To test the loop without a model, use any function that returns one row per crop.
This one uses the mean colour of each crop. It is not a ReID model: the colour of a
person changes with the light, so it will not tell people apart well.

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

Most ReID models are trained in a deep learning framework. Each framework can export
a trained model to ONNX, usually with a function such as `export` in its own API.
In general:

1. Load the trained weights and switch the model to inference mode, so that
   dropout and batch statistics are fixed.
2. Export with a dummy input of the crop shape you will use. Use opset 13 or later.
3. Check the file with the `onnx` package (`onnx.checker.check_model`).
4. Run it once in onnxruntime on a random crop and compare the output with the
   framework's output on the same input. A mismatch usually means a wrong input order
   or normalisation.

`OnnxEmbedder` handles both a fixed and a free batch size, so the export can use either.

## What to check before you use a model

- **Input size.** Use the height and width the model was trained with. Many person
  models take 256 by 128, but check the model's documentation. A mismatch gives
  poor embeddings and, for a fixed size, an error when the embedder is created.
- **Colour order.** Most models expect RGB. Frames from OpenCV are BGR, so pass
  `bgr=True`.
- **Mean and standard deviation.** The default is ImageNet's, on a 0 to 1 scale. A
  model trained with other values needs them, or its embeddings are shifted.
- **Output size.** `D` is the length of each embedding. It is found from the model
  when it is created, or after one run.
- **Licences.** The weights and the data they were trained on have their own licences.
  Check both before you use the model, and check whether the licence allows your use,
  such as commercial use or redistribution. The licence of the code that produced the
  weights does not necessarily cover the weights. Several public person ReID datasets
  are licensed for research only, and weights trained on them can carry that limit.

## Cost

`reid.crops` takes about 3 ms for 50 people from a 1080p frame, on one thread of an
Apple M5 on a quiet machine. At a load of about 3 it measured 4.7 ms.
`python -m benchmarks.crops` measures it. The model usually costs more than the crops,
and it grows with the crop size and the model's size. Time `embedder(frame, boxes)` on
your own hardware, with the number of strong detections you expect per frame.

Pass only the strong detections to the embedder. Each crop costs a model run, so a
crowd of weak detections can cost more than the tracker.

## Running on a GPU

`providers` is passed to onnxruntime. For a GPU, install the GPU build of onnxruntime
(a different package from the CPU one, which the extra installs), and pass its
provider, for example `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`.
A provider that is not in use raises a `ValueError` that lists the available ones, so a
typing mistake or a missing package is not hidden by a quiet move to the CPU. The
session is set not to fall back to the CPU when a run fails, so a failing run raises.

## Model requirements

The embedder accepts one input and one output, both float32. Float16 inputs or outputs,
several inputs or outputs, and an output of shape `[N, D, 1, 1]` are refused. Export
only the embedding, as `[N, D]`, with the crops as the single input.

## Using the embedder

An embedder holds an onnxruntime session, which cannot be pickled. Create one in each
process, for example in each worker of a multiprocessing pool, rather than sending one
to another process.
