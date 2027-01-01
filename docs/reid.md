# Match by appearance

Boxes alone can't tell people apart when they cross, or when someone hides and reappears somewhere
else. A re-identification (ReID) model can help: it turns the image inside a box into a list of
numbers, an *embedding*, and gives similar numbers for the same person. tracky can use these
embeddings together with the boxes.

You supply the model, because tracky doesn't include or download any. Running it usually takes much
longer than the tracking. Try [the default tracker](choose-a-tracker.md) first, and add appearance
if IDs still get mixed up.

- [Choose how to use appearance](#choose-how-to-use-appearance)
- [Let tracky call your model](#let-tracky-call-your-model)
- [Compute the embeddings yourself](#compute-the-embeddings-yourself)
- [Prepare a model](#prepare-a-model)
- [How much it helps](#how-much-it-helps) and [what it costs](#what-it-costs)
- [Matching rules](#matching-rules)

## Choose how to use appearance

| You want to | Use | How it works |
|---|---|---|
| Keep IDs when people cross | `appearance=True` with `tracky`, `botsort`, `hybridsort`, `boosttrack` or `tracktrack`; or the `deepocsort` preset | Chooses between boxes that already overlap a track |
| Find a person again in another place | `reid=True` with `tracky` | Also compares lost tracks with unmatched boxes by looks alone, anywhere in the picture |

With `reid=True`, tracky can only find a person again while it still keeps the lost track. That is
1.5 seconds by default, so raise `max_unseen_s` for longer absences.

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

`video` and `detect` stand for your own code. `OnnxEmbedder` needs the `onnxruntime` package, which
comes with `pip install "tracky[onnx] @ git+https://github.com/GirinChutia/tracky"`.

You can pass any function that takes the image and boxes and returns one row for each box. This one
uses the average color of each box, so you can try the loop without a model. It can't tell people
apart well, because colors change with the light:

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

tracky calls the function at most once for each frame, and not at all if no box needs it. It passes
your image unchanged and a `float32 [K, 4]` array of `x1, y1, x2, y2` boxes. The function returns
`[K, D]` numbers, where `D` is the same in every call.

### Which boxes it embeds

Only strong detections (a score above 0.6 in the presets) can be embedded. After it has applied
camera motion and prediction, tracky embeds one if:

- it overlaps two or more tracks;
- it overlaps one track that is lost, that two or more detections overlap, or whose stored
  appearance is missing or too old; or
- it overlaps no track, and it could start a new one or match a lost track by looks.

"Too old" means more than 1 second since the last embedding. Change it with
`appearance_refresh_s=`, where 0 embeds a selected track's box in every frame. For rotated boxes,
tracky uses the upright box around each one. [Decision 0009](decisions/0009-selective-reid.md) has
the exact rule.

If your function raises or returns something unusable, tracky undoes the whole frame and raises the
error, so you can try the frame again.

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

With `reid=True`, a person keeps the ID after reappearing far away:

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

- Each row has 1 to 8,192 numbers, the same count in every call until `reset()`.
- tracky scales each row to length 1 for you.
- A row of zeros means "no embedding for this detection". The presets read only strong detections, so
  you can skip the model for the others and give them zeros.
- A tracker with appearance needs embeddings in every call that has detections, and a tracker without
  it refuses them. So you never lose appearance without noticing.
- Pass either `embeddings=`, or `image=` and `embedder=`, but not both.

## Prepare a model

`reid.OnnxEmbedder` runs an ONNX model on the crops. The model takes `[N, 3, height, width]` float32
images and returns `[N, D]` float32 embeddings. `OnnxEmbedder` refuses a model with several inputs or
outputs, with float16 numbers, or with an output such as `[N, D, 1, 1]`.

| `OnnxEmbedder` option | Default | Set it if |
|---|---|---|
| `size` | `(256, 128)` | Your model was trained with another height and width |
| `bgr` | `False` | Your frames are BGR, as from OpenCV |
| `mean`, `std` | ImageNet's | Your model was trained with other values, on a 0 to 1 scale |
| `batch` | 32 | You want to run more or fewer crops at a time |
| `providers` | onnxruntime's default | You want to run on a GPU |

A wrong size, color order or normalization doesn't raise an error, but gives poor embeddings. Compare
one result with the original model's output to check.

**License:** the weights and the data they were trained on have their own licenses. Several public
person ReID datasets are for research only, and the same limit can apply to the weights. Check before
you use a model in a product.

### Export a model to ONNX

1. Load the trained weights and switch the model to inference mode.
2. Export it with a dummy input of your crop size, with opset 13 or later. The batch size can be
   fixed or variable.
3. Check the file with `onnx.checker.check_model`.
4. Run both models on the same input, and compare the outputs.

### Run on a GPU

Install the GPU build of onnxruntime, which is a different package from the one that comes with
`tracky[onnx]`, and pass its provider, for example
`providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`. If onnxruntime can't use a provider
that you asked for, `OnnxEmbedder` raises an error instead of using the CPU without telling you.

Make one embedder in each process, because an onnxruntime session can't be sent to another process.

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

If a box sticks out of the frame, `crops` stretches the visible part to the full size. A box that is
completely outside gives a black crop.

## How much it helps

We have only measured appearance on simulated crowds, not on real video, so compare both settings on
your own video before you rely on it.

`python -m benchmarks.appearance` simulates 40 people who cross and hide, with embeddings at three
levels of noise. These are the ID switches:

| Tracker | Noise 0.3 | Noise 0.7 | Noise 1.5 | Total |
|---|---:|---:|---:|---:|
| `botsort` | 248 | 248 | 248 | 744 |
| `botsort` with appearance | 242 | 242 | 248 | 732 |
| `deepocsort` without appearance (`ocsort`) | 258 | 258 | 258 | 774 |
| `deepocsort` | 237 | 241 | 241 | 719 |

The gain is small here: 2% fewer switches for `botsort` and 7% fewer for `deepocsort`.

## What it costs

Your model is usually the largest cost, so measure it on your own computer with the number of people
you expect. Selective ReID reduces how often it runs. `python -m benchmarks.selective_reid` compares
it with embedding every strong detection, with the same HOTA in each scene:

| Scene | Model calls | Boxes embedded |
|---|---|---|
| Uncrowded | 5 instead of 150 | 30 instead of 900 |
| Crowded | 150, the same | 6,922 instead of 7,455 |

`reid.crops` takes about 3 ms for 50 people in a 1080p frame, on one thread of an Apple M5.

The matching itself takes this long for each `update`, with 512 numbers in each embedding on an Apple
silicon Mac:

| Preset | 100 boxes | 500 boxes |
|---|---:|---:|
| `botsort` without appearance | 0.007 ms | 0.032 ms |
| `botsort` with appearance | 0.039 ms | 0.19 ms |
| `deepocsort` | 0.38 ms | 8.3 ms |

`deepocsort` is slower because it compares every track with every detection. Each track stores its
embedding, which takes 4 bytes for each number.

## Matching rules

tracky keeps one embedding for each track, its appearance memory. Each strong detection that matches
the track moves the memory toward its own embedding, and weak detections never change it. The setting
`keep` is the weight of the old memory.

| Block | Used by | What it does |
|---|---|---|
| [`AppearanceFloor`](config.md#appearancefloor) | `botsort`, `tracktrack`, `tracky` | Counts a pair that looks alike at least as much as its overlap |
| [`AppearanceBonus`](config.md#appearancebonus) | `deepocsort`, `hybridsort`, `boosttrack` | Raises a pair whose looks stand out among the others |
| [`Appearance`](config.md#match) | `tracky` with `reid=True` | Matches by looks alone, above `reid_min_similarity` (0.75) |

`AppearanceFloor` and `AppearanceBonus` only choose among pairs whose boxes already overlap enough.
Tracks and detections of different classes never match by looks, unless you set `same_class=False`.

The reasons behind these rules are in decisions [0005](decisions/0005-appearance.md),
[0007](decisions/0007-appearance-only-reid.md) and [0009](decisions/0009-selective-reid.md).
