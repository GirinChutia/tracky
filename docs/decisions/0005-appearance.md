# 0005: Appearance

Status: accepted 2026-12-29.

What an object looks like helps where boxes alone cannot: people who cross. Appearance only
chooses among the pairs whose boxes already overlap enough, and a track is gone after
`max_unseen_s`, so it does not find a person who reappears somewhere else. That needs a
stage with no spatial gate; see [0007](0007-appearance-only-reid.md). The looks come as an *embedding*, a list of numbers from a neural network:
similar numbers mean similar looks. tracky takes embeddings from any source. Papers:

- BoT-SORT: Aharon et al., 2022 (arXiv 2206.14651), 3.3
- Deep OC-SORT: Maggiolino et al., 2023 (arXiv 2302.11813), 3.3 and 3.4

```python
tracker = tracky.Tracker("botsort", fps=30, appearance=True)
tracks = tracker.update(dets, embeddings=embeddings)     # [N, D], one row per detection
```

## Part 1: embeddings in the tracker

**Input.** `update(..., embeddings=None)`: `[N, D]`, numbers, one row for each row of `dets`, `D` from 1 to
8192 and the same in every call until `reset()`. Contiguous `float32` is the fast path. The rows are copied
first, and the copy is checked and scaled to length 1. A row of zeros means "none for this detection". Many users
only compute them for strong detections: zero rows for detections at or below `strong_score` (0.6 in the presets)
are safe, because only strong detections are read. Values that are not finite, a wrong number of rows or another
`D` are a `ValueError` naming `embeddings`; nothing changes then. Detections dropped by `invalid="drop"` take
their embeddings with them. Checked after the detections.

A config that uses appearance needs `embeddings` in every call with detections: leaving them out is a
`ValueError`, not a silent fallback. An empty frame takes `[0, D]` or an empty list, with the same `D` as before, and
nothing else. Passing embeddings to a config that does
not use them is a `ValueError` too, because the user would believe they count.

**Memory.** `Config.appearance`, an `AppearanceMemory(keep=0.9, by_score=False)`. Each track keeps one
vector `e`, of length 1, or none. After a match with a **strong** detection that has an embedding `f`:

```text
e = f                                       if the track has none yet
e = normalized(a * e + (1 - a) * f)         otherwise
a = keep                                                              by_score=False
a = keep + (1 - keep) * (1 - (score - strong) / (1 - strong))         by_score=True
```

`strong` is the level in use in this frame; with `strong` 1 or a mix shorter than 0.1, `e` stays. A mix that short
comes from two nearly opposite looks, so its direction is mostly rounding noise. Scaling it to length 1 multiplies the
rounding of earlier steps by up to 1 / length, and at 0.1 that stays small. Real embeddings of one object are never
nearly opposite. `keep` is 0 to 1. A new track takes the embedding of its detection. Weak detections never change `e`.

**Matching.** Two new entries for `Match.prefer`. As there, they change which allowed pairs are chosen, never
which are allowed. Each kind at most once per stage. `c` is the cosine of the two vectors, -1 to 1. A pair
in which either side has no vector is left as it is.

`AppearanceFloor(max_distance=0.25, min_iou=0.5)`, from BoT-SORT, Eq. 12 and 13. If `1 - c < max_distance` and
the pair's similarity is above `min_iou`, the pair counts at least `1 - (1 - c) / 2`.

`AppearanceBonus(weight=0.75, boost=0.5)`, from Deep OC-SORT, 3.4. The pair's value grows by
`(weight + (zt + zd) / 2) * max(c, 0)`. `zt` says how clearly the track has one favourite: the difference between its
highest and second highest `c` over all detections of the stage, at most `boost`. It raises every pair of the track, not
only the favourite. `zd` is the same for the detection over all tracks of the stage. With only one candidate the
difference is `boost`. Only pairs with a vector on both sides count.

Order within a stage: similarity and its minimum, class, `AppearanceFloor`, `AppearanceBonus`, `Direction`. The floor
of `Direction` (similarity / 1000) uses the value before `Direction`.

**Cost.** Nothing without appearance. `AppearanceFloor` compares only pairs that overlap. `AppearanceBonus` needs every
track-detection pair of the stage, but keeps the cosine of the candidates only. The memory takes `D` numbers, 4 bytes
each, for every track that has a vector: tracks x D x 4 bytes, so 32 KB per track at `D` 8192. A slot is reused when its
track is removed, and removing a track moves no numbers.

## Presets

| | `botsort(appearance=True)` | `deepocsort` |
|---|---|---|
| Base | `botsort` | `ocsort` |
| Stage 1 also | `AppearanceFloor(0.25, 0.5)` (paper) | `AppearanceBonus(0.75, 0.5)` (paper, for MOT17 and MOT20) |
| Memory | `keep=0.9` (paper) | `keep=0.95, by_score=True` (paper) |
| Camera motion | `camera=`, as before | the same (paper) |

`botsort` gets the options `appearance=False`, `appearance_distance`, `appearance_min_iou`, `appearance_keep`;
`deepocsort` those of `ocsort` plus `appearance_weight`, `appearance_boost`, `appearance_keep`.

Choices: Deep OC-SORT's Eq. 6 has no `max`, so a negative cosine lowers a pair there. We use `max(c, 0)` because
`prefer` must never forbid an allowed pair: a negative cosine adds nothing. This is a departure from the paper.
Its second stage (last seen box) stays on boxes alone. BoT-SORT takes embeddings only from strong detections, which is
why weak ones do not change the memory.

## Part 2: getting embeddings

`tracky.reid.crops(image, boxes, size=(256, 128))` cuts the boxes out of an image and resizes them (bilinear with
averaging when shrinking) to `[N, height, width, 3]` uint8. Boxes are clipped to the image; one without any pixel inside gives a black crop.

`tracky.reid.OnnxEmbedder(model, *, size=(256, 128), mean=..., std=..., bgr=False, batch=32)`, an extra: `pip install "tracky[onnx]"`.
`embedder(image, boxes)` returns `[N, D]` float32. It runs any ONNX model that takes `[N, 3, height, width]` float32 and gives `[N, D]`.
`mean` and `std` default to the usual ImageNet values, on 0 to 1. `bgr=True` for images from OpenCV. tracky ships no weights and
downloads none: the guide says what to look for, and that weights have licences of their own. `import tracky`
never imports `onnxruntime`; without it the class raises an error that says how to install it.

## Native interface

```python
_Engine(..., appearance: tuple[float, bool] | None = None)          # keep, by_score; None if no stage uses it
# prefer entries become (kind, a, b, c): 0 Direction (per_radian, steps, min_shift),
#                                        1 AppearanceFloor (max_distance, min_iou, 0), 2 AppearanceBonus (weight, boost, 0)
_Engine.update(dets, time, camera=None, embeddings=None)            # float32 [N, D], C-contiguous
_core._crops(image, boxes, height, width) -> uint8 [N, height, width, 3]
```

## Gate

1. Engine and reference agree on random videos with random embeddings, for every combination of `prefer`.
2. All existing presets give identical output and are not slower beyond noise.
3. Made-up crowds with distinct, noisy embeddings: fewer id switches than without them.
4. `botsort` with appearance, 100 boxes, 512 numbers each: under 0.1 ms on the M5, without computing the embeddings.
5. Real scores need a ReID model whose licence allows it. That is a separate step.
