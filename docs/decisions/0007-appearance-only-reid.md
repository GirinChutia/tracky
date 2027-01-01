# 0007: Appearance-only re-identification

Status: accepted 2026-12-30.

`AppearanceFloor` and `AppearanceBonus` only choose among the pairs whose boxes already
overlap enough (decision 0005). A track that lost its person can only regain it inside the
overlap gate and before `max_unseen_s`, so neither rule finds a person who reappears
somewhere else. That needs a stage with no spatial gate.

## `Appearance` similarity

`Appearance()` is a similarity for `Match`, like `IoU()` or `BBSI()`. It compares every
track of the stage with every detection of the stage by their vectors alone, wherever
their boxes are:

```text
similarity = max(0, clamp(dot(a, b), -1, 1))
```

`a` is the track's appearance memory and `b` the detection's embedding, both scaled to
length 1, so the dot product is the cosine, -1 to 1. The result is clamped to 0 to 1, so a
negative cosine counts as 0. A pair matches only if the result is strictly above
`min_similarity`: equal is not enough, as with every limit in tracky.

A vector that is missing on either side never matches: a detection with a zero row, or a
track that has no memory yet (it started from a zero row, or never matched a strong
detection with an embedding). `same_class` still applies, and `Appearance() * Score()`
multiplies the cosine by the detection's score, as `Score()` does with the other
similarities.

`Appearance` stages do not fade. Fading (decision 0006) lowers trust in a spatial
similarity because the predicted box of a lost track drifts while the person is unseen. An
appearance vector does not drift over a second, so lowering its similarity would only make
a lost person harder to find again. `fade_s` and `fade_to` therefore apply to stages
measured by `IoU` or `BBSI`, never to an `Appearance` stage.

An `Appearance` stage cannot hold `AppearanceFloor` or `AppearanceBonus` in `prefer`. Those
two are preferences for a stage measured by boxes: the floor needs overlap and raises pairs
above a spatial similarity, and the bonus changes pairs by the same cosine that is now the
similarity itself. An `Appearance` stage already matches by appearance, so either would be
a second way to score the same looks. The config raises `ConfigError` and the engine
refuses them too.

The stage reads the memory described in decision 0005. Matches with strong detections
update it with `keep`; weak detections never change it.

## `tracky(reid=True, reid_min_similarity=0.75)`

Re-identification is opt-in: `reid` defaults to `False`, and `tracky()` is unchanged. With
`reid=True`, one final stage is appended after the strong and weak stages:

```python
Match(dets="strong", tracks=("lost",), similarity=Appearance(), min_similarity=0.75)
```

It sees only lost tracks and strong detections that earlier stages left unmatched, so it
can only recover a track that overlap did not match. `reid_min_similarity` sets its
minimum, from 0 to below 1; 0.75 is `1 - 0.25`, BoT-SORT's cosine distance from decision
0005. The limit is strict: a cosine of 0.75 is not enough. With `reid=True`, `update` needs
`embeddings=`, like any config that uses appearance.

`appearance_keep` sets the memory weight for this stage as well as for `appearance=True`;
its default is 0.9. `appearance_distance` and `appearance_min_iou` still need
`appearance=True`, since they belong to the floor. `reid` and `appearance` can both be on:
the floor stays in the first stage, and the re-identification stage comes last.

`reid=True` needs `max_unseen_s` above 0. With 0 a lost track is removed at its first miss,
so there is nothing to find again. Changing `reid_min_similarity` without `reid=True` is
an error, because it would do nothing.

## Limits

- A lost track is still removed after `max_unseen_s` (or `edge_unseen_s` near the edge), and
  a track whose predicted box leaves the usable coordinate range is removed before
  matching. Re-identification only works inside those bounds.
- The stage compares every unmatched lost track with every unmatched strong detection: its
  cost grows with lost tracks x strong detections x `D`. It uses the same memory and vector
  copy as the other appearance stages.
- A track only gets a memory from strong matches, and a zero embedding never matches. A
  person first seen with a zero row, or only through weak detections, cannot be
  re-identified by looks.
- The 0.75 default comes from BoT-SORT's cosine distance for its spatial stage, not a value
  measured for re-identification. There is no real-video measurement yet; compare
  `reid_min_similarity` on your own video.
