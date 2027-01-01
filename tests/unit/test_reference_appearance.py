"""Hand-checked numbers for the appearance rules of the NumPy reference.

These check the reference itself, before the engine is compared with it. The numbers
come from ``docs/decisions/0005-appearance.md`` worked out by hand.
"""

import math
import warnings

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.tracker import (
    APPEARANCE,
    APPEARANCE_BONUS,
    APPEARANCE_FLOOR,
    DIRECTION,
    Observation,
    ReferenceEngine,
    Stage,
    Track,
)


def make(
    appearance: tuple[float, bool] | None = (0.9, False),
    stages: list[Stage] | None = None,
    *,
    max_unseen_s: float = 1.0,
    fade_s: float = 0.0,
    fade_to: float = 0.5,
) -> ReferenceEngine:
    """A reference with one stage that takes every detection and track."""
    # A floor makes the stage use appearance, so the memory exists.
    stage = (3, 7, [(0, 0.0)], 0.2, 0.0, [(APPEARANCE_FLOOR, 0.25, 0.5, 0.0)])
    return ReferenceEngine(
        strong=0.6,
        weak=0.1,
        new_track=0.6,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(0, [0.35, 0.75, 0.05, 0.05, 1.0]),
        replay_gaps=False,
        stages=stages or [stage],
        confirm_hits=1,
        max_unseen_s=max_unseen_s,
        max_tracks=10,
        same_class=True,
        include=0,
        drop_invalid=False,
        skip_bad_time=False,
        edge_margin=0.0,
        edge_unseen_s=1.0,
        appearance=appearance,
        fade_s=fade_s,
        fade_to=fade_to,
    )


def track_with(vector: list[float] | None, observed: bool = False) -> Track:
    x = np.array([10.0, 10.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    box = np.array([8.0, 8.0, 12.0, 12.0])
    observations = [Observation(box, 0.0)] if observed else []
    return Track(
        id=1,
        x=x,
        p=np.zeros((8, 8)),
        state=2,
        score=0.9,
        class_id=0,
        det_index=0,
        hits=1,
        start_time=0.0,
        last_seen=0.0,
        observations=observations,
        filter_at_last=(x, np.zeros((8, 8))),
        vector=None if vector is None else np.array(vector, dtype=np.float64),
    )


def unit(values: list[float]) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64)
    return array / np.linalg.norm(array)


def test_the_first_embedding_is_taken_as_it_is() -> None:
    engine = make()
    engine.limits = engine.adapted_limits(1)
    track = track_with(None)
    engine.remember(track, unit([0.0, 2.0]), 0.8)
    assert track.vector is not None
    assert np.allclose(track.vector, [0.0, 1.0])


def test_memory_mixes_with_keep_then_normalizes() -> None:
    # e = normalized(0.9 * [1, 0] + 0.1 * [0, 1]), so [0.9, 0.1] over sqrt(0.82).
    engine = make((0.9, False))
    engine.limits = engine.adapted_limits(1)
    track = track_with([1.0, 0.0])
    engine.remember(track, np.array([0.0, 1.0]), 0.8)
    assert track.vector is not None
    assert np.allclose(track.vector, [0.9 / math.sqrt(0.82), 0.1 / math.sqrt(0.82)])


def test_keep_is_the_weight_of_the_old_memory() -> None:
    # With keep 0.1 the new embedding dominates: e = normalized([0.1, 0.9]).
    engine = make((0.1, False))
    engine.limits = engine.adapted_limits(1)
    track = track_with([1.0, 0.0])
    engine.remember(track, np.array([0.0, 1.0]), 0.8)
    assert track.vector is not None
    assert np.allclose(track.vector, [0.1 / math.sqrt(0.82), 0.9 / math.sqrt(0.82)])


def test_by_score_weight_at_the_strong_level_and_at_one() -> None:
    # a = 0.95 + 0.05 * (1 - (0.8 - 0.6) / 0.4) = 0.975 at score 0.8.
    engine = make((0.95, True))
    engine.limits = engine.adapted_limits(1)
    track = track_with([1.0, 0.0])
    engine.remember(track, np.array([0.0, 1.0]), 0.8)
    assert track.vector is not None
    expected = unit([0.975, 0.025])
    assert np.allclose(track.vector, expected)
    # At the strong level a = 1: the old memory stays.
    track = track_with([1.0, 0.0])
    engine.remember(track, np.array([0.0, 1.0]), 0.6)
    assert np.allclose(track.vector, [1.0, 0.0])


def test_a_result_of_length_zero_keeps_the_memory() -> None:
    engine = make((0.5, False))
    engine.limits = engine.adapted_limits(1)
    track = track_with([1.0, 0.0])
    engine.remember(track, np.array([-1.0, 0.0]), 0.8)
    assert np.allclose(track.vector, [1.0, 0.0])


def test_a_result_below_the_limit_keeps_the_memory() -> None:
    """The memory changes only if the mix is 0.1 long or more, as in the engine.

    The mix of [1, 0] and the embedding at angle theta from [-1, 0] with keep 0.5 is about
    theta / 2 long. Theta 0.19 gives 0.095, below the limit, and the memory stays. Theta 0.21
    gives 0.105, and the memory turns towards [0, 1].
    """
    for theta, changed in [(0.19, False), (0.21, True)]:
        engine = make((0.5, False))
        engine.limits = engine.adapted_limits(1)
        track = track_with([1.0, 0.0])
        engine.remember(track, np.array([-math.cos(theta), math.sin(theta)]), 0.8)
        assert track.vector is not None
        if changed:
            assert track.vector[1] > 0.99
        else:
            assert np.allclose(track.vector, [1.0, 0.0])


def test_an_empty_frame_takes_zero_rows_and_a_valid_width() -> None:
    engine = make()
    no_rows = np.zeros((0, 6), dtype=np.float32)
    assert engine.embedding_vectors(np.zeros((0, 4)), []) == []
    assert engine.embedding_vectors(None, []) == []
    assert engine.embedding_vectors([], []) == []
    with pytest.raises(ValueError, match="one row per detection"):
        engine.embedding_vectors(np.ones((5, 7)), [])
    with pytest.raises(ValueError, match="between 1 and 8192"):
        engine.embedding_vectors(np.zeros((0, 0)), [])
    with pytest.raises(ValueError, match="one row per detection"):
        engine.embedding_vectors(np.ones((0, 2, 3)), [])
    # Through update, the same checks come before any change.
    with pytest.raises(ValueError, match="one row per detection"):
        engine.update(no_rows, 0.0, None, np.ones((1, 4)))
    assert engine.frames == 0


def test_ragged_and_too_large_embeddings_are_named_or_refused_quietly() -> None:
    engine = make()
    with pytest.raises(ValueError, match="embeddings must be an array"):
        engine.embedding_vectors([[1.0, 2.0], [1.0]], [True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="finite"):
            engine.embedding_vectors(np.array([[1e39, 1.0]]), [True])


def test_zero_rows_are_no_embedding_and_bad_values_are_refused() -> None:
    assert make().embedding_vectors(np.zeros((2, 3)), [True, True])[0] is None
    engine = make()
    with pytest.raises(ValueError, match="finite"):
        engine.embedding_vectors(np.array([[1.0, np.nan]]), [True])
    with pytest.raises(ValueError, match="one row per detection"):
        engine.embedding_vectors(np.ones((3, 2)), [True, True])
    assert engine.dim is None  # nothing changed by the refusals


def test_dropped_rows_take_their_embeddings_away() -> None:
    engine = make()
    # The second row is not valid: its NaN is not checked, and it has no vector.
    vectors = engine.embedding_vectors(np.array([[3.0, 4.0], [np.nan, 1.0]]), [True, False])
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert vectors[1] is None


def test_floor_counts_at_least_one_minus_half_the_distance() -> None:
    # c = 0.9 gives 1 - (1 - c) / 2 = 0.95, since 1 - c = 0.1 < 0.25 and IoU 0.6 > 0.5.
    engine = make(None, stages=[])
    engine.vectors = [unit([1.0, 0.0])]
    engine.tracks = [track_with(list(unit([0.9, math.sqrt(1 - 0.81)])))]
    similarity = np.array([[0.6]])
    floor = [(APPEARANCE_FLOOR, 0.25, 0.5, 0.0)]
    assert np.allclose(engine.adjusted([0], np.zeros((1, 6)), [0], similarity, floor), [[0.95]])
    # Below min_iou, or too far in appearance, the pair keeps its similarity.
    low = np.array([[0.4]])
    assert np.allclose(engine.adjusted([0], np.zeros((1, 6)), [0], low, floor), [[0.4]])
    far = [(APPEARANCE_FLOOR, 0.05, 0.5, 0.0)]
    assert np.allclose(engine.adjusted([0], np.zeros((1, 6)), [0], similarity, far), [[0.6]])


def test_bonus_with_two_clear_pairs() -> None:
    # Cosines: track 1 with det 1 is 1, track 2 with det 2 is 1, the others 0.
    # Each track and detection has a gap of 1, capped at boost 0.5, so the bonus is
    # (0.75 + (0.5 + 0.5) / 2) * 1 = 1.25 for the two pairs of cosine 1, which keep their
    # value. The pairs of cosine 0 lack 1.25 and drop to the floor, 1/1000 of their value.
    engine = make(None, stages=[])
    engine.vectors = [unit([1.0, 0.0]), unit([0.0, 1.0])]
    engine.tracks = [track_with([1.0, 0.0]), track_with([0.0, 1.0])]
    similarity = np.full((2, 2), 0.5)
    bonus = [(APPEARANCE_BONUS, 0.75, 0.5, 0.0)]
    values = engine.adjusted([0, 1], np.zeros((2, 6)), [0, 1], similarity, bonus)
    assert np.allclose(values, [[0.5, 0.0005], [0.0005, 0.5]])


def test_a_single_candidate_stands_out_by_boost() -> None:
    # Track 0 has cosine 0 with the only detection, track 1 has cosine 1. Track 0 has one
    # candidate, so its gap is boost 0.5. Track 1 has the same gap. The detection has
    # cosines 0 and 1, a gap of 1 capped at 0.5. Pair (1, 0) has (0 + (0.5 + 0.5) / 2) * 1 = 0.5,
    # which pair (0, 0) lacks.
    engine = make(None, stages=[])
    engine.vectors = [unit([1.0, 0.0])]
    engine.tracks = [track_with([0.0, 1.0]), track_with([1.0, 0.0])]
    values = engine.adjusted(
        [0, 1], np.zeros((2, 6)), [0], np.full((2, 1), 0.5), [(APPEARANCE_BONUS, 0.0, 0.5, 0.0)]
    )
    assert np.allclose(values, [[0.0005], [0.5]])


def test_direction_comes_after_the_bonus() -> None:
    # One observation means no direction, so the direction leaves the bonus value alone:
    # the only pair lacks nothing, so it keeps its similarity 0.5.
    engine = make(None, stages=[])
    engine.vectors = [unit([1.0, 0.0])]
    engine.tracks = [track_with([1.0, 0.0], observed=True)]
    values = engine.adjusted(
        [0],
        np.array([[0.0, 0.0, 2.0, 2.0, 0.9, 0.0]]),
        [0],
        np.array([[0.5]]),
        [(APPEARANCE_BONUS, 0.75, 0.5, 0.0), (DIRECTION, 0.2, 3, 1.0)],
    )
    assert values[0, 0] == pytest.approx(0.5)


def test_appearance_product_is_clamped_cosine_and_skips_missing_vectors() -> None:
    engine = make((0.9, False), stages=[(3, 7, [(APPEARANCE, 0.0)], 0.0, 0.0, [])])
    assert engine.appearance == (0.9, False)
    engine.vectors = [unit([1.0, 0.0]), None, unit([-1.0, 0.0]), unit([0.0, 1.0])]
    engine.tracks = [
        track_with(list(unit([1.0, 0.0])), observed=True),
        track_with(None, observed=True),
        track_with(list(unit([-1.0, 0.0])), observed=True),
        track_with(list(unit([0.0, 1.0])), observed=True),
    ]
    product = engine.product(
        [0, 1, 2, 3],
        np.zeros((4, 6)),
        [0, 1, 2, 3],
        [(APPEARANCE, 0.0)],
    )
    expected = np.zeros((4, 4))
    expected[0, 0] = 1.0
    expected[2, 2] = 1.0
    expected[3, 3] = 1.0
    assert np.allclose(product, expected)


def test_appearance_stage_finds_a_lost_track_by_look_and_uses_memory() -> None:
    stage = (1, 4, [(APPEARANCE, 0.0)], 0.75, 0.0, [])
    engine = make((0.9, False), stages=[stage], max_unseen_s=20.0)
    look = np.array([[1.0, 0.0]], dtype=np.float32)
    first = np.array([[0.0, 0.0, 100.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    empty = np.zeros((0, 6), dtype=np.float32)
    far = np.array([[500.0, 0.0, 600.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    assert engine.update(first, 0.0, None, look)[0].tolist() == [1]
    engine.update(empty, 0.1, None, np.zeros((0, 2), dtype=np.float32))
    assert engine.update(far, 0.2, None, look)[0].tolist() == [1]


def test_reference_does_not_fade_an_appearance_stage() -> None:
    stage = (1, 4, [(APPEARANCE, 0.0)], 0.75, 0.0, [])
    engine = make(
        (0.9, False),
        stages=[stage],
        max_unseen_s=20.0,
        fade_s=1.0,
        fade_to=0.5,
    )
    look = np.array([[1.0, 0.0]], dtype=np.float32)
    first = np.array([[0.0, 0.0, 100.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    empty = np.zeros((0, 6), dtype=np.float32)
    far = np.array([[500.0, 0.0, 600.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    assert engine.update(first, 0.0, None, look)[0].tolist() == [1]
    engine.update(empty, 0.1, None, np.zeros((0, 2), dtype=np.float32))
    assert engine.update(far, 20.0, None, look)[0].tolist() == [1]
