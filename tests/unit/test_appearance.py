"""Appearance: config blocks, presets, checks of embeddings and the rules of the engine.

Numbers are worked out by hand, see the comments.
"""

# The tests pass deliberately wrong types to the typed API.
# ruff: noqa: ANN401

import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.lib.stride_tricks import as_strided

import tracky
from tracky import (
    Appearance,
    AppearanceBonus,
    AppearanceFloor,
    AppearanceMemory,
    Config,
    ConfigError,
    Direction,
    Lifecycle,
    Match,
    Score,
    ScoreLevels,
    Tracker,
    presets,
)


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def unit(*values: float) -> np.ndarray:
    array = np.array(values, dtype=np.float32)
    return array / np.linalg.norm(array)


@pytest.mark.parametrize(
    ("block", "options", "message"),
    [
        (AppearanceMemory, {"keep": 1.5}, "AppearanceMemory.keep must be between 0 and 1"),
        (AppearanceMemory, {"keep": -0.1}, "AppearanceMemory.keep must be between 0 and 1"),
        (AppearanceMemory, {"by_score": 1}, "AppearanceMemory.by_score must be a bool"),
        (
            AppearanceFloor,
            {"max_distance": 2.5},
            "AppearanceFloor.max_distance must be between 0 and 2",
        ),
        (
            AppearanceFloor,
            {"min_iou": 1.0},
            "AppearanceFloor.min_iou must be at least 0 and below 1",
        ),
        (AppearanceBonus, {"weight": 11.0}, "AppearanceBonus.weight must be between 0 and 10"),
        (AppearanceBonus, {"boost": 2.5}, "AppearanceBonus.boost must be between 0 and 2"),
        (AppearanceBonus, {"boost": float("nan")}, "AppearanceBonus.boost must be finite"),
    ],
)
def test_blocks_reject_values_out_of_range(
    block: Any, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        block(**options)


def test_one_floor_and_one_bonus_per_stage_at_most() -> None:
    floor = AppearanceFloor()
    with pytest.raises(ConfigError, match="only one AppearanceFloor, got 2"):
        Match(prefer=[floor, floor])
    with pytest.raises(ConfigError, match="only one Direction, got 2"):
        Match(prefer=[Direction(), Direction()])
    # One of each kind is allowed, in any order.
    stage = Match(prefer=[AppearanceBonus(), Direction(), floor])
    assert [type(p) for p in stage.prefer] == [AppearanceBonus, Direction, AppearanceFloor]


def test_memory_without_a_stage_that_reads_it_is_refused() -> None:
    levels = ScoreLevels(strong=0.6, weak=0.6)  # no weak detections, so one stage is enough
    with pytest.raises(ConfigError, match="nothing would read it"):
        Config(stages=[Match()], scores=levels, appearance=AppearanceMemory(keep=0.5))
    # The default memory is never an error, and a stage that reads it is fine.
    assert Config(stages=[Match()], scores=levels).appearance == AppearanceMemory()
    Config(
        stages=[Match(prefer=[AppearanceFloor()])],
        scores=levels,
        appearance=AppearanceMemory(keep=0.5),
    )


def test_presets_with_appearance() -> None:
    assert presets.botsort(appearance=True) == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                dets="strong",
                min_similarity=0.2,
                prefer=[AppearanceFloor(max_distance=0.25, min_iou=0.5)],
            ),
            Match(dets="weak", tracks=("tentative", "confirmed"), min_similarity=0.5),
        ],
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
        appearance=AppearanceMemory(keep=0.9),
    )
    deep = presets.deepocsort()
    # The second stage stays on boxes alone, as in the paper.
    assert deep.stages[1] == presets.ocsort().stages[1]
    assert deep.stages[0].prefer[-1] == AppearanceBonus(weight=0.75, boost=0.5)
    assert deep.appearance == AppearanceMemory(keep=0.95, by_score=True)


def test_botsort_without_appearance_is_unchanged() -> None:
    assert presets.botsort(appearance=False) == presets.botsort()
    assert presets.botsort().appearance == AppearanceMemory()


@pytest.mark.parametrize(
    ("preset", "options"),
    [
        (presets.botsort, {"appearance_keep": 0.5}),
        (presets.botsort, {"appearance_distance": 0.1}),
        (presets.botsort, {"appearance_min_iou": 0.3}),
    ],
)
def test_appearance_options_need_appearance(preset: Any, options: dict[str, float]) -> None:
    ((name, value),) = options.items()
    with pytest.raises(ConfigError, match=f"{name} \\({value}\\) needs"):
        preset(**options)


def test_deepocsort_options_are_checked() -> None:
    with pytest.raises(ConfigError, match="appearance_keep must be between 0 and 1"):
        presets.deepocsort(appearance_keep=1.5)
    with pytest.raises(ConfigError, match="min_score must be between 0 and 1"):
        presets.deepocsort(min_score=2.0)


def test_embeddings_are_refused_without_appearance() -> None:
    subject = Tracker("bytetrack", fps=30)
    with pytest.raises(ValueError, match="does not use appearance"):
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0]])


def test_embeddings_are_needed_with_appearance() -> None:
    subject = Tracker("deepocsort", fps=30)
    with pytest.raises(ValueError, match="embeddings must be given"):
        subject.update(dets([0, 0, 10, 10, 0.9, 0]))
    # An empty frame needs none.
    assert len(subject.update(dets())) == 0


def test_a_bad_detection_is_reported_before_missing_embeddings() -> None:
    subject = Tracker("deepocsort", fps=30)
    # The second box is inside out. The error is about it, not about the embeddings.
    with pytest.raises(ValueError, match=r"dets\[1\] is not a valid box") as error:
        subject.update(dets([0, 0, 10, 10, 0.9, 0], [5, 5, 1, 1, 0.9, 0]))
    assert "embeddings" not in str(error.value)
    assert subject.stats.frames == 0


@pytest.mark.parametrize(
    "embeddings",
    [np.zeros((0, 4)), [], np.zeros((0, 8192), dtype=np.float32), np.zeros((0,))],
)
def test_an_empty_frame_takes_zero_rows_and_a_valid_width(embeddings: Any) -> None:
    subject = Tracker("deepocsort", fps=30)
    assert len(subject.update(dets(), embeddings=embeddings)) == 0
    assert subject.stats.frames == 1


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        (np.ones((5, 7)), "one row per detection, N = 0"),
        (np.ones((1, 4)), "one row per detection, N = 0"),
        (np.zeros((0, 0)), "between 1 and 8192 numbers per row, got 0"),
        (np.zeros((0, 8193)), "between 1 and 8192 numbers per row, got 8193"),
        (np.zeros((0, 2, 3)), "embeddings must be \\[N, D\\]"),
        ([1.0, 2.0], "one row per detection, N = 0"),
    ],
)
def test_an_empty_frame_refuses_other_embeddings(embeddings: Any, message: str) -> None:
    subject = Tracker("deepocsort", fps=30)
    with pytest.raises(ValueError, match=message):
        subject.update(dets(), embeddings=embeddings)
    assert subject.stats.frames == 0


def test_an_empty_frame_keeps_the_width_of_the_first_frame() -> None:
    subject = Tracker("deepocsort", fps=30)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="keep the width of the first frame"):
        subject.update(dets(), embeddings=np.zeros((0, 2)))
    assert len(subject.update(dets(), embeddings=np.zeros((0, 3)))) == 0


def test_ragged_embeddings_name_embeddings() -> None:
    subject = Tracker("deepocsort", fps=30)
    with pytest.raises(ValueError, match="embeddings must be an array") as error:
        subject.update(
            dets([0, 0, 10, 10, 0.9, 0], [5, 5, 20, 20, 0.9, 0]), embeddings=[[1.0, 2.0], [1.0]]
        )
    assert subject.stats.frames == 0
    assert "embeddings" in str(error.value)


def test_a_value_too_large_for_float32_is_refused_without_a_warning() -> None:
    subject = Tracker("deepocsort", fps=30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning would be raised as an error here
        with pytest.raises(ValueError, match="embeddings must hold finite numbers"):
            subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=np.array([[1e39, 1.0]]))
    assert subject.stats.frames == 0


def test_a_mix_shorter_than_the_limit_keeps_the_memory() -> None:
    """A memory changes only if the mix of the old memory and the new embedding is 0.1 long.

    The memory is [1, 0] and the embedding is at angle theta from [-1, 0], with keep 0.5. The
    mix is about theta / 2 long and points almost along [0, 1]. For theta 0.19 it is 0.095
    long, below the limit, so the memory stays. For theta 0.21 it is 0.105 long, so the memory
    turns towards [0, 1].
    """
    for theta, changed in [(0.19, False), (0.21, True)]:
        subject = Tracker(botsort_with_keep(0.5), fps=30)
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0]])
        embedding = [-np.cos(theta), np.sin(theta)]
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[embedding])
        (memory,) = memory_of(subject)
        assert memory is not None
        if changed:
            assert memory[1] > 0.99
        else:
            assert np.allclose(memory, [1.0, 0.0], atol=1e-6)


def test_embeddings_changed_by_another_thread_cannot_reach_a_memory() -> None:
    """Another thread writes infinite values into an embedding while the tracker reads it.

    The writer runs without the interpreter lock, and its strided view sends every write to
    one number. Whatever the writer does, a memory must never hold a value that is not
    finite: the embeddings are copied once, and only the copy is checked and stored.
    """
    count, width = 4, 64
    subject = Tracker("deepocsort", fps=30)
    embeddings = np.ones((count, width), dtype=np.float32)
    source = np.ones(4_000_000, dtype=np.float32)
    source[::2] = np.inf
    cell = as_strided(embeddings[0, 1:], shape=source.shape, strides=(0,), writeable=True)
    boxes = np.zeros((count, 6), dtype=np.float32)
    boxes[:, 0] = np.arange(count) * 100
    boxes[:, 2] = boxes[:, 0] + 50
    boxes[:, 3] = 50
    boxes[:, 4] = 0.9
    stop = threading.Event()

    def writer() -> None:
        while not stop.is_set():
            np.copyto(cell, source)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            subject.reset()
            try:
                subject.update(boxes, embeddings=embeddings)
            except ValueError:
                continue  # refused: nothing changed
            for vector in memory_of(subject):
                assert vector is None or np.isfinite(vector).all()
    finally:
        stop.set()
        thread.join()


def test_embedding_layouts_keep_the_same_memories() -> None:
    base = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    odd = np.ndarray(base.shape, dtype=np.float32, buffer=bytearray(128), strides=(13, 5))
    odd[:] = base
    misaligned = np.ndarray(
        base.shape, dtype=np.float32, buffer=bytearray(base.nbytes + 8), offset=1
    )
    misaligned[:] = base
    reversed_rows = base[::-1].copy()[::-1]
    assert not odd.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_rows.strides[0] < 0
    frame = dets([0, 0, 10, 10, 0.9, 0], [100, 0, 110, 10, 0.9, 0])
    for form in (base, np.asfortranarray(base), reversed_rows, odd, misaligned):
        subject = Tracker("botsort", appearance=True, confirm_hits=1)
        subject._engine.update(frame, 0.0, None, form)  # type: ignore[attr-defined]
        assert [vector.tolist() for _, vector in subject._engine._memory()] == [  # type: ignore[attr-defined]
            [1.0, 0.0],
            [0.0, 1.0],
        ]


def test_zero_size_embeddings_with_odd_strides_are_accepted() -> None:
    subject = Tracker("deepocsort")
    empty_dets = np.zeros((0, 6), dtype=np.float32)
    empty_embeddings = np.ndarray((0, 4), dtype=np.float32, buffer=bytearray(16), strides=(25, 5))
    subject._engine.update(empty_dets, 0.0, None, empty_embeddings)  # type: ignore[attr-defined]
    assert subject.stats.frames == 1


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        (np.ones((2, 3)), "one row per detection, N = 1, got shape"),
        (np.ones(3), "one row per detection"),
        (np.ones((1, 0)), "between 1 and 8192 numbers per row, got 0"),
        (np.array([["a", "b"]]), "embeddings must hold numbers"),
    ],
)
def test_bad_embedding_shapes_are_named(embeddings: Any, message: str) -> None:
    subject = Tracker("botsort", fps=30, appearance=True)
    with pytest.raises(ValueError, match=message):
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=embeddings)


def test_non_finite_embeddings_are_refused_and_change_nothing() -> None:
    subject = Tracker("deepocsort", fps=30)
    with pytest.raises(ValueError, match="embeddings must hold finite numbers"):
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[np.nan, 1.0]])
    assert subject.stats.frames == 0


def test_width_is_fixed_until_reset() -> None:
    subject = Tracker("deepocsort", fps=30)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="keep the width of the first frame"):
        subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0]])
    subject.reset()
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0]])


def test_dropped_detections_take_their_embeddings_away() -> None:
    subject = Tracker("deepocsort", fps=30, invalid="drop", confirm_hits=1)
    # The second box is invalid. Its embedding is NaN, which is not checked: it is dropped.
    out = subject.update(
        dets([0, 0, 10, 10, 0.9, 0], [5, 5, 1, 1, 0.9, 0]),
        embeddings=[[1.0, 0.0], [np.nan, np.nan]],
    )
    assert len(out) == 1
    assert subject.stats.invalid_boxes == 1


def test_a_floor_decides_between_two_equal_boxes() -> None:
    """Two tracks, each with a memory; two detections at the same place.

    Track 1 has the embedding (1, 0) and track 2 (0, 1). Their boxes overlap the two
    detections equally, so boxes alone tie. The appearance floor gives the pair with the
    same embedding the value 1, against about 0.9 for the others, so each track takes the
    detection that looks like it. Without the floor the outcome is a tie.
    """
    config = presets.botsort(appearance=True, new_track_max_iou=1)
    subject = Tracker(config, fps=30)
    first = dets([0, 0, 10, 10, 0.9, 0], [0.5, 0, 10.5, 10, 0.9, 0])
    subject.update(first, embeddings=[unit(1, 0), unit(0, 1)])
    second = dets([0.2, 0, 10.2, 10, 0.9, 0], [0.2, 0, 10.2, 10, 0.9, 0])
    out = subject.update(second, embeddings=[unit(0, 1), unit(1, 0)])
    by_id = dict(zip(out.ids.tolist(), out.det_index.tolist(), strict=True))
    # Track 1 (embedding (1, 0)) takes detection 1, which has (1, 0).
    assert by_id == {1: 1, 2: 0}


def test_explain_shows_appearance_only_when_used() -> None:
    assert "appearance" not in tracky.Tracker("bytetrack", fps=30).explain()
    text = tracky.Tracker("botsort", fps=30, appearance=True).explain()
    assert "appearance" in text
    assert "AppearanceFloor(max_distance=0.25" in text


def test_saving_keeps_the_appearance_blocks(tmp_path: Path) -> None:
    config = presets.deepocsort(appearance_keep=0.8)
    for name in ("config.toml", "config.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config


def test_reid_finds_a_lost_person_by_looks_alone_in_another_place() -> None:
    subject = Tracker("tracky", fps=30, reid=True, confirm_hits=1)
    look = unit(1, 0)
    out = subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[look])
    assert list(out.ids) == [1]
    # An empty frame makes track 1 lost; the next detection is far away, with the same look.
    assert len(subject.update(dets(), embeddings=[])) == 0
    out = subject.update(dets([500, 0, 600, 100, 0.9, 0]), embeddings=[look])
    assert list(out.ids) == [1]
    assert list(out.det_index) == [0]
    assert subject.stats.tracks_started == 1


def test_reid_never_matches_missing_or_zero_vectors() -> None:
    subject = Tracker("tracky", fps=30, reid=True, confirm_hits=1)
    look = unit(1, 0)
    subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[look])
    subject.update(dets(), embeddings=[])
    # The lost track has a look; this detection has a zero row, so it starts a new track.
    out = subject.update(dets([500, 0, 600, 100, 0.9, 0]), embeddings=[[0.0, 0.0]])
    assert list(out.ids) == [2]
    # A track started without a memory (a zero row) cannot be found again by its looks.
    subject = Tracker("tracky", fps=30, reid=True, confirm_hits=1)
    subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[[0.0, 0.0]])
    subject.update(dets(), embeddings=[])
    out = subject.update(dets([500, 0, 600, 100, 0.9, 0]), embeddings=[look])
    assert list(out.ids) == [2]


def test_reid_minimum_is_strict() -> None:
    subject = Tracker("tracky", fps=30, reid=True, reid_min_similarity=0.0, confirm_hits=1)
    subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[unit(1, 0)])
    subject.update(dets(), embeddings=[])
    # Cosine 0 is not above a minimum of 0.
    out = subject.update(dets([500, 0, 600, 100, 0.9, 0]), embeddings=[unit(0, 1)])
    assert list(out.ids) == [2]


def test_appearance_can_be_multiplied_by_score() -> None:
    config = Config(
        scores=ScoreLevels(strong=0.6, weak=0.6, new_track=0.6),
        stages=[
            Match(
                dets="strong",
                tracks=("lost",),
                similarity=Appearance() * Score(),
                min_similarity=0.85,
            )
        ],
        appearance=AppearanceMemory(),
    )
    subject = Tracker(config, fps=30)
    look = unit(1, 0)
    subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[look])
    subject.update(dets(), embeddings=[])
    # Score 0.8 times cosine 1 is 0.8, not above 0.85, so a new track starts.
    out = subject.update(dets([500, 0, 600, 100, 0.8, 0]), embeddings=[look])
    assert list(out.ids) == [2]
    # With a lower minimum it does match.
    config = Config(
        scores=ScoreLevels(strong=0.6, weak=0.6, new_track=0.6),
        stages=[
            Match(
                dets="strong",
                tracks=("lost",),
                similarity=Appearance() * Score(),
                min_similarity=0.75,
            )
        ],
        appearance=AppearanceMemory(),
    )
    subject = Tracker(config, fps=30)
    subject.update(dets([0, 0, 100, 100, 0.9, 0]), embeddings=[look])
    subject.update(dets(), embeddings=[])
    out = subject.update(dets([500, 0, 600, 100, 0.8, 0]), embeddings=[look])
    assert list(out.ids) == [1]


def memory_of(subject: Tracker) -> list[np.ndarray | None]:
    """Each track's appearance memory, in row order (testing hook)."""
    return [vector for _, vector in subject._engine._memory()]  # type: ignore[attr-defined]


def test_memory_mixes_with_keep_and_a_weak_match_keeps_it() -> None:
    # e = normalized(0.9 * [0.6, 0.8] + 0.1 * [0, 1]) = normalized([0.54, 0.82]).
    subject = Tracker(botsort_with_keep(0.9), fps=30)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[3.0, 4.0]])
    subject.update(dets([0, 0, 10, 10, 0.3, 0]), embeddings=[[0.0, 1.0]])  # weak: no change
    (first,) = memory_of(subject)
    assert first is not None
    assert np.allclose(first, [0.6, 0.8], atol=1e-6)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[0.0, 1.0]])
    (after,) = memory_of(subject)
    assert after is not None
    expected = np.array([0.54, 0.82]) / np.hypot(0.54, 0.82)
    assert np.allclose(after, expected, atol=1e-6)


def test_by_score_weight_at_score_point_eight() -> None:
    # Strong 0.6, score 0.8: weight 0.95 + 0.05 * (1 - 0.5) = 0.975.
    subject = Tracker(presets.deepocsort(), fps=30)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=[[1.0, 0.0]])
    subject.update(dets([0, 0, 10, 10, 0.8, 0]), embeddings=[[0.0, 1.0]])
    (after,) = memory_of(subject)
    assert after is not None
    expected = np.array([0.975, 0.025]) / np.hypot(0.975, 0.025)
    assert np.allclose(after, expected, atol=1e-6)


def botsort_with_keep(keep: float) -> Config:
    """``botsort(appearance=True)`` with another memory weight."""
    return presets.botsort(appearance=True, appearance_keep=keep)


def test_embedding_errors_name_the_input_row_after_a_drop() -> None:
    subject = Tracker("deepocsort", fps=30, invalid="drop")
    # Row 0 has a NaN box and is dropped, so the infinite embedding of row 1 is the first one
    # the engine reads. The message must still name row 1, the row of the input.
    with pytest.raises(ValueError, match="got inf in row 1"):
        subject.update(
            dets([np.nan, 0, 10, 10, 0.9, 0], [5, 5, 20, 20, 0.9, 0]),
            embeddings=[[1.0, 0.0], [np.inf, 0.0]],
        )
    assert subject.stats.frames == 0
