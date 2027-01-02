"""Searching config fields for accuracy against speed with `tracky.tune`."""

from __future__ import annotations

import dataclasses
import itertools
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import (
    Appearance,
    AppearanceMemory,
    ClassOverride,
    Config,
    ConfigError,
    ConstantVelocity,
    IoU,
    Lifecycle,
    Match,
    ScoreLevels,
    Shape,
    Tracker,
)
from tracky import eval as te
from tracky.cache import CacheWriter, SequenceCache
from tracky.tune import (
    Choice,
    FloatRange,
    IntRange,
    Trial,
    TuneResult,
    apply_overrides,
    tune,
)


def make_cache(
    *,
    objects: int = 2,
    frames: int = 24,
    gap: tuple[int, int] | None = (8, 11),
    extra_fp: bool = True,
    class_id: int = 0,
    oriented: bool = False,
) -> SequenceCache:
    writer = CacheWriter(fps=30, geometry="oriented" if oriented else "axis_aligned")
    for frame in range(frames):
        rows: list[list[float]] = []
        gt_ids: list[int] = []
        gt_boxes: list[list[float]] = []
        in_gap = gap is not None and gap[0] <= frame < gap[1]
        for index in range(objects):
            cx = 60.0 + 120.0 * index + 0.5 * frame
            cy = 80.0 + 20.0 * index
            if oriented:
                box = [cx, cy, 40.0, 24.0, 0.25]
            else:
                box = [cx - 20.0, cy - 12.0, cx + 20.0, cy + 12.0]
            gt_ids.append(index + 1)
            gt_boxes.append(box)
            if not in_gap:
                rows.append([*box, 0.8, float(class_id)])
        if extra_fp and not in_gap:
            if oriented:
                rows.append([500.0, 500.0, 30.0, 20.0, 0.0, 0.6, 0.0])
            else:
                rows.append([500.0, 500.0, 530.0, 520.0, 0.6, 0.0])
        width = 7 if oriented else 6
        box_columns = 5 if oriented else 4
        writer.append(
            np.asarray(rows, dtype=np.float32).reshape(-1, width),
            gt_ids=np.asarray(gt_ids, dtype=np.int64),
            gt_boxes=np.asarray(gt_boxes, dtype=np.float32).reshape(-1, box_columns),
        )
    return writer.build()


def base_config(*, geometry: str = "axis_aligned") -> Config:
    return Config(
        stages=[
            Match(
                dets="any",
                similarity=IoU(),
                min_similarity=0.99,
            )
        ],
        scores=ScoreLevels(
            strong=0.5,
            weak=0.1,
            new_track=0.5,
            new_track_per_tenfold=-0.1,
        ),
        lifecycle=Lifecycle(max_unseen_s=0.0),
        geometry=geometry,  # type: ignore[arg-type]
    )


def evaluate_config(config: Config, caches: Sequence[SequenceCache]) -> te.EvalResult:
    pairs = [(cache.ground_truth(), cache.replay(Tracker(config, fps=30))) for cache in caches]
    return te.evaluate_sequences(pairs, geometry=config.geometry)


def test_module_is_exported() -> None:
    assert tracky.tune is not None
    assert "tune" in tracky.__all__
    assert tracky.tune.tune is tune
    assert tracky.tune.apply_overrides is apply_overrides
    assert {"Choice", "FloatRange", "IntRange", "Trial", "TuneResult", "tune"} <= set(
        tracky.tune.__all__
    )


def test_search_space_primitives_are_frozen_and_validated() -> None:
    choice = Choice([1, 2, 3])
    assert choice.values == (1, 2, 3)
    with pytest.raises(ValueError, match="empty"):
        Choice([])
    with pytest.raises(ValueError, match="sequence"):
        Choice("abc")
    with pytest.raises(dataclasses.FrozenInstanceError):
        choice.values = (4,)  # type: ignore[misc]

    float_range = FloatRange(0.1, 1.0)
    assert float_range.low == 0.1
    assert float_range.high == 1.0
    assert not float_range.log
    assert FloatRange(0.01, 100.0, log=True).log
    with pytest.raises(TypeError):
        FloatRange(0.1, 1.0, True)  # type: ignore[misc]
    with pytest.raises(ValueError, match="below"):
        FloatRange(1.0, 1.0)
    with pytest.raises(ValueError, match="above 0"):
        FloatRange(0.0, 1.0, log=True)

    int_range = IntRange(1, 5, step=2)
    assert int_range.values() == (1, 3, 5)
    with pytest.raises(ValueError, match="above"):
        IntRange(5, 1)
    with pytest.raises(ValueError, match="at least 1"):
        IntRange(1, 5, step=0)


def test_apply_overrides_updates_any_config_field() -> None:
    base = Config(
        stages=[
            Match(
                dets="any",
                similarity=IoU(buffer=0.05),
                min_similarity=0.2,
                prefer=[Shape(weight=0.25)],
            ),
            Match(
                dets="strong",
                similarity=Appearance(),
                min_similarity=0.1,
            ),
        ],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        motion=ConstantVelocity(position_noise=0.35),
        lifecycle=Lifecycle(
            max_unseen_s=1.0,
            confirm_hits=1,
            fade_s=0.0,
            fade_to=0.5,
            new_track_max_iou=1.0,
        ),
        appearance=AppearanceMemory(keep=0.9, refresh_s=1.0),
        per_class={2: ClassOverride(max_unseen_s=0.5)},
    )
    params: dict[str, Any] = {
        "scores.strong": 0.65,
        "scores.weak": 0.2,
        "scores.new_track": 0.8,
        "lifecycle.max_unseen_s": 2.0,
        "lifecycle.confirm_hits": 2,
        "lifecycle.fade_s": 1.5,
        "lifecycle.fade_to": 0.25,
        "lifecycle.new_track_max_iou": 0.5,
        "stages[0].min_similarity": 0.3,
        "stages[0].similarity[0].buffer": 0.2,
        "stages[0].prefer[0].weight": 0.4,
        "motion.position_noise": 0.5,
        "appearance.keep": 0.8,
        "appearance.refresh_s": 2.0,
        "per_class.2.max_unseen_s": 0.75,
    }
    updated = apply_overrides(base, params)
    assert isinstance(updated, Config)
    assert updated.scores.strong == 0.65
    assert updated.scores.weak == 0.2
    assert updated.scores.new_track == 0.8
    assert updated.lifecycle.max_unseen_s == 2.0
    assert updated.lifecycle.confirm_hits == 2
    assert updated.lifecycle.fade_s == 1.5
    assert updated.lifecycle.fade_to == 0.25
    assert updated.lifecycle.new_track_max_iou == 0.5
    assert updated.stages[0].min_similarity == 0.3
    assert updated.stages[0].similarity.buffer == 0.2  # type: ignore[union-attr]
    assert updated.stages[0].prefer[0].weight == 0.4  # type: ignore[union-attr]
    assert isinstance(updated.motion, ConstantVelocity)
    assert updated.motion.position_noise == 0.5
    assert updated.appearance.keep == 0.8
    assert updated.appearance.refresh_s == 2.0
    assert updated.per_class == ((2, ClassOverride(max_unseen_s=0.75)),)

    dotted = apply_overrides(base, {"per_class.2.max_unseen_s": 0.75})
    bracket = apply_overrides(base, {"per_class[2].max_unseen_s": 0.75})
    assert bracket == dotted
    assert updated == Config.from_dict(updated.to_dict())


def test_apply_overrides_creates_a_new_per_class_entry() -> None:
    base = Config(
        stages=[Match()],
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
    )
    dotted = apply_overrides(base, {"per_class.2.max_unseen_s": 0.5})
    bracketed = apply_overrides(base, {"per_class[2].max_unseen_s": 0.5})
    assert dotted == bracketed
    assert dotted.per_class == ((2, ClassOverride(max_unseen_s=0.5)),)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "scores",
        "scores.unknown",
        "stages[9].min_similarity",
        "stages[0].similarity[99].buffer",
        "stages[0].nope",
        "scores[0]",
        "stages[0",
        "stages[0].",
        "per_class.2.unknown",
    ],
)
def test_apply_overrides_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ConfigError):
        apply_overrides(base_config(), {path: 0.5})


def test_apply_overrides_rejects_invalid_combinations() -> None:
    base = base_config()
    with pytest.raises(ConfigError, match="weak must not be above"):
        apply_overrides(base, {"scores.weak": 0.9})


def test_grid_search_finds_higher_hota_and_saves_ordinary_config(tmp_path: Path) -> None:
    cache = make_cache()
    base = base_config()
    base_hota = evaluate_config(base, [cache]).hota
    space: dict[str, Any] = {
        "scores.strong": [0.5, 0.7, 0.9],
        "lifecycle.max_unseen_s": [0.0, 0.5],
        "stages[0].min_similarity": [0.1, 0.3, 0.99],
    }

    result = tune(base, cache, space)

    assert isinstance(result, TuneResult)
    assert isinstance(result.best, Trial)
    assert result.metric == "hota"
    assert result.config is result.best.config
    assert isinstance(result.config, Config)
    assert result.best.objective == result.best.metrics.hota
    assert result.best.objective > base_hota

    expected_params = [
        dict(zip(space.keys(), combination, strict=True))
        for combination in itertools.product(*space.values())
    ]
    assert [trial.params for trial in result.trials] == expected_params

    for trial in result.trials:
        assert trial.ms_per_frame >= 0.0
        assert trial.objective == trial.metrics.hota
        assert trial.config == Config.from_dict(trial.config.to_dict())

    for suffix in (".toml", ".json"):
        path = tmp_path / f"best{suffix}"
        result.save(path)
        loaded = Config.load(path)
        assert loaded == result.config
        before = cache.replay(Tracker(result.config, fps=30))
        after = cache.replay(Tracker(loaded, fps=30))
        for left, right in zip(before, after, strict=True):
            assert np.array_equal(left.ids, right.ids)
            assert np.array_equal(left.boxes, right.boxes)
        assert te.evaluate(cache.ground_truth(), after) == te.evaluate(cache.ground_truth(), before)


def test_random_search_is_deterministic_with_seed() -> None:
    cache = make_cache()
    base = base_config()
    space: dict[str, Any] = {
        "scores.strong": FloatRange(0.55, 0.85),
        "lifecycle.max_unseen_s": FloatRange(0.01, 2.0, log=True),
        "lifecycle.confirm_hits": IntRange(1, 3),
        "stages[0].min_similarity": Choice([0.1, 0.3]),
    }

    first = tune(base, cache, space, trials=8, seed=42)
    second = tune(base, cache, space, trials=8, seed=42)

    assert len(first.trials) == 8
    assert [trial.params for trial in first.trials] == [trial.params for trial in second.trials]
    assert [trial.config for trial in first.trials] == [trial.config for trial in second.trials]
    assert [trial.metrics for trial in first.trials] == [trial.metrics for trial in second.trials]
    assert [trial.objective for trial in first.trials] == [
        trial.objective for trial in second.trials
    ]
    for trial in first.trials:
        assert 0.55 <= trial.params["scores.strong"] <= 0.85
        assert 0.01 <= trial.params["lifecycle.max_unseen_s"] <= 2.0
        assert trial.params["lifecycle.confirm_hits"] in (1, 2, 3)
        assert trial.params["stages[0].min_similarity"] in (0.1, 0.3)

    log_values = [trial.params["lifecycle.max_unseen_s"] for trial in first.trials]
    assert max(log_values) / min(log_values) > 5.0


def test_tuning_uses_cache_image_size() -> None:
    writer = CacheWriter(fps=30, image_size=(640, 480))
    writer.append(
        [[0, 0, 10, 10, 0.9, 0]],
        gt_ids=[1],
        gt_boxes=[[0, 0, 10, 10]],
    )
    cache = writer.build()
    assert len(cache.replay(Tracker("sfsort", fps=30, image_size=cache.image_size))) == 1
    result = tune("sfsort", cache, {"scores.strong": [0.5]})
    assert result.best.params == {"scores.strong": 0.5}


def test_int_range_sampling_does_not_materialise_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(self: IntRange) -> tuple[int, ...]:
        raise AssertionError("IntRange.values must not be called for random sampling")

    monkeypatch.setattr(IntRange, "values", fail)
    cache = make_cache(frames=4, gap=None, extra_fp=False)
    result = tune(
        base_config(),
        cache,
        {"lifecycle.confirm_hits": IntRange(1, 3)},
        trials=4,
        seed=42,
    )
    rng = np.random.default_rng(42)
    expected = [1 + int(rng.integers(0, 3)) for _ in range(4)]
    assert [trial.params["lifecycle.confirm_hits"] for trial in result.trials] == expected


def test_per_class_tuning_by_dotted_path() -> None:
    cache = make_cache(class_id=2)
    base = Config(
        stages=[Match(dets="any", similarity=IoU(), min_similarity=0.1)],
        scores=ScoreLevels(strong=0.7, weak=0.1, new_track=0.7),
        lifecycle=Lifecycle(max_unseen_s=0.5),
        per_class={2: ClassOverride(max_unseen_s=0.0)},
    )

    result = tune(base, cache, {"per_class[2].max_unseen_s": [0.0, 0.5]})

    assert result.best.params == {"per_class[2].max_unseen_s": 0.5}
    assert result.config.per_class == ((2, ClassOverride(max_unseen_s=0.5)),)
    assert result.best.objective > min(trial.objective for trial in result.trials)
    dotted = apply_overrides(base, {"per_class.2.max_unseen_s": 0.5})
    bracketed = apply_overrides(base, {"per_class[2].max_unseen_s": 0.5})
    assert dotted == bracketed == result.config


def test_multi_sequence_tuning_combines_results() -> None:
    first = make_cache(objects=2, frames=24)
    second = make_cache(objects=1, frames=16, gap=None, extra_fp=False)
    base = base_config()
    base_hota = evaluate_config(base, [first, second]).hota

    result = tune(
        base,
        [first, second],
        {
            "scores.strong": [0.5, 0.7],
            "stages[0].min_similarity": [0.1, 0.3],
        },
    )

    assert len(result.trials) == 4
    assert result.best.objective > base_hota
    expected = evaluate_config(result.best.config, [first, second])
    assert result.best.metrics == expected
    assert result.best.objective == expected.hota
    assert result.best.metrics.gt_dets == sum(
        int(ids.shape[0]) for ids, _ in first.ground_truth()
    ) + sum(int(ids.shape[0]) for ids, _ in second.ground_truth())


def test_oriented_geometry_tuning() -> None:
    cache = make_cache(oriented=True)
    base = base_config(geometry="oriented")
    base_hota = evaluate_config(base, [cache]).hota

    result = tune(base, cache, {"stages[0].min_similarity": [0.1, 0.99]})

    assert result.config.geometry == "oriented"
    assert result.best.objective > base_hota
    assert result.best.metrics == evaluate_config(result.best.config, [cache])


@pytest.mark.parametrize("metric", ["mota", "idf1"])
def test_metric_selection(metric: str) -> None:
    cache = make_cache()
    base = base_config()
    result = tune(
        base,
        cache,
        {
            "scores.strong": [0.5, 0.7],
            "stages[0].min_similarity": [0.1, 0.99],
        },
        metric=metric,  # type: ignore[arg-type]
    )

    assert result.metric == metric
    assert result.best.objective == getattr(result.best.metrics, metric)
    assert result.best.objective == max(getattr(trial.metrics, metric) for trial in result.trials)


def test_pareto_frontier_is_non_dominated_and_sorted() -> None:
    cache = make_cache()
    result = tune(
        base_config(),
        cache,
        {
            "scores.strong": [0.5, 0.7, 0.9],
            "lifecycle.max_unseen_s": [0.0, 0.5],
            "stages[0].min_similarity": [0.1, 0.3, 0.99],
        },
    )

    expected = [
        trial
        for trial in result.trials
        if not any(
            (other.objective > trial.objective and other.ms_per_frame <= trial.ms_per_frame)
            or (other.objective >= trial.objective and other.ms_per_frame < trial.ms_per_frame)
            for other in result.trials
            if other is not trial
        )
    ]
    assert {id(trial) for trial in result.pareto} == {id(trial) for trial in expected}
    assert [trial.ms_per_frame for trial in result.pareto] == sorted(
        trial.ms_per_frame for trial in result.pareto
    )
    assert result.pareto


def test_max_ms_per_frame_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = make_cache(frames=4, gap=None, extra_fp=False)
    space = {"stages[0].min_similarity": [0.1, 0.99]}

    unlimited = tune(base_config(), cache, space, max_ms_per_frame=1e9)
    assert all(trial.ms_per_frame <= 1e9 for trial in unlimited.trials)
    assert unlimited.best.objective == max(trial.objective for trial in unlimited.trials)

    with pytest.raises(ValueError, match="max_ms_per_frame"):
        tune(base_config(), cache, space, max_ms_per_frame=0.0)

    times = iter([0.0, 0.004, 0.004, 0.006])
    fake_time = types.SimpleNamespace(perf_counter=lambda: next(times))
    monkeypatch.setattr(tracky.tune, "time", fake_time)
    filtered = tune(base_config(), cache, space, max_ms_per_frame=0.75)
    assert len(filtered.trials) == 2
    assert filtered.best.params == {"stages[0].min_similarity": 0.99}
    assert filtered.best.ms_per_frame <= 0.75
    assert unlimited.best.params == {"stages[0].min_similarity": 0.1}


def test_invalid_combinations_are_skipped() -> None:
    cache = make_cache()
    base = base_config()
    result = tune(base, cache, {"scores.weak": [0.1, 0.9], "scores.strong": [0.5]})
    assert len(result.trials) == 1
    assert result.trials[0].params == {"scores.weak": 0.1, "scores.strong": 0.5}
    with pytest.raises(ValueError, match="no valid trials"):
        tune(base, cache, {"scores.weak": [0.9], "scores.strong": [0.5]})


def test_validation_errors() -> None:
    cache = make_cache()
    base = base_config()

    with pytest.raises(ValueError, match="space"):
        tune(base, cache, {})
    with pytest.raises(ValueError, match="unknown field"):
        tune(base, cache, {"scores.unknown": [0.5]})
    with pytest.raises(ValueError, match="trials"):
        tune(base, cache, {"scores.strong": FloatRange(0.5, 0.7)})
    with pytest.raises(ValueError, match="metric"):
        tune(base, cache, {"scores.strong": [0.5]}, metric="accuracy")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fps"):
        tune(base, cache, {"scores.strong": [0.5]}, fps=0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        tune(base, cache, {"scores.strong": [0.5]}, iou_threshold=2.0)
    with pytest.raises(ValueError, match="trials"):
        tune(base, cache, {"scores.strong": [0.5]}, trials=0)
    with pytest.raises(ConfigError, match="invalid"):
        tune(base, cache, {"scores.strong": [0.5]}, invalid="nope")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="on_bad_time"):
        tune(base, cache, {"scores.strong": [0.5]}, on_bad_time="nope")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="unknown preset"):
        tune("not_a_preset", cache, {"scores.strong": [0.5]})
    with pytest.raises(ConfigError, match="unknown option"):
        tune("bytetrack", cache, {"scores.strong": [0.5]}, no_such_option=1)
    with pytest.raises(ConfigError, match="needs a preset name"):
        tune(base, cache, {"scores.strong": [0.5]}, no_such_option=1)
    with pytest.raises(ValueError, match="at least one"):
        tune(base, [], {"scores.strong": [0.5]})

    no_gt_writer = CacheWriter(fps=30)
    no_gt_writer.append(np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32))
    with pytest.raises(ValueError, match="ground truth"):
        tune(base, no_gt_writer.build(), {"scores.strong": [0.5]})

    no_time_writer = CacheWriter()
    no_time_writer.append(
        np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32),
        gt_ids=np.array([1], dtype=np.int64),
        gt_boxes=np.array([[0, 0, 10, 10]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="timestamps"):
        tune(base, no_time_writer.build(), {"scores.strong": [0.5]})


def test_preset_base_and_preset_options() -> None:
    cache = make_cache()
    result = tune(
        "bytetrack",
        cache,
        {"lifecycle.confirm_hits": [1, 2]},
        min_iou=0.25,
    )
    assert len(result.trials) == 2
    assert result.config.lifecycle.confirm_hits in (1, 2)
    assert result.config.stages[0].min_similarity == 0.25


@pytest.mark.parametrize("budget", [None, 1e9])
def test_ties_go_to_the_first_trial_not_the_fastest(
    budget: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = make_cache(frames=4, gap=None, extra_fp=False)
    # The second trial is faster, and both score the same.
    times = iter([0.0, 0.006, 0.006, 0.008])
    fake_time = types.SimpleNamespace(perf_counter=lambda: next(times))
    monkeypatch.setattr(tracky.tune, "time", fake_time)
    space = {"lifecycle.max_unseen_s": [0.5, 1.0]}
    result = tune(base_config(), cache, space, max_ms_per_frame=budget)
    first, second = result.trials
    assert first.objective == second.objective
    assert second.ms_per_frame < first.ms_per_frame
    assert result.best is first
