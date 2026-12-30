"""Suggest score levels from sample detector scores."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Real
from typing import Literal

import numpy as np
import numpy.typing as npt

from tracky.config import ConfigError, ScoreLevels

__all__ = ["calibrate"]

Invalid = Literal["raise", "drop"]

_BINS = 100
_MIN_STRONG = 0.2
_MAX_STRONG = 0.85
_MIN_SPREAD = 1e-3
_WEAK_PERCENTILE = 15.0


def calibrate(
    sample: npt.ArrayLike | Sequence[npt.ArrayLike] | Iterable[npt.ArrayLike],
    *,
    invalid: Literal["raise", "drop"] = "raise",
) -> ScoreLevels:
    """Suggest `ScoreLevels` from an unlabeled sample of detector scores.

    The sample may be one ``[N, 6]`` detection array (column 4 is the score, as for
    `Tracker.update`), one ``[N]`` score array, or an iterable of such frames.
    Empty frames are skipped. The strong threshold is the Otsu split of the scores
    over a 100-bin histogram of 0 to 1, clamped to 0.2 through 0.85 and rounded to
    two decimals. When the scores are nearly constant or have no split, it is 80% of
    the median instead (at least 0.05, except all-zero scores give 0). The weak
    threshold is the 15th percentile of the positive scores not above strong (at
    least 0.05, and 0.1 when there are none). The new-track threshold is 0.1 above
    strong, clamped to 0.95 and to the highest sample score, and never below strong.

    Args:
        sample: a ``[N, 6]`` detection array, a ``[N]`` score array, or an iterable
            of either kind, one per frame.
        invalid: ``"raise"`` on a non-finite or out-of-range score, or ``"drop"`` to
            ignore it.

    Returns:
        ``ScoreLevels`` with ``0 <= weak <= strong <= new_track <= 1``.

    Raises:
        ConfigError: `invalid` is not ``"raise"`` or ``"drop"``.
        ValueError: a sample has a bad shape or non-numeric values, a score is
            invalid with ``invalid="raise"``, or no valid scores remain.
    """
    if invalid not in ("raise", "drop"):
        raise ConfigError(f"invalid must be 'raise' or 'drop', got {invalid!r}")

    parts = [_valid_scores(frame, invalid, number) for number, frame in enumerate(_frames(sample))]
    if not parts or all(part.size == 0 for part in parts):
        raise ValueError("sample has no valid detections to calibrate from")
    scores = np.concatenate([part for part in parts if part.size])
    return _suggest(scores)


def _frames(sample: object) -> Iterable[object]:
    if isinstance(sample, np.ndarray):
        if sample.ndim == 0:
            raise ValueError("sample must be a score array, a detection array or frames")
        if sample.ndim <= 2:
            yield sample
        else:
            yield from sample
    elif isinstance(sample, str | bytes):
        raise ValueError("sample must hold scores or detections, not text")
    elif isinstance(sample, Sequence):
        if not sample:
            return
        flat = all(isinstance(item, Real) and not isinstance(item, bool) for item in sample)
        if flat or _is_detection_table(sample):
            yield sample
        else:
            yield from sample
    elif isinstance(sample, Iterable):
        yield from sample
    else:
        raise ValueError(f"sample must hold scores or detections, got {type(sample).__name__}")


def _is_detection_table(sample: Sequence[object]) -> bool:
    return all(
        isinstance(row, Sequence)
        and not isinstance(row, str | bytes)
        and len(row) == 6
        and all(isinstance(value, Real) and not isinstance(value, bool) for value in row)
        for row in sample
    )


def _valid_scores(frame: object, invalid: str, number: int) -> npt.NDArray[np.float64]:
    array = np.asarray(frame)
    if array.ndim == 1:
        values = array
    elif array.ndim == 2:
        if array.shape[1] != 6:
            raise ValueError(f"sample[{number}] must have shape [N] or [N, 6], got {array.shape}")
        values = array[:, 4]
    else:
        raise ValueError(f"sample[{number}] must have shape [N] or [N, 6], got {array.shape}")
    if not (np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.floating)):
        raise ValueError(f"sample[{number}] must hold real numbers, got dtype {values.dtype}")
    scores: npt.NDArray[np.float64] = values.astype(np.float64, copy=False)
    valid = np.isfinite(scores) & (scores >= 0.0) & (scores <= 1.0)
    if not valid.all():
        if invalid == "raise":
            bad = int(np.flatnonzero(~valid)[0])
            score = scores[bad]
            if not np.isfinite(score):
                raise ValueError(f"sample[{number}] score {bad} must be finite, got {score}")
            raise ValueError(f"sample[{number}] score {bad} must be between 0 and 1, got {score}")
        scores = scores[valid]
    return scores


def _suggest(scores: npt.NDArray[np.float64]) -> ScoreLevels:
    low_score = float(np.min(scores))
    high_score = float(np.max(scores))
    strong = None
    if high_score - low_score > _MIN_SPREAD:
        split = _otsu_split(scores)
        if split is not None:
            strong = round(float(np.clip(split, _MIN_STRONG, _MAX_STRONG)), 2)
    if strong is None:
        if high_score == 0.0:
            strong = 0.0
        else:
            strong = round(float(np.clip(float(np.median(scores)) * 0.8, 0.05, _MAX_STRONG)), 2)

    lower = scores[(scores > 0.0) & (scores <= strong)]
    if np.any(scores < strong) and lower.size:
        weak = round(float(np.clip(float(np.percentile(lower, _WEAK_PERCENTILE)), 0.05, strong)), 2)
        weak = min(max(weak, 0.0), strong)
    else:
        weak = round(min(0.1, strong), 2)

    new_track = min(0.95, round(strong + 0.1, 2), high_score)
    new_track = round(min(max(new_track, strong), 1.0), 2)
    return ScoreLevels(strong=strong, weak=weak, new_track=new_track)


def _otsu_split(scores: npt.NDArray[np.float64]) -> float | None:
    bins = np.minimum(np.floor(scores * _BINS).astype(np.int64), _BINS - 1)
    histogram = np.bincount(bins, minlength=_BINS).astype(np.float64)
    total = float(histogram.sum())
    centres = np.arange(_BINS, dtype=np.float64)
    weight_low = np.cumsum(histogram)[:-1]
    weight_high = total - weight_low
    sum_low = np.cumsum(histogram * centres)[:-1]
    sum_total = float((histogram * centres).sum())
    possible = (weight_low > 0.0) & (weight_high > 0.0)
    if not possible.any():
        return None
    mean_low = sum_low / np.where(weight_low > 0.0, weight_low, 1.0)
    mean_high = (sum_total - sum_low) / np.where(weight_high > 0.0, weight_high, 1.0)
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    between = np.where(possible, between, -np.inf)
    best = float(np.max(between))
    tolerance = max(abs(best), 1.0) * 1e-12
    split_bins = np.flatnonzero(between >= best - tolerance)
    return float(np.mean(split_bins + 1) / _BINS)
