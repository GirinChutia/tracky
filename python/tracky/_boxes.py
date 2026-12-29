"""The checks on boxes that ``CameraMotion`` and ``reid.crops`` share.

Boxes are ``[N, 4]`` of ``x1, y1, x2, y2``. Checks and messages are the same wherever they are used.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["checked_boxes"]

_BOX_KINDS = "fiu"


def checked_boxes(value: npt.ArrayLike | None) -> npt.NDArray[np.float64]:
    """The boxes as ``[N, 4]`` float64, checked. None gives no boxes."""
    if value is None:
        return np.zeros((0, 4), dtype=np.float64)
    array: Any = np.asarray(value)
    if array.dtype.kind not in _BOX_KINDS:
        raise ValueError(f"boxes must hold numbers, got dtype {array.dtype}")
    if array.shape == (0,):
        array = array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"boxes must have shape [N, 4], got {array.shape}")
    boxes = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(boxes).all():
        raise ValueError("boxes must be finite: x1, y1, x2, y2 with no NaN or infinity")
    reversed_box = (boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])
    if reversed_box.any():
        row = int(np.argmax(reversed_box))
        raise ValueError(
            f"boxes[{row}] has x2 < x1 or y2 < y1: {boxes[row].tolist()}. Give x1, y1, x2, y2, "
            "the top left and bottom right corners, not x, y, w, h"
        )
    return boxes
