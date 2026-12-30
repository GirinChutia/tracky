"""What `Tracker.update` returns, and the tracker's counters."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

__all__ = ["Stats", "Track", "Tracks"]

_STATE_NAMES = ("tentative", "confirmed", "lost")

_Arrays = tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.uint8],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]


class Track(NamedTuple):
    """One track, as given by iterating `Tracks`."""

    id: int
    """From 1, never reused by the same tracker."""
    box: npt.NDArray[np.float32]
    """Filtered box ``[4]`` x1, y1, x2, y2, or ``[5]`` cx, cy, w, h, angle."""
    score: float
    """Score of the latest matched detection, 0 to 1."""
    class_id: int
    """Class of the latest matched detection."""
    det_index: int
    """Row in this frame's input, or -1 if not matched in this frame."""
    state: str
    """``"tentative"``, ``"confirmed"`` or ``"lost"``."""
    age_s: float
    """Seconds since the track started."""
    unseen_s: float
    """Seconds since the last match."""


class Tracks:
    """The tracks of one frame, in id order, as one array per field.

    It owns its arrays: later updates never change them.
    """

    __slots__ = ("_arrays",)

    def __init__(self, arrays: _Arrays) -> None:
        """Wrap the engine's arrays. Made by `Tracker.update`."""
        self._arrays = arrays

    @property
    def ids(self) -> npt.NDArray[np.int64]:
        """``[M]``. From 1, never reused by the same tracker."""
        return self._arrays[0]

    @property
    def boxes(self) -> npt.NDArray[np.float32]:
        """``[M, 4]`` x1, y1, x2, y2, or oriented ``[M, 5]`` cx, cy, w, h, angle."""
        return self._arrays[1]

    @property
    def scores(self) -> npt.NDArray[np.float32]:
        """``[M]``. Score of the latest matched detection, 0 to 1."""
        return self._arrays[2]

    @property
    def class_ids(self) -> npt.NDArray[np.int32]:
        """``[M]``. Class of the latest matched detection."""
        return self._arrays[3]

    @property
    def det_index(self) -> npt.NDArray[np.int32]:
        """``[M]``. Row in this frame's input, or -1 if not matched in this frame."""
        return self._arrays[4]

    @property
    def states(self) -> npt.NDArray[np.uint8]:
        """``[M]``. 0 tentative, 1 confirmed, 2 lost."""
        return self._arrays[5]

    @property
    def age_s(self) -> npt.NDArray[np.float32]:
        """``[M]``. Seconds since the track started."""
        return self._arrays[6]

    @property
    def unseen_s(self) -> npt.NDArray[np.float32]:
        """``[M]``. Seconds since the last match."""
        return self._arrays[7]

    def __len__(self) -> int:
        """Number of tracks."""
        return len(self._arrays[0])

    def __iter__(self) -> Iterator[Track]:
        """One `Track` per track, with plain Python values."""
        ids, boxes, scores, class_ids, det_index, states, age_s, unseen_s = self._arrays
        for row in zip(
            ids.tolist(),
            boxes,
            scores.tolist(),
            class_ids.tolist(),
            det_index.tolist(),
            states.tolist(),
            age_s.tolist(),
            unseen_s.tolist(),
            strict=True,
        ):
            track_id, box, score, class_id, index, state, age, unseen = row
            yield Track(track_id, box, score, class_id, index, _STATE_NAMES[state], age, unseen)

    def __repr__(self) -> str:
        """Show the ids."""
        return f"Tracks(ids={self.ids.tolist()})"


class Stats(NamedTuple):
    """Counts since the tracker was created. `Tracker.reset` keeps them."""

    frames: int
    """Frames processed, without skipped and rejected ones."""
    skipped_frames: int
    """Frames skipped because their time did not advance (``on_bad_time="skip"``)."""
    invalid_boxes: int
    """Invalid detections dropped (``invalid="drop"``)."""
    ignored_boxes: int
    """Detections with a score at or below the weak level."""
    tracks_started: int
    """Tracks created, confirmed or not."""
    tracks_evicted: int
    """Lost tracks removed to make room for new ones."""
    tracks_refused: int
    """New tracks not created because storage was full."""
    embedder_calls: int
    """Calls made to the embedder for selective ReID."""
    embedded_boxes: int
    """Boxes embedded by the embedder for selective ReID."""
