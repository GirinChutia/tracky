"""Camera motion: checks and converts input, and runs the native estimator."""

import operator

import numpy as np
import numpy.typing as npt

from tracky import _core
from tracky._boxes import checked_boxes

__all__ = ["CameraMotion"]

_MIN_SIZE = 64
_MAX_SIZE = 4096


class CameraMotion:
    """Measures how the camera moved between consecutive images.

    Use it when the camera moves, so that the tracks can move with the background
    before they are predicted. A fixed camera gives very nearly the identity, at little cost. The
    tracker then needs no change.

    Call `update` once per frame. It returns the ``[2, 3]`` matrix that maps pixel
    coordinates of the previous frame to this one. The first frame, and the first
    after `reset`, give the identity. Pass the boxes of objects that may move on their
    own, so that no corners are taken on them. The usual loop::

        camera = CameraMotion()
        tracker = Tracker("botsort", fps=30)
        for frame in video:  # [height, width, 3] or [height, width], uint8
            dets = detect(frame)
            tracks = tracker.update(dets, camera=camera.update(frame, boxes=dets[:, :4]))

    Args:
        size: the longer side, in pixels, that images are shrunk to at most, from 64
            to 4096. The default shrinks 1080p by 3. A smaller size is faster. A larger
            one keeps more levels: at 1920 a 1080p frame is not shrunk and has six
            levels, the coarsest at 1/32 of the frame, which follows shifts of 200 pixels.

    Raises:
        ValueError: `size` is not a whole number in range.
    """

    def __init__(self, *, size: int = 640) -> None:
        """Create an estimator for one video."""
        try:
            value = operator.index(size)
        except TypeError:
            raise ValueError(f"size must be a whole number, got {size!r}") from None
        if not _MIN_SIZE <= value <= _MAX_SIZE:
            raise ValueError(f"size must be from {_MIN_SIZE} to {_MAX_SIZE}, got {size!r}")
        self._native = _core._CameraMotion(value)
        self._ok = False

    @property
    def ok(self) -> bool:
        """Whether the latest `update` measured a motion. False means the identity."""
        return self._ok

    def update(
        self, image: npt.ArrayLike, boxes: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.float64]:
        """Take the next image and return the motion from the previous one.

        Args:
            image: ``[height, width]`` or ``[height, width, 3]`` of ``uint8``. Any
                layout is fine: a copy is made if it is not contiguous.
            boxes: ``[N, 4]``, instead of none: ``x1, y1, x2, y2`` in pixels of the
                image, of objects that may move on their own. ``x2 >= x1`` and
                ``y2 >= y1``, so give corners, not ``x, y, w, h``. Boxes may reach past
                the image. Any number type.

        Returns:
            ``[2, 3]`` float64: ``[[a, b, tx], [c, d, ty]]``, mapping pixels of the
            previous image to this one. The identity if `ok` is False.

        Raises:
            ValueError: an image or boxes that are not allowed (a box with ``x2 < x1`` or
            ``y2 < y1`` names the first such row), a different image shape
                than the first one (call `reset` for a new video), or an image too small
                after shrinking. Nothing changes then.
            RuntimeError: another thread is inside this estimator.
        """
        matrix, ok = self._native.update(_image(image), checked_boxes(boxes))
        self._ok = ok
        return matrix

    def reset(self) -> None:
        """Forget the previous image and the shape, for a new video."""
        self._native.reset()
        self._ok = False


def _image(value: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    array = np.asarray(value)
    if array.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got dtype {array.dtype}")
    if array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 3):
        return np.ascontiguousarray(array)
    raise ValueError(
        f"image must have shape [height, width] or [height, width, 3], got {array.shape}"
    )
