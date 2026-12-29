"""Appearance crops and embeddings: cut boxes out of images and turn them into vectors.

``crops`` makes the images, and ``OnnxEmbedder`` turns them into ``[N, D]`` embeddings
with a model the user supplies. Tracking without appearance needs neither.
"""

import importlib
import operator
import os
import warnings
from collections.abc import Sequence
from types import ModuleType
from typing import Any, Protocol, SupportsIndex

import numpy as np
import numpy.typing as npt

from tracky import _core
from tracky._boxes import checked_boxes

__all__ = ["OnnxEmbedder", "crops"]

_MAX_SIZE = 4096
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def crops(
    image: npt.ArrayLike, boxes: npt.ArrayLike, size: tuple[int, int] = (256, 128)
) -> npt.NDArray[np.uint8]:
    """Cut the boxes out of an image and resize each one to ``size``.

    Each output pixel is a weighted mean of the input pixels around its centre. When
    shrinking, the weights cover the area the output pixel stands for. When enlarging,
    they are bilinear. Pixels past the edge of the image repeat the edge pixel.

    A box is clipped to the image first, so a box that sticks out is stretched from its
    visible part. A box with no pixel inside gives a black crop.

    Args:
        image: ``[height, width, 3]`` of ``uint8`` in RGB order. Any layout is fine: a copy
            is made if it is not contiguous.
        boxes: ``[N, 4]``: ``x1, y1, x2, y2`` in pixels of the image, with ``x2 >= x1`` and
            ``y2 >= y1``. Pixel ``i`` covers ``[i, i + 1)``, so a box one pixel wide has
            ``x2 - x1 == 1``. Any number type. ``[0, 4]`` gives no crops.
        size: ``(height, width)`` of each crop, from 1 to 4096. The default, 256 by 128,
            is common for people.

    Returns:
        ``[N, height, width, 3]`` of ``uint8``, one crop per box, in the same order.

    Raises:
        ValueError: an image that is not ``uint8`` with three channels, or is empty; boxes
            that are not ``[N, 4]`` numbers, that are not finite, or that have ``x2 < x1``
            or ``y2 < y1`` (the first such row is named); or a ``size`` that is not two
            whole numbers in range.

    Example::

        from tracky import reid

        pixels = reid.crops(frame, dets[:, :4])  # [N, 256, 128, 3]
    """
    height, width = _size(size)
    pixels = _image(image)
    _no_none(boxes)
    coordinates = checked_boxes(boxes)
    return _core._crops(pixels, coordinates, height, width)


class OnnxEmbedder:
    """Turns crops of a frame into embeddings with an ONNX model.

    The model takes ``[N, 3, height, width]`` float32 in RGB order, scaled to 0 to 1 and
    then normalised with ``mean`` and ``std``, and gives ``[N, D]``. Any model of that
    shape works, and tracky ships no weights: see ``docs/reid.md`` for what to look for.
    The output is not scaled, because the tracker normalises the rows.

    Needs the ``onnxruntime`` package: ``pip install tracky[onnx]``. Nothing else in tracky
    loads it.

    Args:
        model: a path to an ``.onnx`` file, or its bytes.
        size: ``(height, width)`` of the crops. It must match the model's input if the
            model fixes it.
        mean: the mean of each RGB channel, on a 0 to 1 scale. Default: ImageNet.
        std: the standard deviation of each RGB channel, on a 0 to 1 scale, above zero.
            Default: ImageNet.
        bgr: ``True`` if the frames are BGR, as from OpenCV, so that they are flipped to RGB.
        batch: the most crops per run. A model that fixes its batch size always gets that
            size, with the last run padded, and this value is then not used.
        providers: the onnxruntime execution providers, passed on to ``InferenceSession``.
            ``None`` uses onnxruntime's default.

    Raises:
        ImportError: onnxruntime is not installed.
        ValueError: the model does not take one ``[N, 3, height, width]`` float32 input and
            give one ``[N, D]`` float32 output, its fixed size differs from ``size``, or an
            argument is not allowed.
    """

    def __init__(
        self,
        model: str | os.PathLike[str] | bytes,
        *,
        size: tuple[int, int] = (256, 128),
        mean: tuple[float, float, float] = _IMAGENET_MEAN,
        std: tuple[float, float, float] = _IMAGENET_STD,
        bgr: bool = False,
        batch: int = 32,
        providers: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        """Load the model and check its input and output."""
        self._size = _size(size)
        self._mean = _channels(mean, "mean")
        self._std = _channels(std, "std")
        if (self._std <= 0).any():
            raise ValueError(f"std must be above zero, got {std!r}")
        self._bgr = _flag(bgr, "bgr")
        self._batch = _whole(batch, "batch", 1, 65536)
        ort = _onnxruntime()
        path: str | bytes = os.fspath(model) if isinstance(model, os.PathLike) else model
        if isinstance(providers, str):
            raise ValueError(
                'providers must be a list of names, such as ["CPUExecutionProvider"], '
                f"not the string {providers!r}"
            )
        # onnxruntime warns about a provider it does not have, and then drops it. The warning
        # is held back here, so that the error below says which providers are missing.
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            session: Any = ort.InferenceSession(path, providers=providers)
        if providers is not None:
            _check_providers(session, providers, ort)
        for warning in raised:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
        # A failing run raises, rather than quietly moving the work to the CPU.
        session.disable_fallback()
        self._session: Any = session
        self._input_name, self._fixed_batch, self._dimension = self._check_model()

    @property
    def dimension(self) -> int | None:
        """``D``, the length of each embedding. None until a model that leaves it open has run."""
        return self._dimension

    def __call__(self, image: npt.ArrayLike, boxes: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Embed the crops of the boxes of one image.

        Args:
            image: as for ``crops``.
            boxes: as for ``crops``.

        Returns:
            ``[N, D]`` float32, one row per box, in the same order.

        Raises:
            ValueError: the image or boxes are not allowed (see ``crops``), or the model
                gives something other than ``[N, D]`` finite numbers.
        """
        pixels = crops(image, boxes, self._size)
        if self._dimension is None:
            self._dimension = self._probe()
        dimension = self._dimension
        count = len(pixels)
        result = np.empty((count, dimension), dtype=np.float32)
        step = self._fixed_batch or self._batch
        for start in range(0, count, step):
            chunk = pixels[start : start + step]
            rows = step if self._fixed_batch else len(chunk)
            output = self._run(self._tensor(chunk, rows), len(chunk))
            result[start : start + len(chunk)] = output
        return result

    def _tensor(self, chunk: npt.NDArray[np.uint8], rows: int) -> npt.NDArray[np.float32]:
        """The crops as ``[rows, 3, height, width]``, with zero rows after the last one."""
        scaled = chunk.astype(np.float32) / np.float32(255)
        if self._bgr:
            scaled = scaled[..., ::-1]
        normal = (scaled - self._mean) / self._std
        tensor = np.zeros((rows, 3, *self._size), dtype=np.float32)
        tensor[: len(chunk)] = normal.transpose(0, 3, 1, 2)
        return tensor

    def _run(self, tensor: npt.NDArray[np.float32], used: int) -> npt.NDArray[np.float32]:
        """Run the session, and check that the output is ``[rows, D]`` and finite."""
        output = self._session.run(None, {self._input_name: tensor})[0]
        dimension = self._dimension
        if output.shape != (len(tensor), dimension):
            raise ValueError(
                f"the model gave output of shape {output.shape}, expected "
                f"({len(tensor)}, {dimension})"
            )
        values = np.asarray(output[:used], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("the model gave values that are not finite")
        return values

    def _probe(self) -> int:
        """Find ``D`` with one run on a blank crop, for a model that leaves it open."""
        blank = np.zeros((1, *self._size, 3), dtype=np.uint8)
        output = self._session.run(
            None, {self._input_name: self._tensor(blank, self._fixed_batch or 1)}
        )[0]
        if output.ndim != 2 or output.shape[1] < 1:
            raise ValueError(f"the model gave output of shape {output.shape}, expected [N, D]")
        return int(output.shape[1])

    def _check_model(self) -> tuple[str, int | None, int | None]:
        """Check the session's input and output; return the input name, fixed batch and D."""
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                "the model must have one input and one output, got "
                f"{len(inputs)} and {len(outputs)}"
            )
        model_input, model_output = inputs[0], outputs[0]
        if model_input.type != "tensor(float)":
            raise ValueError(f"the model input must be float32, got {model_input.type}")
        if model_output.type != "tensor(float)":
            raise ValueError(f"the model output must be float32, got {model_output.type}")
        shape = list(model_input.shape)
        if len(shape) != 4:
            raise ValueError(f"the model input must be [N, 3, height, width], got {shape}")
        if isinstance(shape[1], int) and shape[1] != 3:
            raise ValueError(f"the model input must have 3 channels, got {shape[1]}")
        for axis, name, value in ((2, "height", self._size[0]), (3, "width", self._size[1])):
            fixed = shape[axis]
            if isinstance(fixed, int) and fixed != value:
                raise ValueError(
                    f"the model takes crops with {name} {fixed}, but size is {self._size}; "
                    "pass a size that matches the model"
                )
        out_shape = list(model_output.shape)
        if len(out_shape) != 2:
            raise ValueError(f"the model output must be [N, D], got {out_shape}")
        fixed_batch = shape[0] if isinstance(shape[0], int) else None
        dimension = out_shape[1] if isinstance(out_shape[1], int) else None
        return model_input.name, fixed_batch, dimension


def _onnxruntime() -> ModuleType:
    """The onnxruntime module. It is imported only when an embedder is made."""
    try:
        return importlib.import_module("onnxruntime")
    except ImportError as error:
        raise ImportError(
            "OnnxEmbedder needs the onnxruntime package. Install it with: pip install tracky[onnx]"
        ) from error


class _Session(Protocol):
    """The part of an onnxruntime session that the embedder uses to check providers."""

    def get_providers(self) -> Sequence[str]: ...


def _no_none(value: object) -> None:
    """Refuse None where boxes are needed: only the camera reads None as no boxes."""
    if value is None:
        raise ValueError("boxes must be given; for no boxes, pass an empty array of shape [0, 4]")


def _flag(value: object, name: str) -> bool:
    """Check a flag is a ``bool``."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return value


def _check_providers(session: _Session, providers: Sequence[object], ort: ModuleType) -> None:
    """Raise if a requested provider, by name or in a (name, options) pair, is not in use."""
    names: list[str] = []
    for entry in providers:
        if isinstance(entry, str):
            names.append(entry)
        elif isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            names.append(entry[0])
        else:
            raise ValueError(
                f"each provider must be a name or a (name, options) pair, got {entry!r}"
            )
    in_use = list(session.get_providers())
    missing = [name for name in names if name not in in_use]
    if missing:
        raise ValueError(
            f"providers {missing} are not in use; the session has {in_use}. onnxruntime "
            f"reports {list(ort.get_available_providers())} as available"
        )


def _whole_number(value: object) -> int | None:
    """The value as an ``int`` if it is a whole number, else None."""
    if isinstance(value, SupportsIndex):
        return operator.index(value)
    return None


def _size(value: object) -> tuple[int, int]:
    """Check ``size``: two whole numbers from 1 to 4096, as ``(height, width)``."""
    parts = list(value) if isinstance(value, (tuple, list)) else []
    numbers = [_whole_number(part) for part in parts]
    if len(numbers) != 2 or numbers[0] is None or numbers[1] is None:
        raise ValueError(f"size must be (height, width), two whole numbers, got {value!r}")
    height, width = numbers[0], numbers[1]
    if not (1 <= height <= _MAX_SIZE and 1 <= width <= _MAX_SIZE):
        raise ValueError(f"size must be from 1 to {_MAX_SIZE} on each side, got {value!r}")
    return height, width


def _whole(value: object, name: str, low: int, high: int) -> int:
    """Check a whole number from ``low`` to ``high``."""
    number = _whole_number(value)
    if number is None or not low <= number <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}, got {value!r}")
    return number


def _channels(value: object, name: str) -> npt.NDArray[np.float32]:
    """Check three finite numbers, one for each RGB channel."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}") from None
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    return array.astype(np.float32)


def _image(value: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Check an RGB image of ``uint8``, and make it contiguous."""
    array = np.asarray(value)
    if array.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got dtype {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"image must have shape [height, width, 3], got {array.shape}")
    if 0 in array.shape:
        raise ValueError(f"image must hold pixels, got shape {array.shape}")
    return np.ascontiguousarray(array)
