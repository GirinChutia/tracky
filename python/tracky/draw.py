"""Draw tracks on frames with skia-python: boxes, labels and trails."""

# ruff: noqa: ANN401

from __future__ import annotations

import math
import platform
from collections import deque
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from tracky.tracks import Tracks

__all__ = ["Drawer"]

_PALETTE = (
    (45, 212, 191),
    (251, 146, 60),
    (96, 165, 250),
    (244, 114, 182),
    (250, 204, 21),
    (167, 139, 250),
    (74, 222, 128),
    (248, 113, 113),
    (34, 211, 238),
    (232, 121, 249),
)
_FAMILIES = ("Arial", "Helvetica Neue", "Liberation Sans", "Noto Sans", "DejaVu Sans")
_FADE_S = 0.5
_TRAIL_STEP = 4.0
_MIN_TRAIL_POINTS = 4
_MAX_TRAIL_SEGMENTS = 24
_DEFAULT_TRAIL_S = 2.4
_MISSING_SKIA = (
    'tracky.draw needs the skia-python package. Install it with: pip install "tracky[video]"'
)


def _skia() -> Any:
    """Import skia when a drawer is made, with a useful message if it fails."""
    try:
        import skia  # noqa: PLC0415 (only needed when a drawer is made)
    except ModuleNotFoundError as error:
        if error.name == "skia":
            raise ImportError(_MISSING_SKIA) from error
        raise ImportError(_load_error()) from error
    except (ImportError, OSError) as error:
        raise ImportError(_load_error()) from error
    return skia


def _load_error() -> str:
    if platform.system() == "Linux":
        return (
            "skia-python was found but failed to load. On Linux it needs the system packages "
            "libegl1, libgl1 and libfontconfig1."
        )
    return "skia-python was found but failed to load."


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return value


def _number(name: str, value: object, low: float, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or not low <= number <= high:
        if not math.isfinite(high):
            raise ValueError(f"{name} must be {low:g} or more, got {value!r}")
        raise ValueError(f"{name} must be between {low:g} and {high:g}, got {value!r}")
    return number


def _names(value: object) -> dict[int, str] | tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        result: dict[int, str] = {}
        for key, name in value.items():
            if isinstance(key, bool) or not isinstance(key, Integral):
                raise ValueError(f"names keys must be whole numbers, got {key!r}")
            if key < 0:
                raise ValueError(f"names keys must be zero or more, got {key!r}")
            if not isinstance(name, str):
                raise ValueError(f"names values must be strings, got {name!r}")
            result[int(key)] = name
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        names: list[str] = []
        for name in value:
            if not isinstance(name, str):
                raise ValueError(f"names values must be strings, got {name!r}")
            names.append(name)
        return tuple(names)
    raise ValueError(
        f"names must be a mapping or sequence from class id to name, or None, got {value!r}"
    )


def _image(value: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    array = np.asarray(value)
    if array.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got dtype {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"image must have shape [height, width, 3], got {array.shape}")
    if 0 in array.shape:
        raise ValueError(f"image must hold pixels, got shape {array.shape}")
    return array


def _trail_indices(count: int) -> list[int]:
    """At most 25 evenly spaced point indices, keeping both ends."""
    if count <= _MAX_TRAIL_SEGMENTS + 1:
        return list(range(count))
    return [
        round(index * (count - 1) / _MAX_TRAIL_SEGMENTS) for index in range(_MAX_TRAIL_SEGMENTS + 1)
    ]


def _tracks(tracks: object) -> list[tuple[int, tuple[float, ...], int]]:
    if not isinstance(tracks, Tracks):
        raise ValueError(f"tracks must be a Tracks object, got {type(tracks).__name__}")
    boxes = np.asarray(tracks.boxes)
    if boxes.ndim != 2 or boxes.shape[1] not in (4, 5):
        raise ValueError(f"tracks.boxes must have shape [N, 4] or [N, 5], got {boxes.shape}")
    if not np.isfinite(boxes).all():
        raise ValueError("tracks.boxes must be finite")
    return [
        (int(track_id), tuple(float(v) for v in box), int(class_id))
        for track_id, box, class_id in zip(
            tracks.ids.tolist(), boxes, tracks.class_ids.tolist(), strict=True
        )
    ]


class Drawer:
    """Draw track boxes, labels and fading trails on frames.

    Needs the ``skia-python`` package: ``pip install "tracky[video]"``.

    Args:
        names: a mapping or sequence from class id to name, or ``None``. A label
            is ``"person 12"``, or ``"12"`` without a name.
        trail_s: seconds of trail to show, zero or more.
        boxes: draw boxes and corner brackets.
        labels: draw labels.
        brightness: frame brightness multiplier, from 0 to 1. ``1`` leaves the
            frame unchanged away from the drawings.
        color_order: ``"bgr"`` or ``"rgb"``, the channel order of the frame.

    Raises:
        ImportError: skia-python is missing or cannot be loaded.
        ValueError: an argument is not allowed.
    """

    def __init__(
        self,
        *,
        names: Mapping[int, str] | Sequence[str] | None = None,
        trail_s: float = _DEFAULT_TRAIL_S,
        boxes: bool = True,
        labels: bool = True,
        brightness: float = 0.86,
        color_order: Literal["bgr", "rgb"] = "bgr",
    ) -> None:
        """Check the options and load skia."""
        self._names = _names(names)
        self._trail_s = _number("trail_s", trail_s, 0.0)
        self._boxes = _flag("boxes", boxes)
        self._labels = _flag("labels", labels)
        self._brightness = _number("brightness", brightness, 0.0, 1.0)
        order = cast(object, color_order)
        if order not in ("bgr", "rgb"):
            raise ValueError(f"color_order must be 'bgr' or 'rgb', got {color_order!r}")
        self._color_order: Literal["bgr", "rgb"] = color_order
        self._skia = _skia()
        self._typeface, self._family, self._font_mgr, self._style = self._make_font()
        paint_options = {
            "AntiAlias": True,
            "Style": self._skia.Paint.kStroke_Style,
            "StrokeCap": self._skia.Paint.kRound_Cap,
        }
        self._trail_paints = (
            self._skia.Paint(**paint_options),
            self._skia.Paint(**paint_options),
        )
        self._fallbacks: dict[str, Any] = {}
        self._trails: dict[int, deque[tuple[float, float, float, float]]] = {}
        self._last_time: float | None = None

    def _make_font(self) -> tuple[Any, str, Any, Any]:
        skia = self._skia
        manager = skia.FontMgr.RefDefault()
        style = skia.FontStyle.Bold()
        for family in _FAMILIES:
            face = manager.matchFamilyStyle(family, style)
            if face is not None:
                return face, str(face.getFamilyName()), manager, style
        face = manager.legacyMakeTypeface("", style)
        return face, str(face.getFamilyName()), manager, style

    def reset(self) -> None:
        """Forget the trails and the last time."""
        self._trails.clear()
        self._last_time = None

    def draw(
        self,
        image: npt.ArrayLike,
        tracks: Tracks,
        time: object,
    ) -> npt.NDArray[np.uint8]:
        """Draw the tracks on a copy of ``image``.

        Args:
            image: ``[height, width, 3]`` uint8 in this drawer's color order.
                Any memory layout is accepted, and ``image`` is never changed.
            tracks: the tracks of this frame, as a `Tracks` object.
            time: the frame time in seconds, not going backwards.

        Returns:
            A new, C-contiguous uint8 array of the same shape and color order.

        Raises:
            ValueError: a bad image, tracks or time, or a time that goes backwards.
        """
        pixels = _image(image)
        boxes = _tracks(tracks)
        if isinstance(time, bool) or not isinstance(time, Real):
            raise ValueError(f"time must be a number of seconds, got {time!r}")
        try:
            seconds = float(time)
        except OverflowError:
            seconds = math.inf
        if not math.isfinite(seconds):
            raise ValueError(f"time must be finite, got {time!r}")
        if self._last_time is not None and seconds < self._last_time:
            raise ValueError(f"time must not go backwards, got {seconds} after {self._last_time}")
        self._update_trails(boxes, seconds)
        self._last_time = seconds

        skia = self._skia
        height, width = pixels.shape[:2]
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., 0] = pixels[..., 0]
        rgba[..., 1] = pixels[..., 1]
        rgba[..., 2] = pixels[..., 2]
        rgba[..., 3] = 255
        color_type = (
            skia.kBGRA_8888_ColorType if self._color_order == "bgr" else skia.kRGBA_8888_ColorType
        )
        info = skia.ImageInfo.Make(width, height, color_type, skia.kPremul_AlphaType)
        surface = skia.Surface.MakeRasterDirect(info, rgba)
        if surface is None:
            raise ValueError(f"cannot draw on an image of shape {pixels.shape}")
        canvas = surface.getCanvas()
        if self._brightness < 1.0:
            alpha = round((1.0 - self._brightness) * 255.0)
            if alpha:
                canvas.drawRect(
                    skia.Rect(0, 0, width, height),
                    skia.Paint(Color=skia.Color(0, 0, 0, alpha)),
                )
        self._draw_trails(canvas, seconds)
        if self._boxes:
            self._draw_boxes(canvas, boxes)
        if self._labels:
            self._draw_labels(canvas, boxes)
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[..., 0] = rgba[..., 0]
        out[..., 1] = rgba[..., 1]
        out[..., 2] = rgba[..., 2]
        return out

    def _color(self, track_id: int, alpha: float) -> int:
        red, green, blue = _PALETTE[track_id % len(_PALETTE)]
        return int(self._skia.Color(red, green, blue, int(255 * alpha)))

    def _update_trails(
        self, boxes: list[tuple[int, tuple[float, ...], int]], seconds: float
    ) -> None:
        if self._trail_s <= 0:
            self._trails.clear()
            return
        cutoff = seconds - self._trail_s
        for track_id in list(self._trails):
            trail = self._trails[track_id]
            while trail and trail[0][0] <= cutoff:
                trail.popleft()
            if not trail or seconds - trail[-1][0] >= _FADE_S:
                del self._trails[track_id]
        for track_id, box, _ in boxes:
            if len(box) == 4:
                x1, y1, x2, y2 = box
                point = ((x1 + x2) / 2, y2 - 0.04 * (y2 - y1), x2 - x1)
            else:
                cx, cy, width = box[0], box[1], box[2]
                point = (cx, cy, width)
            current = self._trails.get(track_id)
            if current is None:
                current = deque()
                self._trails[track_id] = current
            item = (seconds, point[0], point[1], point[2])
            if current and current[-1][0] == seconds:
                current[-1] = item
            else:
                current.append(item)

    def _draw_trails(self, canvas: Any, seconds: float) -> None:
        if self._trail_s <= 0:
            return
        for track_id, trail in self._trails.items():
            if len(trail) < _MIN_TRAIL_POINTS:
                continue
            points = list(trail)
            out = max(0.0, 1.0 - (seconds - points[-1][0]) / _FADE_S)
            if out <= 0:
                continue
            xy = np.array([[point[1], point[2]] for point in points], dtype=np.float64)
            window = min(9, len(xy) // 2 * 2 - 1)
            if window > 1:
                pad = np.pad(xy, ((window // 2, window // 2), (0, 0)), mode="edge")
                kernel = np.ones(window) / window
                xy = np.stack(
                    [np.convolve(pad[:, axis], kernel, "valid") for axis in (0, 1)], axis=1
                )
            threshold = max(_TRAIL_STEP, 0.15 * abs(points[-1][3]))
            if np.abs(xy - xy[-1]).max() < threshold:
                continue
            thickness = float(np.clip(points[-1][3] * 0.07, 2.2, 7.0))
            indices = _trail_indices(len(points))
            segments: list[tuple[float, float, float, float, float, float]] = []
            for position in range(1, len(indices)):
                previous = indices[position - 1]
                current = indices[position]
                u = 1.0 - (seconds - points[current][0]) / self._trail_s
                u = min(1.0, max(0.0, u))
                alpha = out * u**1.5
                if alpha <= 0:
                    continue
                segments.append(
                    (
                        float(xy[previous, 0]),
                        float(xy[previous, 1]),
                        float(xy[current, 0]),
                        float(xy[current, 1]),
                        u,
                        alpha,
                    )
                )
            for glow in (1, 0):
                paint = self._trail_paints[glow]
                for x0, y0, x1, y1, u, alpha in segments:
                    stroke = (thickness * 2.6 if glow else thickness) * (0.25 + 0.75 * u)
                    paint.setStrokeWidth(float(stroke))
                    paint.setColor(self._color(track_id, alpha * (0.16 if glow else 0.95)))
                    canvas.drawLine(x0, y0, x1, y1, paint)

    def _corners(self, box: tuple[float, ...]) -> list[tuple[float, float]]:
        cx, cy, width, height, angle = box
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        ux, uy = cos_a, -sin_a
        vx, vy = sin_a, cos_a
        return [
            (
                cx + sx * width / 2 * ux + sy * height / 2 * vx,
                cy + sx * width / 2 * uy + sy * height / 2 * vy,
            )
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]

    def _draw_boxes(self, canvas: Any, boxes: list[tuple[int, tuple[float, ...], int]]) -> None:
        def bottom(entry: tuple[int, tuple[float, ...], int]) -> float:
            box = entry[1]
            if len(box) == 4:
                return box[3]
            return max(point[1] for point in self._corners(box))

        for track_id, box, _ in sorted(boxes, key=bottom):
            if len(box) == 4:
                x1, y1, x2, y2 = box
                width, height = x2 - x1, y2 - y1
                if width <= 0 or height <= 0:
                    continue
                self._draw_rect(canvas, track_id, x1, y1, x2, y2, width, height)
            else:
                cx, cy, width, height, angle = box
                if width <= 0 or height <= 0:
                    continue
                canvas.save()
                canvas.translate(cx, cy)
                canvas.rotate(-math.degrees(angle))
                self._draw_rect(
                    canvas, track_id, -width / 2, -height / 2, width / 2, height / 2, width, height
                )
                canvas.restore()

    def _draw_rect(  # noqa: PLR0917
        self,
        canvas: Any,
        track_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        width: float,
        height: float,
    ) -> None:
        skia = self._skia
        smallest = min(width, height)
        radius = float(np.clip(smallest * 0.14, 3.0, 16.0))
        stroke = float(np.clip(smallest * 0.028, 1.6, 4.0))
        rect = skia.RRect.MakeRectXY(skia.Rect(x1, y1, x2, y2), radius, radius)
        shader = skia.GradientShader.MakeLinear(
            [(x1, y1), (x1, y2)],
            [self._color(track_id, 0.03), self._color(track_id, 0.24)],
        )
        canvas.drawRRect(rect, skia.Paint(AntiAlias=True, Shader=shader))
        canvas.drawRRect(
            rect,
            skia.Paint(
                AntiAlias=True,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=stroke * 0.6,
                Color=self._color(track_id, 0.55),
            ),
        )
        length = float(np.clip(smallest * 0.26, 5.0, 42.0))
        path = skia.Path()
        for x, y, sx, sy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x2, y2, -1, -1),
            (x1, y2, 1, -1),
        ):
            path.moveTo(x, y + sy * (radius + length))
            path.lineTo(x, y + sy * radius)
            path.quadTo(x, y, x + sx * radius, y)
            path.lineTo(x + sx * (radius + length), y)
        canvas.drawPath(
            path,
            skia.Paint(
                AntiAlias=True,
                Style=skia.Paint.kStroke_Style,
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeWidth=stroke * 3.4,
                Color=self._color(track_id, 0.18),
            ),
        )
        canvas.drawPath(
            path,
            skia.Paint(
                AntiAlias=True,
                Style=skia.Paint.kStroke_Style,
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeWidth=stroke * 1.5,
                Color=self._color(track_id, 1.0),
            ),
        )

    def _name(self, class_id: int) -> str | None:
        names = self._names
        if isinstance(names, Mapping):
            return names.get(class_id)
        if isinstance(names, tuple) and 0 <= class_id < len(names):
            return names[class_id]
        return None

    def _face_for(self, character: str, primary: Any) -> Any:
        if primary.unicharToGlyph(ord(character)) != 0:
            return primary
        cached = self._fallbacks.get(character)
        if cached is not None:
            return cached
        face = self._font_mgr.matchFamilyStyleCharacter(
            self._family, self._style, ["en"], ord(character)
        )
        if face is None or face.unicharToGlyph(ord(character)) == 0:
            other = self._font_mgr.matchFamilyStyleCharacter(
                "", self._style, ["en"], ord(character)
            )
            if other is not None and other.unicharToGlyph(ord(character)) != 0:
                face = other
        if face is None:
            face = primary
        self._fallbacks[character] = face
        return face

    def _runs(self, text: str, size: float) -> tuple[list[tuple[str, Any, float]], float]:
        skia = self._skia
        groups: list[tuple[str, Any]] = []
        for character in text:
            face = self._face_for(character, self._typeface)
            if groups and groups[-1][1] is face:
                groups[-1] = (groups[-1][0] + character, face)
            else:
                groups.append((character, face))
        runs: list[tuple[str, Any, float]] = []
        total = 0.0
        for segment, face in groups:
            font = skia.Font(face, size)
            width = float(font.measureText(segment))
            runs.append((segment, font, width))
            total += width
        return runs, total

    def _draw_labels(  # noqa: PLR0915
        self, canvas: Any, boxes: list[tuple[int, tuple[float, ...], int]]
    ) -> None:
        skia = self._skia
        height, width = self._canvas_size(canvas)
        margin_x = 2.0 if width >= 4 else 0.0
        margin_y = 2.0 if height >= 4 else 0.0
        available_w = max(1.0, width - 2 * margin_x)
        available_h = max(1.0, height - 2 * margin_y)
        for track_id, box, class_id in boxes:
            name = self._name(class_id)
            text = f"{name} {track_id}" if name is not None else str(track_id)
            if len(box) == 4:
                x1, y1, x2, y2 = box
                box_w, box_h = x2 - x1, y2 - y1
                if box_w <= 0 or box_h <= 0:
                    continue
            else:
                cx, _cy, box_w, box_h, _ = box
                if box_w <= 0 or box_h <= 0:
                    continue
                x1 = cx
                x2 = cx
                y1 = min(point[1] for point in self._corners(box))
                y2 = y1
            smallest = min(box_w, box_h)
            size = float(np.clip(smallest * 0.24, 13.0, 24.0))
            runs, text_w = self._runs(text, size)
            if size <= 0:
                continue
            width_factor = max(text_w / size + 0.95, 1.42)
            height_factor = 1.42
            fit = min(available_w / width_factor, available_h / height_factor)
            if fit < size:
                size = fit
                if size <= 0:
                    continue
                runs, text_w = self._runs(text, size)
            pill_h = size * height_factor
            pill_w = max(text_w + size * 0.95, pill_h)
            pill_w = min(pill_w, available_w)
            pill_h = min(pill_h, available_h)
            if pill_w <= 0 or pill_h <= 0:
                continue
            if len(box) == 4:
                x = x1 if name is not None else (x1 + x2 - pill_w) / 2
                y = y1 - pill_h - size * 0.3
            else:
                x = (x1 + x2 - pill_w) / 2
                y = y1 - pill_h - size * 0.3
            x = min(max(x, margin_x), width - pill_w - margin_x)
            y = min(max(y, margin_y), height - pill_h - margin_y)
            shadow = skia.RRect.MakeRectXY(
                skia.Rect(x, y + 1.5, x + pill_w, y + pill_h + 1.5), pill_h / 2, pill_h / 2
            )
            canvas.drawRRect(
                shadow,
                skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(0, 0, 0, 90),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3),
                ),
            )
            pill = skia.RRect.MakeRectXY(
                skia.Rect(x, y, x + pill_w, y + pill_h), pill_h / 2, pill_h / 2
            )
            canvas.drawRRect(pill, skia.Paint(AntiAlias=True, Color=self._color(track_id, 1.0)))
            paint = skia.Paint(AntiAlias=True, Color=skia.Color(10, 18, 30))
            baseline = y + pill_h / 2 + size * 0.355
            cursor = x + (pill_w - text_w) / 2
            for segment, font, segment_w in runs:
                canvas.drawString(segment, cursor, baseline, font, paint)
                cursor += segment_w

    @staticmethod
    def _canvas_size(canvas: Any) -> tuple[int, int]:
        image_info = canvas.imageInfo()
        return int(image_info.height()), int(image_info.width())
