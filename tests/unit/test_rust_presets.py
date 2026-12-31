"""The Rust `presets::tracky()` is the `tracky` preset of Python.

The Rust preset is reached through a hook of the ``testing`` build.
"""

from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest

import tracky
from tracky import _core

Array = npt.NDArray[np.float32]
Frame = tuple[Array, float, npt.NDArray[np.float64] | None]

BUILD_COMMAND = "maturin develop --features testing"
IMAGE_SIZE = (640.0, 480.0)


class Engine(Protocol):
    """The part of ``tracky._core._Engine`` used here."""

    def update(  # noqa: D102
        self, dets: Array, time: float, camera: npt.NDArray[np.float64] | None = None
    ) -> tuple[npt.NDArray[np.generic], ...]: ...

    def _testing_spec(self) -> str: ...


class CoreTesting(Protocol):
    """The ``testing`` function of ``tracky._core`` used here."""

    def _testing_tracky(self, image_size: tuple[float, float] | None = None) -> Engine: ...


core = cast(CoreTesting, _core)


@pytest.fixture(autouse=True)
def _needs_testing_build() -> None:
    if not hasattr(_core, "_testing_tracky"):
        pytest.fail(
            f"tracky._core was built without the `testing` feature. Run: {BUILD_COMMAND}",
            pytrace=False,
        )


def scene(seed: int, frames: int = 300) -> list[Frame]:
    """Objects that cross, leave and come back, seen through a camera that pans at times.

    Detections are noisy, sometimes missed, often of low score and sometimes false. Time
    steps vary, with a few long gaps.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 12))
    start = rng.uniform((0, 100), (640, 300), (n, 2))
    velocity = rng.uniform(-90, 90, (n, 2)) * (1.0, 0.2)
    size = rng.uniform((25, 50), (70, 150), (n, 2))
    classes = rng.integers(0, 2, n)
    time, view, pan = 0.0, 0.0, 0.0
    hidden = np.zeros(n)
    out: list[Frame] = []
    for _ in range(frames):
        dt = float(rng.uniform(0.01, 0.1))
        if rng.random() < 0.02:
            dt += float(rng.uniform(0.5, 2.5))
        time += dt
        if rng.random() < 0.04:
            pan = float(rng.choice((-250.0, 0.0, 0.0, 250.0)))
        # The camera turns back before it loses the scene for good.
        if abs(view) > 500:
            pan = -np.sign(view) * 250.0
        shift = pan * dt
        view += shift
        # Objects stay near the scene and pass each other.
        position = start + velocity * time
        position = np.abs(np.add(position, (100, 0)) % (1680, 800) - (840, 400)) - (100, 0)
        hidden[rng.random(n) < 0.02] = time + rng.uniform(0.2, 2.0)
        rows = []
        for i in range(n):
            x, y = position[i] - (view, 0) + rng.normal(0, 3, 2)
            w, h = size[i] * rng.normal(1, 0.05, 2)
            seen = -w / 2 < x < IMAGE_SIZE[0] + w / 2
            if not seen or hidden[i] > time or rng.random() < 0.08:
                continue
            score = rng.uniform(0.02, 0.75) if rng.random() < 0.3 else rng.uniform(0.6, 1.0)
            rows.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, score, classes[i]))
        for _ in range(rng.poisson(0.4)):
            x, y = rng.uniform((0, 0), IMAGE_SIZE)
            rows.append((x, y, x + 40, y + 90, rng.uniform(0.0, 1.0), rng.integers(0, 2)))
        camera = np.array([[1.0, 0.0, -shift], [0.0, 1.0, 0.0]]) if shift else None
        out.append((np.array(rows, np.float32).reshape(-1, 6), time, camera))
    return out


@pytest.mark.parametrize("image_size", [None, IMAGE_SIZE, (1920.0, 1080.0)])
def test_spec_is_the_same(image_size: tuple[float, float] | None) -> None:
    python = tracky.Tracker("tracky", image_size=image_size)
    engine = cast(Engine, python._engine)

    assert core._testing_tracky(image_size)._testing_spec() == engine._testing_spec()


@pytest.mark.parametrize("image_size", [None, IMAGE_SIZE])
@pytest.mark.parametrize("seed", range(20))
def test_tracks_are_the_same(seed: int, image_size: tuple[float, float] | None) -> None:
    python = tracky.Tracker("tracky", image_size=image_size)
    rust = core._testing_tracky(image_size)
    returned = 0

    for index, (dets, time, camera) in enumerate(scene(seed)):
        expected = python.update(dets, time, camera=camera)
        ids, boxes, *_ = rust.update(dets, time, camera)

        np.testing.assert_array_equal(ids, expected.ids, err_msg=f"frame {index}")
        np.testing.assert_array_equal(boxes, expected.boxes, err_msg=f"frame {index}")
        returned += len(ids)

    assert returned > 100
