"""Checks that the installed package is wired up correctly.

These tests only need pytest and NumPy, so they also run against a built wheel
in a clean environment.
"""

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

import tracky
from tracky import _core


def test_version_matches_metadata() -> None:
    assert tracky.__version__ == version("tracky")


@pytest.mark.parametrize("step", [1, 2], ids=["contiguous", "strided"])
def test_copy_array_returns_owned_copy(step: int) -> None:
    source = np.arange(8, dtype=np.float32)[::step]
    expected = source.copy()

    result = _core._copy_array(source)

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    assert not np.shares_memory(result, source)
    source[:] = -1
    np.testing.assert_array_equal(result, expected)


def test_copy_array_rejects_wrong_dtype() -> None:
    with pytest.raises(TypeError):
        _core._copy_array(np.zeros(3, dtype=np.float64))


def test_wheel_has_no_testing_hooks() -> None:
    # The wheel job copies this file alone into an empty directory. In a checkout
    # the build may well have the `testing` feature.
    if Path(__file__).with_name("test_core_matches_reference.py").exists():
        pytest.skip("only checked against a wheel, away from the checkout")
    assert not [name for name in dir(_core) if name.startswith("_testing")]


def test_import_loads_no_heavy_modules() -> None:
    # A fresh interpreter, because this process has already imported plenty.
    code = "import json, sys, tracky; print(json.dumps(sorted(sys.modules)))"
    output = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout
    loaded = {name.partition(".")[0] for name in json.loads(output)}

    heavy = {
        "cv2",
        "lap",
        "matplotlib",
        "onnxruntime",
        "pandas",
        "scipy",
        "sklearn",
        "tensorflow",
        "torch",
        "torchvision",
    }
    assert not loaded & heavy
