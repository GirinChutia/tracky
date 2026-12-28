"""Force numeric libraries to one thread. Must not import NumPy."""

import os
import sys

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)

_state = {"set_before_numpy": False}


def force_single_thread() -> None:
    """Set every thread variable to 1 and note whether NumPy was still unloaded."""
    _state["set_before_numpy"] = "numpy" not in sys.modules
    for name in THREAD_VARS:
        os.environ[name] = "1"


def thread_report() -> dict[str, object]:
    """Return the thread variables and whether they were set in time."""
    return {
        "variables": {name: os.environ.get(name) for name in THREAD_VARS},
        "set_before_numpy": _state["set_before_numpy"],
    }
