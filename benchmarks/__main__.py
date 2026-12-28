"""Command line: ``python -m benchmarks run | list | compare``."""

import sys
from collections.abc import Sequence

from benchmarks.threads import force_single_thread


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit code.

    ``compare`` exits 1 for a slowdown and 2 when the files cannot be compared.
    ``run`` exits 1 when an adapter named with ``--adapter`` is unavailable.
    """
    force_single_thread()
    # Imported here so that NumPy loads after the thread limits are set.
    from benchmarks.cli import run_command  # noqa: PLC0415

    return run_command(argv)


if __name__ == "__main__":
    sys.exit(main())
