"""Creating temporary output files beside a target path."""

from __future__ import annotations

import contextlib
import os
import secrets
import stat
from pathlib import Path

__all__: list[str] = []


def create_temp(target: Path) -> Path:
    """Create an empty unique temporary file beside ``target``.

    A new file gets the permissions of ``open()``: ``0o666`` minus the process
    umask. When ``target`` already exists as a regular file, the temporary file
    gets its permissions so an overwritten output keeps them.
    """
    existing_mode: int | None = None
    try:
        info = target.stat()
    except FileNotFoundError:
        info = None
    if info is not None and stat.S_ISREG(info.st_mode):
        existing_mode = stat.S_IMODE(info.st_mode)
    for _ in range(100):
        candidate = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp"
        try:
            descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        try:
            if existing_mode is not None:
                candidate.chmod(existing_mode)
        except BaseException:
            os.close(descriptor)
            with contextlib.suppress(OSError):
                candidate.unlink(missing_ok=True)
            raise
        os.close(descriptor)
        return candidate
    raise FileExistsError(f"cannot create a temporary file beside {target}")
