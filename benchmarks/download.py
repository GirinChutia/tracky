"""Download benchmark videos, labels and detector weights.

Usage::

    python -m benchmarks.download DATA mot17

Everything comes from its publisher; see ``benchmarks/datasets.py``. From the MOTChallenge
archives, only the parts that the benchmark uses are read. Finished files are kept, so a
stopped download can be restarted. Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.datasets import DATASETS, WEIGHTS, Dataset, frame_paths, sequence_folders

ATTEMPTS = 5
BLOCK = 4 * 1024 * 1024


def fetch(url: str, start: int, stop: int | None = None) -> tuple[bytes, int]:
    """The bytes ``start`` to ``stop`` of a file, and the size of the whole file."""
    last = "" if stop is None else str(stop - 1)
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{last}"})
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                found = response.headers["Content-Range"]
                if response.status != http.HTTPStatus.PARTIAL_CONTENT or found is None:
                    raise SystemExit(f"cannot download {url}: the server sends only whole files")
                return response.read(), int(found.rsplit("/", 1)[1])
        # A connection that drops partway raises IncompleteRead, which is not an OSError.
        except (OSError, http.client.HTTPException) as error:
            if attempt == ATTEMPTS - 1:
                raise SystemExit(f"cannot download {url}: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """A file on a web server, read in parts."""

    def __init__(self, url: str) -> None:
        """Look up the size of the file."""
        super().__init__()
        self.url = url
        self.position = 0
        self.size = fetch(url, 0, 1)[1]

    def readable(self) -> bool:
        """It can be read."""
        return True

    def seekable(self) -> bool:
        """It can be read from any position."""
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to a position."""
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def tell(self) -> int:
        """The current position."""
        return self.position

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read the next part into ``buffer``."""
        stop = min(self.size, self.position + len(buffer))
        if self.position >= stop:
            return 0
        part = fetch(self.url, self.position, stop)[0]
        buffer[: len(part)] = part
        self.position += len(part)
        return len(part)


def download_file(url: str, target: Path, sha256: str | None = None) -> None:
    """Download one large file in parts, continuing where an earlier download stopped."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    size = fetch(url, 0, 1)[1]
    done = partial.stat().st_size if partial.exists() else 0
    if done > size:  # left over from another file
        partial.unlink()
        done = 0
    shown = -1
    with partial.open("ab") as opened:
        while done < size:
            done += opened.write(fetch(url, done, min(size, done + 16 * BLOCK))[0])
            if 10 * done // size > shown:
                shown = 10 * done // size
                print(f"  {target.name}: {10 * shown}% of {size / 1e9:.1f} GB", flush=True)
    if sha256 is not None:
        with partial.open("rb") as opened:
            found = hashlib.file_digest(opened, "sha256").hexdigest()
        if found != sha256:
            partial.unlink()
            raise SystemExit(f"{target.name} is damaged; run this again")
    partial.replace(target)


def cut_sequence(url: str, folder: str, skipped: int, target: Path) -> None:
    """Fetch one MOTChallenge video without its first ``skipped`` frames."""
    if target.is_dir():
        return
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    (partial / "img1").mkdir(parents=True)
    (partial / "gt").mkdir()
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), BLOCK)) as archive:
        labels = []
        for line in archive.read(f"{folder}/gt/gt.txt").decode().splitlines():
            frame, rest = line.split(",", 1)
            if int(frame) > skipped:
                labels.append(f"{int(frame) - skipped},{rest}\n")
        (partial / "gt" / "gt.txt").write_text("".join(labels))
        images = sorted(
            (item for item in archive.infolist() if item.filename.startswith(f"{folder}/img1/")),
            key=lambda item: item.header_offset,
        )
        count = 0
        for item in images:
            stem = Path(item.filename).stem
            if stem.isdigit() and int(stem) > skipped:
                name = f"{int(stem) - skipped:06d}.jpg"
                (partial / "img1" / name).write_bytes(archive.read(item))
                count += 1
        info = archive.read(f"{folder}/seqinfo.ini").decode()
    (partial / "seqinfo.ini").write_text(re.sub(r"seqLength=\d+", f"seqLength={count}", info))
    partial.replace(target)
    print(f"  {target.name}: {count} frames", flush=True)


def check(dataset: Dataset, data: Path) -> str | None:
    """What is missing from the downloaded sequences, or None if they are complete."""
    folders = sequence_folders(dataset.root(data))
    if len(folders) != dataset.sequences:
        return f"{len(folders)} of {dataset.sequences} videos"
    frames = sum(len(frame_paths(folder)) for folder in folders)
    if frames != dataset.frames:
        return f"{frames} of {dataset.frames} frames"
    return None


def download_videos(dataset: Dataset, data: Path) -> None:
    """Fetch the videos and labels of one dataset."""
    root = dataset.root(data)
    if dataset.skipped:
        with ThreadPoolExecutor(len(dataset.skipped)) as pool:
            jobs = [
                pool.submit(cut_sequence, dataset.url, folder, count, root / Path(folder).name)
                for folder, count in dataset.skipped.items()
            ]
            for job in jobs:
                job.result()
        return
    archive = data / dataset.key / Path(dataset.url).name
    if not archive.is_file():
        download_file(dataset.url, archive, dataset.sha256)
    print(f"  unpacking {archive.name}", flush=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as opened:
            opened.extractall(archive.parent)
    else:
        with tarfile.open(archive) as opened_tar:
            members = (item for item in opened_tar if not Path(item.name).name.startswith("._"))
            opened_tar.extractall(archive.parent, members, filter="data")
    archive.unlink()


def download(dataset: Dataset, data: Path) -> None:
    """Fetch one dataset and its detector weights into ``data``."""
    if check(dataset, data) is not None:
        print(f"{dataset.name}: downloading videos", flush=True)
        download_videos(dataset, data)
        missing = check(dataset, data)
        if missing is not None:
            raise SystemExit(f"{dataset.name} is incomplete ({missing}); run this again")
    weights = data / "weights" / dataset.weights
    if not weights.is_file():
        print(f"{dataset.name}: downloading detector", flush=True)
        download_file(f"{WEIGHTS}/{dataset.weights}", weights, dataset.weights_sha256)
    print(f"{dataset.name}: ready, {dataset.sequences} videos and {dataset.frames} frames")


def main(argv: Sequence[str] | None = None) -> int:
    """Download the chosen datasets."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.download")
    parser.add_argument("data", type=Path, help="folder to download into")
    parser.add_argument("datasets", nargs="+", choices=list(DATASETS))
    args = parser.parse_args(argv)
    for key in args.datasets:
        download(DATASETS[key], args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
