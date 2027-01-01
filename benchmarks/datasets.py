"""Where the benchmark videos and detector weights come from, and how they are laid out.

The videos and labels are downloaded from their publishers, and the detector weights from a
public collection, at fixed revisions. The repository does not hold or redistribute any of it.
All four datasets are for non-commercial use.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

HUB = "https://huggingface.co"
WEIGHTS = f"{HUB}/Lekim89/yolox/resolve/bd3b33757673659668f69f87844d31c62708bb6e"


@dataclass(frozen=True)
class Dataset:
    """One benchmark dataset."""

    key: str
    name: str
    split: str
    url: str
    """A zip or tar file."""
    weights: str
    weights_sha256: str
    sequences: int
    frames: int
    sha256: str | None = None
    """Checksum of the archive. Not used for the MOTChallenge archives, which are read in parts:
    there, the zip format checks each file."""
    clip: bool = True
    """Whether detections are cut off at the image edge, as the labels are."""
    skipped: Mapping[str, int] = field(default_factory=dict)
    """For the MOTChallenge ablation splits: the videos in the archive, and how many frames at
    the start of each belong to the training half. The rest are renumbered from 1."""

    def root(self, data: Path) -> Path:
        """The folder of sequence folders."""
        return data / self.key / self.split

    def detections(self, data: Path) -> Path:
        """The folder of detection files, one per sequence."""
        return data / self.key / "detections"


DATASETS: dict[str, Dataset] = {
    found.key: found
    for found in (
        Dataset(
            key="mot17",
            name="MOT17",
            split="ablation",
            url="https://motchallenge.net/data/MOT17.zip",
            weights="yolox_x_MOT17_ablation.pt",
            weights_sha256="26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a",
            sequences=7,
            frames=2652,
            clip=False,
            skipped={
                "MOT17/train/MOT17-02-FRCNN": 301,
                "MOT17/train/MOT17-04-FRCNN": 526,
                "MOT17/train/MOT17-05-FRCNN": 419,
                "MOT17/train/MOT17-09-FRCNN": 263,
                "MOT17/train/MOT17-10-FRCNN": 328,
                "MOT17/train/MOT17-11-FRCNN": 451,
                "MOT17/train/MOT17-13-FRCNN": 376,
            },
        ),
        Dataset(
            key="sportsmot",
            name="SportsMOT",
            split="val",
            url=f"{HUB}/datasets/MCG-NJU/SportsMOT/resolve/"
            "1b0b418ea611a8e934f1e773313e719e4fa1265e/dataset/val.tar",
            weights="yolox_x_sportsmot.pt",
            weights_sha256="eb18381f365a5a50c5dba734422a95ba2277aea926b1eb1d486ee390ac3e312b",
            sequences=45,
            frames=26970,
            sha256="35f1c585297426a2ec104f645c6bf8684e7e856c536775b167fe3f2ffd388ac3",
        ),
        Dataset(
            key="mot20",
            name="MOT20",
            split="ablation",
            url="https://motchallenge.net/data/MOT20.zip",
            weights="yolox_x_MOT20_ablation.pt",
            weights_sha256="c8a49d9a58ab6dbc59e2f5daebb552513f6f5474acd9f62b47b4ef738e4900a3",
            sequences=4,
            frames=4464,
            skipped={
                "MOT20/train/MOT20-01": 215,
                "MOT20/train/MOT20-02": 1391,
                "MOT20/train/MOT20-03": 1203,
                "MOT20/train/MOT20-05": 1658,
            },
        ),
        Dataset(
            key="dancetrack",
            name="DanceTrack",
            split="val",
            url=f"{HUB}/datasets/noahcao/dancetrack/resolve/"
            "a0ba42ac690c41e9850a20e76a0b9450a6fb6a47/val.zip",
            weights="yolox_x_dancetrack.pt",
            weights_sha256="f76e036f872a57710d9aebdfad2730e1c0e78bc3805e0526fa4b04a9e3c1d13d",
            sequences=25,
            frames=25508,
            sha256="90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c",
        ),
    )
}
"""The benchmark datasets, in presentation order."""


def sequence_folders(root: Path) -> list[Path]:
    """The sequence folders in ``root``, sorted by name."""
    return sorted(path.parent.parent for path in root.glob("*/gt/gt.txt"))


def frame_paths(sequence: Path) -> list[Path]:
    """The images of one sequence in frame order."""
    # The SportsMOT archive also holds macOS metadata files such as ._000001.jpg.
    return sorted(path for path in (sequence / "img1").glob("*.jpg") if path.stem.isdigit())
