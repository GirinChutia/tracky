"""Selective ReID against full embeddings on deterministic synthetic scenes.

    python -m benchmarks.selective_reid

Runs ``tracky(reid=True)`` and ``botsort(appearance=True)`` with ``refresh_s=1.0`` on an
uncrowded and a crowded scene. The full-embeddings baseline computes a look for every
strong detection of every frame and passes ``embeddings=``. The selective run passes
``image=`` and an embedder, so the engine calls it only for the boxes it selects.

Reports the number of embedder calls and embedded boxes, the call reduction, and HOTA of
both runs, separately for the uncrowded and the crowded scene. HOTA is our own simple
implementation over IoU thresholds 0.05 to 0.95, with one-to-one frame matching by IoU.
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

import tracky
from benchmarks.scenes import Scene, SceneConfig, generate

FPS = 30.0
DIM = 128
STRONG = 0.6
REFRESH_S = 1.0
THRESHOLDS = np.arange(0.05, 0.96, 0.05)
EMBEDDING_NOISE = 0.05

UNROWDED = SceneConfig(
    seed=101,
    n_objects=6,
    n_frames=150,
    fps=FPS,
    image_width=1920,
    image_height=1080,
    box_width=(30.0, 50.0),
    box_height=(60.0, 120.0),
    speed=(15.0, 60.0),
    accel_noise=5.0,
    miss_rate=0.0,
    box_noise=0.02,
    false_positives=0.0,
    score_model="constant",
    score_mean=0.9,
    occlusion=False,
)

CROWDED = SceneConfig(
    seed=202,
    n_objects=60,
    n_frames=150,
    fps=FPS,
    image_width=960,
    image_height=540,
    box_width=(30.0, 70.0),
    box_height=(70.0, 160.0),
    speed=(20.0, 100.0),
    accel_noise=10.0,
    miss_rate=0.02,
    box_noise=0.03,
    false_positives=0.0,
    score_model="constant",
    score_mean=0.95,
    occlusion=True,
)

SCENES: dict[str, SceneConfig] = {"uncrowded": UNROWDED, "crowded": CROWDED}
PRESETS: dict[str, Callable[[], tracky.Config]] = {
    "tracky(reid=True)": lambda: tracky.presets.tracky(reid=True, appearance_refresh_s=REFRESH_S),
    "botsort(appearance=True)": lambda: tracky.presets.botsort(
        appearance=True, appearance_refresh_s=REFRESH_S
    ),
}

DUMMY_IMAGE = np.zeros((1, 1, 3), dtype=np.uint8)


class LookedFrame(NamedTuple):
    """A detection frame and one embedding per detection."""

    dets: NDArray[np.float32]
    embeddings: NDArray[np.float32]
    gt_boxes: NDArray[np.float64]
    gt_ids: NDArray[np.int64]


class FrameOutput(NamedTuple):
    """One frame's tracker output and its ground truth, for HOTA."""

    pred_boxes: NDArray[np.float64]
    pred_ids: NDArray[np.int64]
    gt_boxes: NDArray[np.float64]
    gt_ids: NDArray[np.int64]


class CaseResult(NamedTuple):
    """One preset on one scene, with full embeddings and with selective ReID."""

    scene: str
    preset: str
    full_calls: int
    full_boxes: int
    selective_calls: int
    selective_boxes: int
    call_reduction: float
    hota_full: float
    hota_selective: float
    hota_delta: float


def unit_rows(rng: np.random.Generator, count: int, dim: int) -> NDArray[np.float64]:
    """Random unit vectors, one per row."""
    rows = rng.normal(size=(count, dim))
    return np.asarray(rows / np.linalg.norm(rows, axis=1, keepdims=True), dtype=np.float64)


def prepare(scene: Scene) -> list[LookedFrame]:
    """Add a fixed look per object and noisy embeddings to every detection."""
    rng = np.random.default_rng(scene.config.seed + 1000)
    looks = unit_rows(rng, scene.config.n_objects, DIM)
    noise_scale = EMBEDDING_NOISE / math.sqrt(DIM)
    frames: list[LookedFrame] = []
    for frame in scene.frames:
        count = len(frame.dets)
        noise = rng.normal(0.0, noise_scale, (count, DIM))
        embeddings = np.empty((count, DIM), dtype=np.float32)
        for i, owner in enumerate(frame.gt_ids):
            if owner >= 0:
                embeddings[i] = looks[owner] + noise[i]
            else:
                other = rng.normal(size=DIM)
                embeddings[i] = other / np.linalg.norm(other)
        frames.append(
            LookedFrame(
                dets=frame.dets,
                embeddings=embeddings,
                gt_boxes=frame.gt_boxes.astype(np.float64),
                gt_ids=frame.gt_box_ids.astype(np.int64),
            )
        )
    return frames


class FrameEmbedder:
    """Returns the precomputed embedding of each box, and counts its calls."""

    def __init__(self) -> None:
        """Start with no frame and no calls."""
        self.lookup: dict[tuple[float, ...], NDArray[np.float32]] = {}
        self.calls = 0
        self.boxes = 0

    def set_frame(self, frame: LookedFrame) -> None:
        """Remember the embedding of every detection box of ``frame``."""
        self.lookup = {
            tuple(float(value) for value in row): frame.embeddings[i]
            for i, row in enumerate(frame.dets[:, :4])
        }

    def __call__(self, image: object, boxes: NDArray[np.float32]) -> NDArray[np.float32]:
        """Return the precomputed embedding of each box, counting the call."""
        self.calls += 1
        self.boxes += len(boxes)
        return np.array(
            [self.lookup[tuple(float(value) for value in row)] for row in boxes],
            dtype=np.float32,
        )


def track(
    config: tracky.Config,
    frames: Sequence[LookedFrame],
    *,
    selective: bool,
) -> tuple[int, int, list[FrameOutput]]:
    """Run one tracker over ``frames``, returning calls, boxes and outputs."""
    tracker = tracky.Tracker(config, fps=FPS)
    embedder = FrameEmbedder()
    full_calls = 0
    full_boxes = 0
    outputs: list[FrameOutput] = []
    for frame in frames:
        if selective:
            embedder.set_frame(frame)
            tracks = tracker.update(frame.dets.copy(), image=DUMMY_IMAGE, embedder=embedder)
        else:
            strong = int(np.count_nonzero(frame.dets[:, 4] > STRONG))
            if strong:
                full_calls += 1
                full_boxes += strong
            tracks = tracker.update(frame.dets.copy(), embeddings=frame.embeddings)
        outputs.append(
            FrameOutput(
                pred_boxes=tracks.boxes.astype(np.float64),
                pred_ids=tracks.ids.astype(np.int64),
                gt_boxes=frame.gt_boxes,
                gt_ids=frame.gt_ids,
            )
        )
    if selective:
        stats = tracker.stats
        assert stats.embedder_calls == embedder.calls
        assert stats.embedded_boxes == embedder.boxes
        return stats.embedder_calls, stats.embedded_boxes, outputs
    return full_calls, full_boxes, outputs


def box_iou(boxes_a: NDArray[np.float64], boxes_b: NDArray[np.float64]) -> NDArray[np.float64]:
    """IoU of every box of ``boxes_a`` with every box of ``boxes_b``."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    width = np.maximum(0.0, np.minimum(ax2[:, None], bx2) - np.maximum(ax1[:, None], bx1))
    height = np.maximum(0.0, np.minimum(ay2[:, None], by2) - np.maximum(ay1[:, None], by1))
    intersection = width * height
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0.0, intersection / union, 0.0)


def hota(outputs: Sequence[FrameOutput]) -> float:
    """Mean HOTA over IoU thresholds 0.05 to 0.95."""
    gt_appearances: Counter[int] = Counter(
        int(value) for frame in outputs for value in frame.gt_ids
    )
    pred_appearances: Counter[int] = Counter(
        int(value) for frame in outputs for value in frame.pred_ids
    )
    scores: list[float] = []
    for threshold in THRESHOLDS:
        tp = fp = fn = 0
        pairs: Counter[tuple[int, int]] = Counter()
        for frame in outputs:
            similarity = box_iou(frame.pred_boxes, frame.gt_boxes)
            matched: list[tuple[int, int]] = []
            if similarity.size:
                candidate = np.where(similarity >= threshold, similarity, 0.0)
                rows, cols = linear_sum_assignment(-candidate)
                matched = [
                    (int(row), int(col))
                    for row, col in zip(rows, cols, strict=True)
                    if similarity[row, col] >= threshold
                ]
            tp += len(matched)
            fp += len(frame.pred_boxes) - len(matched)
            fn += len(frame.gt_boxes) - len(matched)
            for row, col in matched:
                pairs[(int(frame.gt_ids[col]), int(frame.pred_ids[row]))] += 1
        det_a = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        if tp:
            ass_a = (
                sum(
                    count * (count / (gt_appearances[gt_id] + pred_appearances[pred_id] - count))
                    for (gt_id, pred_id), count in pairs.items()
                )
                / tp
            )
        else:
            ass_a = 0.0
        scores.append(math.sqrt(det_a * ass_a))
    return float(np.mean(scores))


def run(scene_name: str) -> list[CaseResult]:
    """Run every preset on one named scene, full embeddings and selective ReID."""
    frames = prepare(generate(SCENES[scene_name]))
    results: list[CaseResult] = []
    for preset_name, build in PRESETS.items():
        config = build()
        full_calls, full_boxes, full_outputs = track(config, frames, selective=False)
        selective_calls, selective_boxes, selective_outputs = track(config, frames, selective=True)
        hota_full = hota(full_outputs)
        hota_selective = hota(selective_outputs)
        reduction = 100.0 * (1.0 - selective_calls / full_calls) if full_calls else 0.0
        results.append(
            CaseResult(
                scene=scene_name,
                preset=preset_name,
                full_calls=full_calls,
                full_boxes=full_boxes,
                selective_calls=selective_calls,
                selective_boxes=selective_boxes,
                call_reduction=reduction,
                hota_full=hota_full,
                hota_selective=hota_selective,
                hota_delta=hota_selective - hota_full,
            )
        )
    return results


def render(results: Sequence[CaseResult]) -> str:
    """A table of full and selective embedder work and HOTA."""
    header = (
        f"{'preset':<27}{'full_calls':>11}{'full_boxes':>12}"
        f"{'sel_calls':>11}{'sel_boxes':>11}{'call_reduction':>16}"
        f"{'HOTA_full':>11}{'HOTA_sel':>10}{'HOTA_delta':>12}"
    )
    lines = [header]
    lines.extend(
        f"{result.preset:<27}{result.full_calls:>11}{result.full_boxes:>12}"
        f"{result.selective_calls:>11}{result.selective_boxes:>11}"
        f"{result.call_reduction:>15.1f}%"
        f"{result.hota_full:>11.4f}{result.hota_selective:>10.4f}"
        f"{result.hota_delta:>+12.4f}"
        for result in results
    )
    return "\n".join(lines)


def main() -> None:
    """Run both scenes and print their tables."""
    print(
        f"Selective ReID benchmark, refresh_s = {REFRESH_S:g}, embedding width {DIM}: "
        "full embeddings vs selective ReID."
    )
    for scene_name in SCENES:
        print()
        print(f"{scene_name} scene:")
        print(render(run(scene_name)))
    print()
    print("call_reduction is 100 * (1 - sel_calls / full_calls); HOTA_delta is selective - full.")


if __name__ == "__main__":
    main()
