from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str

def _eval(
    gt_ids: list[npt.NDArray[np.int64]],
    gt_boxes: list[npt.NDArray[np.float64]],
    pred_ids: list[npt.NDArray[np.int64]],
    pred_boxes: list[npt.NDArray[np.float64]],
    geometry: str,
    iou_threshold: float,
) -> tuple[list[float], list[int]]: ...
def _eval_sequences(
    gt_ids: list[npt.NDArray[np.int64]],
    gt_boxes: list[npt.NDArray[np.float64]],
    pred_ids: list[npt.NDArray[np.int64]],
    pred_boxes: list[npt.NDArray[np.float64]],
    sequence_lengths: list[int],
    geometry: str,
    iou_threshold: float,
) -> tuple[list[float], list[int]]: ...
def _eval_mot(
    gt_path: str, pred_path: str, iou_threshold: float
) -> tuple[list[float], list[int]]: ...
def _copy_array(array: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...

class _Engine:
    def __init__(
        self,
        *,
        strong: float,
        weak: float,
        new_track: float,
        strong_per_tenfold: float,
        new_track_per_tenfold: float,
        # 0 axis-aligned, 1 oriented.
        geometry: int = 0,
        # 0 ConstantVelocity: [position, velocity, detection, start position,
        #   start velocity noise] or [position, velocity, detection, start position,
        #   start velocity noise, noise_by_score, noise_score_scale, noise_score_floor,
        #   freeze_lost_size]
        # 1 AverageVelocity: [steps]
        # 2 Stationary: []
        motion: tuple[int, list[float]],
        replay_gaps: bool,  # only with motion 0
        # (detection bits, track state bits, terms, min_similarity,
        # min_similarity_per_tenfold, prefer). Terms are (0, buffer) IoU predicted,
        # (1, 0.0) Score, (2, buffer) IoU last seen, (3, 0.0) BBSI, (4, 0.0) Appearance,
        # (5, 0.0) HeightOverlap.
        # Track state bits are tentative (1), confirmed (2), lost (4) and reentry (8).
        # prefer holds (kind, a, b, c): 0 Direction (per_radian, steps, min_shift),
        # 1 AppearanceFloor (max_distance, min_iou, 0), 2 AppearanceBonus
        # (weight, boost, 0), 3 Confidence (weight, 0, 0), 4 Shape (weight, 0, 0),
        # 5 Mahalanobis (weight, 0, 0). At most one of each kind.
        stages: list[
            tuple[
                int,
                int,
                list[tuple[int, float]],
                float,
                float,
                list[tuple[int, float, float, float]],
            ]
        ],
        confirm_hits: int,
        max_unseen_s: float,
        new_track_max_iou: float,
        max_tracks: int,
        edge_margin: float,
        edge_unseen_s: float,
        fade_s: float,
        fade_to: float,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
        reentry_unseen_s: float = 0.0,
        reentry_margin: float = 0.0,
        reentry_min_pan: float = 0.35,
        reentry_pan_tau_s: float = 3.0,
        image_size: tuple[float, float] | None = None,
        fps: float | None = None,
        # (keep, by_score, refresh_s) of the appearance memory; None if no stage uses
        # appearance.
        appearance: tuple[float, bool, float] | None = None,
        # (class_id, strong, weak, new_track, confirm_hits, max_unseen_s, edge_unseen_s,
        # fade_s, fade_to, new_track_max_iou), with None where a field is not overridden.
        per_class: list[
            tuple[
                int,
                float | None,
                float | None,
                float | None,
                int | None,
                float | None,
                float | None,
                float | None,
                float | None,
                float | None,
            ]
        ] = ...,
        class_groups: list[list[int]] = ...,
        meta: bytes | None = None,
        custom: list[Callable[..., Any]] = ...,
    ) -> None: ...
    def _reconfigure(
        self,
        *,
        strong: float,
        weak: float,
        new_track: float,
        strong_per_tenfold: float,
        new_track_per_tenfold: float,
        # 0 axis-aligned, 1 oriented.
        geometry: int = 0,
        # 0 ConstantVelocity: [position, velocity, detection, start position,
        #   start velocity noise] or [position, velocity, detection, start position,
        #   start velocity noise, noise_by_score, noise_score_scale, noise_score_floor,
        #   freeze_lost_size]
        # 1 AverageVelocity: [steps]
        # 2 Stationary: []
        motion: tuple[int, list[float]],
        replay_gaps: bool,  # only with motion 0
        # (detection bits, track state bits, terms, min_similarity,
        # min_similarity_per_tenfold, prefer). Terms are (0, buffer) IoU predicted,
        # (1, 0.0) Score, (2, buffer) IoU last seen, (3, 0.0) BBSI, (4, 0.0) Appearance,
        # (5, 0.0) HeightOverlap.
        # Track state bits are tentative (1), confirmed (2), lost (4) and reentry (8).
        # prefer holds (kind, a, b, c): 0 Direction (per_radian, steps, min_shift),
        # 1 AppearanceFloor (max_distance, min_iou, 0), 2 AppearanceBonus
        # (weight, boost, 0), 3 Confidence (weight, 0, 0), 4 Shape (weight, 0, 0),
        # 5 Mahalanobis (weight, 0, 0). At most one of each kind.
        stages: list[
            tuple[
                int,
                int,
                list[tuple[int, float]],
                float,
                float,
                list[tuple[int, float, float, float]],
            ]
        ],
        confirm_hits: int,
        max_unseen_s: float,
        new_track_max_iou: float,
        max_tracks: int,
        edge_margin: float,
        edge_unseen_s: float,
        fade_s: float,
        fade_to: float,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
        reentry_unseen_s: float = 0.0,
        reentry_margin: float = 0.0,
        reentry_min_pan: float = 0.35,
        reentry_pan_tau_s: float = 3.0,
        image_size: tuple[float, float] | None = None,
        # (keep, by_score, refresh_s) of the appearance memory; None if no stage uses
        # appearance.
        appearance: tuple[float, bool, float] | None = None,
        # (class_id, strong, weak, new_track, confirm_hits, max_unseen_s, edge_unseen_s,
        # fade_s, fade_to, new_track_max_iou), with None where a field is not overridden.
        per_class: list[
            tuple[
                int,
                float | None,
                float | None,
                float | None,
                int | None,
                float | None,
                float | None,
                float | None,
                float | None,
                float | None,
            ]
        ] = ...,
        class_groups: list[list[int]] = ...,
        meta: bytes,
        custom: list[Callable[..., Any]] = ...,
    ) -> None: ...
    # Input arrays must not be written to until this call returns.
    def update(
        self,
        dets: npt.NDArray[np.float32],
        time: float | None,
        camera: npt.NDArray[np.float64] | None = None,  # [2, 3], any memory layout
        embeddings: npt.NDArray[np.float32] | None = None,  # [N, D]
    ) -> tuple[
        npt.NDArray[np.int64],  # ids [M]
        npt.NDArray[np.float32],  # boxes [M, 4] or [M, 5] when oriented
        npt.NDArray[np.float32],  # scores [M]
        npt.NDArray[np.int32],  # class_ids [M]
        npt.NDArray[np.int32],  # det_index [M]
        npt.NDArray[np.uint8],  # states [M]
        npt.NDArray[np.float32],  # age_s [M]
        npt.NDArray[np.float32],  # unseen_s [M]
    ]: ...
    # Input arrays must not be written to until this call returns.
    def update_with_embedder(
        self,
        dets: npt.NDArray[np.float32],
        time: float | None,
        camera: npt.NDArray[np.float64] | None = None,  # [2, 3], any memory layout
        image: object = None,
        embedder: Callable[[object, npt.NDArray[np.float32]], npt.ArrayLike] | None = None,
    ) -> tuple[
        npt.NDArray[np.int64],  # ids [M]
        npt.NDArray[np.float32],  # boxes [M, 4] or [M, 5] when oriented
        npt.NDArray[np.float32],  # scores [M]
        npt.NDArray[np.int32],  # class_ids [M]
        npt.NDArray[np.int32],  # det_index [M]
        npt.NDArray[np.uint8],  # states [M]
        npt.NDArray[np.float32],  # age_s [M]
        npt.NDArray[np.float32],  # unseen_s [M]
    ]: ...
    def reset(self) -> None: ...
    def stats(self) -> tuple[int, int, int, int, int, int, int, int, int]: ...
    def _save_state(self) -> tuple[bytes, bytes]: ...
    def _restore_state(self, state: bytes) -> None: ...

class _CameraMotion:
    def __init__(self, size: int) -> None: ...
    def update(
        self, image: npt.NDArray[np.uint8], boxes: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], bool]: ...
    def reset(self) -> None: ...

def _crops(
    image: npt.NDArray[np.uint8], boxes: npt.NDArray[np.float64], height: int, width: int
) -> npt.NDArray[np.uint8]: ...
