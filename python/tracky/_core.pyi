import numpy as np
import numpy.typing as npt

__version__: str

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
        # 0 ConstantVelocity: [position, velocity, detection, start position,
        #   start velocity noise]
        # 1 AverageVelocity: [steps]
        # 2 Stationary: []
        motion: tuple[int, list[float]],
        replay_gaps: bool,  # only with motion 0
        # (detection bits, track state bits, terms, min_similarity,
        # min_similarity_per_tenfold, prefer). Terms are (0, buffer) IoU predicted,
        # (1, 0.0) Score, (2, buffer) IoU last seen, (3, 0.0) BBSI. prefer holds at
        # most one (per_radian, steps, min_shift).
        stages: list[
            tuple[int, int, list[tuple[int, float]], float, float, list[tuple[float, int, float]]]
        ],
        confirm_hits: int,
        max_unseen_s: float,
        max_tracks: int,
        edge_margin: float,
        edge_unseen_s: float,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
        image_size: tuple[float, float] | None = None,
        fps: float | None = None,
    ) -> None: ...
    def update(
        self,
        dets: npt.NDArray[np.float32],
        time: float | None,
        camera: npt.NDArray[np.float64] | None = None,  # [2, 3], any memory layout
    ) -> tuple[
        npt.NDArray[np.int64],  # ids [M]
        npt.NDArray[np.float32],  # boxes [M, 4]
        npt.NDArray[np.float32],  # scores [M]
        npt.NDArray[np.int32],  # class_ids [M]
        npt.NDArray[np.int32],  # det_index [M]
        npt.NDArray[np.uint8],  # states [M]
        npt.NDArray[np.float32],  # age_s [M]
        npt.NDArray[np.float32],  # unseen_s [M]
    ]: ...
    def reset(self) -> None: ...
    def stats(self) -> tuple[int, int, int, int, int, int, int]: ...

class _CameraMotion:
    def __init__(self, size: int) -> None: ...
    def update(
        self, image: npt.NDArray[np.uint8], boxes: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], bool]: ...
    def reset(self) -> None: ...
