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
        motion: tuple[float, float, float, float, float],
        stages: list[tuple[int, int, list[tuple[int, float]], float]],
        confirm_hits: int,
        max_unseen_s: float,
        max_tracks: int,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
        fps: float | None = None,
    ) -> None: ...
    def update(
        self, dets: npt.NDArray[np.float32], time: float | None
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
