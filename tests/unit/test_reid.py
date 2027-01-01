"""``tracky.reid``: crops against a slow NumPy reference, the crop rules, the ONNX embedder.

The embedder tests build a tiny ONNX model with the ``onnx`` package, and run it with
onnxruntime. Where onnxruntime is not available, for example on some free-threaded
builds, those tests are skipped with the reason.
"""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import contextlib
import importlib
import importlib.util
import io
import pickle
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from reference.reid import crops as reference_crops
from tracky import _core, reid

ROOT = Path(__file__).resolve().parents[2]
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None
NEEDS_ONNX = pytest.mark.skipif(
    not (HAS_ONNXRUNTIME and HAS_ONNX),
    reason="onnxruntime and onnx are both needed; this Python has no wheel for them",
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def random_image(rng: np.random.Generator, height: int, width: int) -> npt.NDArray[np.uint8]:
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def random_boxes(rng: np.random.Generator, height: int, width: int, count: int) -> Any:
    """Boxes that may stick out of the image, and may be smaller than a pixel."""
    x1 = rng.uniform(-0.5 * width, 1.2 * width, count)
    y1 = rng.uniform(-0.5 * height, 1.2 * height, count)
    return np.c_[x1, y1, x1 + rng.uniform(0, width, count), y1 + rng.uniform(0, height, count)]


@pytest.mark.parametrize("seed", range(40))
def test_crops_match_the_reference_within_rounding(seed: int) -> None:
    rng = np.random.default_rng(seed)
    height, width = (int(v) for v in rng.integers(1, 41, 2))
    image = random_image(rng, height, width)
    boxes = random_boxes(rng, height, width, int(rng.integers(1, 6)))
    out_height, out_width = (int(v) for v in rng.integers(1, 17, 2))

    native = reid.crops(image, boxes, (out_height, out_width)).astype(np.float64)
    expected = reference_crops(image, boxes, out_height, out_width)

    # Both round the same exact value, up to float32 error, so they differ by at most half.
    assert np.abs(native - expected).max() <= 0.5 + 1e-3


def test_crops_have_the_requested_shape_and_type() -> None:
    image = random_image(np.random.default_rng(0), 30, 50)
    result = reid.crops(image, [[0, 0, 10, 20], [5, 5, 45, 25], [1, 1, 2, 2]], (16, 8))
    assert result.dtype == np.uint8
    assert result.shape == (3, 16, 8, 3)
    assert result.flags.c_contiguous


def test_default_size_is_256_by_128() -> None:
    image = random_image(np.random.default_rng(1), 300, 200)
    assert reid.crops(image, [[10, 10, 100, 280]]).shape == (1, 256, 128, 3)


def test_whole_image_at_its_own_size_is_a_copy() -> None:
    image = random_image(np.random.default_rng(2), 24, 17)
    result = reid.crops(image, [[0, 0, 17, 24]], (24, 17))
    np.testing.assert_array_equal(result[0], image)


def test_a_one_pixel_box_at_its_own_size_is_that_pixel() -> None:
    # Pixel 10 covers [10, 11), so its centre is 10.5, the centre of the one output pixel.
    image = random_image(np.random.default_rng(3), 20, 20)
    result = reid.crops(image, [[10, 7, 11, 8]], (1, 1))
    np.testing.assert_array_equal(result[0, 0, 0], image[7, 10])


def test_constant_image_stays_constant() -> None:
    image = np.full((37, 23, 3), 141, dtype=np.uint8)
    boxes = [[-5, -5, 30, 40], [3, 4, 4, 5], [0, 0, 23, 37], [100, 100, 200, 200]]
    for size in [(1, 1), (7, 5), (64, 48), (3, 40)]:
        result = reid.crops(image, boxes, size)
        assert set(np.unique(result[:3])) == {141}
        assert set(np.unique(result[3])) == {0}  # outside the image


def test_a_ramp_stays_a_ramp_when_shrunk_and_enlarged() -> None:
    # Column x holds the value x, so the filter at a pixel centre c returns c - 0.5, exactly,
    # as long as the taps do not reach past the image edge.
    columns = np.arange(256, dtype=np.uint8)
    image = np.repeat(columns[None, :, None], 40, axis=0).repeat(3, axis=2)
    box = [40.0, 0.0, 200.0, 40.0]
    for out_width in (20, 128):  # shrink, then enlarge
        result = reid.crops(image, [box], (4, out_width))[0, 0, :, 0].astype(np.float64)
        centres = 40.0 + (np.arange(out_width) + 0.5) * 160.0 / out_width
        assert np.abs(result - (centres - 0.5)).max() <= 0.5 + 1e-3


def test_a_vertical_ramp_stays_a_ramp() -> None:
    rows = np.arange(200, dtype=np.uint8)
    image = np.repeat(rows[:, None, None], 30, axis=1).repeat(3, axis=2)
    result = reid.crops(image, [[0, 20, 30, 120]], (50, 4))[0, :, 0, 0].astype(np.float64)
    centres = 20.0 + (np.arange(50) + 0.5) * 100.0 / 50
    assert np.abs(result - (centres - 0.5)).max() <= 0.5 + 1e-3


def test_a_box_is_clipped_to_the_image() -> None:
    image = random_image(np.random.default_rng(4), 40, 60)
    clipped = reid.crops(image, [[0, 0, 25, 30]], (12, 9))
    stuck_out = reid.crops(image, [[-10, -20, 25, 30]], (12, 9))
    np.testing.assert_array_equal(stuck_out, clipped)
    past_edge = reid.crops(image, [[50, 10, 90, 30]], (12, 9))
    np.testing.assert_array_equal(past_edge, reid.crops(image, [[50, 10, 60, 30]], (12, 9)))


@pytest.mark.parametrize(
    "box",
    [[60, 0, 80, 40], [0, 40, 60, 50], [-30, -30, 0, 0], [5, 5, 5, 20], [5, 5, 20, 5]],
    ids=["right", "below", "corner", "empty width", "empty height"],
)
def test_a_box_with_no_pixel_inside_gives_black(box: list[float]) -> None:
    image = random_image(np.random.default_rng(5), 40, 60)
    np.testing.assert_array_equal(
        reid.crops(image, [box], (6, 4)), np.zeros((1, 6, 4, 3), np.uint8)
    )


def test_a_huge_box_is_the_whole_image() -> None:
    image = random_image(np.random.default_rng(6), 12, 9)
    huge = reid.crops(image, [[-1e300, -1e300, 1e300, 1e300]], (5, 4))
    np.testing.assert_array_equal(huge, reid.crops(image, [[0, 0, 9, 12]], (5, 4)))
    expected = reference_crops(image, np.array([[-1e6, -1e6, 1e6, 1e6]]), 5, 4)
    assert np.abs(huge.astype(np.float64) - expected).max() <= 0.5 + 1e-3


def test_no_boxes_give_an_empty_result() -> None:
    image = random_image(np.random.default_rng(7), 10, 10)
    assert reid.crops(image, np.zeros((0, 4)), (8, 4)).shape == (0, 8, 4, 3)
    assert reid.crops(image, [], (8, 4)).shape == (0, 8, 4, 3)


def test_each_crop_follows_its_box() -> None:
    rng = np.random.default_rng(8)
    image = random_image(rng, 50, 70)
    boxes = random_boxes(rng, 50, 70, 4)
    together = reid.crops(image, boxes, (9, 7))
    for n in range(4):
        np.testing.assert_array_equal(together[n], reid.crops(image, boxes[n : n + 1], (9, 7))[0])


def test_inputs_of_any_layout_and_number_type_give_the_same_crops() -> None:
    rng = np.random.default_rng(9)
    image = random_image(rng, 30, 40)
    boxes = np.array([[3.0, 4.0, 30.0, 25.0], [-2.0, 1.0, 12.0, 20.0]])
    expected = reid.crops(image, boxes, (10, 6))
    spread = np.zeros((30, 80, 3), np.uint8)
    spread[:, ::2] = image
    assert not spread[:, ::2].flags.c_contiguous
    np.testing.assert_array_equal(reid.crops(spread[:, ::2], boxes, (10, 6)), expected)
    np.testing.assert_array_equal(reid.crops(np.asfortranarray(image), boxes, (10, 6)), expected)
    np.testing.assert_array_equal(reid.crops(image, boxes.astype(np.float32), (10, 6)), expected)
    np.testing.assert_array_equal(reid.crops(image, boxes.tolist(), (10, 6)), expected)
    assert reid.crops(image, boxes.astype(np.int64), (10, 6)).shape == (2, 10, 6, 3)


def test_native_crops_accept_fortran_negative_and_odd_layouts() -> None:
    rng = np.random.default_rng(10)
    image = random_image(rng, 12, 16)
    boxes = np.array([[2.0, 1.0, 12.0, 10.0], [-2.0, 1.0, 6.0, 9.0]])
    expected = _core._crops(image, boxes, 6, 4)
    reversed_image = image[::-1].copy()[::-1]
    odd_image = np.ndarray(
        (12, 16, 3), dtype=np.uint8, buffer=bytearray(12 * 49), strides=(49, 3, 1)
    )
    odd_image[:] = image
    odd_boxes = np.ndarray(boxes.shape, dtype=np.float64, buffer=bytearray(128), strides=(37, 9))
    odd_boxes[:] = boxes
    misaligned = np.ndarray(
        boxes.shape, dtype=np.float64, buffer=bytearray(boxes.nbytes + 8), offset=1
    )
    misaligned[:] = boxes
    assert not odd_boxes.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_image.strides[0] < 0
    for given_image, given_boxes in [
        (np.asfortranarray(image), boxes),
        (reversed_image, boxes),
        (odd_image, boxes),
        (image, odd_boxes),
        (image, misaligned),
    ]:
        np.testing.assert_array_equal(_core._crops(given_image, given_boxes, 6, 4), expected)


@pytest.mark.parametrize(
    ("image", "boxes", "size", "message"),
    [
        (np.zeros((4, 4), np.uint8), [[0, 0, 1, 1]], (2, 2), "image must have shape"),
        (np.zeros((4, 4, 4), np.uint8), [[0, 0, 1, 1]], (2, 2), "image must have shape"),
        (np.zeros((4, 4, 3), np.float32), [[0, 0, 1, 1]], (2, 2), "image must be uint8"),
        (np.zeros((0, 4, 3), np.uint8), [[0, 0, 1, 1]], (2, 2), "image must hold pixels"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1]], (2, 2), r"boxes must have shape \[N, 4\]"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1], [3, 0, 1, 2]], (2, 2), r"boxes\[1\] has"),
        (np.zeros((4, 4, 3), np.uint8), [[0, np.nan, 1, 1]], (2, 2), "boxes must be finite"),
        (np.zeros((4, 4, 3), np.uint8), [["a", 0, 1, 1]], (2, 2), "boxes must hold numbers"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1]], (0, 2), r"size must be from 1 to 4096"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1]], (2, 5000), r"size must be from 1 to 4096"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1]], (4,), "size must be"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1]], 8, "size must be"),
        (np.zeros((4, 4, 3), np.uint8), [[0, 0, 1, 1]], (2.5, 2), "size must be"),
    ],
)
def test_wrong_inputs_are_named(
    image: npt.NDArray[Any], boxes: Any, size: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=re.compile(message)):
        reid.crops(image, boxes, size)


def test_import_tracky_loads_no_onnxruntime() -> None:
    # A fresh interpreter, because this process may have loaded onnxruntime already.
    code = (
        "import sys, tracky, tracky.reid\n"
        "print('onnxruntime' in sys.modules, 'onnx' in sys.modules)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout
    assert output.split() == ["False", "False"]


def test_embedder_without_onnxruntime_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # makes the import fail
    with pytest.raises(ImportError, match=re.escape("pip install tracky[onnx]")):
        reid.OnnxEmbedder(b"not a model")


def make_model(
    *,
    batch: int | None = None,
    size: tuple[int, int] = (4, 4),
    dimension: int | None = 3,
    inputs: int = 1,
    output_rank: int = 2,
    overflow: bool = False,
    flatten: bool = False,
) -> bytes:
    """A model that averages each channel over the crop: ``[N, 3, H, W]`` to ``[N, 3]``.

    Options change it to something the embedder must refuse, or to make the output
    infinite.
    """
    onnx: Any = pytest.importorskip("onnx")
    helper, tensor_proto = onnx.helper, onnx.TensorProto
    graph_inputs = [
        helper.make_tensor_value_info(
            "images", tensor_proto.FLOAT, [batch or "N", 3, size[0], size[1]]
        )
    ]
    if inputs == 2:
        graph_inputs.append(helper.make_tensor_value_info("extra", tensor_proto.FLOAT, ["N"]))
    output_shape: list[Any] = ["N", dimension] if output_rank == 2 else ["N", 3, size[0], size[1]]
    output = helper.make_tensor_value_info("embedding", tensor_proto.FLOAT, output_shape)
    nodes = [helper.make_node("ReduceMean", ["images"], ["pooled"], axes=[2, 3], keepdims=0)]
    nodes.append(helper.make_node("Identity", ["pooled"], ["embedding"]))
    if output_rank == 4:
        nodes = [helper.make_node("Identity", ["images"], ["embedding"])]
    if flatten:
        # Returns the crops themselves, flattened in their order, so a test can see them.
        nodes = [helper.make_node("Flatten", ["images"], ["embedding"], axis=1)]
    initializers: list[Any] = []
    if overflow:
        initializers.append(helper.make_tensor("big", tensor_proto.FLOAT, [], [1e30]))
        nodes = [
            helper.make_node("Mul", ["images", "big"], ["scaled"]),
            helper.make_node("Mul", ["scaled", "big"], ["huge"]),
            helper.make_node("ReduceMean", ["huge"], ["pooled"], axes=[2, 3], keepdims=0),
            helper.make_node("Identity", ["pooled"], ["embedding"]),
        ]
    graph = helper.make_graph(nodes, "tiny", graph_inputs, [output], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return bytes(model.SerializeToString())


def write_model(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "tiny.onnx"
    path.write_bytes(data)
    return path


def channel_means(pixels: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
    """What the tiny model returns: each channel's mean over the normalised crop."""
    scaled = pixels.astype(np.float64) / 255
    normal = (scaled - IMAGENET_MEAN) / IMAGENET_STD
    return normal.mean(axis=(1, 2))


@NEEDS_ONNX
def test_embedder_averages_the_normalised_crops(tmp_path: Path) -> None:
    rng = np.random.default_rng(10)
    image = random_image(rng, 30, 40)
    boxes = random_boxes(rng, 30, 40, 5)
    embedder = reid.OnnxEmbedder(write_model(tmp_path, make_model(size=(6, 4))), size=(6, 4))
    result = embedder(image, boxes)
    assert result.dtype == np.float32
    assert result.shape == (5, 3)
    expected = channel_means(reid.crops(image, boxes, (6, 4)))
    np.testing.assert_allclose(result, expected, atol=1e-4)


@NEEDS_ONNX
def test_bgr_frames_are_flipped_before_the_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    bgr = random_image(rng, 20, 20)
    boxes = [[0, 0, 20, 20], [5, 2, 15, 18]]
    path = write_model(tmp_path, make_model(size=(8, 8)))
    flipped = reid.OnnxEmbedder(path, size=(8, 8), bgr=True)(bgr, boxes)
    plain = reid.OnnxEmbedder(path, size=(8, 8))(bgr[..., ::-1], boxes)
    np.testing.assert_allclose(flipped, plain, atol=1e-6)


@NEEDS_ONNX
def test_fixed_batch_is_padded_and_cut(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    image = random_image(rng, 30, 30)
    boxes = random_boxes(rng, 30, 30, 5)  # 5 crops in runs of 2: the last run has one
    path = write_model(tmp_path, make_model(batch=2, size=(4, 4)))
    result = reid.OnnxEmbedder(path, size=(4, 4))(image, boxes)
    assert result.shape == (5, 3)
    np.testing.assert_allclose(result, channel_means(reid.crops(image, boxes, (4, 4))), atol=1e-4)


@NEEDS_ONNX
def test_batch_option_splits_a_free_batch(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    image = random_image(rng, 30, 30)
    boxes = random_boxes(rng, 30, 30, 7)
    embedder = reid.OnnxEmbedder(
        write_model(tmp_path, make_model(size=(4, 4))), size=(4, 4), batch=3
    )
    np.testing.assert_allclose(
        embedder(image, boxes), channel_means(reid.crops(image, boxes, (4, 4))), atol=1e-4
    )


@NEEDS_ONNX
def test_no_boxes_give_an_empty_embedding(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    embedder = reid.OnnxEmbedder(path, size=(4, 4))
    result = embedder(np.zeros((9, 9, 3), np.uint8), np.zeros((0, 4)))
    assert result.shape == (0, 3)
    assert result.dtype == np.float32


@NEEDS_ONNX
def test_unknown_dimension_is_found_with_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # onnxruntime infers the width of this model, so the width is made open here to test
    # the search for it: one run on a blank crop.
    original = reid.OnnxEmbedder._check_model

    def open_width(self: reid.OnnxEmbedder) -> tuple[str, int | None, int | None]:
        name, batch, _ = original(self)
        return name, batch, None

    monkeypatch.setattr(reid.OnnxEmbedder, "_check_model", open_width)
    path = write_model(tmp_path, make_model(size=(4, 4)))
    embedder = reid.OnnxEmbedder(path, size=(4, 4))
    assert embedder.dimension is None
    result = embedder(np.zeros((9, 9, 3), np.uint8), np.zeros((0, 4)))
    assert result.shape == (0, 3)
    assert embedder.dimension == 3


@NEEDS_ONNX
def test_known_dimension_is_reported(tmp_path: Path) -> None:
    embedder = reid.OnnxEmbedder(write_model(tmp_path, make_model(size=(4, 4))), size=(4, 4))
    assert embedder.dimension == 3


@NEEDS_ONNX
def test_providers_are_passed_on(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    embedder = reid.OnnxEmbedder(path, size=(4, 4), providers=["CPUExecutionProvider"])
    assert embedder(np.zeros((9, 9, 3), np.uint8), [[0, 0, 9, 9]]).shape == (1, 3)


@NEEDS_ONNX
def test_model_bytes_are_accepted() -> None:
    embedder = reid.OnnxEmbedder(make_model(size=(4, 4)), size=(4, 4))
    assert embedder(np.zeros((9, 9, 3), np.uint8), [[0, 0, 9, 9]]).shape == (1, 3)


@NEEDS_ONNX
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"size": (8, 8)}, "takes crops with height 8, but size is"),
        ({"inputs": 2}, "one input and one output"),
        ({"output_rank": 4}, r"output must be \[N, D\]"),
    ],
)
def test_models_that_do_not_fit_are_refused(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    path = write_model(tmp_path, make_model(**{"size": (4, 4), **kwargs}))
    with pytest.raises(ValueError, match=message):
        reid.OnnxEmbedder(path, size=(4, 4))


@NEEDS_ONNX
def test_non_finite_output_is_refused(tmp_path: Path) -> None:
    embedder = reid.OnnxEmbedder(
        write_model(tmp_path, make_model(size=(4, 4), overflow=True)), size=(4, 4)
    )
    with pytest.raises(ValueError, match="not finite"):
        embedder(np.full((9, 9, 3), 255, np.uint8), [[0, 0, 9, 9]])


@NEEDS_ONNX
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"std": (0.2, 0.0, 0.2)}, "std must be above zero"),
        ({"mean": (0.5, 0.5)}, "mean must be three finite numbers"),
        ({"batch": 0}, "batch must be a whole number"),
    ],
)
def test_bad_arguments_are_named(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    with pytest.raises(ValueError, match=message):
        reid.OnnxEmbedder(path, size=(4, 4), **kwargs)


def guide_examples() -> list[tuple[str, str | None]]:
    """The Python blocks of ``docs/reid.md``, with the output shown after each one.

    A block whose first line is a comment starting "Not run" is left out: it needs a
    tracker or a model that this test does not have.
    """
    text = (ROOT / "docs" / "reid.md").read_text(encoding="utf-8")
    fence = re.compile(r"^```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
    blocks = list(fence.finditer(text))
    found: list[tuple[str, str | None]] = []
    for block, after in zip(blocks, [*blocks[1:], None], strict=True):
        if block[1] != "python" or block[2].startswith("# Not run"):
            continue
        shown = None
        if after and after[1] == "text" and not text[block.end() : after.start()].strip():
            shown = after[2]
        found.append((block[2], shown))
    return found


def test_guide_examples_run_and_print_what_is_shown(tmp_path: Path) -> None:
    examples = guide_examples()
    assert len(examples) == 2
    namespace: dict[str, object] = {}
    for code, shown in examples:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, "docs/reid.md", "exec"), namespace)
        if shown is not None:
            assert output.getvalue() == shown


class Recorder:
    """Wraps an onnxruntime session, and records what the embedder asks of it."""

    def __init__(self, session: Any, providers: Any) -> None:
        """Wrap ``session``, which was created with ``providers``."""
        self._session = session
        self.providers_given = providers
        self.run_sizes: list[int] = []
        self.fallback_disabled = False

    def get_inputs(self) -> Any:
        """The session's inputs."""
        return self._session.get_inputs()

    def get_outputs(self) -> Any:
        """The session's outputs."""
        return self._session.get_outputs()

    def get_providers(self) -> Any:
        """The providers in use."""
        return self._session.get_providers()

    def disable_fallback(self) -> None:
        """Record the call, and pass it on."""
        self.fallback_disabled = True
        self._session.disable_fallback()

    def run(self, names: Any, feeds: dict[str, npt.NDArray[Any]]) -> Any:
        """Record the batch size of the run, and pass it on."""
        self.run_sizes.append(len(next(iter(feeds.values()))))
        return self._session.run(names, feeds)


def record_sessions(monkeypatch: pytest.MonkeyPatch) -> list[Recorder]:
    """Make every onnxruntime session the embedder creates a ``Recorder``."""
    ort = importlib.import_module("onnxruntime")
    real = ort.InferenceSession
    created: list[Recorder] = []

    def factory(path: Any, providers: Any = None, **kwargs: Any) -> Recorder:
        recorder = Recorder(real(path, providers=providers, **kwargs), providers)
        created.append(recorder)
        return recorder

    monkeypatch.setattr(ort, "InferenceSession", factory)
    return created


def normalised_flat(pixels: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    """The crops as the embedder feeds them, flattened: float32, RGB, ImageNet normalised.

    The arithmetic is the same as the embedder's, so the values are equal bit for bit.
    """
    mean = IMAGENET_MEAN.astype(np.float32)
    std = IMAGENET_STD.astype(np.float32)
    scaled = pixels.astype(np.float32) / np.float32(255)
    normal = (scaled - mean) / std
    return normal.transpose(0, 3, 1, 2).reshape(len(pixels), -1)


@NEEDS_ONNX
def test_model_sees_the_crops_in_order_and_normalised(tmp_path: Path) -> None:
    rng = np.random.default_rng(20)
    image = random_image(rng, 30, 40)
    boxes = random_boxes(rng, 30, 40, 4)
    path = write_model(tmp_path, make_model(flatten=True, size=(4, 4), dimension=48))
    result = reid.OnnxEmbedder(path, size=(4, 4))(image, boxes)
    np.testing.assert_array_equal(result, normalised_flat(reid.crops(image, boxes, (4, 4))))


@NEEDS_ONNX
def test_model_sees_crops_that_are_not_flipped_or_rotated(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    image = random_image(rng, 30, 30)
    boxes = [[2, 3, 20, 25], [0, 0, 30, 30]]
    path = write_model(tmp_path, make_model(flatten=True, size=(5, 5), dimension=75))
    result = reid.OnnxEmbedder(path, size=(5, 5))(image, boxes)
    np.testing.assert_array_equal(result, normalised_flat(reid.crops(image, boxes, (5, 5))))


@NEEDS_ONNX
def test_providers_are_passed_to_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = record_sessions(monkeypatch)
    path = write_model(tmp_path, make_model(size=(4, 4)))
    reid.OnnxEmbedder(path, size=(4, 4), providers=["CPUExecutionProvider"])
    assert created[0].providers_given == ["CPUExecutionProvider"]
    assert created[0].fallback_disabled


@NEEDS_ONNX
def test_a_provider_that_is_not_in_use_is_refused(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    with pytest.raises(ValueError, match=r"NoSuchProvider.*available") as caught:
        reid.OnnxEmbedder(path, size=(4, 4), providers=["NoSuchProvider"])
    assert "CPUExecutionProvider" in str(caught.value)


@NEEDS_ONNX
def test_a_provider_pair_is_checked_by_name(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    embedder = reid.OnnxEmbedder(path, size=(4, 4), providers=[("CPUExecutionProvider", {})])
    assert embedder(np.zeros((9, 9, 3), np.uint8), [[0, 0, 9, 9]]).shape == (1, 3)
    with pytest.raises(ValueError, match="NoSuchProvider"):
        reid.OnnxEmbedder(path, size=(4, 4), providers=[("NoSuchProvider", {})])


@NEEDS_ONNX
def test_a_string_is_not_read_as_a_list_of_letters(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    with pytest.raises(ValueError, match="not the string"):
        reid.OnnxEmbedder(path, size=(4, 4), providers="CPUExecutionProvider")  # type: ignore[arg-type]


@NEEDS_ONNX
def test_batch_option_limits_each_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created = record_sessions(monkeypatch)
    rng = np.random.default_rng(22)
    image = random_image(rng, 30, 30)
    boxes = random_boxes(rng, 30, 30, 7)
    path = write_model(tmp_path, make_model(size=(4, 4)))
    reid.OnnxEmbedder(path, size=(4, 4), batch=3)(image, boxes)
    assert created[-1].run_sizes == [3, 3, 1]


@NEEDS_ONNX
def test_dummy_run_pads_to_a_fixed_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The width is opened, so that the embedder must find it with one dummy run. The model
    # takes batches of 2 only, so the dummy run must be padded to 2.
    created = record_sessions(monkeypatch)
    original = reid.OnnxEmbedder._check_model

    def open_width(self: reid.OnnxEmbedder) -> tuple[str, int | None, int | None]:
        name, batch, _ = original(self)
        return name, batch, None

    monkeypatch.setattr(reid.OnnxEmbedder, "_check_model", open_width)
    path = write_model(tmp_path, make_model(batch=2, size=(4, 4)))
    embedder = reid.OnnxEmbedder(path, size=(4, 4))
    assert embedder(np.zeros((9, 9, 3), np.uint8), np.zeros((0, 4))).shape == (0, 3)
    assert embedder.dimension == 3
    assert created[-1].run_sizes == [2]


@NEEDS_ONNX
def test_fallback_to_the_cpu_is_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created = record_sessions(monkeypatch)
    reid.OnnxEmbedder(write_model(tmp_path, make_model(size=(4, 4))), size=(4, 4))
    assert created[0].fallback_disabled


def test_none_for_boxes_is_refused() -> None:
    with pytest.raises(ValueError, match="boxes must be given"):
        reid.crops(np.zeros((4, 4, 3), np.uint8), None)


def test_bgr_must_be_a_bool(tmp_path: Path) -> None:
    path = write_model(tmp_path, make_model(size=(4, 4)))
    with pytest.raises(ValueError, match="bgr must be True or False"):
        reid.OnnxEmbedder(path, size=(4, 4), bgr=1)  # type: ignore[arg-type]


def test_a_request_too_large_for_memory_raises_memory_error() -> None:
    # 3 000 000 crops of 4096 by 4096 is about 150 TB: refused before anything is allocated.
    with pytest.raises(MemoryError):
        reid.crops(np.zeros((2, 2, 3), np.uint8), np.zeros((3_000_000, 4)), (4096, 4096))


@NEEDS_ONNX
def test_an_embedder_cannot_be_pickled(tmp_path: Path) -> None:
    embedder = reid.OnnxEmbedder(write_model(tmp_path, make_model(size=(4, 4))), size=(4, 4))
    with pytest.raises(TypeError):
        pickle.dumps(embedder)
