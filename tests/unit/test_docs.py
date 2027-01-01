"""Every Python block in the README and the guides runs, with the output shown.

The blocks of one file run in order and share their names. A ``text`` block that
directly follows a Python block is the output that block must print. A block that
starts with ``# Not run here`` needs a model, a camera or a video, and is skipped.
"""

import contextlib
import io
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import tracky

ROOT = Path(__file__).resolve().parents[2]
GUIDES = [
    "choose-a-tracker",
    "command-line",
    "config",
    "deployment",
    "motion-noise",
    "moving-cameras",
    "presets",
    "quickstart",
    "reid",
    "rotated-boxes",
    "tools",
]
FILES = ["README.md", *(f"docs/{guide}.md" for guide in GUIDES)]
REPOSITORY = "https://github.com/GirinChutia/tracky/blob/main/"
LINK = re.compile(r"\]\(([^)#\s]*)(?:#([^)\s]*))?\)")
HEADING = re.compile(r"^#+ (.+)$", re.MULTILINE)
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def examples(text: str) -> list[tuple[int, str, str | None]]:
    """``(line, code, expected output or None)`` of every Python block."""
    blocks = list(FENCE.finditer(text))
    found = []
    for block, after in zip(blocks, [*blocks[1:], None], strict=True):
        if block[1] != "python" or block[2].startswith("# Not run here"):
            continue
        expected = None
        if after and after[1] == "text" and not text[block.end() : after.start()].strip():
            expected = after[2]
        found.append((text.count("\n", 0, block.start()) + 2, block[2], expected))
    return found


class YOLO:
    """Stands in for ``ultralytics.YOLO``, which the README uses: one box that moves right."""

    def __init__(self, weights: str) -> None:
        """Ignore ``weights``."""

    def __call__(self, video: str, *, stream: bool, conf: float) -> Iterator[SimpleNamespace]:
        """Three frames of results."""
        assert stream
        for x in (100, 105, 110):
            rows = np.array([[x, 50, x + 40, 130, 0.9, 0]], dtype=np.float32)
            tensor = SimpleNamespace(cpu=lambda rows=rows: SimpleNamespace(numpy=lambda: rows))
            boxes = SimpleNamespace(
                data=tensor,
                xyxy=SimpleNamespace(
                    cpu=lambda rows=rows: SimpleNamespace(numpy=lambda: rows[:, :4])
                ),
                conf=SimpleNamespace(
                    cpu=lambda rows=rows: SimpleNamespace(numpy=lambda: rows[:, 4])
                ),
                cls=SimpleNamespace(
                    cpu=lambda rows=rows: SimpleNamespace(numpy=lambda: rows[:, 5])
                ),
            )
            yield SimpleNamespace(boxes=boxes)


@pytest.mark.parametrize("name", FILES)
def test_examples_run_and_print_what_is_shown(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "from tracky.draw import" in (ROOT / name).read_text(encoding="utf-8"):
        pytest.importorskip("skia")
    monkeypatch.chdir(tmp_path)  # some examples save files
    detector = ModuleType("ultralytics")
    detector.YOLO = YOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", detector)
    found = examples((ROOT / name).read_text(encoding="utf-8"))
    assert found, f"no Python blocks in {name}"
    namespace: dict[str, object] = {}
    for line, code, expected in found:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            # The padding makes a traceback point at the line in the Markdown file.
            exec(compile("\n" * (line - 1) + code, str(ROOT / name), "exec"), namespace)
        if expected is not None:
            assert output.getvalue() == expected, f"output of the block at {name}:{line}"


def anchors(page: Path) -> set[str]:
    """The anchors GitHub gives the headings of ``page``."""
    text = FENCE.sub("", page.read_text(encoding="utf-8"))
    return {
        re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in HEADING.findall(text)
    }


INTERNAL_DOCS = {ROOT / "docs/PLAN.md", ROOT / "docs/STATUS.md"}
INTERNAL_DOC_DIRS = {ROOT / "docs/decisions"}


def _is_internal_doc(page: Path) -> bool:
    return page in INTERNAL_DOCS or any(parent in INTERNAL_DOC_DIRS for parent in page.parents)


def test_links_point_to_files_and_headings_that_exist() -> None:
    pages = [
        p
        for p in [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), ROOT / "benchmarks/README.md"]
        if not _is_internal_doc(p)
    ]
    for page in pages:
        for link, anchor in LINK.findall(page.read_text(encoding="utf-8")):
            if link.startswith(REPOSITORY):
                target = ROOT / link.removeprefix(REPOSITORY)
            elif "://" in link:
                continue
            else:
                # PyPI shows the README on its own, where relative links lead nowhere.
                assert not link or page != ROOT / "README.md", f"relative link in README: {link}"
                target = page.parent / link if link else page
            assert target.exists(), f"{page.name}: {link}"
            assert not _is_internal_doc(target), f"{page.name} links to gitignored doc: {link}"
            if anchor and target.suffix == ".md":
                assert anchor in anchors(target), f"{page.name}: {link}#{anchor}"


def test_every_guide_is_in_the_docs_index() -> None:
    index = (ROOT / "docs/README.md").read_text(encoding="utf-8")
    for page in ROOT.glob("docs/*.md"):
        if _is_internal_doc(page):
            continue
        assert page.name == "README.md" or f"({page.name})" in index, page.name


def test_changelog_describes_this_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {tracky.__version__}\n" in changelog


def test_readme_example_tracks_the_box(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = ModuleType("ultralytics")
    detector.YOLO = YOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", detector)
    _, code, _ = examples((ROOT / "README.md").read_text(encoding="utf-8"))[0]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(code, {})
    lines = output.getvalue().splitlines()
    assert [line.split("]")[0] for line in lines] == ["[", "[1", "[1"]
