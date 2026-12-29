"""Every Python block in the README and the guides runs, with the output shown.

The blocks of one file run in order and share their names. A ``text`` block that
directly follows a Python block is the output that block must print.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

import tracky

ROOT = Path(__file__).resolve().parents[2]
FILES = ["README.md", "docs/quickstart.md", "docs/config.md", "docs/motion-noise.md"]
REPOSITORY = "https://github.com/GirinChutia/tracky/blob/main/"
LINK = re.compile(r"\]\(([^)#\s]+)")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def examples(text: str) -> list[tuple[int, str, str | None]]:
    """``(line, code, expected output or None)`` of every Python block."""
    blocks = list(FENCE.finditer(text))
    found = []
    for block, after in zip(blocks, [*blocks[1:], None], strict=True):
        if block[1] != "python":
            continue
        expected = None
        if after and after[1] == "text" and not text[block.end() : after.start()].strip():
            expected = after[2]
        found.append((text.count("\n", 0, block.start()) + 2, block[2], expected))
    return found


@pytest.mark.parametrize("name", FILES)
def test_examples_run_and_print_what_is_shown(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # some examples save files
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


def test_links_point_to_files_that_exist() -> None:
    pages = [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), ROOT / "benchmarks/README.md"]
    for page in pages:
        for link in LINK.findall(page.read_text(encoding="utf-8")):
            if link.startswith(REPOSITORY):
                assert (ROOT / link.removeprefix(REPOSITORY)).exists(), f"{page.name}: {link}"
            elif "://" not in link:
                # PyPI shows the README on its own, where relative links lead nowhere.
                assert page != ROOT / "README.md", f"relative link in the README: {link}"
                assert (page.parent / link).exists(), f"{page.name}: {link}"


def test_changelog_describes_this_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {tracky.__version__}\n" in changelog
