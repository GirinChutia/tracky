"""Every Python example in the API design runs, in order."""

import re
from pathlib import Path

import pytest

DESIGN = Path(__file__).parents[2] / "docs" / "decisions" / "0002-python-api.md"


def test_design_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not DESIGN.exists():
        pytest.skip("internal design record is not present")
    blocks = re.findall(r"^```python\n(.*?)^```", DESIGN.read_text("utf-8"), re.M | re.S)
    assert len(blocks) >= 4
    monkeypatch.chdir(tmp_path)  # one example saves a file
    names: dict[str, object] = {}
    for number, block in enumerate(blocks):
        exec(compile(block, f"{DESIGN.name} block {number}", "exec"), names)
