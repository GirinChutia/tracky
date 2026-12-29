"""Look for long stretches of our code that also appear in other projects.

Usage: ``python tools/similarity.py SOURCES [OURS ...]``

``SOURCES`` has one folder per project. The report names our lines and the project,
and never shows the other project's code, so that nobody has to read it. See
"Release" in CONTRIBUTING.md.

Two comparisons:

- ``words`` keeps names, numbers and operators, and drops keywords and punctuation.
  It works across languages and finds copied or translated code.
- ``shape`` replaces every name by a placeholder and only compares files of the same
  language. It finds code that was copied and then renamed.
"""

import argparse
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OURS = ["crates", "python", "benchmarks", "tests/reference"]
LANGUAGE = {".py": "python", ".pyx": "python", ".rs": "rust"} | dict.fromkeys(
    [".c", ".cc", ".cpp", ".h", ".hpp"], "c"
)
# Tokens in a row that must agree before a stretch is reported.
LENGTH = {"words": 14, "shape": 50}

PYTHON_SKIP = r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|\#[^\n]*'
OTHER_SKIP = r"/\*[\s\S]*?\*/|//[^\n]*"
STRING = r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
TOKEN = r"(?P<name>[A-Za-z_]\w*)|(?P<number>\d[\w.]*)|(?P<sign>[-+*/<>=!&|%^]+)|(?P<other>[^\s\w])"
KEYWORDS = (
    "and as assert auto bool break class const continue def double elif else enum f32 f64 "
    "false float fn for from if impl import in int is let match mod mut none not null or pass "
    "pub raise ref return self size_t static std struct true use usize i32 u32 i64 u64 void "
    "while with yield"
)
Stream = tuple[list[str], list[int]]


def streams(path: Path) -> dict[str, Stream]:
    """The tokens of a file and their line numbers, for each comparison."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    skip = PYTHON_SKIP if LANGUAGE[path.suffix] == "python" else OTHER_SKIP
    words: Stream = ([], [])
    shape: Stream = ([], [])
    keywords = frozenset(KEYWORDS.split())
    line, last = 1, 0
    for token in re.finditer(f"{skip}|{STRING}|{TOKEN}", text):
        line += text.count("\n", last, token.start())
        last = token.start()
        kind, value = token.lastgroup, token[0].lower()
        if kind is None:  # a comment or a string
            continue
        keyword = value in keywords
        if kind != "other" and not keyword:
            words[0].append(value)
            words[1].append(line)
        shape[0].append("name" if kind == "name" and not keyword else value)
        shape[1].append(line)
    return {"words": words, f"shape {LANGUAGE[path.suffix]}": shape}


def windows(kind: str, tokens: list[str]) -> list[tuple[str, ...]]:
    """Every run of tokens of the length used for this comparison."""
    size = LENGTH[kind.split(maxsplit=1)[0]]
    return [tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]


def code_files(folder: Path) -> list[Path]:
    """The source files below a folder, or the file itself."""
    files = [folder] if folder.is_file() else sorted(folder.rglob("*"))
    return [f for f in files if f.suffix in LANGUAGE and f.is_file()]


def shared(folder: Path, ours: dict[str, frozenset[tuple[str, ...]]]) -> dict[str, set[object]]:
    """Which of our windows also appear in this project."""
    found: dict[str, set[object]] = defaultdict(set)
    for path in code_files(folder):
        for kind, (tokens, _) in streams(path).items():
            if kind in ours:
                found[kind].update(ours[kind].intersection(windows(kind, tokens)))
    return dict(found)


def main() -> None:
    """Print every stretch of our code that another project has too."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("sources", type=Path)
    parser.add_argument("ours", type=Path, nargs="*", default=[ROOT / name for name in OURS])
    options = parser.parse_args()

    files = {f: streams(f) for folder in options.ours for f in code_files(folder)}
    known: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for by_kind in files.values():
        for kind, (tokens, _) in by_kind.items():
            known[kind].update(windows(kind, tokens))
    frozen = {kind: frozenset(found) for kind, found in known.items()}
    projects = sorted(p for p in options.sources.iterdir() if p.is_dir())
    if not projects or not files:
        parser.error("found no projects or none of our files")

    reports = []
    with ProcessPoolExecutor(4) as pool:
        results = pool.map(shared, projects, repeat(frozen))
        for project, found in zip(projects, results, strict=True):
            for path, by_kind in files.items():
                for kind, (tokens, lines) in by_kind.items():
                    size, start = LENGTH[kind.split(maxsplit=1)[0]], None
                    hits = [w in found.get(kind, ()) for w in windows(kind, tokens)]
                    for i, hit in enumerate([*hits, False]):
                        if hit and start is None:
                            start = i
                        elif not hit and start is not None:
                            end = i + size - 2
                            place = f"{path}:{lines[start]}-{lines[end]}"
                            reports.append((kind, end - start + 1, place, project.name))
                            start = None

    print(f"{len(files)} of our files against {len(projects)} projects")
    for kind, length, place, name in sorted(reports, key=lambda r: (r[0], -r[1])):
        print(f"{kind:13} {length:4} tokens  {place}  {name}")
    print(f"{len(reports)} shared stretches")


if __name__ == "__main__":
    main()
