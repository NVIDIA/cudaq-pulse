# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write each tutorial's code as one Python script, in docs/tutorials/scripts/.

The tutorials are the pages of docs/tutorials/ and of each target's
docs/targets/<target>/tutorials/; their scripts are all in one folder, so
no two tutorials share a file name. A use-case tutorial with a tab for each
target (a ``tab-set`` with ``:sync-group: target``) has one script per
target, ``<page>-<target id>.py``: the blocks outside the tabs and those of
that target's tabs, as a reader of that tab runs them.

Usage: python tools/tutorial-scripts.py [--check]

A script holds the code its page runs, read the way tests/test_tutorials.py
reads it: the page's Python code blocks and literalincludes in order, those
with the class ``continues`` joined to the next, and none with ``fragment``.
Each block starts a ``# %%`` cell named for its section, and what the page
shows it printing follows it as comments. Blocks the page runs only with a
GPU (``gpu``), with matplotlib (``viz``) or with CUDA-Q QEC (``cudaq-qec``)
run under an ``if`` that is false without them, so the script runs anywhere.
A page that imports an example module it links finds it in the clone's
examples/ or beside the script.

With --check, write nothing and exit 1 if a script is missing, stale, or
has no page.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import textwrap
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = _ROOT / "docs" / "tutorials"
SCRIPTS = TUTORIALS / "scripts"
DOCS = _ROOT / "docs"
_SITE = "https://nvidia.github.io/cudaq-pulse"
_EXAMPLE_LINK = re.compile(r":example:`(?P<path>[^`<>]+\.py)`")
_HEADING = re.compile(r"^(=+|-+|~+|\^+)$")
_DIRECTIVE = re.compile(r"\s*\.\. (?:code-block:: (python)|literalinclude:: \S+)\s*$")

_HEADER = """\
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
\"\"\"{title}: the code of the tutorial, as one script.

{url}

Generated from docs/{page}.rst by tools/tutorial-scripts.py: edit
the page, not this file.
\"\"\"
"""

_NEEDS = {
    "gpu": (
        "GPU",
        "Blocks under ``if GPU:`` need the GPU runtime (Linux, an NVIDIA GPU and\n"
        '# ``pip install "cudaq-pulse[cu12]"`` or ``[cu13]``).',
        "def _gpu_runtime_loads() -> bool:\n"
        "    from cudaq_pulse.runtime import require_gpu_runtime\n\n"
        "    try:\n"
        "        require_gpu_runtime()\n"
        "    except Exception:\n"
        "        return False\n"
        "    return True\n\n\n"
        "GPU = _gpu_runtime_loads()",
    ),
    "viz": (
        "VIZ",
        'Blocks under ``if VIZ:`` need matplotlib (``pip install "cudaq-pulse[viz]"``).',
        'VIZ = importlib.util.find_spec("matplotlib") is not None',
    ),
    "cudaq-qec": (
        "CUDAQ_QEC",
        "Blocks under ``if CUDAQ_QEC:`` need CUDA-Q QEC (``pip install cudaq-qec-cu12``,\n"
        "# or ``cudaq-qec-cu13`` next to ``cudaq-pulse[cu13]``) and the GPU runtime.",
        'CUDAQ_QEC = GPU and importlib.util.find_spec("cudaq_qec") is not None',
    ),
}


def _tutorial_test():
    test = _ROOT / "tests" / "test_tutorials.py"
    spec = importlib.util.spec_from_file_location("_tutorial_pages", test)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def folders() -> list[Path]:
    """The folders of tutorial pages: the use-case tutorials, then each target's."""
    return [TUTORIALS, *sorted(DOCS.glob("targets/*/tutorials"))]


def pages() -> list[Path]:
    # A page with ``:orphan:`` is the old address of a tutorial that moved.
    found = [
        p
        for folder in folders()
        for p in folder.glob("*.rst")
        if p.name != "index.rst" and ":orphan:" not in p.read_text()
    ]
    return sorted(found, key=lambda p: p.stem)


def scripts() -> dict[Path, tuple[Path, str | None]]:
    """Each script to write, with its page and the target it is for (``None``
    for a page without target tabs)."""
    test = _tutorial_test()
    found = {}
    for page in pages():
        for target in test.targets(page) or [None]:
            name = f"{page.stem}-{target}.py" if target else f"{page.stem}.py"
            found[SCRIPTS / name] = (page, target)
    return found


def _title_and_sections(page: Path, target: str | None = None) -> tuple[str, list[str]]:
    """The page's title, and the section each Python block that runs as code
    (each ``code_blocks(page, target)`` entry) sits in, in order."""
    lines = page.read_text().splitlines()
    title, headings = "", []
    for i, line in enumerate(lines):
        if i and _HEADING.match(line) and len(line) >= len(lines[i - 1].strip()) > 0:
            if not lines[i - 1].startswith(" "):
                headings.append((i, lines[i - 1].strip()))
                title = title or lines[i - 1].strip()
    sections = []
    for start in _tutorial_test().code_block_lines(page, target):
        sections.append(next((name for at, name in reversed(headings) if at < start), ""))
    return title, sections


def script(page: Path, target: str | None = None) -> str:
    """The script of *page*, or of *target*'s tabs of it."""
    test = _tutorial_test()
    blocks = test.code_blocks(page, target)
    title, sections = _title_and_sections(page, target)
    assert len(sections) == len(blocks), f"{page.name}: {len(sections)} sections, {len(blocks)}"
    text = page.read_text()
    # A target's script imports what its own blocks import.
    code_text = "\n".join(code for _, code, _ in blocks) if target else text

    cells: list[str] = []
    needs: set[str] = set()
    last_section = None
    for (classes, code, shown), section in zip(blocks, sections, strict=True):
        if "fragment" in classes:
            continue
        block_needs = [need for need in _NEEDS if need in classes]
        if "cudaq-qec" in block_needs:
            block_needs = ["cudaq-qec"]
        needs.update(block_needs)
        guards = [_NEEDS[need][0] for need in block_needs]
        if guards:
            code = f"if {' and '.join(guards)}:\n" + textwrap.indent(code, "    ")
        if shown:
            # An abridged block is not the printout line for line.
            says = (
                "Prints, wrapped here, with ... for text left out"
                if "abridged" in classes
                else "Prints"
            )
            code += f"\n\n# {says}:\n" + "\n".join(f"#   {line}".rstrip() for line in shown)
        if section != last_section:
            code = f"# %% {section}\n{code}"
            last_section = section
        cells.append(code)

    preamble = []
    imported = []
    for linked in sorted({m["path"] for m in _EXAMPLE_LINK.finditer(text)}):
        module = Path(linked).stem
        if re.search(rf"^\s*(?:from {module} import|import {module}\b)", code_text, flags=re.M):
            imported.append((module, Path(linked).parent.as_posix()))
    if imported:
        names = " and ".join(f"examples/{d}/{m}.py" for m, d in imported)
        # In a clone the script is docs/tutorials/scripts/<page>.py, so its
        # fourth parent is the clone. .parent stops at the root, so a script
        # saved higher up, as ~/<page>.py, still runs; parents[3] would raise
        # IndexError there.
        lines = [
            f"# The page imports {names}. Run this script from a",
            "# clone of the repository, or save that file beside it.",
            '_EXAMPLES = Path(__file__).resolve().parent.parent.parent.parent / "examples"',
        ]
        for directory in dict.fromkeys(d for _, d in imported):
            lines.append(f'sys.path.insert(0, str(_EXAMPLES / "{directory}"))')
        preamble.append("\n".join(lines))
    # CUDA-Q QEC's guard reads the GPU's.
    if "cudaq-qec" in needs:
        needs.add("gpu")
    for need in (n for n in _NEEDS if n in needs):
        _, note, definition = _NEEDS[need]
        preamble.append(f"# {note}\n{definition}")

    imports = []
    if any(n in needs for n in ("viz", "cudaq-qec")):
        imports.append("import importlib.util")
    if imported:
        imports += ["import sys", "from pathlib import Path"]
    docname = page.relative_to(DOCS).with_suffix("").as_posix()
    url = f"{_SITE}/{docname}.html"
    if target:
        label = next(label for _, label, sync in test.tabs(page) if sync == target)
        title, url = f"{title} ({label})", f"{url}?target={target}"
    head = _HEADER.format(title=title, url=url, page=docname)
    parts = preamble + cells
    if imports:
        parts.insert(0, "\n".join(sorted(imports, key=lambda s: (s.startswith("from"), s))))
    return head + "\n" + "\n\n\n".join(p.rstrip("\n") for p in parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only check the scripts are current")
    args = parser.parse_args()
    found = scripts()
    wanted = {path: script(page, target) for path, (page, target) in found.items()}
    problems = []
    if len({page.stem for page, _ in found.values()}) != len(pages()):
        problems.append("two tutorials share a file name, so they would share a script")
    for path, text in wanted.items():
        if path.is_file() and path.read_text() == text:
            continue
        if args.check:
            state = "stale" if path.exists() else "missing"
            problems.append(f"{path.relative_to(_ROOT)} is {state}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(_ROOT)}")
    for path in sorted(SCRIPTS.glob("*.py")):
        if path not in wanted:
            problems.append(f"{path.relative_to(_ROOT)} has no tutorial page")
    for problem in problems:
        print(f"FAIL {problem}: run python tools/tutorial-scripts.py")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
