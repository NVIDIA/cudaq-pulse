# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every MLIR example of the docs parses, and each dialect's page names its ops.

The examples are the ``.. code-block:: mlir`` blocks of the pages under
``docs/`` and the ```` ```mlir ```` fences of the descriptions in the ODS
files, which the build copies into the generated dialect reference pages.
The built ``cudaq-pulse-opt`` reads each one and verifies it, as it reads a
file. An example that is a module is read as it is. Any other is read as the
body of a module: its ``func.func`` and ``classical.callable`` operations at
the top of the module, and its other operations, in their order, in the body
of a function of no arguments. An example writes every value it uses, so a
reader can paste it into a file and run it.

The overview page of each dialect names every operation the ODS files define
for it, so a new operation is placed in its overview as well as in its
generated reference entry.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from tests import _tools

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_DIALECTS = _ROOT / "core" / "mlir" / "include" / "cudaq-pulse" / "Dialect"
pytestmark = pytest.mark.skipif(
    not (_DOCS.is_dir() and _DIALECTS.is_dir()), reason="needs the source tree"
)

# The page that gives the overview of each dialect, by its name.
OVERVIEWS = {
    "pulse": "architecture/pulse_dialect.rst",
    "classical": "architecture/classical_dialect.rst",
    "simulation": "architecture/simulation_dialects.rst",
    "qop": "architecture/simulation_dialects.rst",
    "cudm": "architecture/simulation_dialects.rst",
}

_BLOCK = re.compile(r"^(\s*)\.\. code-block:: mlir\s*$")
_FENCE = re.compile(r"^[ \t]*```mlir\n(.*?)^[ \t]*```", re.M | re.S)
# The operations that a statement of an example that is no module stands for
# at the top of the module.
_AT_TOP = ("func.func", "classical.callable")
_DIALECT = re.compile(r'^def (\w+)Dialect : Dialect \{\s*let name = "(\w+)";', re.M)
# An operation: `def X : PulseOp<"drive"`, `def X : Op<SimulationDialect, "expectation"`.
_OPERATION = re.compile(r'^def \w+\s*:\s*(?:(\w+)Op<|Op<(\w+)Dialect,\s*)"(\w+)"', re.M)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _rst_blocks(text: str) -> list[tuple[int, str]]:
    """(line, text) of each ``code-block:: mlir`` of the page *text*, at any depth."""
    lines = text.splitlines()
    found = []
    for i, line in enumerate(lines):
        m = _BLOCK.match(line)
        if not m:
            continue
        depth, k = len(m.group(1)), i + 1
        while k < len(lines) and lines[k].strip().startswith(":") and _indent(lines[k]) > depth:
            k += 1
        body = []
        for inner in lines[k:]:
            if inner.strip() and _indent(inner) <= depth:
                break
            body.append(inner)
        found.append((i + 1, textwrap.dedent("\n".join(body)).strip("\n") + "\n"))
    return found


def examples() -> list[tuple[str, str]]:
    """(where, text) of each MLIR example of the pages and of the ODS files."""
    found = []
    for page in sorted(_DOCS.rglob("*.rst")):
        for line, block in _rst_blocks(page.read_text(encoding="utf-8")):
            found.append((f"{page.relative_to(_ROOT).as_posix()}:{line}", block))
    for file in sorted(_DIALECTS.rglob("*.td")):
        text = file.read_text(encoding="utf-8")
        for m in _FENCE.finditer(text):
            where = f"{file.relative_to(_ROOT).as_posix()}:{text.count(chr(10), 0, m.start()) + 1}"
            found.append((where, textwrap.dedent(m.group(1)).strip("\n") + "\n"))
    return found


def statements(text: str) -> list[list[str]]:
    """The lines of each statement at the top of the example *text*. One
    begins on a line that is not indented and does not close a region; a
    comment above it is its own."""
    found: list[list[str]] = []
    comments: list[str] = []
    for line in text.splitlines():
        if line.startswith("//"):
            comments.append(line)
        elif line[:1] not in ("", " ", "\t", "}") or not found:
            found.append([*comments, line])
            comments = []
        else:
            found[-1] += [*comments, line]
            comments = []
    if comments:
        found.append(comments)
    return found


def _head(statement: list[str]) -> str:
    return next((line for line in statement if not line.startswith("//")), "")


def as_module(text: str) -> str:
    """The module the example *text* is read as."""
    found = statements(text)
    if any(_head(s).startswith("module") for s in found):
        return text
    top = ["\n".join(s) for s in found if _head(s).startswith(_AT_TOP)]
    inside = ["\n".join(s) for s in found if not _head(s).startswith(_AT_TOP)]
    module = "module {\n"
    if top:
        module += textwrap.indent("\n".join(top), "  ") + "\n"
    if inside:
        body = textwrap.indent("\n".join(inside), "    ")
        module += f"  func.func @example() {{\n{body}\n    return\n  }}\n"
    return module + "}\n"


def driver() -> str:
    """The built cudaq-pulse-opt: in this checkout's build tree, or on PATH."""
    for build in ("dev", "docs"):
        built = _ROOT / "build" / build / "bin" / "cudaq-pulse-opt"
        if built.exists() and os.access(built, os.X_OK):
            return str(built)
    found = shutil.which("cudaq-pulse-opt")
    if found is None:
        _tools.missing("cudaq-pulse-opt", "cudaq-pulse-opt is neither built here nor on PATH")
    return found


def operations() -> dict[str, list[str]]:
    """The operations the ODS files define, by the name of their dialect."""
    texts = [file.read_text(encoding="utf-8") for file in sorted(_DIALECTS.rglob("*.td"))]
    names = {m.group(1): m.group(2) for text in texts for m in _DIALECT.finditer(text)}
    found: dict[str, list[str]] = {}
    for text in texts:
        for m in _OPERATION.finditer(text):
            dialect = names[m.group(1) or m.group(2)]
            found.setdefault(dialect, []).append(f"{dialect}.{m.group(3)}")
    return found


_EXAMPLES = examples()


def test_there_are_examples_of_every_dialect():
    used = {m.group(1) for _, text in _EXAMPLES for m in re.finditer(r"\b([a-z]+)\.[a-z_]+", text)}
    assert set(OVERVIEWS) <= used, set(OVERVIEWS) - used


def test_an_example_is_read_inside_a_module_unless_it_is_one():
    example = (
        "// A callee, a declaration and a body.\n"
        "classical.callable @f {x}\n"
        "func.func private @g() {\n"
        "  return\n"
        "}\n"
        "%a = arith.constant 1 : i64\n"
        "// Its own comment.\n"
        "scf.if %c {\n"
        "} else {\n"
        "}\n"
    )
    assert as_module(example) == (
        "module {\n"
        "  // A callee, a declaration and a body.\n"
        "  classical.callable @f {x}\n"
        "  func.func private @g() {\n"
        "    return\n"
        "  }\n"
        "  func.func @example() {\n"
        "    %a = arith.constant 1 : i64\n"
        "    // Its own comment.\n"
        "    scf.if %c {\n"
        "    } else {\n"
        "    }\n"
        "    return\n"
        "  }\n"
        "}\n"
    )
    whole = "// A module.\nmodule attributes {pulse.moves} {\n}\n"
    assert as_module(whole) == whole


def test_a_block_inside_a_list_is_read_to_the_end_of_its_indent():
    page = (
        "- An item:\n"
        "\n"
        "  .. code-block:: mlir\n"
        "     :caption: one\n"
        "\n"
        "     %a = arith.constant 1 : i64\n"
        "       // deeper\n"
        "\n"
        "  The item goes on.\n"
    )
    assert _rst_blocks(page) == [(3, "%a = arith.constant 1 : i64\n  // deeper\n")]


def test_each_operation_is_found_under_its_dialect():
    found = operations()
    assert set(found) == set(OVERVIEWS)
    assert {"pulse.drive", "pulse.call", "pulse.get_coupling_line"} <= set(found["pulse"])
    assert found["simulation"] == ["simulation.expectation"]
    assert "cudm.create_elementary_op" in found["cudm"]


@pytest.mark.parametrize(("where", "text"), _EXAMPLES, ids=[where for where, _ in _EXAMPLES])
def test_the_example_parses_and_verifies(where, text):
    result = subprocess.run(
        [driver(), "-"],
        input=as_module(text),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"{where}:\n{text}\n{result.stderr[-3000:]}"


@pytest.mark.parametrize("dialect", sorted(OVERVIEWS))
def test_the_overview_of_each_dialect_names_each_of_its_operations(dialect):
    page = _DOCS / OVERVIEWS[dialect]
    named = set(re.findall(r"``([\w.]+)``", page.read_text(encoding="utf-8")))
    missing = sorted(set(operations()[dialect]) - named)
    assert not missing, f"{page.relative_to(_ROOT)} does not name {missing}"
