# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/targets/cat_qubits/target.rst runs what it shows and draws what it says.

The page's code that runs today prints what its output blocks show, as a
tutorial page's does; its planned code has the class ``fragment`` and is not
run. The page's text holds no number of its own: each is a substitution
of ``target.inc``, which ``docs/targets/cat_qubits/figures/target.py``
writes from the library and the page's own code. Each figure has both
themes and the page's ``:alt:`` as its description, and is what that script
draws. The table of what is built and what is planned is one file, which every page
that shows it includes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_transmon_surface17_page import _prose
from tests.test_tutorial_figures import _desc, _themed_figures, same_figure
from tests.test_tutorials import _abridges, code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_TARGET = _DOCS / "targets" / "cat_qubits"
_PAGE = _TARGET / "target.rst"
_TABLE = _TARGET / "status.inc"
_INCLUDE = _TARGET / "target.inc"
_SCRIPT = _TARGET / "figures" / "target.py"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


def test_the_page_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    namespace: dict = {"__name__": "cat_qubits_page"}
    ran = 0
    for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
        if "fragment" in classes:
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(
                compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), namespace
            )
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert shown is not None, f"block {number} has no output block"
        same = _abridges(shown, printed) if "abridged" in classes else printed == shown
        assert same, f"block {number}: printed {printed!r}, its output block shows {shown!r}"
        ran += 1
    assert ran >= 3


def test_the_planned_code_is_marked_and_not_run():
    blocks = code_blocks(_PAGE)
    planned = [code for classes, code, _ in blocks if "fragment" in classes]
    # The planned names appear only in code that is not run.
    for name in ("expectation(", "measure_xx"):
        assert any(name in code for code in planned), name
        assert not any(name in code for classes, code, _ in blocks if "fragment" not in classes)


def test_the_text_holds_no_number_of_its_own():
    words = re.findall(r"[\w.-]*\d[\w.-]*", _prose(_PAGE.read_text()))
    # 0 and 1 are the ancilla's outcomes, which the page names in words.
    typed = sorted({w.strip(".-") for w in words} - {"0", "1"})
    assert typed == [], (
        f"the page's text gives {typed} itself; give each as a substitution that "
        f"{_SCRIPT.name} writes into {_INCLUDE.name}"
    )


def test_every_substitution_of_the_page_is_in_the_include():
    page = _PAGE.read_text()
    defined = set(re.findall(r"^\.\. \|([\w-]+)\| replace::", _INCLUDE.read_text(), flags=re.M))
    used = set(re.findall(r"\|([\w-]+)\|", _prose(page, substitutions=True)))
    assert used and used <= defined, f"not in {_INCLUDE.name}: {sorted(used - defined)}"
    assert f".. include:: {_INCLUDE.name}" in page


def _includes(page: Path) -> set[Path]:
    """The files *page* includes, resolved."""
    found = re.findall(r"^\.\. include:: (\S+)$", page.read_text(), flags=re.M)
    return {(page.parent / name).resolve() for name in found}


def test_the_table_of_what_is_built_is_one_file_that_the_pages_include():
    including = sorted(
        str(page.relative_to(_DOCS))
        for page in _DOCS.rglob("*.rst")
        if _TABLE.resolve() in _includes(page)
    )
    assert including == [
        "status.rst",
        "targets/cat_qubits/cat_chain.rst",
        "targets/cat_qubits/target.rst",
        "targets/cat_qubits/tutorials/storage_mode.rst",
    ]
    text = _TABLE.read_text()
    assert "list-table" in text and "Built" in text and "Planned" in text


def test_each_figure_has_both_themes_and_the_page_says_what_it_shows():
    figures = list(_themed_figures(_PAGE))
    assert len(figures) >= 6
    for light, alt in figures:
        dark = light.with_name(f"{light.stem}-dark{light.suffix}")
        assert light.exists() and dark.exists(), f"{light.name} needs both files"
        for svg in (light, dark):
            title, desc = _desc(svg)
            assert title and desc, f"{svg.name} has no title or description"
            assert alt == " ".join(desc.split()), (
                f"the :alt: of {light.name} is not its description; run "
                f"python {_SCRIPT.relative_to(_ROOT)} and copy the description"
            )
            assert "<image" not in svg.read_text(), f"{svg.name} embeds an image"


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib")
def test_the_include_and_the_figures_are_what_the_script_writes(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        "PULSE_FIGURES_DIR": str(tmp_path),
        "MPLBACKEND": "Agg",
    }
    env.setdefault("MPLCONFIGDIR", str(tmp_path / "mpl"))
    env.pop("CUDAQ_PULSE_QUANTUM_SYSTEM", None)
    result = subprocess.run(
        [sys.executable, _SCRIPT.name],
        cwd=_SCRIPT.parent,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    update = f"run python {_SCRIPT.relative_to(_ROOT)}"
    assert (tmp_path / _INCLUDE.name).read_text() == _INCLUDE.read_text(), (
        f"{_INCLUDE.name} is not what the library says now; {update}"
    )
    drawn = sorted(tmp_path.glob("*.svg"))
    used = {light.name for light, _ in _themed_figures(_PAGE)}
    assert {svg.name for svg in drawn if not svg.stem.endswith("-dark")} == used
    for svg in drawn:
        committed = _SCRIPT.parent / svg.name
        assert committed.exists(), f"{_SCRIPT.name} draws {svg.name}, which is not committed"
        assert same_figure(svg.read_text(), committed.read_text()), (
            f"{svg.name} is not what {_SCRIPT.name} draws now; {update}"
        )
