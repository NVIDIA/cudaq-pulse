# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The example of "Coupling lines" in docs/user_guide/writing_backends.rst
runs as written and prints what the page shows: a backend's two reads of a
program that holds coupling lines, ``backends._coupling_pulses`` and the
export of ``backends._without_coupling_lines``."""

from __future__ import annotations

import ast
import contextlib
import io
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import backends

from tests import test_load_coupling_definitions as cz


class FluxBackend:
    name = "flux"
    coupling_lines = True


def test_the_example_of_the_backend_page_prints_what_the_page_shows(tmp_path):
    """The flux CZ of "Coupling lines" in docs/user_guide/writing_backends.rst,
    run as written on the page, prints the lists its comments show."""
    page = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "writing_backends.rst"
    blocks = page.read_text().split(".. code-block:: python")
    block = next(b for b in blocks if "def flux_cz" in b)
    code = []
    for line in block.split("\n")[1:]:
        if line and not line.startswith("   "):
            break
        code.append(line[3:])
    source = "\n".join(code)
    shown: list[str] = []
    for line in code:
        text = line.strip()
        if text.startswith("# ["):
            shown.append(text[2:])
        elif text.startswith("#  ") and shown:
            shown[-1] += " " + text[2:].strip()
    script = tmp_path / "flux_cz_example.py"
    script.write_text(source + "\n")
    control = cz.control_system(coupler_ns=1.5)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(
            str(script),
            init_globals={
                "pulse": pulse,
                "backends": backends,
                "qs": cz.quantum_system(control),
                "backend": FluxBackend(),
            },
        )
    assert len(shown) == 2
    assert [ast.literal_eval(line) for line in printed.getvalue().splitlines()] == [
        ast.literal_eval(line) for line in shown
    ]
