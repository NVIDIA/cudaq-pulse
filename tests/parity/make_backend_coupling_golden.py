# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the writing-backends guide's two controller views from Python."""

import ast
import contextlib
import io
import json
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import backends
from cudaq_pulse._target import export

from tests import test_load_coupling_definitions as cz

ROOT = Path(__file__).resolve().parents[2]


class FluxBackend:
    name = "flux"
    coupling_lines = True


def run():
    page = ROOT / "docs/user_guide/writing_backends.rst"
    blocks = runpy.run_path(str(ROOT / "tests/test_tutorials.py"))["code_blocks"]
    source = next(code for _, code, _ in blocks(page) if "def flux_cz" in code)
    system = cz.quantum_system(cz.control_system(coupler_ns=1.5))
    # Target/1 stores the base controller. The Rust builder supplies the coupler's
    # three-cycle placement on the line itself.
    base = cz.quantum_system(cz.control_system(coupler_ns=0.0))
    scope = {"pulse": pulse, "backends": backends, "qs": system, "backend": FluxBackend()}
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        exec(compile(source, str(page), "exec", dont_inherit=True), scope)
    pulses, events = (ast.literal_eval(line) for line in captured.getvalue().splitlines())
    fixture = {
        "pulses": pulses,
        "events": events,
        "rest": scope["rest"],
        "target": export(base, base.control_system),
    }
    (ROOT / "docs/rust/targets/writing_backends_coupling.json").write_text(
        json.dumps(fixture, separators=(",", ":"), sort_keys=True) + "\n",
    )


if __name__ == "__main__":
    run()
