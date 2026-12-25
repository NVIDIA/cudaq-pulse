# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/targets/neutral_atoms/atom_array.rst runs what it shows, and the
shipped system ``atom_array:N`` is what the page and the registry say."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.test_tutorials import code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_PAGE = _ROOT / "docs" / "targets" / "neutral_atoms" / "atom_array.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


def test_the_page_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    namespace: dict = {"__name__": "atom_array_page"}
    blocks = code_blocks(_PAGE)
    assert len(blocks) >= 6
    for number, (_, code, shown) in enumerate(blocks, 1):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(
                compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), namespace
            )
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert shown is not None, f"block {number} has no output block"
        assert printed == shown, f"block {number}: printed {printed!r}, the page shows {shown!r}"


def test_rust_guide_fixture_matches_the_python_systems():
    from tests.parity.make_neutral_atom_guides_golden import FIXTURE, fixture

    actual = json.loads(json.dumps(fixture()))
    assert actual == json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.level0
@pytest.mark.parametrize(("spec", "count"), [("atom_array:4", 4), ("atom_array:5:grid", 5)])
def test_the_name_and_the_function_build_one_system(spec, count):
    from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel
    from cudaq_pulse.systems import atom_array

    named = pulse.quantum_system(spec)
    built = atom_array(count, grid=spec.endswith("grid"))
    assert named.name == built.name == spec
    assert named == built and named.fingerprint == built.fingerprint
    assert named.model == NeutralAtomModel(c6_hz_um6=862.69e9)
    assert [q.site for q in named.physical_qudits.values()] == list(range(count))
    assert named.control_system is None
    # By name, a system file holds the name; built, the whole system.
    assert pulse.QuantumSystem.from_dict(json.loads(json.dumps(named.as_dict()))) == named
    assert pulse.QuantumSystem.from_dict(json.loads(json.dumps(built.as_dict()))) == built


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("atom_array", "needs an atom count of 1 or more"),
        ("atom_array:four", "needs an atom count of 1 or more"),
        ("atom_array:0", "needs an atom count of 1 or more"),
        ("atom_array:04", "needs an atom count of 1 or more"),
        ("atom_array:\u00b2", "needs an atom count of 1 or more"),
        ("atom_array:\u0663", "needs an atom count of 1 or more"),
        ("atom_array:4:ring", "is a row or a grid"),
        ("atom_array:4:", "is a row or a grid"),
    ],
)
def test_a_name_it_cannot_build_is_refused(spec, message):
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.quantum_system(spec)


def test_the_name_loads_the_neutral_atom_module_only_when_it_is_looked_up():
    import subprocess

    code = (
        "import sys, cudaq_pulse as pulse\n"
        "pulse.quantum_system('transmon_lattice:2')\n"
        "assert 'atom_array' in pulse.systems.available_quantum_systems()\n"
        "assert 'cudaq_pulse.quantum_systems.neutral_atom' not in sys.modules\n"
        "pulse.quantum_system('atom_array:2')\n"
        "assert 'cudaq_pulse.quantum_systems.neutral_atom' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
