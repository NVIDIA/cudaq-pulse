# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/targets/cat_qubits/cat_chain.rst runs what it shows, and the
shipped system ``cat_chain:N`` is what the page and the registry say."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.test_tutorials import code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_PAGE = _ROOT / "docs" / "targets" / "cat_qubits" / "cat_chain.rst"


@pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")
def test_the_page_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    namespace: dict = {"__name__": "cat_chain_page"}
    blocks = code_blocks(_PAGE)
    assert len(blocks) >= 7
    for number, (_, code, shown) in enumerate(blocks, 1):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(
                compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), namespace
            )
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert shown is not None, f"block {number} has no output block"
        assert printed == shown, f"block {number}: printed {printed!r}, the page shows {shown!r}"


@pytest.mark.level0
@pytest.mark.parametrize("count", [1, 3])
def test_the_name_and_the_function_build_one_system(count):
    from cudaq_pulse.quantum_systems.cat import CatModel, cat_chain, two_photon_exchange

    named = pulse.quantum_system(f"cat_chain:{count}")
    built = cat_chain(count)
    assert named.name == built.name == f"cat_chain:{count}"
    assert named == built and named.fingerprint == built.fingerprint
    assert isinstance(named.model, CatModel)
    assert dict(named.model.cats) == {2 * k: 2 * k + 1 for k in range(count)}
    labels = [q.label for q in named.physical_qudits.values()]
    cats = [label for k in range(count) for label in (f"C{k}", f"B{k}")]
    assert labels == cats + [f"A{k}{k + 1}" for k in range(count - 1)]
    assert [c.operator for c in named.couplings] == [two_photon_exchange] * count
    assert len(named.residual_zz) == 2 * (count - 1)
    assert named.control_system is None
    # By name, a system file holds the name; built, the whole system.
    assert pulse.QuantumSystem.from_dict(json.loads(json.dumps(named.as_dict()))) == named
    assert pulse.QuantumSystem.from_dict(json.loads(json.dumps(built.as_dict()))) == built


@pytest.mark.parametrize(
    "spec", ["cat_chain", "cat_chain:three", "cat_chain:0", "cat_chain:03", "cat_chain:²"]
)
def test_a_name_it_cannot_build_is_refused(spec):
    with pytest.raises(pulse.InvalidValueError, match="needs a cat count of 1 or more"):
        pulse.quantum_system(spec)


def test_the_name_loads_the_cat_module_only_when_it_is_looked_up():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "pulse.quantum_system('transmon_lattice:2')\n"
        "assert 'cat_chain' in pulse.quantum_systems.available_quantum_systems()\n"
        "assert 'cudaq_pulse.quantum_systems.cat' not in sys.modules\n"
        "pulse.quantum_system('cat_chain:1')\n"
        "assert 'cudaq_pulse.quantum_systems.cat' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
