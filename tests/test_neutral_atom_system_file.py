# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A system file holds atoms: ``NeutralAtomModel`` as ``{"kind":
"neutral_atom", "c6_hz_um6": ...}`` and ``FluorescenceReadout`` as
``{"kind": "fluorescence", "error_1to0": ..., "error_0to1": ...}``, the
keywords each is made with, read back equal with the same fingerprint, in
format ``cudaq-pulse.system/1``. A file without atoms loads none of the
neutral-atom module."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import DispersiveReadout, Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout, NeutralAtomModel

_C6 = 862.69e9
_W = 2 * math.pi * 1e6 * 1e-9


def _atoms(distance_um=5.0, *, readout=None, model=None):
    return pulse.quantum_system(
        name="atom-pair",
        qudits={
            k: PhysicalQudit(
                k,
                None,
                t1_us=150.0,
                t2_star_us=4.0,
                drive=Drive(amplitude_scale_rad_per_ns=_W),
                readout=readout,
                site=k,
            )
            for k in range(2)
        },
        sites=[(0.0, 0.0), (distance_um, 0.0)],
        model=NeutralAtomModel(c6_hz_um6=_C6) if model is None else model,
        clock_ghz=1.0,
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(clock_ghz=1.0, drive_lines=[DriveLine(range(2), broadcast=True)])
            ]
        ),
    )


def _through_json(data):
    return json.loads(json.dumps(data))


@pytest.mark.level0
def test_the_model_and_the_readout_round_trip_with_their_keywords():
    qs = _atoms(readout=FluorescenceReadout(error_1to0=0.02, error_0to1=0.01))
    data = _through_json(qs.as_dict())
    assert data["format"] == "cudaq-pulse.system/1"
    assert data["model"] == {"kind": "neutral_atom", "c6_hz_um6": _C6}
    assert data["qudits"][0]["readout"] == {
        "kind": "fluorescence",
        "error_1to0": 0.02,
        "error_0to1": 0.01,
    }
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs and read.fingerprint == qs.fingerprint
    assert read.model == NeutralAtomModel(c6_hz_um6=_C6)
    assert read.physical_qudits[1].readout == FluorescenceReadout(error_1to0=0.02, error_0to1=0.01)
    assert read.sites == qs.sites


def test_a_saved_file_loads_and_simulates_the_blockade(tmp_path):
    qs = _atoms()
    path = tmp_path / "atoms.json"
    path.write_text(json.dumps(qs.as_dict(), indent=1))
    read = pulse.QuantumSystem.load(path)
    assert read == qs

    @pulse.kernel
    def laser(atoms, duration):
        drive(get_drive_line(*atoms), square(duration, 1.0))  # noqa: F821

    pi_ns = round(math.pi / (math.sqrt(2) * _W))
    rho = [
        pulse.simulate(laser, system.qudits[0:2], pi_ns * pulse.ns).density_matrix
        for system in (qs, read)
    ]
    assert np.allclose(rho[0], rho[1], atol=1e-12)
    # Blockaded at 5 um: one excitation shared, almost none in both.
    assert rho[1][3, 3].real < 1e-3


def test_fluorescence_errors_are_not_read_as_a_dispersive_confusion():
    data = _through_json(_atoms(readout=FluorescenceReadout(error_1to0=0.3)).as_dict())
    read = pulse.QuantumSystem.from_dict(data)
    readout = read.physical_qudits[0].readout
    assert type(readout) is FluorescenceReadout
    assert (readout.error_1to0, readout.error_0to1) == (0.3, 0.0)


def test_a_dispersive_readout_still_reads_its_two_errors_as_a_confusion():
    qs = pulse.quantum_system(
        name="one",
        qudits={0: PhysicalQudit(0, 5e9, 50.0, 30.0, readout=DispersiveReadout(frequency_hz=7e9))},
    )
    data = _through_json(qs.as_dict())
    data["qudits"][0]["readout"].pop("confusion", None)
    data["qudits"][0]["readout"] |= {"error_1to0": 0.02, "error_0to1": 0.01}
    confusion = pulse.QuantumSystem.from_dict(data).physical_qudits[0].readout.confusion
    assert np.allclose(confusion, [[0.99, 0.01], [0.02, 0.98]])


@pytest.mark.parametrize(
    ("change", "path", "message"),
    [
        (lambda d: d["model"].pop("c6_hz_um6"), "model.c6_hz_um6", "is missing"),
        (lambda d: d["model"].update(levels={"0": 3}), "model.levels", "is not a known key"),
        (lambda d: d["model"].update(c6_hz_um6=-1.0), "model.c6_hz_um6", "positive finite"),
        (lambda d: d["model"].update(c6_hz_um6="862.69e9"), "model.c6_hz_um6", "a number"),
        (lambda d: d["model"].update(kind="rydberg"), "model.kind", "must be one of"),
        (
            lambda d: d["qudits"][0]["readout"].update(error_0to1=1.5),
            "qudits[0].readout.error_0to1",
            "is not a finite number in [0, 1]",
        ),
        (
            lambda d: d["qudits"][0]["readout"].update(confusion=[[1, 0], [0, 1]]),
            "qudits[0].readout.confusion",
            "is not a known key",
        ),
    ],
)
def test_a_file_s_atom_problems_are_named_at_their_paths(change, path, message):
    data = _through_json(_atoms(readout=FluorescenceReadout(error_1to0=0.02)).as_dict())
    change(data)
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    found = {p.path: p for p in error.value.problems}
    assert path in found, list(found)
    assert message in found[path].message or message in str(error.value)


def test_a_file_without_atoms_loads_no_neutral_atom_module(tmp_path):
    path = tmp_path / "transmons.json"
    path.write_text(json.dumps(pulse.quantum_system("transmon_lattice:2").as_dict()))
    code = (
        "import sys, cudaq_pulse as pulse\n"
        f"pulse.QuantumSystem.load({str(path)!r}).as_dict()\n"
        "assert 'cudaq_pulse.quantum_systems.neutral_atom' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
