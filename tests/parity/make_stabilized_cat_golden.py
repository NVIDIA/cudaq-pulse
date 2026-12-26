# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture both CPU holds in the stabilized Cat example."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies
from cudaq_pulse.runtime._expectations import _reduced

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("stabilized_cat.json")


def complex_matrix(matrix):
    values = np.asarray(matrix).ravel()
    return np.column_stack((values.real, values.imag)).tolist()


def pump_fill_fixture(scope):
    system = scope["two"]
    modes = tuple(q.index for q in scope["cats"])
    storages = scope["cats"][::2]
    storage_ids = {q.index for q in storages}
    assert {tuple(coupling.qudits) for coupling in system.couplings} == {
        (modes[0], modes[1]),
        (modes[2], modes[3]),
    }
    assert all(not storage_ids.issuperset(term.qudits) for term in system.residual_zz)
    compiled = scope["compiled"]
    program = compiled.lower(*scope["cats"])
    filled = compiled.replace_idle(scope["rule"]).lower(*scope["cats"])
    windows = [
        {"storage": window.qudit, "start": window.start, "end": window.end}
        for window in filled.idle_windows
        if window.filled
    ]

    def snapshot(scheduled):
        result = scope["pulse"].simulate(scheduled)
        small = [_reduced(result.density_matrix, result.dims, (mode,)) for mode in range(2)]
        np.testing.assert_allclose(
            result.density_matrix, np.kron(small[1], small[0]), atol=2e-12, rtol=0.0
        )
        codes = [result.code_state(storage) for storage in storages]
        return {
            "dims": result.dims,
            "times_ns": result.times_ns,
            "storage_densities": [complex_matrix(density) for density in small],
            "code_densities": [complex_matrix(code.density_matrix) for code in codes],
            "leakages": [code.leakage for code in codes],
        }

    left, kept = snapshot(program), snapshot(filled)
    assert left["leakages"][0] > 0.1
    assert kept["leakages"][0] < 0.01
    return {
        "target": export(system),
        "levels": [system.model.levels_of(q) for q in modes],
        "frequency_hz": [system.physical_qudits[q]._frame_hz for q in modes],
        "anharmonicity_hz": [system.physical_qudits[q].anharmonicity_hz or 0.0 for q in modes],
        "t1_ns": [system.physical_qudits[q].t1_us * 1000 for q in modes],
        "t2_ns": [system.physical_qudits[q].t2_star_us * 1000 for q in modes],
        "thermal": [system.physical_qudits[q].thermal_population for q in modes],
        "drive_scale": [system.drive_amplitude_scale(q) for q in modes],
        "windows": windows,
        "left": left,
        "kept": kept,
    }


def fixture():
    path = ROOT / "examples/cat/stabilized_cat.py"
    source, fill = path.read_text().split("# [start fill]", 1)
    scope = {"__file__": str(path), "__name__": "stabilized_cat"}
    exec(compile(source, str(path), "exec"), scope)
    # Reuse the example's two-cat kernel and idle rule, keeping the complete
    # simulation results so both reduced states can be recorded.
    exec(compile(fill.split("left = pulse.simulate", 1)[0], str(path), "exec"), scope)
    system = scope["held_system"]
    modes = (0, 1)
    levels = tuple(scope["held"].dims)
    frequencies = layout_frequencies(system._description, modes)
    anharmonicities = layout_anharmonicities(system._description, modes, levels)

    def result(name, qudit):
        value = scope[name]
        code = value.code_state(scope[qudit])
        ordinary = copy.copy(value)
        vars(ordinary).pop("_model", None)
        fock = ordinary.code_state(scope[qudit])
        photons, parity = scope["storage_photons_and_parity"](value, 0)
        return {
            "dims": value.dims,
            "density": complex_matrix(value.density_matrix),
            "code_density": complex_matrix(code.density_matrix),
            "leakage": code.leakage,
            "fock_density": complex_matrix(fock.density_matrix),
            "fock_leakage": fock.leakage,
            "photons": photons,
            "parity": parity,
            "times_ns": value.times_ns,
        }

    return {
        "target": export(system),
        "frequency_hz": [frequencies.get(q, system.physical_qudits[q]._frame_hz) for q in modes],
        "anharmonicity_hz": [
            anharmonicities.get(q, system.physical_qudits[q].anharmonicity_hz or 0.0) for q in modes
        ],
        "t1_ns": [system.physical_qudits[q].t1_us * 1000 for q in modes],
        "t2_ns": [system.physical_qudits[q].t2_star_us * 1000 for q in modes],
        "thermal": [system.physical_qudits[q].thermal_population for q in modes],
        "drive_scale": [system.drive_amplitude_scale(q) for q in modes],
        "photons": scope["PHOTONS"],
        "g2_hz": scope["G2_HZ"],
        "buffer_amplitude": scope["BUFFER_AMPLITUDE"],
        "held": result("held", "s0"),
        "eliminated": result("reduced", "e0"),
        "pump_fill": pump_fill_fixture(scope),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from the Python stabilized Cat runs")
    else:
        GOLDEN.write_text(output)
