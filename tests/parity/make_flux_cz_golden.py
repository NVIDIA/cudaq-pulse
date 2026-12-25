# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the calibration and simulation reference for the Rust flux CZ."""

import json
import runpy
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse._target import export
from cudaq_pulse.ops import drive, get_coupling_line, square
from cudaq_pulse.quantum_systems import PhysicalQudit, TransmonModel
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies
from cudaq_pulse.runtime._coupled import _Mapping

from tests._sources import source_file

GOLDEN = Path(__file__).with_name("transmon_surface17_flux_cz.json")
PAIR = (3, 10)  # D4, X2 in least-significant-first order
PROBE_POINTS = [
    [-0.5, 5.00e9, -250e6],
    [0.25, 5.04e9, -180e6],
    [0.5, 4.96e9, -220e6],
]
PROBE_DRIVES = [[8, -0.25], [12, 0.375]]


@pulse.kernel
def flux_probe(qudit):
    line = get_coupling_line(qudit)
    drive(line, square(8, -0.25))
    drive(line, square(12, 0.375))


def probe():
    """Check interpolation of both shifts on a qutrit with zero between samples."""
    amplitudes, frequencies, alphas = np.asarray(PROBE_POINTS).T

    def tuning(values):
        return np.interp(values, amplitudes, frequencies), np.interp(values, amplitudes, alphas)

    system = pulse.quantum_system(
        name="sampled-flux-tuning",
        clock_ghz=2.0,
        qudits={
            0: PhysicalQudit(
                0,
                float(tuning(0.0)[0]),
                0.0,
                0.0,
                anharmonicity_hz=float(tuning(0.0)[1]),
                tuning=tuning,
                label="probe",
            )
        },
        model=TransmonModel(levels={0: 3}),
    )
    program = pulse.compile(flux_probe, quantum_system=system).lower(system.qudits[0])
    state = np.full(3, 1.0 / np.sqrt(3.0))
    result = pulse.simulate(
        program, levels=3, initial_state=state, dt_ns=1.0 / 512.0, backend="cpu"
    )
    coherences = result.density_matrix[1:, 0]
    return {
        "target": export(system),
        "anharmonicity_hz": float(tuning(0.0)[1]),
        "points": PROBE_POINTS,
        "drives": PROBE_DRIVES,
        "coherences": np.stack([coherences.real, coherences.imag], axis=1).tolist(),
    }


def tuning_table(qudit, samples):
    """Tabulate the shipped qudit tuning at the amplitudes used by the schedule."""
    values = np.array(sorted({0.0, -0.32, 0.32} | set(samples)))
    frequencies, alphas = qudit.tuning(values)
    return np.array([values, frequencies, alphas]).T.tolist()


def fixture():
    samples = defaultdict(set)
    mapped = _Mapping._mapped

    def capture(mapping, params):
        # This callback layout is shared with the native operator lowering.
        # Only single-carrier frequency and anharmonicity terms are needed.
        if params[10] < 2 and params[12] == 1:
            samples[int(params[13])].update(params[14:])
        return mapped(mapping, params)

    with patch.object(_Mapping, "_mapped", capture):
        example = runpy.run_path(
            str(source_file("examples/transmon/transmon_surface17_flux_cz.py"))
        )
    system = example["system"]
    program = example["program"]
    description = system._description
    qudits = [system.physical_qudits[i] for i in PAIR]
    frequencies = layout_frequencies(description, PAIR)
    alphas = layout_anharmonicities(description, PAIR, (3, 3))

    def sweep(parameter, values):
        return [
            [value, *example["cz_numbers"](program.rebind({parameter: value}))] for value in values
        ]

    simulated = example["simulated"]
    return {
        "probe": probe(),
        "tuning": [tuning_table(q, samples[i]) for q, i in zip(qudits, PAIR, strict=True)],
        "frequency_hz": [frequencies[i] for i in PAIR],
        "anharmonicity_hz": [alphas[i] for i in PAIR],
        "t1_ns": [q.t1_us * 1000.0 for q in qudits],
        "t2_ns": [q.t2_star_us * 1000.0 for q in qudits],
        "thermal_populations": [q.thermal_population for q in qudits],
        "strength_hz": description.coupling(*PAIR).strength_hz,
        "values": example["values"],
        "cz": example["cz_numbers"](program),
        "swap": example["swap"],
        "error": example["error"],
        "leakage": simulated.leakage(),
        "pauli": example["errors"],
        "coherent_error": example["coherent_error"],
        "transition_sweep": sweep(
            "transition", (scale * example["amplitude"] for scale in (0.97, 0.99, 1.01))
        ),
        "park_sweep": sweep(
            "park", (example["park_for"](offset * 1e6) for offset in (-3, -1.125, 1))
        ),
        "sudden_swap": example["swapped"](example["sudden"]),
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
