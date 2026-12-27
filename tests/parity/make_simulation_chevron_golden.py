# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a two-axis Rabi sweep from the Python CPU simulator."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems.base import layout_anharmonicities

GOLDEN = Path(__file__).with_name("simulation_chevron.json")
AMPLITUDES = (0.0, 0.08, 0.16, 0.24)
DETUNINGS_HZ = (-20e6, -10e6, 0.0, 10e6, 20e6)
DT_NS = 0.025


@pulse.kernel
def chevron(qudit, amplitude: float, detuning_hz: float):
    drive_line = get_drive_line(qudit)
    shift_frequency(drive_line.tone, detuning_hz)
    drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


def fixture():
    system = pulse.quantum_system("transmon_surface17")
    qudit = system.physical_qudits[0]
    target = system._description
    # The simulated carrier retains the shift from its omitted neighbours.
    alpha = layout_anharmonicities(target, (0,), (3,)).get(0, qudit.anharmonicity_hz)
    amplitudes = np.asarray(AMPLITUDES)[:, None]
    detunings = np.asarray(DETUNINGS_HZ)
    cases = []
    for levels in (2, 3):
        sweep = pulse.simulate(
            chevron,
            system.qudits[0],
            amplitudes,
            detunings,
            levels=levels,
            dt_ns=DT_NS,
            backend="cpu",
        )
        density = sweep.density_matrix.reshape(-1, levels * levels)
        cases.append(
            {
                "levels": levels,
                "density": np.stack((density.real, density.imag), axis=-1).tolist(),
            }
        )
    return {
        "amplitudes": list(AMPLITUDES),
        "detunings_hz": list(DETUNINGS_HZ),
        "dt_ns": DT_NS,
        "anharmonicity_hz": alpha,
        "t1_ns": 1e3 * qudit.t1_us,
        "t2_ns": 1e3 * qudit.t2_star_us,
        "thermal_population": qudit.thermal_population,
        "drive_scale_rad_per_ns": target.drive_amplitude_scale(0),
        "cases": cases,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, separators=(",", ":")) + "\n")
