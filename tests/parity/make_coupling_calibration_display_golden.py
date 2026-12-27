# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python component and interaction text from a shared system file."""

import json
from pathlib import Path

import cudaq_pulse as pulse


def run():
    data = {
        "format": "cudaq-pulse.system/1",
        "name": "display_couplings",
        "qudits": [
            {"index": q, "frequency_hz": frequency, "t1_us": 0.0, "t2_star_us": 0.0}
            for q, frequency in enumerate([5.1e9, 4.8e9, 5.7e9])
        ],
        "couplings": [
            {"qudits": [0, 1], "strength_hz": None},
            {
                "qudits": [0, 2],
                "strength_hz": 5.5e6,
                "calibrations": [
                    {"gate": "cz", "duration_ns": 98.0},
                    {
                        "gate": "cz",
                        "transition": [1, 2],
                        "duration_ns": 112,
                        "buffer_ns": 0.0,
                        "interaction_frequency_hz": 1e9,
                    },
                ],
            },
        ],
        "residual_zz": [
            {"qudits": [0, 1], "rate_hz": -50.0},
            {"qudits": [2, 1], "rate_hz": 2e3, "levels": [1, 2]},
        ],
        "readout_crosstalk": [
            {"resonator_of": 0, "qudit": 1, "chi_hz": -20_000},
            {"resonator_of": 0, "qudit": 2, "chi_hz": [-25e3]},
        ],
    }
    data["qudits"][0].update(
        readout={"kind": "dispersive", "dispersive_shift_hz": -435_000, "linewidth_hz": 800_000},
        calibrations=[
            {"gate": "x", "duration_ns": 32.0, "sigma_ns": 8.0, "area_rad": 3.15},
            {
                "gate": "x90",
                "duration_ns": 24,
                "sigma_ns": 6.0,
                "amplitude": 0.17,
                "beta_ns": 0.25,
                "phase_rad": 0.125,
            },
            {"gate": "z", "phase_rad": 0.0},
            {
                "gate": "readout",
                "duration_ns": 500,
                "amplitude": 0.1,
                "sigma_ns": 24,
                "integration_ns": 450,
            },
        ],
    )
    system = pulse.QuantumSystem.from_dict(data)
    qudit_calibrations = system.physical_qudits[0]._calibrations
    values = {
        "system": data,
        "qudit_calibrations": [str(cal) for cal in qudit_calibrations.values()],
        "couplings": [str(coupling) for coupling in system.couplings],
        "coupling_calibrations": [str(cal) for cal in system.couplings[1]._calibrations.values()],
        "residual_zz": [str(term) for term in system.residual_zz],
        "readout_crosstalk": [str(term) for term in system.readout_crosstalk],
    }
    Path(__file__).with_name("coupling_calibration_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
