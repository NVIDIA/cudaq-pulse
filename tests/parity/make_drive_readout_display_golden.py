# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python drive and dispersive-readout text from shared system inputs."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Amplifier


def fixture(name, frequency, drive, readout):
    data = {
        "format": "cudaq-pulse.system/1",
        "name": "display_components",
        "qudits": [
            {
                "index": 0,
                "frequency_hz": frequency,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
                "drive": drive,
                "readout": {"kind": "dispersive", **readout},
            }
        ],
    }
    qudit = pulse.QuantumSystem.from_dict(data).physical_qudits[0]
    receiver = qudit.readout
    amplifiers = []
    for amplifier in receiver.amplifiers:
        gain_db = float(amplifier.gain_db)
        noise_temperature_k = float(amplifier.noise_temperature_k)
        amplifiers.append(
            {
                "gain_db": gain_db,
                "noise_temperature_k": noise_temperature_k,
                "text": str(Amplifier(gain_db=gain_db, noise_temperature_k=noise_temperature_k)),
            }
        )
    properties = {}
    for field in (
        "dispersive_shift_hz",
        "linewidth_hz",
        "efficiency",
        "depletion_ns",
        "delay_ns",
        "phase_rad",
        "loss_db",
        "photons_at_unit_amplitude",
    ):
        value = getattr(receiver, field)
        properties[field] = None if value is None else float(value)
    properties["confusion"] = receiver.confusion
    return {
        "case": name,
        "system": data,
        "drive": str(qudit.drive),
        "readout": str(receiver),
        "properties": properties,
        "replacement": str(
            receiver.replace(delay_ns=42.5, confusion=[[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
        ),
        "amplifiers": amplifiers,
    }


def run():
    cases = [
        fixture("defaults", 5e9, {"kind": "drive"}, {}),
        fixture(
            "calibrated",
            5e9,
            {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.5},
            {
                "frequency_hz": 6.3e9,
                "dispersive_shift_hz": -435_000,
                "linewidth_hz": 800_000,
                "efficiency": 0.5,
                "confusion": [[0.97, 0.03], [0.07, 0.93]],
                "depletion_ns": 0,
                "phase_rad": -0.0,
            },
        ),
        fixture(
            "single amplifier",
            {"offset_hz": 0.0},
            {"kind": "drive", "amplitude_scale_rad_per_ns": 0.0},
            {
                "frequency_hz": {"offset_hz": 1e9},
                "phase_rad": 0.05,
                "delay_ns": 50,
                "loss_db": 0.5,
                "amplifiers": [{"gain_db": 20, "noise_temperature_k": 0.5}],
                "photons_at_unit_amplitude": 480.0,
            },
        ),
        fixture(
            "amplifier chain",
            5e9,
            {"kind": "microwave"},
            {
                "amplifiers": [
                    {"gain_db": 0.0, "noise_temperature_k": 0.02},
                    {"gain_db": 20.0, "noise_temperature_k": 3.5},
                ]
            },
        ),
    ]
    Path(__file__).with_name("drive_readout_display.json").write_text(
        json.dumps(cases, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
