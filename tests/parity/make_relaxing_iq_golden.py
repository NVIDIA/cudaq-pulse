# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture points and traces from qubit and qutrit T1 relaxation in a readout."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import get_readout_line, readout, square
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

GOLDEN = Path(__file__).with_name("relaxing_iq.json")
QUTRIT_GOLDEN = Path(__file__).with_name("relaxing_qutrit_iq.json")
TRANSITION_GOLDEN = Path(__file__).with_name("relaxing_transition_iq.json")


@pulse.kernel
def relaxing_readout(qubit):
    return readout(get_readout_line(qubit), square(400, 0.12))


def moments(samples, sampling=False):
    samples = samples.astype(np.complex128)
    result = {
        "mean": [samples.real.mean(), samples.imag.mean()],
        "variance": [samples.real.var(), samples.imag.var()],
    }
    if sampling:
        result["count"] = len(samples)
        result["fourth"] = [
            ((quadrature - quadrature.mean()) ** 4).mean()
            for quadrature in (samples.real, samples.imag)
        ]
    return result


def fixture(initial=(0.0, 1.0), thermal=0.0, shots=5000, t1_us=0.15):
    qs = pulse.quantum_system(
        name="relaxing-iq-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=t1_us,
                t2_star_us={} if isinstance(t1_us, dict) else 0.0,
                thermal_population=thermal,
                readout=DispersiveReadout(
                    dispersive_shift_hz=-2.0e6,
                    linewidth_hz=6.3e6,
                    photons_at_unit_amplitude=1600.0,
                ),
            )
        },
    )
    program = relaxing_readout.lower(qs.qudits[0])
    cases = []
    for readout_model in ["model", "model_with_decay"]:
        result = pulse.simulate(
            program,
            levels=len(initial),
            initial_state=np.array(initial),
            shots_count=shots,
            seed=73,
            readout=readout_model,
            iq=True,
        )
        points = result.iq[:, 0]
        traces = result.iq_trace(0)
        dt = 1 / qs.clock_ghz
        reconstructed = traces.sum(axis=1) * dt / math.sqrt(traces.shape[1] * dt)
        assert np.max(np.abs(reconstructed - points)) < 2e-6
        grouped = []
        sampling = len(initial) > 2
        for level in range(len(initial)):
            mask = result.true_records[:, 0] == level
            grouped.append(
                {
                    "points": moments(points[mask], sampling=sampling),
                    "cycles": [
                        {"cycle": cycle, "moments": moments(traces[mask, cycle], sampling=sampling)}
                        for cycle in ((90, 300) if sampling else (0, 90, 199, 300, 399))
                    ],
                }
            )
        cases.append({"readout_model": readout_model, "grouped": grouped})
    data = {"shots": len(points), "cycles": traces.shape[1], "cases": cases}
    if isinstance(t1_us, dict):
        data["probability_by_level"] = [
            sum(branch.probability for branch in result.branches if branch.levels[0] == level)
            for level in range(len(initial))
        ]
    return data


def qutrit_fixture():
    initial_states = [(0.0, 0.0, 1.0), tuple(np.sqrt([0.15, 0.20, 0.65]))]
    return [
        {"initial": initial, "thermal": thermal, "readout": fixture(initial, thermal, shots=6000)}
        for initial, thermal in zip(initial_states, (0.0, 0.19), strict=True)
    ]


def transition_fixture():
    initial = tuple(np.sqrt([0.10, 0.25, 0.65]))
    return [
        {
            "initial": initial,
            "t1_ns": transitions,
            "readout": fixture(
                initial,
                shots=6000,
                t1_us={(source, target): t / 1000 for source, target, t in transitions},
            ),
        }
        for transitions in (
            ((2, 1, 80.0), (1, 0, 220.0), (0, 1, 900.0)),
            ((2, 0, 100.0), (0, 2, 480.0)),
        )
    ]


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
    QUTRIT_GOLDEN.write_text(json.dumps(qutrit_fixture(), sort_keys=True, indent=2) + "\n")
    TRANSITION_GOLDEN.write_text(json.dumps(transition_fixture(), sort_keys=True, indent=2) + "\n")
