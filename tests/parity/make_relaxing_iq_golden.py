# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture points and traces from two-level T1 relaxation in a readout."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import get_readout_line, readout, square
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

GOLDEN = Path(__file__).with_name("relaxing_iq.json")


@pulse.kernel
def relaxing_readout(qubit):
    return readout(get_readout_line(qubit), square(400, 0.12))


def moments(samples):
    samples = samples.astype(np.complex128)
    return {
        "mean": [samples.real.mean(), samples.imag.mean()],
        "variance": [samples.real.var(), samples.imag.var()],
    }


def fixture():
    qs = pulse.quantum_system(
        name="relaxing-iq-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.15,
                t2_star_us=0.0,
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
            levels=2,
            initial_state=np.array([0.0, 1.0]),
            shots_count=5000,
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
        for level in (0, 1):
            mask = result.true_records[:, 0] == level
            grouped.append(
                {
                    "points": moments(points[mask]),
                    "cycles": [
                        {"cycle": cycle, "moments": moments(traces[mask, cycle])}
                        for cycle in (0, 90, 199, 300, 399)
                    ],
                }
            )
        cases.append({"readout_model": readout_model, "grouped": grouped})
    return {"shots": len(points), "cycles": traces.shape[1], "cases": cases}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
