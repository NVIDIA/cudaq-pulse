# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture points and traces with passive loss and a two-stage receiver chain."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import get_readout_line, readout, square
from cudaq_pulse.quantum_systems import Amplifier, DispersiveReadout, PhysicalQudit

from tests.parity.make_relaxing_iq_golden import moments

GOLDEN = Path(__file__).with_name("amplified_iq.json")
FREQUENCY_HZ = 6.769e9


@pulse.kernel
def read_with_amplifiers(qubit):
    return readout(get_readout_line(qubit), square(400, 0.05))


def fixture():
    cases = []
    for loss, efficiency, stages in (
        (3.0, 0.6, ()),
        (1.0, None, ((20.0, 0.3), (40.0, 3.0))),
        (1.0, None, ((0.0, 0.3), (40.0, 3.0))),
    ):
        receiver = DispersiveReadout(
            frequency_hz=FREQUENCY_HZ,
            dispersive_shift_hz=-2e6,
            linewidth_hz=6.3e6,
            photons_at_unit_amplitude=1600.0,
            loss_db=loss,
            efficiency=efficiency,
            amplifiers=[Amplifier(gain_db=gain, noise_temperature_k=temp) for gain, temp in stages],
        )
        qubit = PhysicalQudit(
            index=0,
            frequency_hz=5e9,
            anharmonicity_hz=-2e8,
            t1_us=0.0,
            t2_star_us=0.0,
            readout=receiver,
        )
        system = pulse.quantum_system(name="amplified-iq", qudits={0: qubit})
        result = pulse.simulate(
            read_with_amplifiers.lower(system.qudits[0]),
            initial_state=[2**-0.5, 2**-0.5],
            levels=2,
            shots_count=5000,
            seed=83,
            iq=True,
        )
        points = result.iq[:, 0]
        traces = result.iq_trace(0)
        scale = (1 / system.clock_ghz / traces.shape[1]) ** 0.5
        np.testing.assert_allclose(
            scale * traces.sum(axis=1, dtype=np.complex128), points, rtol=3e-7, atol=0.001
        )
        grouped = []
        for true in (0, 1):
            mask = result.true_records[:, 0] == true
            grouped.append(
                {
                    "points": moments(points[mask], sampling=True),
                    "cycles": [
                        {"cycle": cycle, "moments": moments(traces[mask, cycle], sampling=True)}
                        for cycle in (36, 247)
                    ],
                }
            )
        cases.append({"loss": loss, "efficiency": efficiency, "stages": stages, "grouped": grouped})
    return {
        "frequency_hz": FREQUENCY_HZ,
        "shots": len(points),
        "cycles": traces.shape[1],
        "cases": cases,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n")
