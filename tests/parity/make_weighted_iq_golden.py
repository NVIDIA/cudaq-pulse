# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture IQ from a detuned Gaussian-square probe and complex acquisition weights."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import (
    acquire,
    gaussian_square,
    get_readout_line,
    probe,
    set_frequency,
    square,
    wait,
)
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

GOLDEN = Path(__file__).with_name("weighted_iq.json")


@pulse.kernel
def shaped_acquisition(qubit):
    line = get_readout_line(qubit)
    set_frequency(line.tone, 6.701e9)
    shaped = gaussian_square(240, 0.08, 16, 48)
    signal = probe(line, shaped)
    outcome = acquire(signal, 40, square(256, 0.6 + 0.8j))
    wait(line, 80)
    return outcome


def fixture():
    qs = pulse.quantum_system(
        name="weighted-iq-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                readout=DispersiveReadout(
                    frequency_hz=6.7e9,
                    dispersive_shift_hz=-2.0e6,
                    linewidth_hz=6.3e6,
                    photons_at_unit_amplitude=1600.0,
                    efficiency=0.4,
                    phase_rad=0.25,
                    delay_ns=9.25,
                ),
            )
        },
    )
    result = pulse.simulate(
        shaped_acquisition.lower(qs.qudits[0]), levels=2, shots_count=4000, seed=73, iq=True
    )
    assert not np.any(result.true_records)
    iq = result.iq[:, 0]
    traces = result.iq_trace(0)
    dt = 1 / qs.clock_ghz
    weight = 0.6 + 0.8j
    reconstructed = (traces * weight.conjugate()).sum(axis=1) * dt / math.sqrt(traces.shape[1] * dt)
    assert np.max(np.abs(reconstructed - iq)) < 2e-6

    def moments(samples):
        samples = samples.astype(np.complex128)
        return {
            "mean": [samples.real.mean(), samples.imag.mean()],
            "variance": [samples.real.var(), samples.imag.var()],
        }

    return {
        "shots": len(iq),
        "cycles": traces.shape[1],
        "points": moments(iq),
        "windows": [
            {"cycle": cycle, "moments": moments(traces[:, cycle])}
            for cycle in (0, 27, 128, 223, 255)
        ],
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
