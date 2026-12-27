# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the seeded Python square-readout IQ example in the simulation guide."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync
from cudaq_pulse.quantum_systems import DispersiveReadout, MicrowaveDrive, PhysicalQudit

GOLDEN = Path(__file__).with_name("square_iq.json")


@pulse.kernel
def active_reset(qubit):
    drive_line = get_drive_line(qubit)
    readout_line = get_readout_line(qubit)
    result = readout(readout_line, square(500 * pulse.ns, 0.05))
    sync(drive_line, readout_line)
    if result:
        drive(drive_line, square(20 * pulse.ns, math.pi / 20.0))


def fixture():
    qs = pulse.quantum_system(
        name="one-qubit-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=50.0,
                t2_star_us=30.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                readout=DispersiveReadout(
                    dispersive_shift_hz=-2.0e6,
                    linewidth_hz=6.3e6,
                    photons_at_unit_amplitude=1600.0,
                ),
            )
        },
    )
    result = pulse.simulate(
        active_reset.lower(qs.qudits[0]), shots_count=2000, seed=11, readout="model", iq=True
    )
    assert not np.any(result.true_records)
    iq = result.iq[:, 0]
    trace = result.iq_trace(0)
    dt = 1 / qs.clock_ghz
    reconstructed = trace.sum(axis=1) * dt / math.sqrt(trace.shape[1] * dt)
    assert np.max(np.abs(reconstructed - iq)) < 2e-6

    def moments(samples):
        return {
            "mean": [samples.real.mean(), samples.imag.mean()],
            "variance": [samples.real.var(), samples.imag.var()],
        }

    return {
        "shots": len(iq),
        "cycles": trace.shape[1],
        "points": moments(iq),
        "first_cycle": moments(trace[:, 0].astype(np.complex128)),
        "last_cycle": moments(trace[:, -1].astype(np.complex128)),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
