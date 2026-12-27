# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture seeded IQ-driven waits, submit times, and per-shot correlations in Python."""

import json
from collections import defaultdict
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import get_drive_line, get_readout_line, readout, square, sync, wait
from cudaq_pulse.quantum_systems import DispersiveReadout, MicrowaveDrive, PhysicalQudit

GOLDEN = Path(__file__).with_name("iq_callback.json")


@pulse.classical(max_latency_ns=50)
def choose_wait(point: complex) -> float:
    return 240.0 if point.imag > 0 else 100.0


@pulse.classical(max_latency_ns=50)
def audit(bit: pulse.Bits) -> float:
    return float(bit[0])


@pulse.kernel
def track_with_iq(q):
    drive = get_drive_line(q)
    receiver = get_readout_line(q)
    first = readout(receiver, square(400, 0.08))
    sync(drive, receiver)
    delay = choose_wait.submit(first).result()
    wait(drive, delay, bounds=(100, 240))
    sync(drive, receiver)
    second = readout(receiver, square(80, 0.02))
    audit.submit([second]).result()
    return first, second


def fixture():
    qs = pulse.quantum_system(
        name="iq-feedback-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                readout=DispersiveReadout(
                    dispersive_shift_hz=2.0e6,
                    linewidth_hz=6.3e6,
                    photons_at_unit_amplitude=100.0,
                ),
            )
        },
    )
    control = pulse.ControlSystem(links={"controller": pulse.Link(fixed_ns=4, feedback_ns=8)})
    kernel = pulse.compile(track_with_iq, control_system=control).lower(qs.qudits[0])
    captured = []

    def select(point):
        point = np.complex64(point)
        captured.append(point)
        return 240.0 if point.imag > 0 else 100.0

    result = pulse.simulate(
        kernel,
        levels=2,
        initial_state=[2**-0.5, 2**-0.5],
        shots_count=4000,
        seed=23,
        branches="sampled",
        handlers={"choose_wait": select},
        readout={0: [[0.78, 0.22], [0.35, 0.65]]},
        iq=True,
    )
    probabilities = defaultdict(float)
    for branch in result.branches:
        choose, report = branch.calls
        key = (branch.levels[0], int(choose.answer), choose.start_ns, report.start_ns)
        probabilities[key] += branch.probability
    assert len(captured) == 4000
    points = np.asarray(captured, dtype=np.complex128)
    retained = result.iq[:, 0].astype(np.complex64)
    np.testing.assert_array_equal(np.sort_complex(retained), np.sort_complex(captured))
    correlations = []
    for actual in (0, 1):
        for reported in (0, 1):
            matches = (result.true_records[:, 0] == actual) & (result.records[:, 0] == reported)
            group = retained[matches].astype(np.complex128)
            correlations.append(
                [actual, reported, group.real.mean(), group.imag.mean(), (group.imag > 0).mean()]
            )
    return {
        "shots": len(points),
        "mean": [points.real.mean(), points.imag.mean()],
        "variance": [points.real.var(), points.imag.var()],
        "groups": [[*key, probability] for key, probability in sorted(probabilities.items())],
        "correlations": correlations,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
