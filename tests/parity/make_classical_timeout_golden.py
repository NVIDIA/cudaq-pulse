# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture branches and timing from the Python Classical Calls timeout example."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

GOLDEN = Path(__file__).with_name("classical_timeout.json")


@pulse.classical(min_latency_ns=3000, nominal_latency_ns=3500, max_latency_ns=4500, link="gpu")
def decode(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.kernel
def feed_forward(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(500 * pulse.ns, 0.05))
    in_time, correction = decode.submit([m]).result(timeout=4 * pulse.us)
    sync(d, r)
    if in_time:
        if correction:
            drive(d, square(20 * pulse.ns, 0.16))
    else:
        if m:
            drive(d, square(20 * pulse.ns, 0.16))


def fixture():
    qs = pulse.quantum_system(
        name="classical-links",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )
    control = pulse.ControlSystem(
        links={
            "gpu": pulse.Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50),
            "controller": pulse.Link(fixed_ns=4, feedback_ns=8, slots=4),
        }
    )
    scheduled = pulse.compile(feed_forward, control_system=control).lower(qs.qudits[0])
    [timing] = scheduled.export_to_controller(version=2)["calls"]
    result = pulse.simulate(
        scheduled, levels=2, initial_state=[2**-0.5] * 2, latency_branching=True
    )
    nominal = pulse.simulate(scheduled, levels=2, initial_state=[2**-0.5] * 2)
    sampled = pulse.simulate(
        scheduled,
        levels=2,
        initial_state=[2**-0.5] * 2,
        shots_count=2000,
        seed=19,
        branches="sampled",
    )
    branches = []
    for branch in result.branches:
        [record] = branch.calls
        branches.append(
            {
                "levels": branch.levels,
                "probability": branch.probability,
                "in_time": record.in_time,
                "answer": record.answer,
                "start_ns": record.start_ns,
            }
        )
    return {
        "clock_ghz": float(qs.clock_ghz),
        "mlir": scheduled.mlir(),
        "sampled_in_time_weight": sum(
            b.probability for b in sampled.branches if b.calls[0].in_time
        ),
        "late_population": result.postselect(
            lambda branch: not branch.calls[0].in_time
        ).level_population(1),
        "timing": {
            field: timing[field] for field in ("submit_cycles", "due_cycles", "taken_cycles")
        },
        "timeout_ns": scheduled._concrete().next_call([[0, 1]])[-1],
        "branches": branches,
        "nominal_latencies": [b.calls[0].in_time for b in nominal.branches],
        "times_ns": result.times_ns.tolist()
        if hasattr(result.times_ns, "tolist")
        else result.times_ns,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2) + "\n")
