# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readout, measurement, and measurement-conditioned feedback.

Shows how to use readout channels and acquire IQ data, and how an ``if`` on a
measurement result is kept as a conditional region in the kernel IR.
"""

import math

import cudaq_pulse as pulse


@pulse.kernel
def measure_single_qudit(qudit, x_duration, x_sigma, drag_beta, readout_duration):
    """Prepare |1> and measure.

    Demonstrates the readout channel: get_readout_line returns the readout
    line, and readout() acquires IQ data at the line's own tone.
    """
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    x_pulse = drag(x_duration, 0.5, x_sigma, drag_beta)
    drive(drive_line, x_pulse)

    sync(drive_line, readout_line)

    readout_envelope = square(readout_duration, 0.05)
    readout(readout_line, readout_envelope)


@pulse.kernel
def active_reset(qudit, x_duration, readout_duration):
    """Active reset: measure, and if excited, apply an X pulse.

    The ``if`` becomes an scf.if region: compiling keeps it as a branch on
    pulse.is_set and schedules it for the longer arm.
    """
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    readout_envelope = square(readout_duration, 0.05)
    result = readout(readout_line, readout_envelope)

    sync(drive_line, readout_line)

    if result:
        # A pi pulse: with H = amplitude * X / 2, this amplitude (rad/ns)
        # rotates by pi in 20 ns.
        x_pulse = square(x_duration, math.pi / 20)
        drive(drive_line, x_pulse)


@pulse.kernel
def repeated_measurement(
    qudit, shot_count, x_duration, x_sigma, drag_beta, readout_duration, shot_gap
):
    """Repeated preparation and measurement in a single kernel.

    A for loop wrapping prepare-measure cycles.
    """
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    x_half = drag(x_duration, 0.25, x_sigma, drag_beta)

    for _shot in range(shot_count):
        drive(drive_line, x_half)
        sync(drive_line, readout_line)

        readout(readout_line, square(readout_duration, 0.05))

        sync(drive_line, readout_line)
        wait(drive_line, shot_gap)


@pulse.kernel
def ramsey_with_readout(qudit, tau, x_duration, x_sigma, drag_beta, readout_duration):
    """Ramsey experiment: pi/2 - tau - pi/2 - measure.

    Demonstrates the full single-qubit characterization loop with readout.
    """
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    half_pi = drag(x_duration, 0.25, x_sigma, drag_beta)

    drive(drive_line, half_pi)

    wait(drive_line, tau)

    drive(drive_line, half_pi)

    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    x_duration = 20 * pulse.ns
    x_sigma = 5 * pulse.ns
    drag_beta = 0.25 * pulse.ns
    readout_duration = 500 * pulse.ns

    print("=== Measure single qubit ===")
    scheduled = pulse.compile(measure_single_qudit, quantum_system=qs).lower(
        qs.qudits[0], x_duration, x_sigma, drag_beta, readout_duration
    )
    print(scheduled.mlir())

    print("\n=== Active reset (measurement-conditioned branch) ===")
    scheduled = pulse.compile(active_reset, quantum_system=qs).lower(
        qs.qudits[0], x_duration, readout_duration
    )
    print(scheduled.mlir())

    print("\n=== Simulating it (CPU reference) ===")
    from cudaq_pulse.quantum_systems import PhysicalQudit

    reset_demo = pulse.quantum_system(
        name="reset-demo",
        qudits={
            0: PhysicalQudit(
                index=0, frequency_hz=5e9, anharmonicity_hz=-2e8, t1_us=0.0, t2_star_us=0.0
            )
        },
    )
    # Start in (|0> + |1>) / sqrt(2): each outcome is equally likely, and
    # either way the qubit ends in |0>.
    scheduled = pulse.compile(active_reset, quantum_system=reset_demo).lower(
        reset_demo.qudits[0], x_duration, readout_duration
    )
    result = pulse.simulate(
        scheduled, initial_state=[2**-0.5, 2**-0.5, 0.0], shots_count=1000, seed=7
    )
    for branch in result.branches:
        print(f"  measured {branch.levels}: p = {branch.probability:.3f}")
    print(f"  final |0> population: {result.level_population(0):.4f}")
    assert len(result.branches) == 2, (
        f"Active reset should produce two branches, got {len(result.branches)}"
    )
    assert all(abs(branch.probability - 0.5) < 0.01 for branch in result.branches), (
        "Each active reset branch should have probability 0.5, got "
        f"{[(branch.levels, branch.probability) for branch in result.branches]}"
    )
    assert result.level_population(0) > 0.99, (
        f"Active reset should leave level 0 above 0.99, got {result.level_population(0):.4f}"
    )

    print("\n=== Repeated measurement (5 shots) ===")
    shot_gap = 250 * pulse.ns
    scheduled = pulse.compile(repeated_measurement, quantum_system=qs).lower(
        qs.qudits[0], 5, x_duration, x_sigma, drag_beta, readout_duration, shot_gap
    )
    print(scheduled.mlir())

    print("\n=== Ramsey with readout (tau=200) ===")
    tau = 100 * pulse.ns
    scheduled = pulse.compile(ramsey_with_readout, quantum_system=qs).lower(
        qs.qudits[0], tau, x_duration, x_sigma, drag_beta, readout_duration
    )
    print(scheduled.mlir())
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")
