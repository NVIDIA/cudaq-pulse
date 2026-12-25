# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-qubit programs with sync barriers and registers of qudit handles.

Shows qudits passed one by one and as a register (a slice of the quantum system's
handles), the sync primitive for cross-line coordination, and patterns for
building multi-qubit pulse programs.
"""

import cudaq_pulse as pulse

# ── 1. Qudits passed one by one ──────────────────────────────────────────────


@pulse.kernel
def two_qudit_simultaneous(qudit_0, qudit_1, x_duration, x_sigma):
    """Drive two qubits simultaneously, then sync them."""

    drive_line_0 = get_drive_line(qudit_0)
    drive_line_1 = get_drive_line(qudit_1)

    drive(drive_line_0, gaussian(x_duration, 0.25, x_sigma))
    drive(drive_line_1, gaussian(x_duration, 0.30, x_sigma))

    sync(drive_line_0, drive_line_1)

    drive(drive_line_0, gaussian(x_duration, 0.25, x_sigma))
    drive(drive_line_1, gaussian(x_duration, 0.30, x_sigma))


# ── 2. Qudits and amplitudes as parameters ───────────────────────────────────


@pulse.kernel
def parametric_pi_half(qudit_0, qudit_1, amplitude_0, amplitude_1, x_duration, x_sigma, drag_beta):
    """Calibration-friendly: pass the qudits, their amplitudes and the pulse shape in."""
    drive_line_0 = get_drive_line(qudit_0)
    drive_line_1 = get_drive_line(qudit_1)

    drive(drive_line_0, drag(x_duration, amplitude_0, x_sigma, drag_beta))
    drive(drive_line_1, drag(x_duration, amplitude_1, x_sigma, drag_beta))


# ── 3. A register of qudits ──────────────────────────────────────────────────


@pulse.kernel
def qvec_simultaneous_drive(qudit_vector, amplitude, x_duration, x_sigma):
    """Drive two qubits of a register in parallel.

    qs.qudits[0:4] is a register of four qudits; individual qudits
    are accessed by indexing.
    """
    drive_line_0 = get_drive_line(qudit_vector[0])
    drive_line_1 = get_drive_line(qudit_vector[1])

    drive(drive_line_0, gaussian(x_duration, amplitude, x_sigma))
    drive(drive_line_1, gaussian(x_duration, amplitude, x_sigma))
    sync(drive_line_0, drive_line_1)


# ── 4. Sync patterns ─────────────────────────────────────────────────────────


@pulse.kernel
def sync_after_asymmetric_ops(qudit_0, qudit_1, x_duration, x_sigma, long_duration):
    """Sync after different-duration ops to re-align timelines.

    Without sync, the two lines would diverge in time.
    """

    drive_line_0 = get_drive_line(qudit_0)
    drive_line_1 = get_drive_line(qudit_1)

    drive(drive_line_0, square(long_duration, 0.1))
    drive(drive_line_1, gaussian(x_duration, 0.25, x_sigma))

    sync(drive_line_0, drive_line_1)

    drive(drive_line_0, gaussian(x_duration, 0.25, x_sigma))
    drive(drive_line_1, gaussian(x_duration, 0.25, x_sigma))


@pulse.kernel
def staggered_readout(qudit_0, qudit_1, x_duration, x_sigma, readout_duration, stagger_wait):
    """Read two qubits out one after the other's start, with sync + wait.

    The sync ends the drives of both qudits together, though qudit_1 takes
    two pulses to qudit_0's one. From there qudit_0 is read out at once and
    qudit_1 stagger_wait later. Each readout line waits the stagger, before
    or after its readout, so both hold the same length and the schedule
    policy has no room to slide one readout under the other.
    """

    drive_line_0 = get_drive_line(qudit_0)
    drive_line_1 = get_drive_line(qudit_1)
    readout_line_0 = get_readout_line(qudit_0)
    readout_line_1 = get_readout_line(qudit_1)

    drive(drive_line_0, gaussian(x_duration, 0.5, x_sigma))
    drive(drive_line_1, gaussian(x_duration, 0.25, x_sigma))
    drive(drive_line_1, gaussian(x_duration, 0.25, x_sigma))

    sync(drive_line_0, drive_line_1, readout_line_0, readout_line_1)

    outcome_0 = readout(readout_line_0, square(readout_duration, 0.05))
    wait(readout_line_0, stagger_wait)
    wait(readout_line_1, stagger_wait)
    outcome_1 = readout(readout_line_1, square(readout_duration, 0.05))
    return outcome_0, outcome_1


def spans(scheduled, kind):
    """The (start, end) cycles of the *kind* operations on each line, by line."""
    lines = {}
    for op in scheduled.schedule:
        if op.kind == kind:
            lines.setdefault(op.line, []).append((op.start, op.end))
    return [lines[line] for line in sorted(lines)]


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    x_duration = 20 * pulse.ns
    x_sigma = 5 * pulse.ns

    print("=== Two-qubit simultaneous drive ===")
    scheduled = pulse.compile(two_qudit_simultaneous, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], x_duration, x_sigma
    )
    print(scheduled.mlir())

    print("\n=== Parametric pi/2 ===")
    drag_beta = 0.25 * pulse.ns
    scheduled = pulse.compile(parametric_pi_half, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.25, 0.28, x_duration, x_sigma, drag_beta
    )
    print(scheduled.mlir())

    print("\n=== Register simultaneous drive ===")
    scheduled = pulse.compile(qvec_simultaneous_drive, quantum_system=qs).lower(
        qs.qudits[0:4], 0.3, x_duration, x_sigma
    )
    print(scheduled.mlir())

    print("\n=== Sync after asymmetric ops ===")
    long_duration = 100 * pulse.ns
    scheduled = pulse.compile(sync_after_asymmetric_ops, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], x_duration, x_sigma, long_duration
    )
    long_line, short_line = spans(scheduled, "drive")
    print(f"  drives on qudit 0's line: {long_line}")
    print(f"  drives on qudit 1's line: {short_line}")
    assert short_line[0][1] == long_line[0][1], "the shorter drive does not end with the longer one"
    assert short_line[1][0] == long_line[1][0], "the drives after the sync do not start together"

    print("\n=== Staggered readout ===")
    readout_duration = 400 * pulse.ns
    stagger_wait = 250 * pulse.ns
    scheduled = pulse.compile(staggered_readout, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], x_duration, x_sigma, readout_duration, stagger_wait
    )
    one_pulse, two_pulses = spans(scheduled, "drive")
    (readout_0,), (readout_1,) = spans(scheduled, "readout")
    print(f"  drives: {one_pulse} and {two_pulses}")
    print(f"  readouts: {readout_0} and {readout_1}")
    assert one_pulse[-1][1] == two_pulses[-1][1], "the drives before the sync do not end together"
    assert readout_0[0] == one_pulse[-1][1], "the first readout does not start at the sync"
    apart = (readout_1[0] - readout_0[0]) / qs.clock_ghz * pulse.ns
    assert apart == stagger_wait, f"the readouts start {apart} apart, not {stagger_wait}"
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")
