# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare and check a three-qubit GHZ state with echoed cross-resonance pulses.

On transmon_surface17 the data qubits 0, 1 and 2 are not coupled to each
other. Use the connected path 0 -> 10 -> 1. Its native entangler is a flux
CZ; the cross-resonance pulses below are calibrated in the two-level CPU
simulation, not on hardware. This model includes thermal preparation and
decoherence but does not measure leakage into higher transmon levels.
"""

import math

import cudaq_pulse as pulse


@pulse.kernel
def superpose(qudit):
    line = get_drive_line(qudit)
    drive(line, line.get_calibration(pulse.gates.Y90))


@pulse.kernel
def echoed_turn(control, target, length, amplitude: float):
    c = get_drive_line(control)
    t = get_drive_line(target)
    flip = c.get_calibration(pulse.gates.X)
    # Drive the control at the target frequency. The echo reverses both the
    # drive sign and the control, retaining their conditional action.
    sync(c, t)
    drive(c, gaussian_square(length, amplitude, 10 * pulse.ns, length - 40 * pulse.ns), tone=t.tone)
    drive(c, flip)
    drive(
        c, gaussian_square(length, -amplitude, 10 * pulse.ns, length - 40 * pulse.ns), tone=t.tone
    )
    drive(c, flip)
    sync(c, t)


@pulse.kernel
def cnot(control, target, length, amplitude: float, axis: float):
    echoed_turn(control, target, length, amplitude)
    # Add a target quarter turn: cancel the turn for control 0, double it for 1.
    t = get_drive_line(target)
    shift_phase(t.tone, -axis)
    drive(t, t.get_calibration(pulse.gates.X90))
    shift_phase(t.tone, axis)


@pulse.kernel
def excited_control(control, target, length, amplitude: float, axis: float):
    c = get_drive_line(control)
    drive(c, c.get_calibration(pulse.gates.X))
    cnot(control, target, length, amplitude, axis)


def calibrate(control, target):
    # At fixed amplitude choose the CR length closest to a quarter turn,
    # then correct the drive area using P(1) = sin²(angle / 2).
    amplitude = 0.9
    probes = []
    for ns in (300, 340):
        length = ns * pulse.ns
        turn = pulse.simulate(echoed_turn, control, target, length, amplitude, levels=2)
        population = turn.level_population(1, target)
        probes.append((abs(population - 0.5), ns, population))
    _, ns, population = min(probes)
    length = ns * pulse.ns
    # Round past simulation noise so format /2 golden exports stay identical across platforms.
    amplitude = round(amplitude * (math.pi / 2) / (2 * math.asin(math.sqrt(population))), 6)

    # For these real CR envelopes, try the two signs of the target X90. The
    # right sign undoes the turn on |00>; check that it also flips |10>.
    for axis in (0.0, math.pi):
        args = length, amplitude, axis
        ground = pulse.simulate(cnot, control, target, *args, levels=2).density_matrix
        if ground[0, 0].real > 0.9:
            break
    else:
        raise AssertionError("Neither sign of X90 preserves |00>")
    excited = pulse.simulate(excited_control, control, target, *args, levels=2).density_matrix
    assert excited[-1, -1].real > 0.9  # joint probability of |11>
    return args


@pulse.kernel
def ghz_3(q0, q1, q2, length01, amp01: float, axis01: float, length12, amp12: float, axis12: float):
    superpose(q0)
    cnot(q0, q1, length01, amp01, axis01)
    cnot(q1, q2, length12, amp12, axis12)


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    a, b, c = (qs.qudits[i] for i in (0, 10, 1))
    plus = pulse.simulate(superpose, a, levels=2)
    assert abs(plus.level_population(1, a) - 0.5) < 0.02

    first, second = calibrate(a, b), calibrate(b, c)
    rho = pulse.simulate(ghz_3, a, b, c, *first, *second, levels=2).density_matrix
    p000, p111, coherence = rho[0, 0].real, rho[-1, -1].real, rho[0, -1]
    fidelity = (p000 + p111) / 2 + coherence.real
    print(f"P(000) = {p000:.3f}, P(111) = {p111:.3f}; sum = {p000 + p111:.3f}")
    print(f"|rho[000,111]| = {abs(coherence):.3f}; GHZ+ fidelity = {fidelity:.3f}")
    # The ideal populations and coherence are each 1/2, the population sum 1.
    assert abs(p000 - 0.5) < 0.1 and abs(p111 - 0.5) < 0.1
    assert abs(coherence - 0.5) < 0.12  # complex value: a GHZ- state must fail too
    assert fidelity > 0.85
