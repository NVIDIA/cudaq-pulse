# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T1/T2 measurement with Lindblad dissipators.

Prepares a qubit, waits, and measures. ``pulse.simulate()`` evolves each
compiled experiment with the Lindblad dissipators of the quantum system's T1 and T2
and the qubit's thermal population, on the CPU. The T1 sweep is simulated
and compared with the exponential decay T1 predicts; the Ramsey and echo
experiments are simulated over a sweep of waits, with the qubit's T2* and
T2 echo in their headings. Each sweep is one call: the wait is a ``float``
parameter in nanoseconds, and an array of waits simulates one member per
wait.
"""

import math

import cudaq_pulse as pulse
import numpy as np


@pulse.kernel
def t1_experiment(qudit, wait_ns: float, x_duration, x_sigma, drag_beta, pi_amp, readout_duration):
    """T1 measurement: X pulse -> wait -> readout.

    The wait, in nanoseconds, is a float parameter to sweep T1 decay.
    """
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    x_pulse = drag(x_duration, pi_amp, x_sigma, drag_beta)
    drive(drive_line, x_pulse)

    wait(drive_line, wait_ns * pulse.ns)

    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


@pulse.kernel
def t2_ramsey(qudit, tau_ns: float, x_duration, x_sigma, drag_beta, half_pi_amp, readout_duration):
    """T2* (Ramsey) measurement: pi/2 -> tau -> pi/2 -> readout."""
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    half_pi = drag(x_duration, half_pi_amp, x_sigma, drag_beta)

    drive(drive_line, half_pi)
    wait(drive_line, tau_ns * pulse.ns)
    drive(drive_line, half_pi)

    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


@pulse.kernel
def t2_echo(
    qudit, tau_ns: float, x_duration, x_sigma, drag_beta, pi_amp, half_pi_amp, readout_duration
):
    """T2 (Hahn echo) measurement: pi/2 -> tau/2 -> pi -> tau/2 -> pi/2 -> readout."""
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    half_pi = drag(x_duration, half_pi_amp, x_sigma, drag_beta)
    pi_pulse = drag(x_duration, pi_amp, x_sigma, drag_beta)
    half_tau = tau_ns / 2 * pulse.ns

    drive(drive_line, half_pi)
    wait(drive_line, half_tau)
    drive(drive_line, pi_pulse)
    wait(drive_line, half_tau)
    drive(drive_line, half_pi)

    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    qudit = qs.qudits[0]
    spec = qs.physical_qudits[0]
    t1_ns = spec.t1_us * 1e3
    # 20 ns DRAG pulses with sigma = 5 ns, calibrated for the 17-qubit transmon
    # quantum system's drive scale.
    x_duration = 20 * pulse.ns
    x_sigma = 5 * pulse.ns
    drag_beta = 0.25 * pulse.ns
    pi_amp = 0.26
    half_pi_amp = 0.13
    readout_duration = 500 * pulse.ns

    print(f"=== T1 experiment on {spec.label} (T1 = {spec.t1_us:.1f} us), CPU simulation ===")
    t1 = pulse.compile(t1_experiment, quantum_system=qs)
    waits_ns = np.array([0.0, 2000.0, 5000.0, 10000.0])
    # A 0.25 ns step (two per clock cycle) resolves these pulses and the
    # third level's anharmonicity, and keeps the long waits fast.
    decays = pulse.simulate(
        t1, qudit, waits_ns, x_duration, x_sigma, drag_beta, pi_amp, readout_duration, dt_ns=0.25
    )
    first = None
    for wait_ns, result, p1 in zip(waits_ns, decays, decays.level_population(1), strict=True):
        readout_ns = result.measurements[0].start_ns
        if first is None:
            first = (readout_ns, p1)
        p0 = spec.thermal_population
        expected = p0 + (first[1] - p0) * math.exp(-(readout_ns - first[0]) / t1_ns)
        print(
            f"  wait={wait_ns * qs.clock_ghz:6.0f} clock cycles: P(1) = {p1:.3f}"
            f"  (T1 decay predicts {expected:.3f})"
        )
        assert abs(p1 - expected) < 0.01, (
            f"T1: P(1) = {p1:.3f} after {readout_ns:.0f} ns should follow the decay "
            f"towards the thermal population at T1 = {spec.t1_us:.1f} us, {expected:.3f}"
        )

    taus_ns = np.array([0.0, 250.0, 1000.0, 4000.0, 10000.0])

    # The two half-pi pulses add up to a pi pulse, so the qubit ends near
    # |1>; dephasing during tau draws it towards 0.5.
    print(f"\n=== T2* Ramsey on {spec.label} (T2* = {spec.t2_star_us:.1f} us), CPU simulation ===")
    ramsey = pulse.compile(t2_ramsey, quantum_system=qs)
    fringes = pulse.simulate(
        ramsey,
        qudit,
        taus_ns,
        x_duration,
        x_sigma,
        drag_beta,
        half_pi_amp,
        readout_duration,
        dt_ns=0.25,
    )
    previous = 1.0
    for tau_ns, p1 in zip(taus_ns, fringes.level_population(1), strict=True):
        print(f"  tau={tau_ns:6.0f} ns: P(1) = {p1:.3f}")
        assert 0.5 < p1 <= previous, (
            f"Ramsey: dephasing should draw P(1) from near 1 down towards 0.5 as tau grows, "
            f"got {p1:.3f} at tau = {tau_ns:.0f} ns after {previous:.3f}"
        )
        previous = p1

    # Half-pi, pi and half-pi add up to a full turn, so the qubit ends near
    # |0>; what dephasing the echo does not undo draws it towards 0.5.
    print(f"\n=== T2 echo on {spec.label} (T2 echo = {spec.t2_echo_us:.1f} us), CPU simulation ===")
    echo = pulse.compile(t2_echo, quantum_system=qs)
    echoes = pulse.simulate(
        echo,
        qudit,
        taus_ns,
        x_duration,
        x_sigma,
        drag_beta,
        pi_amp,
        half_pi_amp,
        readout_duration,
        dt_ns=0.25,
    )
    previous = 0.0
    for tau_ns, p1 in zip(taus_ns, echoes.level_population(1), strict=True):
        print(f"  tau={tau_ns:6.0f} ns: P(1) = {p1:.3f}")
        assert previous <= p1 < 0.5, (
            f"echo: what dephasing the echo does not undo should draw P(1) from near 0 up "
            f"towards 0.5 as tau grows, got {p1:.3f} at tau = {tau_ns:.0f} ns "
            f"after {previous:.3f}"
        )
        previous = p1
