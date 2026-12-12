# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical spin-echo examples.

Implements the Hahn echo sequence, pi/2 - tau - pi - tau - pi/2, and its
CPMG extension, pi/2_X - [tau - pi_Y - tau]^n - pi/2_X. Both refocus
dephasing due to static frequency detuning and low-frequency noise.
"""

import cudaq_pulse as pulse
import numpy as np


@pulse.kernel
def hahn_echo(qudit, sigma, amp_half_pi, amp_pi, tau):
    """Hahn echo: pi/2_X - tau - pi_X - tau - pi/2_X."""
    drive_line = get_drive_line(qudit)

    dur_half_pi = 4 * sigma
    dur_pi = 4 * sigma

    half_pi_envelope = gaussian(dur_half_pi, amp_half_pi, sigma)
    pi_envelope = gaussian(dur_pi, amp_pi, sigma)

    # pi/2 pulse about X
    drive(drive_line, half_pi_envelope)

    # Free evolution
    wait(drive_line, tau)

    # pi refocusing pulse about X
    drive(drive_line, pi_envelope)

    # Free evolution
    wait(drive_line, tau)

    # Final pi/2 pulse about X
    drive(drive_line, half_pi_envelope)


@pulse.kernel
def cpmg_echo(qudit, sigma, amp_half_pi, amp_pi, tau, refocus_count):
    """CPMG dynamical decoupling: pi/2_X - [tau - pi_Y - tau]^n - pi/2_X."""
    drive_line = get_drive_line(qudit)

    dur_half_pi = 4 * sigma
    dur_pi = 4 * sigma

    half_pi_envelope = gaussian(dur_half_pi, amp_half_pi, sigma)
    pi_envelope = gaussian(dur_pi, amp_pi, sigma)

    # Initial pi/2 about X
    drive(drive_line, half_pi_envelope)

    for _i in range(refocus_count):
        wait(drive_line, tau)
        # pi about Y = phase shift of pi/2 then pi_X
        shift_phase(drive_line.tone, np.pi / 2)
        drive(drive_line, pi_envelope)
        shift_phase(drive_line.tone, -np.pi / 2)
        wait(drive_line, tau)

    # Final pi/2 about X
    drive(drive_line, half_pi_envelope)


def cycles(time):
    """*time* in cycles of the quantum system's program clock."""
    return time / pulse.ns * qs.clock_ghz


def main():
    sigma = 5 * pulse.ns  # Gaussian sigma; pulses last 4 sigma
    amp_half_pi = 0.25
    amp_pi = 0.50
    tau = 250 * pulse.ns

    print("=== Hahn Echo ===")
    scheduled = pulse.compile(hahn_echo, quantum_system=qs).lower(
        qs.qudits[0], sigma, amp_half_pi, amp_pi, tau
    )
    total_hahn = 2 * (4 * sigma) + 4 * sigma + 2 * tau
    print(f"  Expected duration: {cycles(total_hahn):.0f} clock cycles")
    print(f"  Scheduled duration: {cycles(scheduled.duration):.0f} clock cycles")
    assert round(cycles(scheduled.duration)) == round(cycles(total_hahn)), (
        f"Hahn echo is scheduled for {cycles(scheduled.duration):.0f} cycles, "
        f"not the {cycles(total_hahn):.0f} its three pulses and two waits take"
    )
    print(scheduled.mlir())
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")

    print("\n=== CPMG-4 Echo ===")
    refocus_count = 4
    scheduled = pulse.compile(cpmg_echo, quantum_system=qs).lower(
        qs.qudits[0], sigma, amp_half_pi, amp_pi, tau, refocus_count
    )
    total_cpmg = 2 * (4 * sigma) + refocus_count * (4 * sigma + 2 * tau)
    print(f"  Expected duration: {cycles(total_cpmg):.0f} clock cycles")
    print(f"  Scheduled duration: {cycles(scheduled.duration):.0f} clock cycles")
    assert round(cycles(scheduled.duration)) == round(cycles(total_cpmg)), (
        f"CPMG-{refocus_count} echo is scheduled for {cycles(scheduled.duration):.0f} cycles, "
        f"not the {cycles(total_cpmg):.0f} its pulses and waits take"
    )
    print(scheduled.mlir())
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    main()
