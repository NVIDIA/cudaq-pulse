# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The inversion sits halfway between the two half rotations. Vary
# the final phase to read out the refocused coherence.

"""Refocus a static detuning and sweep the final rotation's phase."""

import cudaq_pulse as pulse


@pulse.kernel
def transmon_hahn_echo(qudit, phase_rad: float):
    control = get_drive_line(qudit)
    half_pi = gaussian(24 * pulse.ns, 0.11, 6 * pulse.ns)
    pi_pulse = gaussian(24 * pulse.ns, 0.22, 6 * pulse.ns)
    drive(control, half_pi)
    wait(control, 40 * pulse.ns)
    drive(control, pi_pulse)
    wait(control, 40 * pulse.ns)
    shift_phase(control.tone, phase_rad)
    drive(control, half_pi)
