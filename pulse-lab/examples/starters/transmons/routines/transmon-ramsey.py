# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The free-evolution wait lets phase accumulate. The second half
# rotation converts phase into an excited-state population.

"""Sweep the second rotation's phase after a 60 ns Ramsey wait."""

import cudaq_pulse as pulse


@pulse.kernel
def transmon_ramsey(qudit, phase_rad: float):
    control = get_drive_line(qudit)
    half_pi = gaussian(24 * pulse.ns, 0.11, 6 * pulse.ns)
    drive(control, half_pi)
    wait(control, 60 * pulse.ns)
    shift_phase(control.tone, phase_rad)
    drive(control, half_pi)
