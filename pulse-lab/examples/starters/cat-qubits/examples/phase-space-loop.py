# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The first turns are fixed at a quarter turn. Scan the closing angle
# to see where the four displacements bring the mode back to vacuum.

"""Sweep the angle of the last displacement in a square phase-space loop."""

import cudaq_pulse as pulse


@pulse.kernel
def phase_space_loop(storage, closing_phase: float):
    control = get_drive_line(storage)
    leg = square(32 * pulse.ns, 0.35)
    drive(control, leg)
    shift_phase(control.tone, 1.5707963267948966)
    drive(control, leg)
    shift_phase(control.tone, 1.5707963267948966)
    drive(control, leg)
    shift_phase(control.tone, closing_phase)
    drive(control, leg)
