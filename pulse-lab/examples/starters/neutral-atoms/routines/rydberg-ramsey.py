# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Two half rotations convert phase accumulated during the wait into
# a measurable excited-state population.

"""Read out an optical Ramsey fringe by varying the final pulse phase."""

import cudaq_pulse as pulse


@pulse.kernel
def rydberg_ramsey(atom, phase_rad: float):
    laser = get_drive_line(atom)
    half_pi = square(125 * pulse.ns, 1.0)
    drive(laser, half_pi)
    wait(laser, 200 * pulse.ns)
    shift_phase(laser.tone, phase_rad)
    drive(laser, half_pi)
