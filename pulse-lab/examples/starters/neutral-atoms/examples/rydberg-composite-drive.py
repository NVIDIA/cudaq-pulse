# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep the amplitude of two optical rotations with perpendicular axes."""

import cudaq_pulse as pulse


@pulse.kernel
def rydberg_composite_drive(atom, amplitude: float):
    laser = get_drive_line(atom)
    rotation = square(125 * pulse.ns, amplitude)
    drive(laser, rotation)
    shift_phase(laser.tone, 1.5707963267948966)
    drive(laser, rotation)
