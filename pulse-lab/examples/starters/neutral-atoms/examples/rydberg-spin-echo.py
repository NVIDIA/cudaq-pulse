# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Insert a Rydberg inversion between the two waits of a Ramsey sequence."""

import cudaq_pulse as pulse


@pulse.kernel
def rydberg_spin_echo(atom, phase_rad: float):
    laser = get_drive_line(atom)
    half_pi = square(125 * pulse.ns, 1.0)
    drive(laser, half_pi)
    wait(laser, 240 * pulse.ns)
    drive(laser, square(250 * pulse.ns, 1.0))
    wait(laser, 240 * pulse.ns)
    shift_phase(laser.tone, phase_rad)
    drive(laser, half_pi)
