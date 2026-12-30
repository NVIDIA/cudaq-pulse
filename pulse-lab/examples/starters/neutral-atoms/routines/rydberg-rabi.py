# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The sweep uses one site of the atom chain and varies both controls
# on its 250 ns laser pulse.

"""Map optical Rabi excitation against laser amplitude and detuning."""

import cudaq_pulse as pulse


@pulse.kernel
def rydberg_rabi(atom, amplitude: float, detuning_hz: float):
    laser = get_drive_line(atom)
    shift_frequency(laser.tone, detuning_hz)
    drive(laser, square(250 * pulse.ns, amplitude))
