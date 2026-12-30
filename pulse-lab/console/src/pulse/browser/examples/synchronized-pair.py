# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Align two drive lines after pulses of different lengths. Then compare
# absolute tone settings on the left with relative shifts on the right.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def synchronized_pair(
    left: pulse.Qudit,
    right: pulse.Qudit,
    detuning_hz: float = 1e6,
    phase_rad: float = 0.25,
):
    left_port = get_drive_line(left)
    right_port = get_drive_line(right)
    drive(left_port, square(4.8 * pulse.ns, 0.2))
    wait(left_port, 0.8 * pulse.ns)
    drive(right_port, gaussian(8 * pulse.ns, 0.15, 2 * pulse.ns))
    sync(left_port, right_port)
    set_frequency(left_port.tone, 5.3e9 + detuning_hz)
    set_phase(left_port.tone, phase_rad)
    shift_frequency(right_port.tone, -detuning_hz)
    shift_phase(right_port.tone, -phase_rad)
    drive(left_port, square(6.4 * pulse.ns, 0.125))
    drive(right_port, square(3.2 * pulse.ns, 0.25))
