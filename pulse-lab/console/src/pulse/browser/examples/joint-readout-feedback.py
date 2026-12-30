# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Start both readouts together. Use the right result to drive the left
# transmon, and compare the joint outcome probabilities in Run.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def joint_feedback(
    left: pulse.Qudit,
    right: pulse.Qudit,
    amplitude: float = 0.125,
    correction: float = 0.25,
):
    left_drive = get_drive_line(left)
    right_drive = get_drive_line(right)
    left_readout = get_readout_line(left)
    right_readout = get_readout_line(right)
    drive(left_drive, square(16, amplitude))
    drive(right_drive, gaussian(20, 0.22, 5))
    sync(left_drive, right_drive, left_readout, right_readout)
    readout(left_readout, square(8 * pulse.ns, 0.05))
    measured = readout(right_readout, square(12 * pulse.ns, 0.05))
    sync(left_drive, right_readout)
    if measured:
        drive(left_drive, square(4.8 * pulse.ns, correction))
