# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Choose a different drive for each measured bit. In Run, compare
# the two feedback branches and their probabilities.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def two_arm_feedback(
    q: pulse.Qudit,
    amplitude: float = 0.125,
    correction: float = 0.25,
):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    drive(drive_line, square(16, amplitude))
    sync(drive_line, readout_line)
    measured = readout(readout_line, square(32, 0.05))
    sync(drive_line, readout_line)
    if measured:
        drive(drive_line, square(16, correction))
    else:
        drive(drive_line, square(12, 0.125))
