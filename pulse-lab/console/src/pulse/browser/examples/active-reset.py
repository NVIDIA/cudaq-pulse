# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Measure after the preparation drive. Apply a correction only on a 1.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def active_reset(
    q: pulse.Qudit,
    amplitude: float = 0.125,
    reset_amplitude: float = 0.39269908169872414,
):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    drive(drive_line, square(16, amplitude))
    sync(drive_line, readout_line)
    measured = readout(readout_line, square(32, 0.05))
    sync(drive_line, readout_line)
    if measured:
        drive(drive_line, square(16, reset_amplitude))
