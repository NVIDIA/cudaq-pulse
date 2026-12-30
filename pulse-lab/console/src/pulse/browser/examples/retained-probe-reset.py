# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Each round acquires a window inside the probe and resets on a 1.
# The zero unroll threshold keeps the loop in scheduled Pulse MLIR.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap", unroll_threshold=0)
def repeated_probe_reset(
    q: pulse.Qudit,
    amplitude: float = 0.125,
    reset_amplitude: float = 0.39269908169872414,
):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    for _ in range(3):
        drive(drive_line, square(16, amplitude))
        sync(drive_line, readout_line)
        signal = probe(readout_line, square(32, 0.05))
        measured = acquire(signal, 4, square(16, 1.0))
        sync(drive_line, readout_line)
        if measured:
            drive(drive_line, square(16, reset_amplitude))
        sync(drive_line, readout_line)
