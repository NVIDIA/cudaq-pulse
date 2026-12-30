# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Send the measured bit to a classical callable before choosing a drive.
# The inverted reply applies the correction on a measured 0.

import cudaq_pulse as pulse


@pulse.classical(max_latency_ns=0)
def invert(bit: pulse.Bits) -> bool:
    return not bit[0]


@pulse.kernel(schedule="asap")
def inverted_readout_reply(
    q: pulse.Qudit, amplitude: float = 0.125, correction_amplitude: float = 0.25
):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    drive(drive_line, square(16, amplitude))
    sync(drive_line, readout_line)
    measured = readout(readout_line, square(32, 0.05))
    sync(drive_line, readout_line)
    reply = invert.submit([measured]).result()
    if reply:
        drive(drive_line, square(16, correction_amplitude))
