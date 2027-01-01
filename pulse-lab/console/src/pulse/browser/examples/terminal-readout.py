# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prepare the transmon, align its drive and readout lines, then measure.
# Run shows the probabilities of the resulting 0 and 1 outcomes.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def observe(q: pulse.Qudit, amplitude: float = 0.125):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    drive(drive_line, square(16, amplitude))
    sync(drive_line, readout_line)
    readout(readout_line, square(32, 0.05))
