# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Send three identical square pulses with a four-cycle wait after each.
# Vary amplitude to see how the rotations accumulate.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def repeated_drive(q: pulse.Qudit, amplitude: float = 0.125):
    port = get_drive_line(q)
    for _ in range(3):
        drive(port, square(8, amplitude))
        wait(port, 4)
