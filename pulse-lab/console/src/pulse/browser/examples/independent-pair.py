# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The two drive lines can run concurrently. Compare their overlapping
# square and Gaussian envelopes.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def independent_pair(
    left: pulse.Qudit,
    right: pulse.Qudit,
    left_amplitude: float = 0.125,
    right_amplitude: float = 0.25,
):
    left_port = get_drive_line(left)
    right_port = get_drive_line(right)
    drive(left_port, square(8, left_amplitude))
    wait(right_port, 3)
    drive(right_port, gaussian(12, right_amplitude, 3))
    wait(left_port, 4)
    drive(left_port, square(8, left_amplitude))
