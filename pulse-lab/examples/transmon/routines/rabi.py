# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The sweep adjusts amplitude and detuning on one transmon drive line.

"""A 32 ns Gaussian Rabi drive on one transmon."""

import cudaq_pulse as pulse


@pulse.kernel
def chevron(qudit, amplitude: float, detuning_hz: float):
    line = get_drive_line(qudit)
    shift_frequency(line.tone, detuning_hz)
    drive(line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
