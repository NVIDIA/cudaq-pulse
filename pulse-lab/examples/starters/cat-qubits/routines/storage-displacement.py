# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep the pulse duration fixed and sweep the displacement amplitude.

"""Displace the storage mode from vacuum with a resonant pulse."""

import cudaq_pulse as pulse


@pulse.kernel
def storage_displacement(storage, drive_amplitude: float):
    control = get_drive_line(storage)
    drive(control, square(32 * pulse.ns, drive_amplitude))
