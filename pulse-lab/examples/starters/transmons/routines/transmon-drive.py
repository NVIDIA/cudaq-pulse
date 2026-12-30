# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep duration and width fixed so the sweep isolates drive amplitude.

"""Sweep one Gaussian drive on the lattice transmon."""

import cudaq_pulse as pulse


@pulse.kernel
def transmon_drive(qudit, amplitude: float):
    control = get_drive_line(qudit)
    envelope = gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns)
    drive(control, envelope)
