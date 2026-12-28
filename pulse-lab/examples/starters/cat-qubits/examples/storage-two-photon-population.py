# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vary a displacement and track the occupation of the two-photon number state."""

import cudaq_pulse as pulse


@pulse.kernel
def storage_two_photon_population(storage, drive_amplitude: float):
    control = get_drive_line(storage)
    drive(control, square(48 * pulse.ns, drive_amplitude))
