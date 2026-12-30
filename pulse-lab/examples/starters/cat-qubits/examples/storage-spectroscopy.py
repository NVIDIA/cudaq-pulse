# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A constant envelope isolates how the storage mode responds to detuning.

"""Find the storage-mode resonance by sweeping the drive frequency."""

import cudaq_pulse as pulse


@pulse.kernel
def storage_spectroscopy(storage, detuning_hz: float):
    control = get_drive_line(storage)
    shift_frequency(control.tone, detuning_hz)
    drive(control, square(96 * pulse.ns, 0.35))
