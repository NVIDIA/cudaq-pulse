# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prepare one transmon, then drive its flux line for a tunable duration.
# The device profile supplies the flux-to-frequency calibration.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def flux_pair(
    tuned: pulse.Qudit,
    partner: pulse.Qudit,
    flux_cycles: float = 24,
    amplitude: float = 0.125,
):
    microwave = get_drive_line(tuned)
    flux_q1 = get_coupling_line(tuned)
    drive(microwave, square(16, 0.125))
    sync(microwave, flux_q1)
    drive(flux_q1, square(flux_cycles, amplitude))
