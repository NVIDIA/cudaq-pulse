# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Integrate a 16-cycle acquisition window four cycles into the probe.
# The final argument supplies the two discriminator rows.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def observe_probe(q: pulse.Qudit, amplitude: float = 0.125):
    drive_line = get_drive_line(q)
    readout_line = get_readout_line(q)
    drive(drive_line, square(16, amplitude))
    sync(drive_line, readout_line)
    probe_pulse = probe(readout_line, square(32, 0.05))
    acquire(probe_pulse, 4, square(16, 1.0), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
