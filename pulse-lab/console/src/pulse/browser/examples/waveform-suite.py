# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Compare shaped and sampled drives in the output envelopes. The
# complex envelope puts the cosine derivative in its quadrature.

import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def waveform_suite(q: pulse.Qudit, amplitude: float = 0.125, beta: float = 0.25):
    port = get_drive_line(q)
    envelope = cosine(32, amplitude)
    quadrature = envelope + 1j * beta * derivative(envelope)
    drive(port, drag(40, amplitude, 8, beta))
    drive(port, cosine(24, amplitude))
    drive(port, gaussian_square(40, amplitude, 7, 12))
    drive(port, tanh_ramp(16, amplitude, 4))
    drive(port, quadrature)
    drive(port, custom_samples([0.015, 0.09, 0.125, -0.04, 0.025, 0.0]))
