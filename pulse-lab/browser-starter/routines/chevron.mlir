// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Surface-17 transmon D1. The target clock is 2 GHz (0.5 ns per cycle).
// Use the tutorial's 32 ns Gaussian with an 8 ns sigma.
// Vary drive amplitude and detuning to map the excited-state response.
module @rabi attributes {pulse.param_names = ["amplitude", "detuning_hz"]} {
  func.func @chevron(%q: !pulse.qudit, %amplitude: f64, %detuning_hz: f64) {
    %line, %tone = pulse.get_drive_line %q
        {frequency_hz = 3884968867.2938495 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %shifted = pulse.shift_frequency %tone, %detuning_hz
        : !pulse.tone, f64 -> !pulse.tone
    %duration = arith.constant 64 : i64
    %sigma = arith.constant 16.0 : f64
    %shape = pulse.gaussian %duration, %amplitude, %sigma
        : i64, f64, f64 -> !pulse.waveform
    %out, %driven = pulse.drive %line, %shape, %shifted
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    return
  }
}
