// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sweep the amplitude and detuning of one 250 ns laser pulse on A0.
// The workspace shows the full 16-site device; the simulation evolves A0.
// Read the final population across the sweep to see the Rabi chevron.
module @rydberg_chevron attributes {
  pulse.param_names = ["amplitude", "detuning_hz"]
} {
  func.func @rydberg_chevron(
      %atom: !pulse.qudit,
      %amplitude: f64,
      %detuning_hz: f64
  ) {
    %line, %tone = pulse.get_drive_line %atom
        {frequency_hz = 0.0 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %detuned = pulse.shift_frequency %tone, %detuning_hz
        : !pulse.tone, f64 -> !pulse.tone
    %duration = arith.constant 250 : i64
    %zero = arith.constant 0.0 : f64
    %shape = pulse.square %duration, %amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %out, %final_tone = pulse.drive %line, %shape, %detuned
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    return
  }
}
