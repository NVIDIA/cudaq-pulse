// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Displace storage mode C0 twice. The sweep measures the vacuum population.
// Equal pulses at opposite phases cancel; equal phases add.
// Vary the second pulse's phase and amplitude to trace that interference.
module @cat_displacement_interference attributes {
  pulse.param_names = ["amplitude", "phase_rad"]
} {
  func.func @displacement_interference(
      %storage: !pulse.qudit,
      %amplitude: f64,
      %phase_rad: f64
  ) {
    %line, %tone = pulse.get_drive_line %storage
        {frequency_hz = 4000000000.0 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %duration = arith.constant 48 : i64
    %first_amplitude = arith.constant 0.175 : f64
    %zero = arith.constant 0.0 : f64
    %first = pulse.square %duration, %first_amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %driven, %first_tone = pulse.drive %line, %first, %tone
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    %rotated = pulse.shift_phase %first_tone, %phase_rad
        : !pulse.tone, f64 -> !pulse.tone
    %second = pulse.square %duration, %amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %out, %final_tone = pulse.drive %driven, %second, %rotated
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    return
  }
}
