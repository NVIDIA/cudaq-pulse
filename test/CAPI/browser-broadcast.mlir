// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0, 1]>]>,
  pulse.qudit_count = 2 : i64
} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %q0, %q1 {frequency_hz = 5.0e+09 : f64}
      : (!pulse.qudit, !pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %cycles = arith.constant 8 : i64
    %amplitude = arith.constant 0.3 : f64
    %zero = arith.constant 0.0 : f64
    %waveform = pulse.square %cycles, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %driven, %updated = pulse.drive %line, %waveform, %tone
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
