// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.qudit_count = 2 : i64
} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.get_drive_line %q1 {frequency_hz = 5.0e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %cycles = arith.constant 12 : i64
    %a0 = arith.constant 0.2 : f64
    %a1 = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w0 = pulse.square %cycles, %a0, %zero : i64, f64, f64 -> !pulse.waveform
    %w1 = pulse.square %cycles, %a1, %zero : i64, f64, f64 -> !pulse.waveform
    %d0a, %t0a = pulse.drive %d0, %w0, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d1a, %t1a = pulse.drive %d1, %w1, %t1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
