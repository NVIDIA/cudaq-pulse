// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>, pulse.qudit_count = 2 : i64} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line0, %tone0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line1, %tone1 = pulse.get_drive_line %q1 {frequency_hz = 5.0e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %cycles0 = arith.constant 8 : i64
    %cycles1 = arith.constant 6 : i64
    %a0 = arith.constant 0.3 : f64
    %a1 = arith.constant 0.18 : f64
    %zero = arith.constant 0.0 : f64
    %wave0 = pulse.square %cycles0, %a0, %zero : i64, f64, f64 -> !pulse.waveform
    %wave1 = pulse.square %cycles1, %a1, %zero : i64, f64, f64 -> !pulse.waveform
    %after0, %next0 = pulse.drive %line0, %wave0, %tone0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %joined0, %joined1 = pulse.sync %after0, %line1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %after1, %next1 = pulse.drive %joined1, %wave1, %tone1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
