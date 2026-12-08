// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-verify | FileCheck %s

// A placed function's ops are read where the schedule shaped them, each
// less its line's delay (qudit 0's drive line, 3 cycles): each line is held
// 40 cycles of a period of 40, and line a is done with the loop at
// 3 + 40 + 2 * 40 = 123 as played.

// CHECK-LABEL: func.func @main
// CHECK: pulse.period_cycles = 40
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>]>} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<placed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %amp = arith.constant 2.500000e-01 : f64
    %n = arith.constant 40 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %b, %bt = pulse.get_drive_line %1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %w = pulse.square %n, %amp, %cst : i64, f64, f64 -> !pulse.waveform
      %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 3 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v = pulse.square %n, %amp, %cst : i64, f64, f64 -> !pulse.waveform
      %b1, %bt1 = pulse.drive %b0, %v, %bt0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %a1, %at1, %b1, %bt1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    } {pulse.period_cycles = 40 : i64}
    %w9 = pulse.square %n, %amp, %cst : i64, f64, f64 -> !pulse.waveform
    %a9, %at9 = pulse.drive %2#0, %w9, %2#1 <{duration_cycles = 40 : i64, start_cycles = 123 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
