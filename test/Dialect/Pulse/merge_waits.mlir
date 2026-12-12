// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-merge-waits %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-merge-waits --pulse-schedule-alap %s | FileCheck %s --check-prefix=TIME
// RUN: cudaq-pulse-opt --pulse-merge-waits --pulse-schedule-alap --pulse-frame-changes %s | FileCheck %s --check-prefix=PLACE

// Waits in a row on one line become one wait of their total length.
// CHECK-LABEL: func.func @in_a_row
// CHECK: arith.constant 350 : i64
// CHECK: pulse.wait
// CHECK-NOT: pulse.wait
// CHECK: pulse.drive
// TIME-LABEL: func.func @in_a_row
// TIME: pulse.drive {{.*}}start_cycles = 350
func.func @in_a_row() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c100 = arith.constant 100 : i64
  %c50 = arith.constant 50 : i64
  %c200 = arith.constant 200 : i64
  %w100 = pulse.duration_from_int %c100 : (i64) -> !pulse.duration
  %w50 = pulse.duration_from_int %c50 : (i64) -> !pulse.duration
  %w200 = pulse.duration_from_int %c200 : (i64) -> !pulse.duration
  %d1 = pulse.wait %d0, %w100 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %d2 = pulse.wait %d1, %w50 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %d3 = pulse.wait %d2, %w200 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %c40 = arith.constant 40 : i64
  %a = arith.constant 1.000000e-01 : f64
  %z = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c40, %a, %z : i64, f64, f64 -> !pulse.waveform
  %d4, %t1 = pulse.drive %d3, %x, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// A drive between two waits, or a wait whose length is a parameter, keeps
// them apart.
// CHECK-LABEL: func.func @apart
// CHECK-COUNT-2: pulse.wait
// CHECK: pulse.drive
// CHECK-COUNT-2: pulse.wait
func.func @apart(%len: i64) {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c100 = arith.constant 100 : i64
  %w100 = pulse.duration_from_int %c100 : (i64) -> !pulse.duration
  %wlen = pulse.duration_from_int %len : (i64) -> !pulse.duration
  %d1 = pulse.wait %d0, %w100 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %d2 = pulse.wait %d1, %wlen {pulse.variable_wait, pulse.min_cycles = 0 : i64} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %c40 = arith.constant 40 : i64
  %a = arith.constant 1.000000e-01 : f64
  %z = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c40, %a, %z : i64, f64, f64 -> !pulse.waveform
  %d3, %t1 = pulse.drive %d2, %x, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d4 = pulse.wait %d3, %w100 {pulse.variable_wait, pulse.min_cycles = 10 : i64} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %d5 = pulse.wait %d4, %w100 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  return
}

// A tone change between two waits keeps them apart: it is made after the
// first, where the program reaches it on the line.
// CHECK-LABEL: func.func @tone_change_between
// CHECK: pulse.wait
// CHECK-NEXT: pulse.shift_frequency
// CHECK-NEXT: pulse.wait
// PLACE-LABEL: func.func @tone_change_between
// PLACE: pulse.shift_frequency {{.*}}start_cycles = 400
func.func @tone_change_between() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c400 = arith.constant 400 : i64
  %c500 = arith.constant 500 : i64
  %w400 = pulse.duration_from_int %c400 : (i64) -> !pulse.duration
  %w500 = pulse.duration_from_int %c500 : (i64) -> !pulse.duration
  %hz = arith.constant 1.000000e+06 : f64
  %d1 = pulse.wait %d0, %w400 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %t1 = pulse.shift_frequency %t0, %hz : !pulse.tone, f64 -> !pulse.tone
  %d2 = pulse.wait %d1, %w500 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %c40 = arith.constant 40 : i64
  %a = arith.constant 1.000000e-01 : f64
  %z = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c40, %a, %z : i64, f64, f64 -> !pulse.waveform
  %d3, %t2 = pulse.drive %d2, %x, %t1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}
