// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fuse-rounds="spacing=24,32" %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-fuse-pulses %s | FileCheck %s --check-prefix=KEPT

// pulse-fuse-rounds fuses drives across a loop's rounds only where they
// meet closer than a controller of its spacing allows: here one that takes
// two operations exactly 24 cycles apart or at least 32.
// pulse-fuse-pulses leaves every loop as it is.

// 8 cycles apart, refused: the rounds meet in one drive of 16.
// CHECK-LABEL: func.func @refused
// CHECK: scf.for
// CHECK: arith.constant 16 : i64
// CHECK: pulse.drive %{{.*}} {fused}
// CHECK: scf.yield
// KEPT-LABEL: func.func @refused
// KEPT: scf.for
// KEPT-NOT: fused
// KEPT: scf.yield
func.func @refused() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %n = arith.constant 8 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 1.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c = pulse.wait %a, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %e, %f = pulse.drive %c, %x, %b : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %e, %f : !pulse.drive_line, !pulse.tone
  }
  return
}

// Exactly 24 cycles apart: taken, the loop stays as it is.
// CHECK-LABEL: func.func @exact
// CHECK-NOT: fused
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @exact() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %n = arith.constant 24 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 1.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c = pulse.wait %a, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %e, %f = pulse.drive %c, %x, %b : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %e, %f : !pulse.drive_line, !pulse.tone
  }
  return
}

// 40 cycles apart: taken.
// CHECK-LABEL: func.func @apart
// CHECK-NOT: fused
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @apart() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %n = arith.constant 40 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 1.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c = pulse.wait %a, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %e, %f = pulse.drive %c, %x, %b : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %e, %f : !pulse.drive_line, !pulse.tone
  }
  return
}
