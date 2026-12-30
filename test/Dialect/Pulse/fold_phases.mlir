// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fold-phases %s | FileCheck %s

// CHECK-LABEL: func.func @fold_shift_into_drive
func.func @fold_shift_into_drive() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %ph = arith.constant 0.785398163397448 : f64
  // The shift_phase should be folded into the drive as a persistent frame attr
  %t2 = pulse.shift_phase %t, %ph : !pulse.tone, f64 -> !pulse.tone
  %duration = arith.constant 40 : i64
  %amplitude = arith.constant 3.000000e-01 : f64
  %sigma = arith.constant 1.000000e+01 : f64
  %wf = pulse.gaussian %duration, %amplitude, %sigma
      : i64, f64, f64 -> !pulse.waveform
  // CHECK: = pulse.drive
  // CHECK-SAME: frame_phase_offset
  %d2, %t3 = pulse.drive %d, %wf, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  // CHECK-NOT: pulse.shift_phase
  return
}

// Two shifts before one drive fold into it only where their sum in double
// is the sum of their values counted in 2^-128 turn, as the export counts
// them: 0.25 and 0.5 make 0.75 exactly; pi / 2 and pi / 2 make pi, a
// 2^-128 turn off, so the first stays a shift_phase.
// CHECK-LABEL: func.func @fold_two_shifts
// CHECK-NOT: pulse.shift_phase
// CHECK: pulse.drive {{.*}}frame_phase_offset = 7.500000e-01
// CHECK-LABEL: func.func @keep_a_shift_that_would_not_add_exactly
// CHECK: pulse.shift_phase %{{.*}}, %{{.*}} : !pulse.tone, f64 -> !pulse.tone
// CHECK-NEXT: pulse.drive {{.*}}frame_phase_offset = 1.5707963267948966
// CHECK-NOT: pulse.shift_phase
func.func @fold_two_shifts(%wf: !pulse.waveform) {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %a = arith.constant 0.25 : f64
  %b = arith.constant 0.5 : f64
  %t1 = pulse.shift_phase %t, %a : !pulse.tone, f64 -> !pulse.tone
  %t2 = pulse.shift_phase %t1, %b : !pulse.tone, f64 -> !pulse.tone
  %d1, %t3 = pulse.drive %d, %wf, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

func.func @keep_a_shift_that_would_not_add_exactly(%wf: !pulse.waveform) {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %quarter = arith.constant 1.5707963267948966 : f64
  %t1 = pulse.shift_phase %t, %quarter : !pulse.tone, f64 -> !pulse.tone
  %t2 = pulse.shift_phase %t1, %quarter : !pulse.tone, f64 -> !pulse.tone
  %d1, %t3 = pulse.drive %d, %wf, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// CHECK-LABEL: func.func @fold_negative_zero
// CHECK-NOT: pulse.shift_phase
// CHECK: pulse.drive {{.*}}frame_phase_offset = 0.000000e+00
func.func @fold_negative_zero(%wf: !pulse.waveform) {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %zero = arith.constant -0.000000e+00 : f64
  %shifted = pulse.shift_phase %t, %zero : !pulse.tone, f64 -> !pulse.tone
  %d2, %t2 = pulse.drive %d, %wf, %shifted : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}
