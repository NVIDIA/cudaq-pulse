// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fold-constants %s | FileCheck %s --check-prefix=FOLD
// RUN: cudaq-pulse-opt --pulse-fold-phases %s | FileCheck %s --check-prefix=PHASES
// RUN: cudaq-pulse-opt --pulse-fold-constants --pulse-fold-phases %s | FileCheck %s --check-prefix=BOTH

// pulse-fold-constants drops a frame change by zero and merges equal
// constants; pulse-fold-phases only moves frame changes into the drives they
// precede.
// FOLD-LABEL: func.func @frames
// FOLD-COUNT-1: arith.constant 2.000000e-01
// FOLD-NOT: arith.constant 2.000000e-01
// FOLD-NOT: pulse.shift_phase
// FOLD-NOT: frame_phase_offset

// PHASES-LABEL: func.func @frames
// PHASES-COUNT-2: arith.constant 2.000000e-01
// PHASES-NOT: pulse.shift_phase
// PHASES: pulse.drive {{.*}}frame_phase_offset = 0.000000e+00

// BOTH-LABEL: func.func @frames
// BOTH-COUNT-1: arith.constant 2.000000e-01
// BOTH-NOT: arith.constant 2.000000e-01
// BOTH-NOT: pulse.shift_phase
// BOTH-NOT: frame_phase_offset
func.func @frames() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c40 = arith.constant 40 : i64
  %a = arith.constant 2.000000e-01 : f64
  %b = arith.constant 2.000000e-01 : f64
  %none = arith.constant 0.000000e+00 : f64
  %sigma = arith.constant 1.000000e+01 : f64
  %x = pulse.gaussian %c40, %a, %sigma : i64, f64, f64 -> !pulse.waveform
  %y = pulse.gaussian %c40, %b, %sigma : i64, f64, f64 -> !pulse.waveform
  %t1 = pulse.shift_phase %t0, %none : !pulse.tone, f64 -> !pulse.tone
  %d1, %t2 = pulse.drive %d0, %x, %t1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2, %t3 = pulse.drive %d1, %y, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// FOLD-LABEL: func.func @straight_line_constants
// FOLD-NEXT: %[[SEVEN:.*]] = arith.constant 7 : i64
// FOLD-NEXT: return %[[SEVEN]], %[[SEVEN]], %[[SEVEN]] : i64, i64, i64
func.func @straight_line_constants() -> (i64, i64, i64) {
  %first = arith.constant 7 : i64
  %same = arith.constant 7 : i64
  %four = arith.constant 4 : i64
  %three = arith.constant 3 : i64
  %folded = arith.addi %four, %three : i64
  return %first, %same, %folded : i64, i64, i64
}
