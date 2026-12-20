// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fuse-pulses %s | FileCheck %s

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// Scheduled drives fuse only where the second starts as the first ends: one
// pulse would play through a gap between them.
// CHECK-LABEL: func.func @gap
// CHECK-COUNT-2: pulse.drive {{.*}}duration_cycles = 8 : i64
// CHECK-NOT: fused
func.func @gap() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %x = pulse.square %c8, %a, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d0, %x, %t0 <{duration_cycles = 8 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  %d2, %t2 = pulse.drive %d1, %x, %t1 <{duration_cycles = 8 : i64, start_cycles = 16 : i64}> : !d, !w, !t -> !d, !t
  return
}

// Back to back, they fuse into one drive that keeps the first's start.
// CHECK-LABEL: func.func @back_to_back
// CHECK: pulse.drive {{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}> {fused}
// CHECK-NOT: = pulse.drive %
func.func @back_to_back() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %x = pulse.square %c8, %a, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d0, %x, %t0 <{duration_cycles = 8 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  %d2, %t2 = pulse.drive %d1, %x, %t1 <{duration_cycles = 8 : i64, start_cycles = 8 : i64}> : !d, !w, !t -> !d, !t
  return
}
