// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fuse-pulses %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-fuse-pulses --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt --pulse-fuse-pulses --pulse-hoist-loop-invariants --pulse-schedule-asap --pulse-verify %s > /dev/null

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// Fusing unscheduled drives makes an unscheduled drive: it holds neither a
// start nor a length, which pulse-verify would read as a scheduled operation
// without a start.
// CHECK-LABEL: func.func @three_in_a_row
// CHECK: arith.constant 24 : i64
// CHECK: pulse.drive {{[^<]*}} {fused}
// CHECK-NOT: = pulse.drive %
func.func @three_in_a_row() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %zero = arith.constant 0.0 : f64
  %x = pulse.square %c8, %a, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d0, %x, %t0 : !d, !w, !t -> !d, !t
  %d2, %t2 = pulse.drive %d1, %x, %t1 : !d, !w, !t -> !d, !t
  %d3, %t3 = pulse.drive %d2, %x, %t2 : !d, !w, !t -> !d, !t
  return
}
