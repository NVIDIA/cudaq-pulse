// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify > /dev/null

// A loop that states its period in a schedule block, after a block that
// holds one of its own: the blocks before it keep their schedules (the drive
// on line b ends with the one on line a, at 80, as the inner alap block
// places it), and the loop's rounds are placed under the policy of its
// block, as soon as possible in each 72 cycles.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// CHECK-LABEL: func.func @after_blocks(
// CHECK: pulse.drive {{.*}}<{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 16 : i64, start_cycles = 64 : i64}>
// CHECK: scf.for
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 80 : i64}>
// CHECK: } {pulse.period_cycles = 72 : i64}
// CHECK-NOT: pulse.schedule_block
func.func @after_blocks(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %n80 = arith.constant 80 : i64
  %n40 = arith.constant 40 : i64
  %n16 = arith.constant 16 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w80 = pulse.square %n80, %amp, %zero : i64, f64, f64 -> !w
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w16 = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !w
  %a1, %at1, %b1, %bt1 = pulse.schedule_block asap (%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t) {
  ^bb0(%a0: !d, %at0: !t, %b0: !d, %bt0: !t):
    %a2, %at2, %b2, %bt2 = pulse.schedule_block alap (%a0, %at0, %b0, %bt0) : (!d, !t, !d, !t) -> (!d, !t, !d, !t) {
    ^bb0(%x: !d, %xt: !t, %y: !d, %yt: !t):
      %x1, %xt1 = pulse.drive %x, %w80, %xt : !d, !w, !t -> !d, !t
      %y1, %yt1 = pulse.drive %y, %w16, %yt : !d, !w, !t -> !d, !t
      pulse.yield %x1, %xt1, %y1, %yt1 : !d, !t, !d, !t
    }
    pulse.yield %a2, %at2, %b2, %bt2 : !d, !t, !d, !t
  }
  %a3, %at3 = pulse.schedule_block asap (%a1, %at1) : (!d, !t) -> (!d, !t) {
  ^bb0(%a4: !d, %at4: !t):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a5 = %a4, %at5 = %at4) -> (!d, !t) {
      %a6, %at6 = pulse.drive %a5, %w40, %at5 : !d, !w, !t -> !d, !t
      scf.yield %a6, %at6 : !d, !t
    } {pulse.period_cycles = 72 : i64}
    pulse.yield %o#0, %o#1 : !d, !t
  }
  return
}
