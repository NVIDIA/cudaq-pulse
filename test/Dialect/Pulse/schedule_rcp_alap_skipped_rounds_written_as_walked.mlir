// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Rounds of four rounds under alap_rcp on two controllers whose starts are
// known exactly: qudit 3's line moves 32 cycles an inner round and qudit 1's
// 40. Two drive lanes serve the two lines: each drive takes the lane freed
// last of those free when it is ready, so each line keeps a lane of its own
// and plays at its own period, as under alap, both ending at 960; the pass
// skips rounds and writes one loop of loops, as it does walking every round
// (the test hook). Before, a drive took the lane freed first, the two lines
// swapped lanes and qudit 3's line was held to 40 cycles a round.
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-verify | FileCheck %s
// RUN: env CUDAQ_PULSE_TEST_WALK_LOOPS=1 cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s

// CHECK: scf.for %{{.*}} = %c0 to %c6 step
// CHECK: scf.for %{{.*}} = %c0 to %c4 step
// CHECK: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 128, 32>, start_cycles = 192 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 160, 40>, start_cycles = 0 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 128, 32>, start_cycles = 208 : i64}>
// CHECK-NOT: scf.for
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 3>, #pulse.controller<>]>} {
  func.func @kernel() {
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d3, %t3 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n16 = arith.constant 16 : i64
    %n40 = arith.constant 40 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w16 = pulse.square %n16, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %o:4 = scf.for %i = %c0 to %c6 step %c1 iter_args(%a3 = %d3, %at3 = %t3, %a1 = %d1, %at1 = %t1) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %p:4 = scf.for %j = %c0 to %c4 step %c1 iter_args(%b3 = %a3, %bt3 = %at3, %b1 = %a1, %bt1 = %at1) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %x, %xt = pulse.drive %b3, %w16, %bt3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %y, %yt = pulse.drive %b1, %w40, %bt1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %u, %ut = pulse.drive %x, %w16, %xt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %u, %ut, %y, %yt : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %p#0, %p#1, %p#2, %p#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}
