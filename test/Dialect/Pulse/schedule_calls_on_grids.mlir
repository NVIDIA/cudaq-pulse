// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-alap | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=max-drives=2" | FileCheck %s --check-prefixes=CHECK,RCP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=max-drives=2 alap" | FileCheck %s --check-prefixes=CHECK,ALAPRCP
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap --pulse-frame-changes --pulse-verify --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN

// On lines whose controllers start operations on grids coarser than one
// cycle, a call starts on the grids of the lines it has operations on, and
// a definition whose own schedule does not fit them is scheduled again for
// them: the call runs that copy, made once per set of grids.

!d = !pulse.drive_line
!t = !pulse.tone

// Qudit 0's drive line starts operations every 4 cycles, qudit 1's every 3.
// The definitions keep their own schedules. A copy is scheduled forward
// whatever the policy, under the limits where the pass has them (and named
// after them), and placed after its definition, its copies in name order.
// CHECK-LABEL: func.func private @two(
// CHECK: start_cycles = 0 : i64
// CHECK: start_cycles = 10 : i64
// CHECK-LABEL: func.func private @two.grid3{{(\.limit2\.2)?}}(
// CHECK-SAME: pulse.length_cycles = 22 : i64, pulse.line_grids = array<i64: 3>
// CHECK-SAME: pulse.scheduled_from = @two
// CHECK: start_cycles = 0 : i64
// CHECK: start_cycles = 12 : i64
// CHECK-LABEL: func.func private @two.grid4{{(\.limit2\.2)?}}(
// CHECK-SAME: pulse.line_grids = array<i64: 4>
// CHECK: start_cycles = 12 : i64
// CHECK-LABEL: func.func private @fits(
// CHECK-NOT: scheduled_from
// CHECK-LABEL: func.func private @both(
// CHECK: start_cycles = 10 : i64
// CHECK-LABEL: func.func private @both.grid4.3{{(\.limit2\.2)?}}(
// RCP-SAME: pulse.lane_limits = array<i64: 2, 2, 0, 0>
// CHECK-SAME: pulse.line_grids = array<i64: 4, 3>
// CHECK-SAME: pulse.scheduled_from = @both
// CHECK: start_cycles = 0 : i64
// CHECK: start_cycles = 12 : i64
//
// Each call starts on the grids of its lines: @both on 12, the least common
// multiple of 4 and 3. @both's last sync is at its cycle 22, on the grid 12
// at 24: the call after it on qudit 1 starts 24 cycles after it does.
// CHECK-LABEL: func.func @kernel(
// ASAP: pulse.call @two.grid4({{.*}}<{duration_cycles = 22 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @two.grid3({{.*}}<{duration_cycles = 22 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @two.grid4({{.*}}<{duration_cycles = 22 : i64, start_cycles = 24 : i64}>
// ASAP: pulse.call @fits({{.*}}<{duration_cycles = 22 : i64, start_cycles = 48 : i64}>
// ASAP: pulse.call @fits({{.*}}<{duration_cycles = 22 : i64, start_cycles = 24 : i64}>
// ASAP: pulse.call @both.grid4.3({{.*}}<{duration_cycles = 22 : i64, start_cycles = 72 : i64}>
// ASAP: pulse.call @fits({{.*}}<{duration_cycles = 22 : i64, start_cycles = 96 : i64}>
// ALAP: pulse.call @two.grid4({{.*}}start_cycles = 0 : i64}>
// ALAP: pulse.call @two.grid3({{.*}}start_cycles = 24 : i64}>
// ALAP: pulse.call @two.grid4({{.*}}start_cycles = 24 : i64}>
// ALAP: pulse.call @fits({{.*}}start_cycles = 48 : i64}>
// ALAP: pulse.call @fits({{.*}}start_cycles = 48 : i64}>
// ALAP: pulse.call @both.grid4.3({{.*}}start_cycles = 72 : i64}>
// ALAP: pulse.call @fits({{.*}}start_cycles = 96 : i64}>
// Under the limits each pulse of a call takes the lane its gate written out
// takes (the lane freed last of those free when it is ready): the two lanes
// hold the calls where asap and alap place them.
// RCP: pulse.call @two.grid4.limit2.2({{.*}}start_cycles = 0 : i64}>
// RCP: pulse.call @two.grid3.limit2.2({{.*}}start_cycles = 0 : i64}>
// RCP: pulse.call @two.grid4.limit2.2({{.*}}start_cycles = 24 : i64}>
// RCP: pulse.call @fits({{.*}}start_cycles = 48 : i64}>
// RCP: pulse.call @fits({{.*}}start_cycles = 24 : i64}>
// RCP: pulse.call @both.grid4.3.limit2.2({{.*}}start_cycles = 72 : i64}>
// RCP: pulse.call @fits({{.*}}start_cycles = 96 : i64}>
// ALAPRCP: pulse.call @two.grid4.limit2.2({{.*}}start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @two.grid3.limit2.2({{.*}}start_cycles = 24 : i64}>
// ALAPRCP: pulse.call @two.grid4.limit2.2({{.*}}start_cycles = 24 : i64}>
// ALAPRCP: pulse.call @fits({{.*}}start_cycles = 48 : i64}>
// ALAPRCP: pulse.call @fits({{.*}}start_cycles = 48 : i64}>
// ALAPRCP: pulse.call @both.grid4.3.limit2.2({{.*}}start_cycles = 72 : i64}>
// ALAPRCP: pulse.call @fits({{.*}}start_cycles = 96 : i64}>
//
// Written out, each drive starts on its line's grid.
// WRITTEN-LABEL: func.func @kernel(
// WRITTEN-NOT: pulse.call
// WRITTEN: pulse.drive {{.*}}start_cycles = 0 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 12 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 72 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 84 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 96 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 108 : i64}>
// WRITTEN-NOT: func.func private
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>], controllers = [#pulse.controller<grid_cycles = 4>, #pulse.controller<grid_cycles = 3>]>} {
  // Its second drive starts at its cycle 10: it fits neither line.
  func.func private @two(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 20 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 10 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    return %d2, %t2 : !d, !t
  }
  // Its second drive starts at its cycle 12: it fits both lines.
  func.func private @fits(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 22 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 12 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    return %d2, %t2 : !d, !t
  }
  // On both lines: the second line's drive starts at its cycle 10, after a
  // sync of the two.
  func.func private @both(%c: !d, %ct: !t, %u: !d, %ut: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 20 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %s:2 = pulse.sync %c, %u : !d, !d -> !d, !d
    %c1, %ct1 = pulse.drive %s#0, %w, %ct <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    %r:2 = pulse.sync %c1, %s#1 : !d, !d -> !d, !d
    %u1, %ut1 = pulse.drive %r#1, %w, %ut <{duration_cycles = 10 : i64, start_cycles = 10 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    %e:2 = pulse.sync %r#0, %u1 : !d, !d -> !d, !d
    return %e#0, %ct1, %e#1, %ut1 : !d, !t, !d, !t
  }
  func.func @kernel() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a0, %ta = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b0, %tb = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %a1:2 = pulse.call @two(%a0, %ta) : (!d, !t) -> (!d, !t)
    %b1:2 = pulse.call @two(%b0, %tb) : (!d, !t) -> (!d, !t)
    %a2:2 = pulse.call @two(%a1#0, %a1#1) : (!d, !t) -> (!d, !t)
    %a3:2 = pulse.call @fits(%a2#0, %a2#1) : (!d, !t) -> (!d, !t)
    %b2:2 = pulse.call @fits(%b1#0, %b1#1) : (!d, !t) -> (!d, !t)
    %x:4 = pulse.call @both(%a3#0, %a3#1, %b2#0, %b2#1) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %b3:2 = pulse.call @fits(%x#2, %x#3) : (!d, !t) -> (!d, !t)
    return
  }
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

// One controller whose lines start operations every 4 cycles: the calls of
// @two run its copy, and each drive starts on the grid.
// CHECK-LABEL: func.func private @two.grid4{{(\.limit2\.2)?}}(
// CHECK-LABEL: func.func @one_controller(
// CHECK: pulse.call @two.grid4{{(\.limit2\.2)?}}({{.*}}<{duration_cycles = 22 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.call @two.grid4{{(\.limit2\.2)?}}({{.*}}<{duration_cycles = 22 : i64, start_cycles = 24 : i64}>
// WRITTEN-LABEL: func.func @one_controller(
// WRITTEN: pulse.drive {{.*}}start_cycles = 0 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 12 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 24 : i64}>
// WRITTEN: pulse.drive {{.*}}start_cycles = 36 : i64}>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0]>], controllers = [#pulse.controller<grid_cycles = 4>]>} {
  func.func private @two(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 20 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 10 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    return %d2, %t2 : !d, !t
  }
  func.func @one_controller() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %a0, %ta = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %a1:2 = pulse.call @two(%a0, %ta) : (!d, !t) -> (!d, !t)
    %a2:2 = pulse.call @two(%a1#0, %a1#1) : (!d, !t) -> (!d, !t)
    return
  }
}
