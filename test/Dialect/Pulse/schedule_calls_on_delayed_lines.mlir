// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN

// Qudit 0's drive line plays 3 cycles late. Each call runs a copy of @cx
// whose drives on that line, and the changes of its tone, start 3 cycles
// later: one copy for each place the line takes among the arguments. A
// call keeps the start it is scheduled at and lasts until its copy ends;
// @cx stays as it is. Written out, each line plays the copy's drives and
// tone changes at the call's start.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>, #pulse.line<drive, qudits = [1]>]>} {
  // CHECK-LABEL: func.func private @cx(
  // CHECK-SAME: pulse.length_cycles = 50 : i64, pulse.schedule_state = #pulse.schedule_state<timed>
  // CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 20 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 40 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 40 : i64
  func.func private @cx(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 50 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 20 : i64
    %n10 = arith.constant 10 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
    %w10 = pulse.square %n10, %amp, %zero : i64, f64, f64 -> !w
    %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 20 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %s:2 = pulse.sync %a1, %b : !d, !d -> !d, !d
    %b1, %bt1 = pulse.drive %s#1, %w, %bt <{duration_cycles = 20 : i64, start_cycles = 20 : i64}> : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_phase %at1, %amp <{duration_cycles = 0 : i64, start_cycles = 40 : i64}> : !t, f64 -> !t
    %a2, %at3 = pulse.drive %s#0, %w10, %at2 <{duration_cycles = 10 : i64, start_cycles = 40 : i64}> : !d, !w, !t -> !d, !t
    return %a2, %at3, %b1, %bt1 : !d, !t, !d, !t
  }
  // CHECK-LABEL: func.func private @cx.delay0.0.3.3(
  // CHECK-SAME: pulse.length_cycles = 50 : i64, pulse.line_delays = array<i64: 0, 0, 3, 3>, pulse.schedule_state = #pulse.schedule_state<placed>, pulse.scheduled_from = @cx
  // CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 23 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 40 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 40 : i64
  // CHECK-LABEL: func.func private @cx.delay3.3.0.0(
  // CHECK-SAME: pulse.length_cycles = 53 : i64, pulse.line_delays = array<i64: 3, 3, 0, 0>, pulse.schedule_state = #pulse.schedule_state<placed>, pulse.scheduled_from = @cx
  // CHECK: pulse.drive {{.*}}start_cycles = 3 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 20 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 43 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 43 : i64

  // CHECK-LABEL: func.func @kept(
  // CHECK-SAME: pulse.schedule_state = #pulse.schedule_state<placed>
  // CHECK: pulse.call @cx.delay3.3.0.0({{.*}}<{duration_cycles = 53 : i64, start_cycles = 0 : i64}>
  // CHECK: pulse.call @cx.delay0.0.3.3({{.*}}<{duration_cycles = 50 : i64, start_cycles = 40 : i64}>
  // CHECK: pulse.call @cx.delay3.3.0.0({{.*}}<{duration_cycles = 53 : i64, start_cycles = 80 : i64}>
  // WRITTEN-LABEL: func.func @kept(
  // WRITTEN: pulse.drive {{.*}}start_cycles = 3 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 20 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 43 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 43 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 40 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 63 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 80 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 80 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 83 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 100 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 123 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 123 : i64
  func.func @kept() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %g:4 = pulse.call @cx(%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %h:4 = pulse.call @cx(%g#2, %g#3, %g#0, %g#1) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %k:4 = pulse.call @cx(%h#2, %h#3, %h#0, %h#1) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    return
  }
}
