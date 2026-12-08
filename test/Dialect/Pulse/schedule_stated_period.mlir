// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" | FileCheck %s --check-prefixes=CHECK,RCP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" | FileCheck %s --check-prefixes=CHECK,ALAPRCP
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" --pulse-verify > /dev/null

// A loop that states its period (pulse.period_cycles) starts each round one
// period after the one before; each op of its body repeats every period, a
// round may run on while the next starts on other lines, and each line
// leaves the loop once its last round is done with it. A line the body does
// not use is not touched.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

func.func private @y(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 16 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

// Rounds of calls: x on line a and y on line b need 40 cycles (56 with one
// drive at a time) of the stated 72. Without the period they would repeat
// every 40 and 16 cycles. The call on line c runs beside the loop.
// CHECK-LABEL: func.func @calls(
// CHECK: scf.for
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
// ASAP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
// ALAP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 48 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
// RCP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 40 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 40 : i64}>
// CHECK: } {pulse.period_cycles = 72 : i64}
// Line a leaves after its last round's x, at 184; line b after its y, at 160.
// ASAP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 184 : i64}>
// ASAP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, start_cycles = 160 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 184 : i64}>
// ALAP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, start_cycles = 208 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 216 : i64}>
// RCP: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, start_cycles = 256 : i64}>
// CHECK-NOT: pulse.schedule_block
func.func @calls(%qa: !pulse.qudit, %qb: !pulse.qudit, %qc: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %c, %ct = pulse.get_drive_line %qc : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %o:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> (!d, !t, !d, !t) {
    %a1, %at1 = pulse.call @x(%a0, %at0) : (!d, !t) -> (!d, !t)
    %b1, %bt1 = pulse.call @y(%b0, %bt0) : (!d, !t) -> (!d, !t)
    scf.yield %a1, %at1, %b1, %bt1 : !d, !t, !d, !t
  } {pulse.period_cycles = 72 : i64}
  %c9, %ct9 = pulse.call @y(%c, %ct) : (!d, !t) -> (!d, !t)
  %a9, %at9 = pulse.call @x(%o#0, %o#1) : (!d, !t) -> (!d, !t)
  %b9, %bt9 = pulse.call @y(%o#2, %o#3) : (!d, !t) -> (!d, !t)
  return
}

// The same with the drives written in place, and a stated period of 64.
// CHECK-LABEL: func.func @in_place(
// CHECK: scf.for
// ASAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 64>, start_cycles = 48 : i64}>
// RCP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// RCP: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 64>, start_cycles = 40 : i64}>
// CHECK: } {pulse.period_cycles = 64 : i64}
// ASAP: pulse.drive {{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 168 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
// CHECK-NOT: pulse.schedule_block
func.func @in_place(%qa: !pulse.qudit, %qb: !pulse.qudit, %qc: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %c, %ct = pulse.get_drive_line %qc : (!pulse.qudit) -> (!d, !t)
  %n40 = arith.constant 40 : i64
  %n16 = arith.constant 16 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w16 = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %o:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> (!d, !t, !d, !t) {
    %a1, %at1 = pulse.drive %a0, %w40, %at0 : !d, !w, !t -> !d, !t
    %b1, %bt1 = pulse.drive %b0, %w16, %bt0 : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1, %b1, %bt1 : !d, !t, !d, !t
  } {pulse.period_cycles = 64 : i64}
  %c9, %ct9 = pulse.drive %c, %w16, %ct : !d, !w, !t -> !d, !t
  %a9, %at9 = pulse.drive %o#0, %w40, %o#1 : !d, !w, !t -> !d, !t
  %b9, %bt9 = pulse.drive %o#2, %w16, %o#3 : !d, !w, !t -> !d, !t
  return
}

// A loop that states its period inside one that does not: 3 rounds of 48,
// the last done with line a at 136.
// CHECK-LABEL: func.func @nested(
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 152, 48>, start_cycles = 0 : i64}>
// CHECK: } {pulse.period_cycles = 48 : i64}
// CHECK: pulse.call @y({{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 152>, start_cycles = 136 : i64}>
func.func @nested(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %o:4 = scf.for %i = %c0 to %c4 step %c1 iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> (!d, !t, !d, !t) {
    %s:2 = pulse.sync %a0, %b0 : !d, !d -> !d, !d
    %n:2 = scf.for %j = %c0 to %c3 step %c1 iter_args(%a1 = %s#0, %at1 = %at0) -> (!d, !t) {
      %a2, %at2 = pulse.call @x(%a1, %at1) : (!d, !t) -> (!d, !t)
      scf.yield %a2, %at2 : !d, !t
    } {pulse.period_cycles = 48 : i64}
    %e:2 = pulse.sync %n#0, %s#1 : !d, !d -> !d, !d
    %b2, %bt2 = pulse.call @y(%e#1, %bt0) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %n#1, %b2, %bt2 : !d, !t, !d, !t
  }
  return
}
