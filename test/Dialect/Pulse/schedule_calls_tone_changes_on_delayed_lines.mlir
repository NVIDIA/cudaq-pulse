// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-frame-changes --pulse-expand-calls --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-frame-changes --pulse-expand-calls --pulse-verify | FileCheck %s

// A tone change in a call on lines with a delay is made where the same
// change written in place is: once its tone's last pulse ends on the line
// that played it and its own line reaches it, and no later than the drive
// that plays with it. Qudit 0's line plays 7 cycles late. @t drives qudit
// 1's line with qudit 0's tone, changes the tone and drives qudit 0's line
// with it: the change is made where the first drive ends on qudit 1's line
// (36), not 7 cycles after the definition places it.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 7>, #pulse.line<drive, qudits = [1]>]>} {
  func.func private @t(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 56 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n36 = arith.constant 36 : i64
    %n20 = arith.constant 20 : i64
    %amp = arith.constant 0.25 : f64
    %ph = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %w36 = pulse.square %n36, %amp, %z : i64, f64, f64 -> !w
    %w20 = pulse.square %n20, %amp, %z : i64, f64, f64 -> !w
    %b1, %at1 = pulse.drive %b, %w36, %at <{duration_cycles = 36 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_phase %at1, %ph <{duration_cycles = 0 : i64, start_cycles = 36 : i64}> : !t, f64 -> !t
    %a1, %at3 = pulse.drive %a, %w20, %at2 <{duration_cycles = 20 : i64, start_cycles = 36 : i64}> : !d, !w, !t -> !d, !t
    return %a1, %at3, %b1, %bt : !d, !t, !d, !t
  }

  // CHECK-LABEL: func.func @kept(
  // CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 36 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 43 : i64
  func.func @kept() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %g:4 = pulse.call @t(%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    return
  }

  // CHECK-LABEL: func.func @in_place(
  // CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 36 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 43 : i64
  func.func @in_place() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %n36 = arith.constant 36 : i64
    %n20 = arith.constant 20 : i64
    %amp = arith.constant 0.25 : f64
    %ph = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %w36 = pulse.square %n36, %amp, %z : i64, f64, f64 -> !w
    %w20 = pulse.square %n20, %amp, %z : i64, f64, f64 -> !w
    %b1, %at1 = pulse.drive %b, %w36, %at : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_phase %at1, %ph : !t, f64 -> !t
    %a1, %at3 = pulse.drive %a, %w20, %at2 : !d, !w, !t -> !d, !t
    return
  }
}
