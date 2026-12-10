// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap --pulse-frame-changes --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-alap --pulse-frame-changes --pulse-verify | FileCheck %s

// A phase or frequency change of a tone on lines with a delay is made by the
// time the drive that plays with it starts, and where the line it is made
// on reaches it: each line's timeline starts its delay late, a sync is
// reached on each of its lines that line's delay after the sync, and a line
// no op has used yet is free from its delay on.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// Qudit 1's line plays 7 cycles late. Qudit 0's tone is driven on qudit 0's
// line until 20, then on qudit 1's line from 20, where its pulse before
// ends, until 60, then changed and driven on qudit 0's line at 60: no two
// pulses of the tone overlap as played.
// CHECK-LABEL: func.func @played_on_a_later_line(
// CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
// CHECK: pulse.drive {{.*}}start_cycles = 20 : i64
// CHECK: pulse.shift_phase {{.*}}start_cycles = 60 : i64
// CHECK: pulse.drive {{.*}}start_cycles = 60 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1], delay_cycles = 7>]>} {
  func.func @played_on_a_later_line() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %n = arith.constant 20 : i64
    %n40 = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %ph = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !w
    %w40 = pulse.square %n40, %amp, %z : i64, f64, f64 -> !w
    %a1, %at1 = pulse.drive %a, %w, %at : !d, !w, !t -> !d, !t
    %b1, %at2 = pulse.drive %b, %w40, %at1 : !d, !w, !t -> !d, !t
    %at3 = pulse.shift_phase %at2, %ph : !t, f64 -> !t
    %a2, %at4 = pulse.drive %a1, %w, %at3 : !d, !w, !t -> !d, !t
    return
  }
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// Qudit 0's line plays 7 cycles late. Qudit 1's line drives until 40, then
// both lines sync: qudit 0's line reaches the sync at 47, where the change
// of its tone is made, with the drive it plays with.
// CHECK-LABEL: func.func @after_a_sync(
// CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
// CHECK: pulse.shift_frequency {{.*}}start_cycles = 47 : i64
// CHECK: pulse.drive {{.*}}start_cycles = 47 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 7>, #pulse.line<drive, qudits = [1]>]>} {
  func.func @after_a_sync() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %n = arith.constant 20 : i64
    %n40 = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %hz = arith.constant 1.0e6 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !w
    %w40 = pulse.square %n40, %amp, %z : i64, f64, f64 -> !w
    %b1, %bt1 = pulse.drive %b, %w40, %bt : !d, !w, !t -> !d, !t
    %s:2 = pulse.sync %a, %b1 : !d, !d -> !d, !d
    %at1 = pulse.shift_frequency %at, %hz : !t, f64 -> !t
    %a1, %at2 = pulse.drive %s#0, %w, %at1 : !d, !w, !t -> !d, !t
    return
  }
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A change before anything on a line 7 cycles late: the line is free from
// 7, where its first drive starts.
// CHECK-LABEL: func.func @first_on_its_line(
// CHECK: pulse.shift_phase {{.*}}start_cycles = 7 : i64
// CHECK: pulse.drive {{.*}}start_cycles = 7 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 7>]>} {
  func.func @first_on_its_line() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %n = arith.constant 20 : i64
    %amp = arith.constant 0.25 : f64
    %ph = arith.constant 0.5 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !w
    %at1 = pulse.shift_phase %at, %ph : !t, f64 -> !t
    %a1, %at2 = pulse.drive %a, %w, %at1 : !d, !w, !t -> !d, !t
    return
  }
}
