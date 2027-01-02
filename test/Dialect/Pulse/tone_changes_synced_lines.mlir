// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-frame-changes --split-input-file %s | FileCheck %s

// A line that enters a kept loop only through a sync (#1254): each round
// syncs it with a line it drives on and does nothing else with it, its tone
// or its pulses. A change of its tone after the loop is made where the line
// is, at the end of the last round's sync (3 rounds of 40: cycle 120), as
// the loop written out makes it; not where its tone is free (cycle 0).

// CHECK-LABEL: func.func @after_the_loop
func.func @after_the_loop() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %da, %ta = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %db, %tb = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %f = arith.constant -1.000000e+06 : f64
  %duration = arith.constant 40 : i64
  %amplitude = arith.constant 5.000000e-02 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %wf = pulse.square %duration, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %da, %t = %ta, %m = %db) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line) {
    %l1, %t1 = pulse.drive %l, %wf, %t <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %s:2 = pulse.sync %l1, %m : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    scf.yield %s#0, %t1, %s#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line
  }
  // CHECK: pulse.shift_frequency
  // CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 120 : i64}>
  %tb1 = pulse.shift_frequency %tb, %f : !pulse.tone, f64 -> !pulse.tone
  %lb, %tb2 = pulse.drive %r#2, %wf, %tb1 <{duration_cycles = 40 : i64, start_cycles = 120 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// -----

// The same change in the loop, after the sync, which carries the tone: made
// where the sync meets in each round, at 40 and a period of 40 (40, 80 and
// 120 written out), not at the start of each round.

// CHECK-LABEL: func.func @in_the_loop
func.func @in_the_loop() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %da, %ta = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %db, %tb = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %f = arith.constant -1.000000e+06 : f64
  %duration = arith.constant 40 : i64
  %amplitude = arith.constant 5.000000e-02 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %wf = pulse.square %duration, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %r:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %da, %t = %ta, %m = %db, %u = %tb) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    %l1, %t1 = pulse.drive %l, %wf, %t <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %s:2 = pulse.sync %l1, %m : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    // CHECK: pulse.shift_frequency
    // CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 40 : i64}>
    %u1 = pulse.shift_frequency %u, %f : !pulse.tone, f64 -> !pulse.tone
    scf.yield %s#0, %t1, %s#1, %u1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  %lb, %tb2 = pulse.drive %r#2, %wf, %r#3 <{duration_cycles = 40 : i64, start_cycles = 120 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// -----

// Nested: an outer loop of 2 rounds hands the line to an inner loop of 3
// that only syncs it, then drives 16 cycles on the other line. Each inner
// round meets 40 later and each outer round 136 later, longer than the two
// inner rounds after the first (80), so the line is free no later than the
// other in every round, the first included. The change after both loops is
// made at the end of the last sync: 136 + 2 * 40 + 40 = 256.

// CHECK-LABEL: func.func @nested
func.func @nested() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %da, %ta = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %db, %tb = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %f = arith.constant -1.000000e+06 : f64
  %duration = arith.constant 40 : i64
  %short = arith.constant 16 : i64
  %amplitude = arith.constant 5.000000e-02 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %wf = pulse.square %duration, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %wf16 = pulse.square %short, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %o:3 = scf.for %j = %c0 to %c2 step %c1 iter_args(%l = %da, %t = %ta, %m = %db) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line) {
    %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%li = %l, %ti = %t, %mi = %m) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line) {
      %l1, %t1 = pulse.drive %li, %wf, %ti <{duration_cycles = 40 : i64, period_cycles = array<i64: 136, 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %s:2 = pulse.sync %l1, %mi : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      scf.yield %s#0, %t1, %s#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line
    }
    %l2, %t2 = pulse.drive %r#0, %wf16, %r#1 <{duration_cycles = 16 : i64, period_cycles = array<i64: 136>, start_cycles = 120 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %l2, %t2, %r#2 : !pulse.drive_line, !pulse.tone, !pulse.drive_line
  }
  // CHECK: pulse.shift_frequency
  // CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 256 : i64}>
  %tb1 = pulse.shift_frequency %tb, %f : !pulse.tone, f64 -> !pulse.tone
  %lb, %tb2 = pulse.drive %o#2, %wf, %tb1 <{duration_cycles = 40 : i64, start_cycles = 256 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// -----

// Where the line is free later before the loop than where the sync first
// meets (a drive on it to cycle 60, the first meeting at 40), the meeting is
// not where the other line is free in every round. The rounds are followed
// one by one: the sync meets at 60, 80 and 120, so the line is free at 120
// after the loop, and the change is made there, as the rounds written out
// at these times make it.

// CHECK-LABEL: func.func @later_before_the_loop
func.func @later_before_the_loop() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %da, %ta = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %db, %tb = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %f = arith.constant -1.000000e+06 : f64
  %duration = arith.constant 40 : i64
  %long = arith.constant 60 : i64
  %amplitude = arith.constant 5.000000e-02 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %wf = pulse.square %duration, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %wf60 = pulse.square %long, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
  %db1, %tb0 = pulse.drive %db, %wf60, %tb <{duration_cycles = 60 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %da, %t = %ta, %m = %db1) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line) {
    %l1, %t1 = pulse.drive %l, %wf, %t <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %s:2 = pulse.sync %l1, %m : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    scf.yield %s#0, %t1, %s#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line
  }
  // CHECK: pulse.shift_frequency
  // CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 120 : i64}>
  %tb1 = pulse.shift_frequency %tb0, %f : !pulse.tone, f64 -> !pulse.tone
  %lb, %tb2 = pulse.drive %r#2, %wf, %tb1 <{duration_cycles = 40 : i64, start_cycles = 140 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}
