// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-verify | FileCheck %s --check-prefixes=CHECK,LATE,TWO --implicit-check-not "start_cycles = -"
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=3 max-readouts=1 alap" --pulse-verify | FileCheck %s --check-prefixes=CHECK,LATE,THREE --implicit-check-not "start_cycles = -"
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s --check-prefixes=CHECK,LATE,THREE
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1" --pulse-verify | FileCheck %s --check-prefixes=CHECK,EARLY,TWO

// Rounds of rounds with a call in each, under resource limits. Each inner
// round calls a function with two drives at once and drives one of its
// lines; a fourth line goes through both loops untouched, so the lines the
// outer loop carries do not all move alike; calls follow the loops.
//
// The schedule that starts every operation as late as possible hands the
// lanes out from the end, each op taking the lane that frees soonest after
// it of those free then, so the calls of the rounds keep their lanes: the
// rounds are placed as alap places them, the first call at time zero and
// the drive after it at 40, its rounds 64 and 320 cycles apart. With three
// lanes the calls after the loops are too; with two they wait for lanes as
// the schedule placed from the start has them. (Before, ops took the lane
// that freed first: the call of the first round would have started at -8,
// and the pass kept the schedule placed from the start, the drive at 32.
// tests/test_calls_kept.py checks a program that still would.)

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @three(%a: !d, %at: !t, %b: !d, %bt: !t, %c: !d, %ct: !t) -> (!d, !t, !d, !t, !d, !t) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %ns = arith.constant 16 : i64
  %zs = arith.constant 0.0 : f64
  %as = arith.constant 0.1 : f64
  %ws = pulse.square %ns, %as, %zs : i64, f64, f64 -> !pulse.waveform
  %b1, %bt1 = pulse.drive %b, %ws, %bt <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %b2, %bt2 = pulse.drive %b1, %ws, %bt1 <{duration_cycles = 16 : i64, start_cycles = 16 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %n = arith.constant 32 : i64
  %d = pulse.duration_from_int %n : (i64) -> !pulse.duration
  %c1 = pulse.wait %c, %d <{duration_cycles = 32 : i64, start_cycles = 0 : i64}> : (!d, !pulse.duration) -> !d
  %nl = arith.constant 64 : i64
  %zl = arith.constant 0.0 : f64
  %al = arith.constant 0.1 : f64
  %wl = pulse.square %nl, %al, %zl : i64, f64, f64 -> !pulse.waveform
  %a1, %at1 = pulse.drive %a, %wl, %at <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %a1, %at1, %b2, %bt2, %c1, %ct : !d, !t, !d, !t, !d, !t
}
func.func private @one(%amp: f64, %d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %d1, %t1 : !d, !t
}
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.call @three({{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 0 : i64}>
// LATE: pulse.drive {{.*}}<{duration_cycles = 24 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 40 : i64}>
// EARLY: pulse.drive {{.*}}<{duration_cycles = 24 : i64, period_cycles = array<i64: 320, 64>, start_cycles = 32 : i64}>
// TWO: pulse.call @one({{.*}}start_cycles = 1272 : i64}>
// TWO: pulse.call @three({{.*}}start_cycles = 1312 : i64}>
// TWO: pulse.call @one({{.*}}start_cycles = 1376 : i64}>
// TWO: pulse.call @three({{.*}}start_cycles = 1416 : i64}>
// TWO: pulse.call @one({{.*}}start_cycles = 1448 : i64}>
// THREE: pulse.call @one({{.*}}start_cycles = 1416 : i64}>
func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit, %q3: !pulse.qudit) {
  %l0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %l1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %l2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %l3, %t3 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %outer = arith.constant 4 : index
  %inner = arith.constant 5 : index
  %amp = arith.constant 0.2 : f64
  %r:8 = scf.for %i = %c0 to %outer step %c1 iter_args(%o0 = %l0, %ot0 = %t0, %o1 = %l1, %ot1 = %t1, %o2 = %l2, %ot2 = %t2, %o3 = %l3, %ot3 = %t3) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
    %s:8 = scf.for %j = %c0 to %inner step %c1 iter_args(%i0 = %o0, %it0 = %ot0, %i1 = %o1, %it1 = %ot1, %i2 = %o2, %it2 = %ot2, %i3 = %o3, %it3 = %ot3) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
      // FORGET: :[[@LINE+1]]:{{[0-9]+}}: error: the schedule pass placed this operation before time zero: start -8; the schedule that starts every operation as late as possible does not fit here, and the pass did not keep the one that starts each as soon as possible, which does
      %g:6 = pulse.call @three(%i1, %it1, %i2, %it2, %i0, %it0) : (!d, !t, !d, !t, !d, !t) -> (!d, !t, !d, !t, !d, !t)
      %nk = arith.constant 24 : i64
      %zk = arith.constant 0.0 : f64
      %ak = arith.constant 0.35 : f64
      %wk = pulse.square %nk, %ak, %zk : i64, f64, f64 -> !pulse.waveform
      %k, %kt = pulse.drive %g#2, %wk, %g#3 : !d, !pulse.waveform, !t -> !d, !t
      scf.yield %g#4, %g#5, %g#0, %g#1, %k, %kt, %i3, %it3 : !d, !t, !d, !t, !d, !t, !d, !t
    }
    scf.yield %s#0, %s#1, %s#2, %s#3, %s#4, %s#5, %s#6, %s#7 : !d, !t, !d, !t, !d, !t, !d, !t
  }
  %u:2 = pulse.call @one(%amp, %r#4, %r#5) : (f64, !d, !t) -> (!d, !t)
  %v:6 = pulse.call @three(%r#6, %r#7, %r#2, %r#3, %r#0, %r#1) : (!d, !t, !d, !t, !d, !t) -> (!d, !t, !d, !t, !d, !t)
  %w:2 = pulse.call @one(%amp, %v#0, %v#1) : (f64, !d, !t) -> (!d, !t)
  %x:6 = pulse.call @three(%v#4, %v#5, %u#0, %u#1, %w#0, %w#1) : (!d, !t, !d, !t, !d, !t) -> (!d, !t, !d, !t, !d, !t)
  %y:2 = pulse.call @one(%amp, %x#4, %x#5) : (f64, !d, !t) -> (!d, !t)
  return
}
