// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A branch waits for the readouts its condition comes from, through what an
// scf.if yields and what a loop carries, and for those only.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt '--pulse-schedule-asap=readout-latency=400' %s | FileCheck %s --check-prefix=LATENCY
// RUN: cudaq-pulse-opt '--pulse-schedule-alap=readout-latency=400' %s | FileCheck %s --check-prefix=LATENCY

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// A latch with no timed op in its arms passes the readout on to a branch:
// the branch's drive waits for it, the readout stays before it under alap.
// CHECK-LABEL: func.func @latch_back
// CHECK: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 64 : i64, start_cycles = 64 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 300 : i64, start_cycles = 128 : i64}>
func.func @latch_back() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %k300 = arith.constant 300 : i64
  %w300 = pulse.square %k300, %amp, %zero : i64, f64, f64 -> !w
  %true = arith.constant true
  %false = arith.constant false
  %R1, %S1, %m0 = pulse.readout %R0, %w64, %S0, discriminated : !r, !w, !t -> !r, !t, !m
  %b0 = pulse.is_set %m0 : !m -> i1
  %r = scf.if %b0 -> (i1) {
    scf.yield %true : i1
  } else {
    scf.yield %false : i1
  }
  %D1, %T1 = scf.if %r -> (!d, !t) {
    %dd, %tt = pulse.drive %D0, %w64, %T0 : !d, !w, !t -> !d, !t
    scf.yield %dd, %tt : !d, !t
  } else {
    scf.yield %D0, %T0 : !d, !t
  }
  %D2, %T2 = pulse.drive %D1, %w300, %T1 : !d, !w, !t -> !d, !t
  return
}

// A loop's counter, which no readout feeds, beside a carried measured bit:
// a branch on the counter after the loop does not wait for the bit's
// readout.
// CHECK-LABEL: func.func @sibling
// CHECK: pulse.readout {{.*}}<{duration_cycles = 2000 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 1744 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 64 : i64, start_cycles = 1936 : i64}>
func.func @sibling() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %D1, %T1 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %k2000 = arith.constant 2000 : i64
  %w2000 = pulse.square %k2000, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %lb = arith.constant 0 : index
  %ub = arith.constant 4 : index
  %st = arith.constant 1 : index
  %R1, %S1, %m0 = pulse.readout %R0, %w2000, %S0, discriminated : !r, !w, !t -> !r, !t, !m
  %b0 = pulse.is_set %m0 : !m -> i1
  %D2, %T2, %cnt, %x = scf.for %i = %lb to %ub step %st iter_args(%d = %D0, %t = %T0, %c = %c0, %xa = %b0) -> (!d, !t, i64, i1) {
    %c2 = arith.addi %c, %one : i64
    %dd, %tt = pulse.drive %d, %w64, %t : !d, !w, !t -> !d, !t
    scf.yield %dd, %tt, %c2, %xa : !d, !t, i64, i1
  }
  %p = arith.trunci %cnt : i64 to i1
  %D3, %T3 = scf.if %p -> (!d, !t) {
    %dd, %tt = pulse.drive %D1, %w64, %T1 : !d, !w, !t -> !d, !t
    scf.yield %dd, %tt : !d, !t
  } else {
    scf.yield %D1, %T1 : !d, !t
  }
  return
}

// Each round of a loop that states its period branches on the bit the
// round before read out: with a latency of 400 the drive of round k starts
// once readout k-1 has ended and 400 more cycles passed.
// LATENCY-LABEL: func.func @stated_200
// LATENCY: pulse.drive {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 200>, start_cycles = 264 : i64}>
// LATENCY: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}>
func.func @stated_200() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %false = arith.constant false
  %lb = arith.constant 0 : index
  %ub = arith.constant 4 : index
  %st = arith.constant 1 : index
  %Dn, %Tn, %Rn, %Sn, %xn = scf.for %i = %lb to %ub step %st iter_args(%d = %D0, %t = %T0, %r = %R0, %s = %S0, %x = %false) -> (!d, !t, !r, !t, i1) {
    %d1, %t1 = scf.if %x -> (!d, !t) {
      %dd, %tt = pulse.drive %d, %w64, %t : !d, !w, !t -> !d, !t
      scf.yield %dd, %tt : !d, !t
    } else {
      scf.yield %d, %t : !d, !t
    }
    %r1, %s1, %m = pulse.readout %r, %w64, %s, discriminated : !r, !w, !t -> !r, !t, !m
    %b = pulse.is_set %m : !m -> i1
    scf.yield %d1, %t1, %r1, %s1, %b : !d, !t, !r, !t, i1
  } {pulse.period_cycles = 200 : i64}
  return
}

// LATENCY-LABEL: func.func @stated_100
// LATENCY: pulse.drive {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 100>, start_cycles = 364 : i64}>
// LATENCY: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
func.func @stated_100() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %false = arith.constant false
  %lb = arith.constant 0 : index
  %ub = arith.constant 4 : index
  %st = arith.constant 1 : index
  %Dn, %Tn, %Rn, %Sn, %xn = scf.for %i = %lb to %ub step %st iter_args(%d = %D0, %t = %T0, %r = %R0, %s = %S0, %x = %false) -> (!d, !t, !r, !t, i1) {
    %d1, %t1 = scf.if %x -> (!d, !t) {
      %dd, %tt = pulse.drive %d, %w64, %t : !d, !w, !t -> !d, !t
      scf.yield %dd, %tt : !d, !t
    } else {
      scf.yield %d, %t : !d, !t
    }
    %r1, %s1, %m = pulse.readout %r, %w64, %s, discriminated : !r, !w, !t -> !r, !t, !m
    %b = pulse.is_set %m : !m -> i1
    scf.yield %d1, %t1, %r1, %s1, %b : !d, !t, !r, !t, i1
  } {pulse.period_cycles = 100 : i64}
  return
}
