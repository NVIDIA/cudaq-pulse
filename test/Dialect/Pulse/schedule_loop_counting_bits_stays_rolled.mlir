// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop of 10**8 rounds that carries the count of the bits it reads out
// stays one loop, each round a period of 64 cycles after the one before:
// where nothing but the count reads it, and where each round drives only
// when the count of the rounds before is odd. (tests/test_perf_guard.py
// times the same loops.)
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-asap" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-alap" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=alap=true" | FileCheck %s

// Only the count reads the bits.
// CHECK-LABEL: func.func @main
// CHECK: scf.for
// CHECK: period_cycles = array<i64: 64>
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r0, %tr0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %none = arith.constant 0 : i64
  %one_i = arith.constant 1 : i64
  %c64 = arith.constant 64 : i64
  %c40 = arith.constant 40 : i64
  %lb = arith.constant 0 : index
  %ub = arith.constant 100000000 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c64, %amp, %zero : i64, f64, f64 -> !w
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w

  %res:5 = scf.for %i = %lb to %ub step %step
      iter_args(%d = %d0, %t = %t0, %c = %none, %r = %r0, %tr = %tr0)
      -> (!d, !t, i64, !r, !t) {
    %d2, %t2 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t
    %r2, %tr2, %m = pulse.readout %r, %ro, %tr, discriminated : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %one = arith.extui %bit : i1 to i64
    %c2 = arith.addi %c, %one : i64
    scf.yield %d2, %t2, %c2, %r2, %tr2 : !d, !t, i64, !r, !t
  }

  return
}

// -----

// Each round branches on the count.
// CHECK-LABEL: func.func @main
// CHECK: scf.for
// CHECK: period_cycles = array<i64: 64>
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r0, %tr0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %none = arith.constant 0 : i64
  %one_i = arith.constant 1 : i64
  %c64 = arith.constant 64 : i64
  %c40 = arith.constant 40 : i64
  %lb = arith.constant 0 : index
  %ub = arith.constant 100000000 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c64, %amp, %zero : i64, f64, f64 -> !w
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w

  %res:5 = scf.for %i = %lb to %ub step %step
      iter_args(%d = %d0, %t = %t0, %c = %none, %r = %r0, %tr = %tr0)
      -> (!d, !t, i64, !r, !t) {
    %par = arith.andi %c, %one_i : i64
    %odd = arith.cmpi ne, %par, %none : i64
    %d2, %t2 = scf.if %odd -> (!d, !t) {
      %d3, %t3 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t
      scf.yield %d3, %t3 : !d, !t
    } else {
      scf.yield %d, %t : !d, !t
    }
    %r2, %tr2, %m = pulse.readout %r, %ro, %tr, discriminated : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %one = arith.extui %bit : i1 to i64
    %c2 = arith.addi %c, %one : i64
    scf.yield %d2, %t2, %c2, %r2, %tr2 : !d, !t, i64, !r, !t
  }

  return
}
