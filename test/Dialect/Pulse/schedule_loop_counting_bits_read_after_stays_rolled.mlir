// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop of 10**8 rounds whose count of the bits it reads out starts from a
// bit read before the loop, and that a branch after the loop reads, stays
// one loop, each round a period of 64 cycles after the one before.
// (tests/test_perf_guard.py times the same loop.)
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-asap" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-alap" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp" | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=alap=true" | FileCheck %s

// A branch after the loop reads the count.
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
  %rb, %trb, %mb = pulse.readout %r0, %ro, %tr0, discriminated
      : !r, !w, !t -> !r, !t, !m
  %bb = pulse.is_set %mb : !m -> i1
  %cb = arith.extui %bb : i1 to i64
  %res:5 = scf.for %i = %lb to %ub step %step
      iter_args(%d = %d0, %t = %t0, %c = %cb, %r = %rb, %tr = %trb)
      -> (!d, !t, i64, !r, !t) {
    %d2, %t2 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t
    %r2, %tr2, %m = pulse.readout %r, %ro, %tr, discriminated : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %one = arith.extui %bit : i1 to i64
    %c2 = arith.addi %c, %one : i64
    scf.yield %d2, %t2, %c2, %r2, %tr2 : !d, !t, i64, !r, !t
  }
  %pa = arith.andi %res#2, %one_i : i64
  %oa = arith.cmpi ne, %pa, %none : i64
  %da, %ta = scf.if %oa -> (!d, !t) {
    %da2, %ta2 = pulse.drive %res#0, %x, %res#1 : !d, !w, !t -> !d, !t
    scf.yield %da2, %ta2 : !d, !t
  } else {
    scf.yield %res#0, %res#1 : !d, !t
  }
  return
}
