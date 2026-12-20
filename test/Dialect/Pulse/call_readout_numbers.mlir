// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-expand-calls | FileCheck %s

// A kernel that numbers its readouts (one in a loop, or after a branch on a
// measurement) numbers those of each call of a definition among them: the
// call states the numbers (pulse.readout_numbers), and writing it out gives
// them to its callee's readouts, in the callee's order. A call that states
// none writes its readouts out unnumbered.

!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

func.func private @measure_twice(%r: !r, %t: !t) -> (!r, !t, !m, !m)
    attributes {pulse.length_cycles = 200 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %c100 = arith.constant 100 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %x = pulse.square %c100, %a, %z : i64, f64, f64 -> !w
  %r1, %t1, %m1 = pulse.readout %r, %x, %t, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  %r2, %t2, %m2 = pulse.readout %r1, %x, %t1, iq <{duration_cycles = 100 : i64, start_cycles = 100 : i64}> : !r, !w, !t -> !r, !t, !m
  return %r2, %t2, %m1, %m2 : !r, !t, !m, !m
}

// CHECK-LABEL: func.func @shot
// CHECK: pulse.readout {{.*}}start_cycles = 0 : i64}> {pulse.readout_number = 3 : i64}
// CHECK: pulse.readout {{.*}}start_cycles = 100 : i64}> {pulse.readout_number = 4 : i64}
// CHECK: pulse.readout {{.*}}start_cycles = 200 : i64}> :
// CHECK-NOT: pulse.readout_number
// CHECK: pulse.readout {{.*}}start_cycles = 300 : i64}> :
func.func @shot() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %r0, %u0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %a:4 = pulse.call @measure_twice(%r0, %u0) <{duration_cycles = 200 : i64, start_cycles = 0 : i64}> {pulse.readout_numbers = array<i64: 3, 4>} : (!r, !t) -> (!r, !t, !m, !m)
  %b:4 = pulse.call @measure_twice(%a#0, %a#1) <{duration_cycles = 200 : i64, start_cycles = 200 : i64}> : (!r, !t) -> (!r, !t, !m, !m)
  return
}
