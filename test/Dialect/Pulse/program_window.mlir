// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-program-window="start=100 end=300" | FileCheck %s --check-prefix=ROUNDS
// RUN: cudaq-pulse-opt %s --pulse-program-window="start=150 end=440" | FileCheck %s --check-prefix=TAIL
// RUN: cudaq-pulse-opt %s --pulse-program-window="start=40 end=300" | FileCheck %s --check-prefix=WRITTEN

// pulse-program-window: the operations that start in [start, end), moved
// to start at cycle 0. Rounds of a loop that lie in the window stay a loop,
// its lower bound moved so each round keeps its counter; a round an edge
// falls in is written out at that round's times. A zero-length change at an
// edge lies in the window that starts there.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// Rounds 1 and 2 of 4, each 100 cycles: from cycle 0.
// ROUNDS-LABEL: func.func @rounds
// ROUNDS-NOT: pulse.shift_frequency
// ROUNDS: %[[UB:.*]] = arith.constant 3 : index
// ROUNDS-NEXT: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %[[UB]] step
// ROUNDS: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
// ROUNDS: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 40 : i64}>
// ROUNDS-NEXT: scf.yield
// ROUNDS-NEXT: }
// ROUNDS-NEXT: return

// Rounds 2 and 3, from cycle 50, then the drive after the loop.
// TAIL-LABEL: func.func @rounds
// TAIL: %[[UB:.*]] = arith.constant 4 : index
// TAIL-NEXT: scf.for %{{.*}} = %c2{{(_[0-9]+)?}} to %[[UB]] step
// TAIL: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 100>, start_cycles = 50 : i64}>
// TAIL: scf.yield
// TAIL-NEXT: }
// TAIL-NEXT: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 250 : i64}>

// The window starts at round 0's change of phase (cycle 40): that round is
// written out, its change at cycle 0, and rounds 1 and 2 follow.
// WRITTEN-LABEL: func.func @rounds
// WRITTEN: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// WRITTEN: scf.for
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 100>, start_cycles = 60 : i64}>
func.func @rounds() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e9 : f64} : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %n = arith.constant 40 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %df = arith.constant 2.0e6 : f64
  %ph = arith.constant 0.5 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
  %t1 = pulse.shift_frequency %t0, %df <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !t, f64 -> !t
  %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0, %t = %t1) -> (!d, !t) {
    %d1, %t2 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %t3 = pulse.shift_phase %t2, %ph <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 40 : i64}> : !t, f64 -> !t
    scf.yield %d1, %t3 : !d, !t
  }
  %d5, %t5 = pulse.drive %r#0, %w, %r#1 <{duration_cycles = 40 : i64, start_cycles = 400 : i64}> : !d, !w, !t -> !d, !t
  return
}
