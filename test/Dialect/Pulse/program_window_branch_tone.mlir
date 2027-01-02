// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-program-window="start=100 tones=true"

// A drive in a measured branch, cycles 60 to 76, and a frequency change of
// its tone after the branch that the schedule starts at cycle 64, before the
// drive ends. Where the branch runs, the change takes effect at 76, else at
// 64: the tone's phase at a cut after them depends on the outcome, and the
// cut is refused. (The schedule passes place such a change after the
// branch; this schedule is written by hand.)

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform

module {
  // expected-error @+1 {{pulse-program-window: a pulse in a measured branch before the cut ends at cycle 76, after a later change of its tone starts (cycle 64), so the tone's state at the cut depends on the branch's outcome}}
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %a_readout = arith.constant 5.000000e-02 : f64
    %a_arm = arith.constant 7.000000e-02 : f64
    %a_after = arith.constant 2.000000e-02 : f64
    %zero = arith.constant 0.000000e+00 : f64
    %df = arith.constant -1.000000e+06 : f64
    %n60 = arith.constant 60 : i64
    %n16 = arith.constant 16 : i64
    %n24 = arith.constant 24 : i64
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!d, !t)
    %r0, %rt0 = pulse.get_readout_line %q {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!r, !t)
    %w60 = pulse.square %n60, %a_readout, %zero : i64, f64, f64 -> !w
    %r1, %rt1, %m = pulse.readout %r0, %w60, %rt0, iq <{duration_cycles = 60 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !pulse.measurement
    %set = pulse.is_set %m : !pulse.measurement -> i1
    %arm:2 = scf.if %set -> (!d, !t) {
      %w16 = pulse.square %n16, %a_arm, %zero : i64, f64, f64 -> !w
      %d1, %t1 = pulse.drive %d0, %w16, %t0 <{duration_cycles = 16 : i64, start_cycles = 60 : i64}> : !d, !w, !t -> !d, !t
      scf.yield %d1, %t1 : !d, !t
    } else {
      scf.yield %d0, %t0 : !d, !t
    }
    %t2 = pulse.shift_frequency %arm#1, %df <{duration_cycles = 0 : i64, start_cycles = 64 : i64}> : !t, f64 -> !t
    %w24 = pulse.square %n24, %a_after, %zero : i64, f64, f64 -> !w
    %d2, %t3 = pulse.drive %arm#0, %w24, %t2 <{duration_cycles = 24 : i64, start_cycles = 76 : i64}> : !d, !w, !t -> !d, !t
    return
  }
}
