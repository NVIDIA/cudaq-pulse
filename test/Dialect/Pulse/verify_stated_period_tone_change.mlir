// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-verify

// A timed loop that states its period keeps it in its tone changes too: a
// frequency shift made at another period than the loop states is refused,
// as a drive would be.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @same_each_round(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 16 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %hz = arith.constant 1.0e6 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 400 cycles, and its operations repeat every 0}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 16 : i64, period_cycles = array<i64: 400>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_frequency %at1, %hz <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 16 : i64}> : !t, f64 -> !t
    scf.yield %a1, %at2 : !d, !t
  } {pulse.period_cycles = 400 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @longer_period(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 16 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %hz = arith.constant 1.0e6 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 400 cycles, and one round of it needs 1000 (600 more); raise pulse.period_cycles or shorten the round}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 16 : i64, period_cycles = array<i64: 400>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_frequency %at1, %hz <{duration_cycles = 0 : i64, period_cycles = array<i64: 1000>, start_cycles = 16 : i64}> : !t, f64 -> !t
    scf.yield %a1, %at2 : !d, !t
  } {pulse.period_cycles = 400 : i64}
  return
}
