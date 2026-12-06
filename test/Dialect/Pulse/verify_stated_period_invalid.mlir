// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-verify

// A scheduled loop that states its period (pulse.period_cycles), as another
// compiler wrote it, keeps it: each op repeats every period, and one round
// spans no more.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @repeats_apart(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 72 cycles, and its operations repeat every 40}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 72 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @spans_more(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 72 cycles, and one round of it spans 80 (8 more)}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %a2, %at2 = pulse.drive %a1, %w, %at1 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 40 : i64}> : !d, !w, !t -> !d, !t
    scf.yield %a2, %at2 : !d, !t
  } {pulse.period_cycles = 72 : i64}
  return
}
