// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-verify

// A scheduled loop that states its period (pulse.period_cycles), as another
// compiler wrote it, keeps it: each op repeats every period, one round holds
// no line longer, and each line leaves the loop once its last round is done
// with it.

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
  // expected-error @+1 {{this loop states a period of 72 cycles, and one round of it holds a line for 80 (8 more); raise pulse.period_cycles or shorten the round}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %a2, %at2 = pulse.drive %a1, %w, %at1 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 40 : i64}> : !d, !w, !t -> !d, !t
    scf.yield %a2, %at2 : !d, !t
  } {pulse.period_cycles = 72 : i64}
  return
}

// -----

// Each line the body uses leaves the loop once its last round is done with
// it: line a's last drive ends at 40 + 2 * 72 = 184.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @leaves_early(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 72 cycles, and an operation on a line it uses starts at cycle 180, before the loop's last round is done with the line at 184}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 72 : i64}
  %a9, %at9 = pulse.drive %o#0, %w, %o#1 <{duration_cycles = 40 : i64, start_cycles = 180 : i64}> : !d, !w, !t -> !d, !t
  return
}

// -----

// Rounds that start at 8: the last is done with line a at 48 + 2 * 72 = 192.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @leaves_before_its_rounds_end(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %m = arith.constant 8 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %v = pulse.square %m, %amp, %zero : i64, f64, f64 -> !w
  %a8, %at8 = pulse.drive %a, %v, %at <{duration_cycles = 8 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 72 cycles, and an operation on a line it uses starts at cycle 188, before the loop's last round is done with the line at 192}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a8, %at0 = %at8) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 8 : i64}> : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 72 : i64}
  %a9, %at9 = pulse.drive %o#0, %w, %o#1 <{duration_cycles = 40 : i64, start_cycles = 188 : i64}> : !d, !w, !t -> !d, !t
  return
}
