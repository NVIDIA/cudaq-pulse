// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-schedule-alap
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics "--pulse-schedule-rcp=max-drives=1"
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics "--pulse-schedule-rcp=max-drives=1 alap"

// What a loop that states its period (pulse.period_cycles) is refused for,
// each at the loop.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A round that needs more than the period.
func.func @longer(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 16 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

// An inner loop's round of 2^53 cycles under a period of 2^52, in an outer
// loop of period 2^53 that two inner rounds overrun at any inner period
// that fits a round: no copy keeps it, and
// doubling 2^53 twelve times would pass 2^63 (signed overflow, which the
// sanitizer build stops on). Periods this long are not searched, and the
// error names what one round needs.
func.func @longest(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %cycles = arith.constant 9007199254740992 : i64
  %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %o:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    // expected-error @+1 {{this loop states a period of 4503599627370496 cycles, and one round of it needs 9007199254740992 (4503599627370496 more); raise pulse.period_cycles or shorten the round}}
    %p:2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%a1 = %a0, %at1 = %at0) -> (!d, !t) {
      %a2 = pulse.wait %a1, %length : (!d, !pulse.duration) -> !d
      scf.yield %a2, %at1 : !d, !t
    } {pulse.period_cycles = 4503599627370496 : i64}
    scf.yield %p#0, %p#1 : !d, !t
  } {pulse.period_cycles = 9007199254740992 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A trip count known only while the program runs.
func.func @unknown_trips(%q: !pulse.qudit, %n: index) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %len = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %len, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+1 {{this loop states a period of 64 cycles, and its trip count is not a constant; a loop that states its period runs a known number of rounds}}
  %o:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 64 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

// A period that is not a positive i64.
func.func @zero(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{'scf.for' op states pulse.period_cycles as 0 : i64; a loop's period is a positive i64, in cycles of the program clock}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    scf.yield %a0, %at0 : !d, !t
  } {pulse.period_cycles = 0 : i64}
  return
}
