// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-verify | FileCheck %s --implicit-check-not "start_cycles = -"
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s --check-prefix=ALAP

// Rounds of rounds without a call, under resource limits: each outer round
// drives one line, runs 1000 rounds of a 40-cycle drive on another and 7
// rounds of a 16-cycle drive on the first; two lines go through untouched.
// Placed from the end, each drive takes the lane that frees soonest after
// it of those free then, so the lines keep their lanes: the 40-cycle drive
// of the first round starts at time zero, as under alap, its rounds 40000
// cycles apart. (Before, ops took the lane that freed first; placed from
// the end, that drive would have started at -8, and the pass kept the
// schedule placed from the start. tests/test_calls_kept.py checks a program
// that still would, with and without the test hook that hides the starts
// of rounds an inner loop leaves out.)

!d = !pulse.drive_line
!t = !pulse.tone

// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 40000, 40>, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 40000, 40>, start_cycles = 0 : i64}>
func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit, %q3: !pulse.qudit) {
  %c1, %c2 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %c3, %c4 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %c5, %c6 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %c7, %c8 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
  %c9 = arith.constant 0.1 : f64
  %c10 = arith.constant 16 : i64
  %c11 = arith.constant 0.0 : f64
  %c12 = pulse.square %c10, %c9, %c11 : i64, f64, f64 -> !pulse.waveform
  %c13, %c14 = pulse.drive %c1, %c12, %c2 : !d, !pulse.waveform, !t -> !d, !t
  %c15 = arith.constant 0 : index
  %c16 = arith.constant 1 : index
  %c17 = arith.constant 7 : index
  %c18:8 = scf.for %c27 = %c15 to %c17 step %c16 iter_args(%c19 = %c13, %c20 = %c14, %c21 = %c3, %c22 = %c4, %c23 = %c5, %c24 = %c6, %c25 = %c7, %c26 = %c8) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
    %c28 = arith.constant 0.1 : f64
    %c29 = arith.constant 16 : i64
    %c30 = arith.constant 0.0 : f64
    %c31 = pulse.square %c29, %c28, %c30 : i64, f64, f64 -> !pulse.waveform
    %c32, %c33 = pulse.drive %c23, %c31, %c24 : !d, !pulse.waveform, !t -> !d, !t
    %c34 = arith.constant 0 : index
    %c35 = arith.constant 1 : index
    %c36 = arith.constant 1000 : index
    %c37:8 = scf.for %c46 = %c34 to %c36 step %c35 iter_args(%c38 = %c19, %c39 = %c20, %c40 = %c21, %c41 = %c22, %c42 = %c32, %c43 = %c33, %c44 = %c25, %c45 = %c26) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
      %c47 = arith.constant 0.2 : f64
      %c48 = arith.constant 40 : i64
      %c49 = arith.constant 0.0 : f64
      %c50 = pulse.square %c48, %c47, %c49 : i64, f64, f64 -> !pulse.waveform
      %c51, %c52 = pulse.drive %c44, %c50, %c45 : !d, !pulse.waveform, !t -> !d, !t
      scf.yield %c38, %c39, %c40, %c41, %c42, %c43, %c51, %c52 : !d, !t, !d, !t, !d, !t, !d, !t
    }
    %c53 = arith.constant 0 : index
    %c54 = arith.constant 1 : index
    %c55 = arith.constant 7 : index
    %c56:8 = scf.for %c65 = %c53 to %c55 step %c54 iter_args(%c57 = %c37#0, %c58 = %c37#1, %c59 = %c37#2, %c60 = %c37#3, %c61 = %c37#4, %c62 = %c37#5, %c63 = %c37#6, %c64 = %c37#7) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
      %c66 = arith.constant 0.1 : f64
      %c67 = arith.constant 16 : i64
      %c68 = arith.constant 0.0 : f64
      %c69 = pulse.square %c67, %c66, %c68 : i64, f64, f64 -> !pulse.waveform
      %c70, %c71 = pulse.drive %c61, %c69, %c62 : !d, !pulse.waveform, !t -> !d, !t
      scf.yield %c57, %c58, %c59, %c60, %c70, %c71, %c63, %c64 : !d, !t, !d, !t, !d, !t, !d, !t
    }
    scf.yield %c56#0, %c56#1, %c56#2, %c56#3, %c56#4, %c56#5, %c56#6, %c56#7 : !d, !t, !d, !t, !d, !t, !d, !t
  }
  %c72 = arith.constant 0.1 : f64
  %c73 = arith.constant 16 : i64
  %c74 = arith.constant 0.0 : f64
  %c75 = pulse.square %c73, %c72, %c74 : i64, f64, f64 -> !pulse.waveform
  %c76, %c77 = pulse.drive %c18#2, %c75, %c18#3 : !d, !pulse.waveform, !t -> !d, !t
  return
}
