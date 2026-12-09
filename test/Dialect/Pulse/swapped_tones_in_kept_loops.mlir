// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-frame-changes %s | FileCheck %s

// A scheduled program whose inner kept loop passes the storage's and the
// pump's tones round to round in swapped places, in both arms of a
// measured branch: what the loop carries into a round alternates between
// them (walks of period 2). In outer round 0, inner round 1, the rounds
// written out make the Z on the carried tone where the pump the round
// before freed it, not where it is placed; it is refused (also at 21 to
// 39 rounds: tests/runtime/test_pump_tone.py), where the check answers
// with sets of rounds rather than walking them.

// CHECK: %38 = pulse.shift_phase %arg10, %cst_4 <{{.*}}start_cycles = 512 : i64}> {{.*}}pulse.unplaced = "in a kept loop of {{[0-9]+}} rounds, where the rounds written out place it at other times in some rounds"

module @program attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.coupling_lines, pulse.param_names = ["x", "y"], pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 8.000000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 3.000000e-01 : f64
    %c60_i64 = arith.constant 60 : i64
    %cst_0 = arith.constant 2.000000e-01 : f64
    %cst_1 = arith.constant 1.000000e+05 : f64
    %cst_2 = arith.constant 5.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %c64_i64 = arith.constant 64 : i64
    %cst_3 = arith.constant 5.000000e-02 : f64
    %c20_i64 = arith.constant 20 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 40 : index
    %c0 = arith.constant 0 : index
    %cst_4 = arith.constant 1.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %c4000_i64 = arith.constant 4000 : i64
    %cst_5 = arith.constant 0.000000e+00 : f64
    %cst_6 = arith.constant 2.000000e+09 : f64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_7, %tone_8 = pulse.get_drive_line %1 {frequency_hz = 8.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_9, %tone_10 = pulse.get_readout_line %1 {frequency_hz = 8.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.get_coupling_line %0, %1 : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %3 = pulse.tone %cst_6, %cst_5 {pulse.coupling_tone = array<i64: 0, 2, 1, -1>} : f64, f64 -> !pulse.tone
    %4 = pulse.duration_from_int %c4000_i64 : (i64) -> !pulse.duration
    %5 = pulse.wait %2, %4 <{duration_cycles = 4000 : i64, start_cycles = 0 : i64}> : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %6 = pulse.square %c16_i64, %cst_4, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %5, %6, %3 <{duration_cycles = 16 : i64, start_cycles = 4000 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
    %7 = pulse.square %c20_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_11, %updated_tone_12 = pulse.drive %line, %7, %tone <{duration_cycles = 20 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %8 = pulse.square %c16_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_13, %updated_tone_14 = pulse.drive %line_7, %8, %tone_8 <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %9:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %updated_tone_14, %arg2 = %updated_tone_12, %arg3 = %updated_line, %arg4 = %line_9, %arg5 = %tone_10, %arg6 = %updated_tone) -> (!pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone) {
      %20 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_23, %updated_tone_24, %result_25 = pulse.readout %arg4, %20, %arg5, iq <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}> {pulse.readout_iteration = array<i64: -1, 0, 0, -1, 0, 0, 0, 1, 0>, pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %21 = pulse.is_set %result_25 : !pulse.measurement -> i1
      %22:3 = scf.if %21 -> (!pulse.tone, !pulse.coupling_line, !pulse.tone) {
        %26 = pulse.shift_phase %arg1, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 64 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        %27 = pulse.square %c40_i64, %cst_2, %cst_5 : i64, f64, f64 -> !pulse.waveform
        %updated_line_26, %updated_tone_27 = pulse.drive %arg3, %27, %arg6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 4016 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
        scf.yield %26, %updated_line_26, %updated_tone_27 : !pulse.tone, !pulse.coupling_line, !pulse.tone
      } else {
        scf.yield %arg1, %arg3, %arg6 : !pulse.tone, !pulse.coupling_line, !pulse.tone
      }
      %23 = pulse.shift_frequency %arg2, %cst_1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds, where its line is free at one time in every round (no op on it in the loop), so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
      %24 = pulse.shift_phase %23, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds, where its tone is free before its line in some rounds and after it in others, so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
      %25 = pulse.shift_phase %24, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds, where its tone is free before its line in some rounds and after it in others, so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
      scf.yield %22#0, %25, %22#1, %updated_line_23, %updated_tone_24, %22#2 : !pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone
    }
    %10 = pulse.square %c60_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_15, %updated_tone_16 = pulse.drive %updated_line_11, %10, %9#1 <{duration_cycles = 60 : i64, start_cycles = 20 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %11 = pulse.shift_phase %updated_tone_16, %cst <{duration_cycles = 0 : i64, start_cycles = 80 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
    %12 = pulse.square %c16_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_17, %updated_tone_18 = pulse.drive %updated_line_13, %12, %9#0 <{duration_cycles = 16 : i64, start_cycles = 192 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %13:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %updated_tone_18, %arg2 = %11, %arg3 = %9#2, %arg4 = %9#3, %arg5 = %9#4, %arg6 = %9#5) -> (!pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone) {
      %20 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_23, %updated_tone_24, %result_25 = pulse.readout %arg4, %20, %arg5, iq <{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 192 : i64}> {pulse.readout_iteration = array<i64: -1, 0, 0, -1, 0, 1, 0, 1, 0>, pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %21 = pulse.is_set %result_25 : !pulse.measurement -> i1
      %22:3 = scf.if %21 -> (!pulse.tone, !pulse.coupling_line, !pulse.tone) {
        %26 = pulse.shift_phase %arg1, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 256 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        %27 = pulse.square %c40_i64, %cst_2, %cst_5 : i64, f64, f64 -> !pulse.waveform
        %updated_line_26, %updated_tone_27 = pulse.drive %arg3, %27, %arg6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 4136 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
        scf.yield %26, %updated_line_26, %updated_tone_27 : !pulse.tone, !pulse.coupling_line, !pulse.tone
      } else {
        scf.yield %arg1, %arg3, %arg6 : !pulse.tone, !pulse.coupling_line, !pulse.tone
      }
      %23 = pulse.shift_frequency %arg2, %cst_1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 192 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds, where its line is free at one time in every round (no op on it in the loop), so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
      %24 = pulse.shift_phase %23, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 192 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
      %25 = pulse.shift_phase %24, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 64>, start_cycles = 192 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
      scf.yield %22#0, %25, %22#1, %updated_line_23, %updated_tone_24, %22#2 : !pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone
    }
    %14 = pulse.square %c60_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_19, %updated_tone_20 = pulse.drive %updated_line_15, %14, %13#1 <{duration_cycles = 60 : i64, start_cycles = 80 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %15 = pulse.shift_phase %updated_tone_20, %cst <{duration_cycles = 0 : i64, start_cycles = 140 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
    %16 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
    %updated_line_21, %updated_tone_22, %result = pulse.readout %13#3, %16, %13#4, iq <{duration_cycles = 64 : i64, start_cycles = 384 : i64}> {pulse.readout_iteration = array<i64: -1, 0, 0>, pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %17 = pulse.is_set %result : !pulse.measurement -> i1
    %18:2 = scf.if %17 -> (!pulse.drive_line, !pulse.tone) {
      %20 = pulse.square %c40_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_23, %updated_tone_24 = pulse.drive %updated_line_17, %20, %13#0 <{duration_cycles = 40 : i64, start_cycles = 448 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %21 = pulse.shift_phase %updated_tone_24, %cst <{duration_cycles = 0 : i64, start_cycles = 488 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
      scf.yield %updated_line_23, %21 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %updated_line_17, %13#0 : !pulse.drive_line, !pulse.tone
    }
    %19:8 = scf.for %arg0 = %c1 to %c3 step %c1 iter_args(%arg1 = %18#0, %arg2 = %18#1, %arg3 = %updated_line_19, %arg4 = %15, %arg5 = %13#2, %arg6 = %updated_line_21, %arg7 = %updated_tone_22, %arg8 = %13#5) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone) {
      %20 = pulse.square %c20_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_23, %updated_tone_24 = pulse.drive %arg3, %20, %arg4 <{duration_cycles = 20 : i64, period_cycles = array<i64: 140>, start_cycles = 140 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %21 = pulse.square %c16_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_25, %updated_tone_26 = pulse.drive %arg1, %21, %arg2 <{duration_cycles = 16 : i64, period_cycles = array<i64: 448>, start_cycles = 488 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %22:6 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %updated_tone_26, %arg11 = %updated_tone_24, %arg12 = %arg5, %arg13 = %arg6, %arg14 = %arg7, %arg15 = %arg8) -> (!pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone) {
        %32 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
        %updated_line_36, %updated_tone_37, %result_38 = pulse.readout %arg13, %32, %arg14, iq <{duration_cycles = 64 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 448 : i64}> {pulse.readout_iteration = array<i64: 0, 1, 1, -1, 0, 0, 1, 1, 0>, pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %33 = pulse.is_set %result_38 : !pulse.measurement -> i1
        %34:3 = scf.if %33 -> (!pulse.tone, !pulse.coupling_line, !pulse.tone) {
          %38 = pulse.shift_phase %arg10, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 512 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
          %39 = pulse.square %c40_i64, %cst_2, %cst_5 : i64, f64, f64 -> !pulse.waveform
          %updated_line_39, %updated_tone_40 = pulse.drive %arg12, %39, %arg15 <{duration_cycles = 40 : i64, period_cycles = array<i64: 240, 40>, start_cycles = 4256 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
          scf.yield %updated_tone_40, %updated_line_39, %38 : !pulse.tone, !pulse.coupling_line, !pulse.tone
        } else {
          scf.yield %arg15, %arg12, %arg10 : !pulse.tone, !pulse.coupling_line, !pulse.tone
        }
        %35 = pulse.shift_frequency %arg11, %cst_1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 448 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds (inside 1 other loop), where its line is free at one time in every round (no op on it in the loop), so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
        %36 = pulse.shift_phase %35, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 448 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        %37 = pulse.shift_phase %36, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 448 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        scf.yield %34#0, %37, %34#1, %updated_line_36, %updated_tone_37, %34#2 : !pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone
      }
      %23 = pulse.square %c60_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_27, %updated_tone_28 = pulse.drive %updated_line_23, %23, %22#1 <{duration_cycles = 60 : i64, period_cycles = array<i64: 140>, start_cycles = 160 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %24 = pulse.shift_phase %updated_tone_28, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 140>, start_cycles = 220 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
      %25 = pulse.square %c16_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_29, %updated_tone_30 = pulse.drive %updated_line_25, %25, %22#0 <{duration_cycles = 16 : i64, period_cycles = array<i64: 448>, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %26:6 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %updated_tone_30, %arg11 = %24, %arg12 = %22#2, %arg13 = %22#3, %arg14 = %22#4, %arg15 = %22#5) -> (!pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone) {
        %32 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
        %updated_line_36, %updated_tone_37, %result_38 = pulse.readout %arg13, %32, %arg14, iq <{duration_cycles = 64 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 640 : i64}> {pulse.readout_iteration = array<i64: 0, 1, 1, -1, 0, 1, 1, 1, 0>, pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %33 = pulse.is_set %result_38 : !pulse.measurement -> i1
        %34:3 = scf.if %33 -> (!pulse.tone, !pulse.coupling_line, !pulse.tone) {
          %38 = pulse.shift_phase %arg10, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 704 : i64}> {pulse.followed, pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
          %39 = pulse.square %c40_i64, %cst_2, %cst_5 : i64, f64, f64 -> !pulse.waveform
          %updated_line_39, %updated_tone_40 = pulse.drive %arg12, %39, %arg15 <{duration_cycles = 40 : i64, period_cycles = array<i64: 240, 40>, start_cycles = 4376 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
          scf.yield %38, %updated_line_39, %updated_tone_40 : !pulse.tone, !pulse.coupling_line, !pulse.tone
        } else {
          scf.yield %arg10, %arg12, %arg15 : !pulse.tone, !pulse.coupling_line, !pulse.tone
        }
        %35 = pulse.shift_frequency %arg11, %cst_1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 640 : i64}> {pulse.followed, pulse.unplaced = "in a kept loop of 3 rounds (inside 1 other loop), where its line is free at one time in every round (no op on it in the loop), so it has no one place in each round that the rounds written out give it"} : !pulse.tone, f64 -> !pulse.tone
        %36 = pulse.shift_phase %35, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 640 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        %37 = pulse.shift_phase %36, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 448, 64>, start_cycles = 640 : i64}> {pulse.followed} : !pulse.tone, f64 -> !pulse.tone
        scf.yield %34#0, %37, %34#1, %updated_line_36, %updated_tone_37, %34#2 : !pulse.tone, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone
      }
      %27 = pulse.square %c60_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_31, %updated_tone_32 = pulse.drive %updated_line_27, %27, %26#1 <{duration_cycles = 60 : i64, period_cycles = array<i64: 140>, start_cycles = 220 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %28 = pulse.shift_phase %updated_tone_32, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 140>, start_cycles = 280 : i64}> {pulse.carried = 0 : i64, pulse.followed} : !pulse.tone, f64 -> !pulse.tone
      %29 = pulse.square %c64_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
      %updated_line_33, %updated_tone_34, %result_35 = pulse.readout %26#3, %29, %26#4, iq <{duration_cycles = 64 : i64, period_cycles = array<i64: 448>, start_cycles = 832 : i64}> {pulse.readout_iteration = array<i64: 0, 1, 1>, pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %30 = pulse.is_set %result_35 : !pulse.measurement -> i1
      %31:2 = scf.if %30 -> (!pulse.drive_line, !pulse.tone) {
        %32 = pulse.square %c40_i64, %cst_3, %cst_5 : i64, f64, f64 -> !pulse.waveform
        %updated_line_36, %updated_tone_37 = pulse.drive %updated_line_29, %32, %26#0 <{duration_cycles = 40 : i64, period_cycles = array<i64: 448>, start_cycles = 896 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %33 = pulse.shift_phase %updated_tone_37, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 448>, start_cycles = 936 : i64}> {pulse.followed, pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
        scf.yield %updated_line_36, %33 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %updated_line_29, %26#0 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %31#0, %31#1, %updated_line_31, %28, %26#2, %updated_line_33, %updated_tone_34, %26#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.coupling_line, !pulse.readout_line, !pulse.tone, !pulse.tone
    } {pulse.carried_in = array<i64: 0>, pulse.exit_updates = array<i64: 0>}
    return
  }
}
