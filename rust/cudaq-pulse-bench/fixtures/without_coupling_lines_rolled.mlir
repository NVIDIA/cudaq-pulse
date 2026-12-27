// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module @flux_czs attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.coupling_lines, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [4600079968.0255747, 4399920031.9744253]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<placed>} {
    %cst = arith.constant -1.000000e-01 : f64
    %cst_0 = arith.constant -2.000000e-01 : f64
    %cst_1 = arith.constant 3.000000e-01 : f64
    %c24_i64 = arith.constant 24 : i64
    %cst_2 = arith.constant 0.000000e+00 : f64
    %cst_3 = arith.constant 1.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c0 = arith.constant 0 : index
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 4600079968.0255747 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_4, %tone_5 = pulse.get_drive_line %1 {frequency_hz = 4399920031.9744253 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.get_coupling_line %0, %1 {delay_cycles = 3 : i64} : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %3 = pulse.get_coupling_line %0 : (!pulse.qudit) -> !pulse.coupling_line
    %c31 = arith.constant 31 : index
    %4:6 = scf.for %arg0 = %c0 to %c31 step %c1 iter_args(%arg1 = %3, %arg2 = %2, %arg3 = %line, %arg4 = %tone, %arg5 = %line_4, %arg6 = %tone_5) -> (!pulse.coupling_line, !pulse.coupling_line, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %17 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
      %updated_line_9, %updated_tone_10 = pulse.drive %arg3, %17, %arg4 <{duration_cycles = 16 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %18:4 = pulse.sync %updated_line_9, %arg5, %arg2, %arg1 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
      %19 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
      %20 = pulse.drive_baseband %18#2, %19 <{duration_cycles = 24 : i64, period_cycles = array<i64: 40>, start_cycles = 35 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
      %21 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
      %22 = pulse.drive_baseband %18#3, %21 <{duration_cycles = 24 : i64, period_cycles = array<i64: 40>, start_cycles = 32 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
      %23 = pulse.shift_phase %updated_tone_10, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 16 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %24 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
      %25 = pulse.wait %18#0, %24 <{duration_cycles = 24 : i64, period_cycles = array<i64: 40>, start_cycles = 16 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %26 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
      %27 = pulse.wait %18#1, %26 <{duration_cycles = 24 : i64, period_cycles = array<i64: 40>, start_cycles = 16 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %28 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
      %updated_line_11, %updated_tone_12 = pulse.drive %27, %28, %arg6 <{duration_cycles = 16 : i64, period_cycles = array<i64: 40>, start_cycles = 40 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %22, %20, %25, %23, %updated_line_11, %updated_tone_12 : !pulse.coupling_line, !pulse.coupling_line, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %c31_6 = arith.constant 31 : index
    %5 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %4#2, %5, %4#3 <{duration_cycles = 16 : i64, start_cycles = 1240 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %6:4 = pulse.sync %updated_line, %4#4, %4#1, %4#0 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %7 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %8 = pulse.drive_baseband %6#2, %7 <{duration_cycles = 24 : i64, start_cycles = 1275 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %9 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %10 = pulse.drive_baseband %6#3, %9 <{duration_cycles = 24 : i64, start_cycles = 1272 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %11 = pulse.shift_phase %updated_tone, %cst <{duration_cycles = 0 : i64, start_cycles = 1256 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
    %12 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %13 = pulse.wait %6#0, %12 <{duration_cycles = 24 : i64, start_cycles = 1272 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %14 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %15 = pulse.wait %6#1, %14 <{duration_cycles = 24 : i64, start_cycles = 1256 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %16 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_7, %updated_tone_8 = pulse.drive %15, %16, %4#5 <{duration_cycles = 16 : i64, start_cycles = 1280 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
