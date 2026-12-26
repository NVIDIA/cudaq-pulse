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
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 4600079968.0255747 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_4, %tone_5 = pulse.get_drive_line %1 {frequency_hz = 4399920031.9744253 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.get_coupling_line %0, %1 {delay_cycles = 3 : i64} : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %3 = pulse.get_coupling_line %0 : (!pulse.qudit) -> !pulse.coupling_line
    %4 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %4, %tone <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %5:4 = pulse.sync %updated_line, %line_4, %2, %3 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %6 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %7 = pulse.drive_baseband %5#2, %6 <{duration_cycles = 24 : i64, start_cycles = 35 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %8 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %9 = pulse.drive_baseband %5#3, %8 <{duration_cycles = 24 : i64, start_cycles = 32 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %10 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %11 = pulse.wait %5#0, %10 <{duration_cycles = 24 : i64, start_cycles = 16 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %12 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %13 = pulse.wait %5#1, %12 <{duration_cycles = 24 : i64, start_cycles = 16 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %14 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_6, %updated_tone_7 = pulse.drive %13, %14, %tone_5 <{duration_cycles = 16 : i64, start_cycles = 40 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %15 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_8, %updated_tone_9 = pulse.drive %11, %15, %updated_tone <{duration_cycles = 16 : i64, start_cycles = 40 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %16:4 = pulse.sync %updated_line_8, %updated_line_6, %7, %9 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %17 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %18 = pulse.drive_baseband %16#2, %17 <{duration_cycles = 24 : i64, start_cycles = 75 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %19 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %20 = pulse.drive_baseband %16#3, %19 <{duration_cycles = 24 : i64, start_cycles = 72 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %21 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %22 = pulse.wait %16#0, %21 <{duration_cycles = 24 : i64, start_cycles = 56 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %23 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %24 = pulse.wait %16#1, %23 <{duration_cycles = 24 : i64, start_cycles = 56 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %25 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_10, %updated_tone_11 = pulse.drive %24, %25, %updated_tone_7 <{duration_cycles = 16 : i64, start_cycles = 80 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %26 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_12, %updated_tone_13 = pulse.drive %22, %26, %updated_tone_9 <{duration_cycles = 16 : i64, start_cycles = 80 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %27:4 = pulse.sync %updated_line_12, %updated_line_10, %18, %20 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %28 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %29 = pulse.drive_baseband %27#2, %28 <{duration_cycles = 24 : i64, start_cycles = 115 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %30 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %31 = pulse.drive_baseband %27#3, %30 <{duration_cycles = 24 : i64, start_cycles = 112 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %32 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %33 = pulse.wait %27#0, %32 <{duration_cycles = 24 : i64, start_cycles = 96 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %34 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %35 = pulse.wait %27#1, %34 <{duration_cycles = 24 : i64, start_cycles = 96 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %36 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_14, %updated_tone_15 = pulse.drive %35, %36, %updated_tone_11 <{duration_cycles = 16 : i64, start_cycles = 120 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %37 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_16, %updated_tone_17 = pulse.drive %33, %37, %updated_tone_13 <{duration_cycles = 16 : i64, start_cycles = 120 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %38:4 = pulse.sync %updated_line_16, %updated_line_14, %29, %31 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %39 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %40 = pulse.drive_baseband %38#2, %39 <{duration_cycles = 24 : i64, start_cycles = 155 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %41 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %42 = pulse.drive_baseband %38#3, %41 <{duration_cycles = 24 : i64, start_cycles = 152 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %43 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %44 = pulse.wait %38#0, %43 <{duration_cycles = 24 : i64, start_cycles = 136 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %45 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %46 = pulse.wait %38#1, %45 <{duration_cycles = 24 : i64, start_cycles = 136 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %47 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_18, %updated_tone_19 = pulse.drive %46, %47, %updated_tone_15 <{duration_cycles = 16 : i64, start_cycles = 160 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %48 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_20, %updated_tone_21 = pulse.drive %44, %48, %updated_tone_17 <{duration_cycles = 16 : i64, start_cycles = 160 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %49:4 = pulse.sync %updated_line_20, %updated_line_18, %40, %42 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %50 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %51 = pulse.drive_baseband %49#2, %50 <{duration_cycles = 24 : i64, start_cycles = 195 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %52 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %53 = pulse.drive_baseband %49#3, %52 <{duration_cycles = 24 : i64, start_cycles = 192 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %54 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %55 = pulse.wait %49#0, %54 <{duration_cycles = 24 : i64, start_cycles = 176 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %56 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %57 = pulse.wait %49#1, %56 <{duration_cycles = 24 : i64, start_cycles = 176 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %58 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_22, %updated_tone_23 = pulse.drive %57, %58, %updated_tone_19 <{duration_cycles = 16 : i64, start_cycles = 200 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %59 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_24, %updated_tone_25 = pulse.drive %55, %59, %updated_tone_21 <{duration_cycles = 16 : i64, start_cycles = 200 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %60:4 = pulse.sync %updated_line_24, %updated_line_22, %51, %53 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %61 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %62 = pulse.drive_baseband %60#2, %61 <{duration_cycles = 24 : i64, start_cycles = 235 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %63 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %64 = pulse.drive_baseband %60#3, %63 <{duration_cycles = 24 : i64, start_cycles = 232 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %65 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %66 = pulse.wait %60#0, %65 <{duration_cycles = 24 : i64, start_cycles = 216 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %67 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %68 = pulse.wait %60#1, %67 <{duration_cycles = 24 : i64, start_cycles = 216 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %69 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_26, %updated_tone_27 = pulse.drive %68, %69, %updated_tone_23 <{duration_cycles = 16 : i64, start_cycles = 240 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %70 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_28, %updated_tone_29 = pulse.drive %66, %70, %updated_tone_25 <{duration_cycles = 16 : i64, start_cycles = 240 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %71:4 = pulse.sync %updated_line_28, %updated_line_26, %62, %64 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %72 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %73 = pulse.drive_baseband %71#2, %72 <{duration_cycles = 24 : i64, start_cycles = 275 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %74 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %75 = pulse.drive_baseband %71#3, %74 <{duration_cycles = 24 : i64, start_cycles = 272 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %76 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %77 = pulse.wait %71#0, %76 <{duration_cycles = 24 : i64, start_cycles = 256 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %78 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %79 = pulse.wait %71#1, %78 <{duration_cycles = 24 : i64, start_cycles = 256 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %80 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_30, %updated_tone_31 = pulse.drive %79, %80, %updated_tone_27 <{duration_cycles = 16 : i64, start_cycles = 280 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %81 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_32, %updated_tone_33 = pulse.drive %77, %81, %updated_tone_29 <{duration_cycles = 16 : i64, start_cycles = 280 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %82:4 = pulse.sync %updated_line_32, %updated_line_30, %73, %75 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %83 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %84 = pulse.drive_baseband %82#2, %83 <{duration_cycles = 24 : i64, start_cycles = 315 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %85 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %86 = pulse.drive_baseband %82#3, %85 <{duration_cycles = 24 : i64, start_cycles = 312 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %87 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %88 = pulse.wait %82#0, %87 <{duration_cycles = 24 : i64, start_cycles = 296 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %89 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %90 = pulse.wait %82#1, %89 <{duration_cycles = 24 : i64, start_cycles = 296 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %91 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_34, %updated_tone_35 = pulse.drive %90, %91, %updated_tone_31 <{duration_cycles = 16 : i64, start_cycles = 320 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %92 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_36, %updated_tone_37 = pulse.drive %88, %92, %updated_tone_33 <{duration_cycles = 16 : i64, start_cycles = 320 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %93:4 = pulse.sync %updated_line_36, %updated_line_34, %84, %86 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %94 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %95 = pulse.drive_baseband %93#2, %94 <{duration_cycles = 24 : i64, start_cycles = 355 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %96 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %97 = pulse.drive_baseband %93#3, %96 <{duration_cycles = 24 : i64, start_cycles = 352 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %98 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %99 = pulse.wait %93#0, %98 <{duration_cycles = 24 : i64, start_cycles = 336 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %100 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %101 = pulse.wait %93#1, %100 <{duration_cycles = 24 : i64, start_cycles = 336 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %102 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_38, %updated_tone_39 = pulse.drive %101, %102, %updated_tone_35 <{duration_cycles = 16 : i64, start_cycles = 360 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %103 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_40, %updated_tone_41 = pulse.drive %99, %103, %updated_tone_37 <{duration_cycles = 16 : i64, start_cycles = 360 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %104:4 = pulse.sync %updated_line_40, %updated_line_38, %95, %97 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %105 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %106 = pulse.drive_baseband %104#2, %105 <{duration_cycles = 24 : i64, start_cycles = 395 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %107 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %108 = pulse.drive_baseband %104#3, %107 <{duration_cycles = 24 : i64, start_cycles = 392 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %109 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %110 = pulse.wait %104#0, %109 <{duration_cycles = 24 : i64, start_cycles = 376 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %111 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %112 = pulse.wait %104#1, %111 <{duration_cycles = 24 : i64, start_cycles = 376 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %113 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_42, %updated_tone_43 = pulse.drive %112, %113, %updated_tone_39 <{duration_cycles = 16 : i64, start_cycles = 400 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %114 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_44, %updated_tone_45 = pulse.drive %110, %114, %updated_tone_41 <{duration_cycles = 16 : i64, start_cycles = 400 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %115:4 = pulse.sync %updated_line_44, %updated_line_42, %106, %108 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %116 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %117 = pulse.drive_baseband %115#2, %116 <{duration_cycles = 24 : i64, start_cycles = 435 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %118 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %119 = pulse.drive_baseband %115#3, %118 <{duration_cycles = 24 : i64, start_cycles = 432 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %120 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %121 = pulse.wait %115#0, %120 <{duration_cycles = 24 : i64, start_cycles = 416 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %122 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %123 = pulse.wait %115#1, %122 <{duration_cycles = 24 : i64, start_cycles = 416 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %124 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_46, %updated_tone_47 = pulse.drive %123, %124, %updated_tone_43 <{duration_cycles = 16 : i64, start_cycles = 440 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %125 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_48, %updated_tone_49 = pulse.drive %121, %125, %updated_tone_45 <{duration_cycles = 16 : i64, start_cycles = 440 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %126:4 = pulse.sync %updated_line_48, %updated_line_46, %117, %119 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %127 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %128 = pulse.drive_baseband %126#2, %127 <{duration_cycles = 24 : i64, start_cycles = 475 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %129 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %130 = pulse.drive_baseband %126#3, %129 <{duration_cycles = 24 : i64, start_cycles = 472 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %131 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %132 = pulse.wait %126#0, %131 <{duration_cycles = 24 : i64, start_cycles = 456 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %133 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %134 = pulse.wait %126#1, %133 <{duration_cycles = 24 : i64, start_cycles = 456 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %135 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_50, %updated_tone_51 = pulse.drive %134, %135, %updated_tone_47 <{duration_cycles = 16 : i64, start_cycles = 480 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %136 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_52, %updated_tone_53 = pulse.drive %132, %136, %updated_tone_49 <{duration_cycles = 16 : i64, start_cycles = 480 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %137:4 = pulse.sync %updated_line_52, %updated_line_50, %128, %130 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %138 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %139 = pulse.drive_baseband %137#2, %138 <{duration_cycles = 24 : i64, start_cycles = 515 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %140 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %141 = pulse.drive_baseband %137#3, %140 <{duration_cycles = 24 : i64, start_cycles = 512 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %142 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %143 = pulse.wait %137#0, %142 <{duration_cycles = 24 : i64, start_cycles = 496 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %144 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %145 = pulse.wait %137#1, %144 <{duration_cycles = 24 : i64, start_cycles = 496 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %146 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_54, %updated_tone_55 = pulse.drive %145, %146, %updated_tone_51 <{duration_cycles = 16 : i64, start_cycles = 520 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %147 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_56, %updated_tone_57 = pulse.drive %143, %147, %updated_tone_53 <{duration_cycles = 16 : i64, start_cycles = 520 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %148:4 = pulse.sync %updated_line_56, %updated_line_54, %139, %141 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %149 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %150 = pulse.drive_baseband %148#2, %149 <{duration_cycles = 24 : i64, start_cycles = 555 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %151 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %152 = pulse.drive_baseband %148#3, %151 <{duration_cycles = 24 : i64, start_cycles = 552 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %153 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %154 = pulse.wait %148#0, %153 <{duration_cycles = 24 : i64, start_cycles = 536 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %155 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %156 = pulse.wait %148#1, %155 <{duration_cycles = 24 : i64, start_cycles = 536 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %157 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_58, %updated_tone_59 = pulse.drive %156, %157, %updated_tone_55 <{duration_cycles = 16 : i64, start_cycles = 560 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %158 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_60, %updated_tone_61 = pulse.drive %154, %158, %updated_tone_57 <{duration_cycles = 16 : i64, start_cycles = 560 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %159:4 = pulse.sync %updated_line_60, %updated_line_58, %150, %152 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %160 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %161 = pulse.drive_baseband %159#2, %160 <{duration_cycles = 24 : i64, start_cycles = 595 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %162 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %163 = pulse.drive_baseband %159#3, %162 <{duration_cycles = 24 : i64, start_cycles = 592 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %164 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %165 = pulse.wait %159#0, %164 <{duration_cycles = 24 : i64, start_cycles = 576 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %166 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %167 = pulse.wait %159#1, %166 <{duration_cycles = 24 : i64, start_cycles = 576 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %168 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_62, %updated_tone_63 = pulse.drive %167, %168, %updated_tone_59 <{duration_cycles = 16 : i64, start_cycles = 600 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %169 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_64, %updated_tone_65 = pulse.drive %165, %169, %updated_tone_61 <{duration_cycles = 16 : i64, start_cycles = 600 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %170:4 = pulse.sync %updated_line_64, %updated_line_62, %161, %163 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %171 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %172 = pulse.drive_baseband %170#2, %171 <{duration_cycles = 24 : i64, start_cycles = 635 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %173 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %174 = pulse.drive_baseband %170#3, %173 <{duration_cycles = 24 : i64, start_cycles = 632 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %175 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %176 = pulse.wait %170#0, %175 <{duration_cycles = 24 : i64, start_cycles = 616 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %177 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %178 = pulse.wait %170#1, %177 <{duration_cycles = 24 : i64, start_cycles = 616 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %179 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_66, %updated_tone_67 = pulse.drive %178, %179, %updated_tone_63 <{duration_cycles = 16 : i64, start_cycles = 640 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %180 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_68, %updated_tone_69 = pulse.drive %176, %180, %updated_tone_65 <{duration_cycles = 16 : i64, start_cycles = 640 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %181:4 = pulse.sync %updated_line_68, %updated_line_66, %172, %174 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %182 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %183 = pulse.drive_baseband %181#2, %182 <{duration_cycles = 24 : i64, start_cycles = 675 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %184 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %185 = pulse.drive_baseband %181#3, %184 <{duration_cycles = 24 : i64, start_cycles = 672 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %186 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %187 = pulse.wait %181#0, %186 <{duration_cycles = 24 : i64, start_cycles = 656 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %188 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %189 = pulse.wait %181#1, %188 <{duration_cycles = 24 : i64, start_cycles = 656 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %190 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_70, %updated_tone_71 = pulse.drive %189, %190, %updated_tone_67 <{duration_cycles = 16 : i64, start_cycles = 680 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %191 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_72, %updated_tone_73 = pulse.drive %187, %191, %updated_tone_69 <{duration_cycles = 16 : i64, start_cycles = 680 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %192:4 = pulse.sync %updated_line_72, %updated_line_70, %183, %185 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %193 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %194 = pulse.drive_baseband %192#2, %193 <{duration_cycles = 24 : i64, start_cycles = 715 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %195 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %196 = pulse.drive_baseband %192#3, %195 <{duration_cycles = 24 : i64, start_cycles = 712 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %197 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %198 = pulse.wait %192#0, %197 <{duration_cycles = 24 : i64, start_cycles = 696 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %199 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %200 = pulse.wait %192#1, %199 <{duration_cycles = 24 : i64, start_cycles = 696 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %201 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_74, %updated_tone_75 = pulse.drive %200, %201, %updated_tone_71 <{duration_cycles = 16 : i64, start_cycles = 720 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %202 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_76, %updated_tone_77 = pulse.drive %198, %202, %updated_tone_73 <{duration_cycles = 16 : i64, start_cycles = 720 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %203:4 = pulse.sync %updated_line_76, %updated_line_74, %194, %196 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %204 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %205 = pulse.drive_baseband %203#2, %204 <{duration_cycles = 24 : i64, start_cycles = 755 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %206 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %207 = pulse.drive_baseband %203#3, %206 <{duration_cycles = 24 : i64, start_cycles = 752 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %208 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %209 = pulse.wait %203#0, %208 <{duration_cycles = 24 : i64, start_cycles = 736 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %210 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %211 = pulse.wait %203#1, %210 <{duration_cycles = 24 : i64, start_cycles = 736 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %212 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_78, %updated_tone_79 = pulse.drive %211, %212, %updated_tone_75 <{duration_cycles = 16 : i64, start_cycles = 760 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %213 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_80, %updated_tone_81 = pulse.drive %209, %213, %updated_tone_77 <{duration_cycles = 16 : i64, start_cycles = 760 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %214:4 = pulse.sync %updated_line_80, %updated_line_78, %205, %207 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %215 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %216 = pulse.drive_baseband %214#2, %215 <{duration_cycles = 24 : i64, start_cycles = 795 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %217 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %218 = pulse.drive_baseband %214#3, %217 <{duration_cycles = 24 : i64, start_cycles = 792 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %219 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %220 = pulse.wait %214#0, %219 <{duration_cycles = 24 : i64, start_cycles = 776 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %221 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %222 = pulse.wait %214#1, %221 <{duration_cycles = 24 : i64, start_cycles = 776 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %223 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_82, %updated_tone_83 = pulse.drive %222, %223, %updated_tone_79 <{duration_cycles = 16 : i64, start_cycles = 800 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %224 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_84, %updated_tone_85 = pulse.drive %220, %224, %updated_tone_81 <{duration_cycles = 16 : i64, start_cycles = 800 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %225:4 = pulse.sync %updated_line_84, %updated_line_82, %216, %218 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %226 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %227 = pulse.drive_baseband %225#2, %226 <{duration_cycles = 24 : i64, start_cycles = 835 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %228 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %229 = pulse.drive_baseband %225#3, %228 <{duration_cycles = 24 : i64, start_cycles = 832 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %230 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %231 = pulse.wait %225#0, %230 <{duration_cycles = 24 : i64, start_cycles = 816 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %232 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %233 = pulse.wait %225#1, %232 <{duration_cycles = 24 : i64, start_cycles = 816 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %234 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_86, %updated_tone_87 = pulse.drive %233, %234, %updated_tone_83 <{duration_cycles = 16 : i64, start_cycles = 840 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %235 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_88, %updated_tone_89 = pulse.drive %231, %235, %updated_tone_85 <{duration_cycles = 16 : i64, start_cycles = 840 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %236:4 = pulse.sync %updated_line_88, %updated_line_86, %227, %229 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %237 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %238 = pulse.drive_baseband %236#2, %237 <{duration_cycles = 24 : i64, start_cycles = 875 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %239 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %240 = pulse.drive_baseband %236#3, %239 <{duration_cycles = 24 : i64, start_cycles = 872 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %241 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %242 = pulse.wait %236#0, %241 <{duration_cycles = 24 : i64, start_cycles = 856 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %243 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %244 = pulse.wait %236#1, %243 <{duration_cycles = 24 : i64, start_cycles = 856 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %245 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_90, %updated_tone_91 = pulse.drive %244, %245, %updated_tone_87 <{duration_cycles = 16 : i64, start_cycles = 880 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %246 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_92, %updated_tone_93 = pulse.drive %242, %246, %updated_tone_89 <{duration_cycles = 16 : i64, start_cycles = 880 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %247:4 = pulse.sync %updated_line_92, %updated_line_90, %238, %240 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %248 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %249 = pulse.drive_baseband %247#2, %248 <{duration_cycles = 24 : i64, start_cycles = 915 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %250 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %251 = pulse.drive_baseband %247#3, %250 <{duration_cycles = 24 : i64, start_cycles = 912 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %252 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %253 = pulse.wait %247#0, %252 <{duration_cycles = 24 : i64, start_cycles = 896 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %254 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %255 = pulse.wait %247#1, %254 <{duration_cycles = 24 : i64, start_cycles = 896 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %256 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_94, %updated_tone_95 = pulse.drive %255, %256, %updated_tone_91 <{duration_cycles = 16 : i64, start_cycles = 920 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %257 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_96, %updated_tone_97 = pulse.drive %253, %257, %updated_tone_93 <{duration_cycles = 16 : i64, start_cycles = 920 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %258:4 = pulse.sync %updated_line_96, %updated_line_94, %249, %251 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %259 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %260 = pulse.drive_baseband %258#2, %259 <{duration_cycles = 24 : i64, start_cycles = 955 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %261 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %262 = pulse.drive_baseband %258#3, %261 <{duration_cycles = 24 : i64, start_cycles = 952 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %263 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %264 = pulse.wait %258#0, %263 <{duration_cycles = 24 : i64, start_cycles = 936 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %265 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %266 = pulse.wait %258#1, %265 <{duration_cycles = 24 : i64, start_cycles = 936 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %267 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_98, %updated_tone_99 = pulse.drive %266, %267, %updated_tone_95 <{duration_cycles = 16 : i64, start_cycles = 960 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %268 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_100, %updated_tone_101 = pulse.drive %264, %268, %updated_tone_97 <{duration_cycles = 16 : i64, start_cycles = 960 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %269:4 = pulse.sync %updated_line_100, %updated_line_98, %260, %262 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %270 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %271 = pulse.drive_baseband %269#2, %270 <{duration_cycles = 24 : i64, start_cycles = 995 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %272 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %273 = pulse.drive_baseband %269#3, %272 <{duration_cycles = 24 : i64, start_cycles = 992 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %274 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %275 = pulse.wait %269#0, %274 <{duration_cycles = 24 : i64, start_cycles = 976 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %276 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %277 = pulse.wait %269#1, %276 <{duration_cycles = 24 : i64, start_cycles = 976 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %278 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_102, %updated_tone_103 = pulse.drive %277, %278, %updated_tone_99 <{duration_cycles = 16 : i64, start_cycles = 1000 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %279 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_104, %updated_tone_105 = pulse.drive %275, %279, %updated_tone_101 <{duration_cycles = 16 : i64, start_cycles = 1000 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %280:4 = pulse.sync %updated_line_104, %updated_line_102, %271, %273 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %281 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %282 = pulse.drive_baseband %280#2, %281 <{duration_cycles = 24 : i64, start_cycles = 1035 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %283 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %284 = pulse.drive_baseband %280#3, %283 <{duration_cycles = 24 : i64, start_cycles = 1032 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %285 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %286 = pulse.wait %280#0, %285 <{duration_cycles = 24 : i64, start_cycles = 1016 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %287 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %288 = pulse.wait %280#1, %287 <{duration_cycles = 24 : i64, start_cycles = 1016 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %289 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_106, %updated_tone_107 = pulse.drive %288, %289, %updated_tone_103 <{duration_cycles = 16 : i64, start_cycles = 1040 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %290 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_108, %updated_tone_109 = pulse.drive %286, %290, %updated_tone_105 <{duration_cycles = 16 : i64, start_cycles = 1040 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %291:4 = pulse.sync %updated_line_108, %updated_line_106, %282, %284 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %292 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %293 = pulse.drive_baseband %291#2, %292 <{duration_cycles = 24 : i64, start_cycles = 1075 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %294 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %295 = pulse.drive_baseband %291#3, %294 <{duration_cycles = 24 : i64, start_cycles = 1072 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %296 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %297 = pulse.wait %291#0, %296 <{duration_cycles = 24 : i64, start_cycles = 1056 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %298 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %299 = pulse.wait %291#1, %298 <{duration_cycles = 24 : i64, start_cycles = 1056 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %300 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_110, %updated_tone_111 = pulse.drive %299, %300, %updated_tone_107 <{duration_cycles = 16 : i64, start_cycles = 1080 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %301 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_112, %updated_tone_113 = pulse.drive %297, %301, %updated_tone_109 <{duration_cycles = 16 : i64, start_cycles = 1080 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %302:4 = pulse.sync %updated_line_112, %updated_line_110, %293, %295 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %303 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %304 = pulse.drive_baseband %302#2, %303 <{duration_cycles = 24 : i64, start_cycles = 1115 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %305 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %306 = pulse.drive_baseband %302#3, %305 <{duration_cycles = 24 : i64, start_cycles = 1112 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %307 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %308 = pulse.wait %302#0, %307 <{duration_cycles = 24 : i64, start_cycles = 1096 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %309 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %310 = pulse.wait %302#1, %309 <{duration_cycles = 24 : i64, start_cycles = 1096 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %311 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_114, %updated_tone_115 = pulse.drive %310, %311, %updated_tone_111 <{duration_cycles = 16 : i64, start_cycles = 1120 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %312 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_116, %updated_tone_117 = pulse.drive %308, %312, %updated_tone_113 <{duration_cycles = 16 : i64, start_cycles = 1120 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %313:4 = pulse.sync %updated_line_116, %updated_line_114, %304, %306 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %314 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %315 = pulse.drive_baseband %313#2, %314 <{duration_cycles = 24 : i64, start_cycles = 1155 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %316 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %317 = pulse.drive_baseband %313#3, %316 <{duration_cycles = 24 : i64, start_cycles = 1152 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %318 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %319 = pulse.wait %313#0, %318 <{duration_cycles = 24 : i64, start_cycles = 1136 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %320 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %321 = pulse.wait %313#1, %320 <{duration_cycles = 24 : i64, start_cycles = 1136 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %322 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_118, %updated_tone_119 = pulse.drive %321, %322, %updated_tone_115 <{duration_cycles = 16 : i64, start_cycles = 1160 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %323 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_120, %updated_tone_121 = pulse.drive %319, %323, %updated_tone_117 <{duration_cycles = 16 : i64, start_cycles = 1160 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %324:4 = pulse.sync %updated_line_120, %updated_line_118, %315, %317 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %325 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %326 = pulse.drive_baseband %324#2, %325 <{duration_cycles = 24 : i64, start_cycles = 1195 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %327 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %328 = pulse.drive_baseband %324#3, %327 <{duration_cycles = 24 : i64, start_cycles = 1192 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %329 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %330 = pulse.wait %324#0, %329 <{duration_cycles = 24 : i64, start_cycles = 1176 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %331 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %332 = pulse.wait %324#1, %331 <{duration_cycles = 24 : i64, start_cycles = 1176 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %333 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_122, %updated_tone_123 = pulse.drive %332, %333, %updated_tone_119 <{duration_cycles = 16 : i64, start_cycles = 1200 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %334 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_124, %updated_tone_125 = pulse.drive %330, %334, %updated_tone_121 <{duration_cycles = 16 : i64, start_cycles = 1200 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %335:4 = pulse.sync %updated_line_124, %updated_line_122, %326, %328 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %336 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %337 = pulse.drive_baseband %335#2, %336 <{duration_cycles = 24 : i64, start_cycles = 1235 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %338 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %339 = pulse.drive_baseband %335#3, %338 <{duration_cycles = 24 : i64, start_cycles = 1232 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %340 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %341 = pulse.wait %335#0, %340 <{duration_cycles = 24 : i64, start_cycles = 1216 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %342 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %343 = pulse.wait %335#1, %342 <{duration_cycles = 24 : i64, start_cycles = 1216 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %344 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_126, %updated_tone_127 = pulse.drive %343, %344, %updated_tone_123 <{duration_cycles = 16 : i64, start_cycles = 1240 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %345 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_128, %updated_tone_129 = pulse.drive %341, %345, %updated_tone_125 <{duration_cycles = 16 : i64, start_cycles = 1240 : i64}> {frame_phase_offset = -1.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %346:4 = pulse.sync %updated_line_128, %updated_line_126, %337, %339 : !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.drive_line, !pulse.coupling_line, !pulse.coupling_line
    %347 = pulse.square %c24_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %348 = pulse.drive_baseband %346#2, %347 <{duration_cycles = 24 : i64, start_cycles = 1275 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %349 = pulse.square %c24_i64, %cst_0, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %350 = pulse.drive_baseband %346#3, %349 <{duration_cycles = 24 : i64, start_cycles = 1272 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %351 = pulse.shift_phase %updated_tone_129, %cst <{duration_cycles = 0 : i64, start_cycles = 1256 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
    %352 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %353 = pulse.wait %346#0, %352 <{duration_cycles = 24 : i64, start_cycles = 1272 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %354 = pulse.duration_from_int %c24_i64 : (i64) -> !pulse.duration
    %355 = pulse.wait %346#1, %354 <{duration_cycles = 24 : i64, start_cycles = 1256 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %356 = pulse.square %c16_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line_130, %updated_tone_131 = pulse.drive %355, %356, %updated_tone_127 <{duration_cycles = 16 : i64, start_cycles = 1280 : i64}> {frame_phase_offset = -2.000000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
