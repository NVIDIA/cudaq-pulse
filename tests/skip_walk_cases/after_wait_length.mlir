// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py):
// a kept loop of kept loops after a wait whose length is an answer, on two
// controllers.
module @rounds attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 1.000000e+01 : f64, slot_bytes = 1024 : i64, slots = 4 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1]>, #pulse.line<drive, qudits = [2], controller = 1>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1]>, #pulse.line<readout, qudits = [2], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<peer_latency_cycles = 50>, #pulse.controller<peer_latency_cycles = 8>]>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09, 5.200000e+09, 5.300000e+09]>, pulse.qudit_count = 4 : i64} {
  classical.callable @length {args = ["bits:1"], device = 0 : i64, dispatch_key = 2211460629 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main() {
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %line_0, %tone_1 = pulse.get_readout_line %1 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_4, %tone_5 = pulse.get_drive_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_6, %tone_7 = pulse.get_drive_line %1 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %line_8, %tone_9 = pulse.get_drive_line %3 {frequency_hz = 5.300000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c16_i64 = arith.constant 16 : i64
    %cst = arith.constant 5.000000e-02 : f64
    %cst_10 = arith.constant 0.000000e+00 : f64
    %4 = pulse.square %c16_i64, %cst, %cst_10 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_0, %4, %tone_1, iq {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %5 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %5, @length(%result) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %6 = classical.wait %future, @length : f64
    %cst_11 = arith.constant 8.000000e+01 : f64
    %7 = arith.mulf %cst_11, %6 : f64
    %cst_12 = arith.constant 5.000000e-01 : f64
    %8 = arith.addf %7, %cst_12 : f64
    %9 = arith.fptosi %8 : f64 to i64
    %10 = pulse.duration_from_int %9 : (i64) -> !pulse.duration
    %11 = pulse.wait %line_2, %10 {classical.variable, pulse.break_line = 0 : i64, pulse.break_site = 0 : i64, pulse.max_cycles = 80 : i64, pulse.min_cycles = 0 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %12 = ub.poison : !pulse.measurement
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %13:11 = scf.for %arg0 = %c0 to %c5 step %c1 iter_args(%arg1 = %11, %arg2 = %tone_3, %arg3 = %line_4, %arg4 = %tone_5, %arg5 = %line_6, %arg6 = %tone_7, %arg7 = %line_8, %arg8 = %tone_9, %arg9 = %12, %arg10 = %updated_line, %arg11 = %updated_tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %16 = ub.poison : !pulse.measurement
      %c0_21 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1_22 = arith.constant 1 : index
      %17:10 = scf.for %arg12 = %c0_21 to %c4 step %c1_22 iter_args(%arg13 = %arg1, %arg14 = %arg2, %arg15 = %arg3, %arg16 = %arg4, %arg17 = %arg5, %arg18 = %arg7, %arg19 = %arg8, %arg20 = %16, %arg21 = %arg10, %arg22 = %arg11) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
        %c20_i64_27 = arith.constant 20 : i64
        %cst_28 = arith.constant 2.000000e-01 : f64
        %cst_29 = arith.constant 0.000000e+00 : f64
        %19 = pulse.square %c20_i64_27, %cst_28, %cst_29 : i64, f64, f64 -> !pulse.waveform
        %updated_line_30, %updated_tone_31 = pulse.drive %arg18, %19, %arg19 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %c4_i64 = arith.constant 4 : i64
        %cst_32 = arith.constant 1.000000e-01 : f64
        %cst_33 = arith.constant 0.000000e+00 : f64
        %20 = pulse.square %c4_i64, %cst_32, %cst_33 : i64, f64, f64 -> !pulse.waveform
        %updated_line_34, %updated_tone_35 = pulse.drive %arg13, %20, %arg14 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %c4_i64_36 = arith.constant 4 : i64
        %cst_37 = arith.constant 1.000000e-01 : f64
        %cst_38 = arith.constant 0.000000e+00 : f64
        %21 = pulse.square %c4_i64_36, %cst_37, %cst_38 : i64, f64, f64 -> !pulse.waveform
        %updated_line_39, %updated_tone_40 = pulse.drive %updated_line_34, %21, %updated_tone_35 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %22:3 = pulse.sync %arg15, %updated_line_39, %arg21 : !pulse.drive_line, !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.drive_line, !pulse.readout_line
        %c24_i64_41 = arith.constant 24 : i64
        %cst_42 = arith.constant 2.000000e-01 : f64
        %cst_43 = arith.constant 0.000000e+00 : f64
        %23 = pulse.square %c24_i64_41, %cst_42, %cst_43 : i64, f64, f64 -> !pulse.waveform
        %updated_line_44, %updated_tone_45 = pulse.drive %updated_line_30, %23, %updated_tone_31 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %c16_i64_46 = arith.constant 16 : i64
        %cst_47 = arith.constant 5.000000e-02 : f64
        %cst_48 = arith.constant 0.000000e+00 : f64
        %24 = pulse.square %c16_i64_46, %cst_47, %cst_48 : i64, f64, f64 -> !pulse.waveform
        %updated_line_49, %updated_tone_50, %result_51 = pulse.readout %22#2, %24, %arg22, iq {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %25 = pulse.is_set %result_51 : !pulse.measurement -> i1
        %26:6 = scf.if %25 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.readout_line) {
          %27:2 = pulse.sync %arg17, %updated_line_49 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
          %c16_i64_52 = arith.constant 16 : i64
          %cst_53 = arith.constant 1.500000e-01 : f64
          %cst_54 = arith.constant 0.000000e+00 : f64
          %28 = pulse.square %c16_i64_52, %cst_53, %cst_54 : i64, f64, f64 -> !pulse.waveform
          %updated_line_55, %updated_tone_56 = pulse.drive %updated_line_44, %28, %updated_tone_45 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          %c4_i64_57 = arith.constant 4 : i64
          %cst_58 = arith.constant 1.000000e-01 : f64
          %cst_59 = arith.constant 0.000000e+00 : f64
          %29 = pulse.square %c4_i64_57, %cst_58, %cst_59 : i64, f64, f64 -> !pulse.waveform
          %updated_line_60, %updated_tone_61 = pulse.drive %22#0, %29, %arg16 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_60, %updated_tone_61, %27#0, %updated_line_55, %updated_tone_56, %27#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.readout_line
        } else {
          scf.yield %22#0, %arg16, %arg17, %updated_line_44, %updated_tone_45, %updated_line_49 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.readout_line
        }
        scf.yield %22#1, %updated_tone_40, %26#0, %26#1, %26#2, %26#3, %26#4, %result_51, %26#5, %updated_tone_50 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
      }
      %c12_i64 = arith.constant 12 : i64
      %cst_23 = arith.constant 1.500000e-01 : f64
      %cst_24 = arith.constant 0.000000e+00 : f64
      %18 = pulse.square %c12_i64, %cst_23, %cst_24 : i64, f64, f64 -> !pulse.waveform
      %updated_line_25, %updated_tone_26 = pulse.drive %17#4, %18, %arg6 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %17#0, %17#1, %17#2, %17#3, %updated_line_25, %updated_tone_26, %17#5, %17#6, %17#7, %17#8, %17#9 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %c24_i64 = arith.constant 24 : i64
    %cst_13 = arith.constant 2.000000e-01 : f64
    %cst_14 = arith.constant 0.000000e+00 : f64
    %14 = pulse.square %c24_i64, %cst_13, %cst_14 : i64, f64, f64 -> !pulse.waveform
    %updated_line_15, %updated_tone_16 = pulse.drive %13#0, %14, %13#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c20_i64 = arith.constant 20 : i64
    %cst_17 = arith.constant 1.500000e-01 : f64
    %cst_18 = arith.constant 0.000000e+00 : f64
    %15 = pulse.square %c20_i64, %cst_17, %cst_18 : i64, f64, f64 -> !pulse.waveform
    %updated_line_19, %updated_tone_20 = pulse.drive %13#2, %15, %13#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
