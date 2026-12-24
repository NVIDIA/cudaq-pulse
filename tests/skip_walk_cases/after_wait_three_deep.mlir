// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py):
// loops three deep after a wait whose length is an answer, at most two drives
// at once.
module @rounds attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 1.000000e+01 : f64, slot_bytes = 1024 : i64, slots = 4 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1]>, #pulse.line<drive, qudits = [2], controller = 1>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1]>, #pulse.line<readout, qudits = [2], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<peer_latency_cycles = 50>, #pulse.controller<peer_latency_cycles = 8>]>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09, 5.200000e+09]>, pulse.qudit_count = 3 : i64} {
  classical.callable @length {args = ["bits:1"], device = 0 : i64, dispatch_key = 2211460629 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main() {
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_0, %tone_1 = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %line_2, %tone_3 = pulse.get_drive_line %2 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %2 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c16_i64 = arith.constant 16 : i64
    %cst = arith.constant 5.000000e-02 : f64
    %cst_6 = arith.constant 0.000000e+00 : f64
    %3 = pulse.square %c16_i64, %cst, %cst_6 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_4, %3, %tone_5, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %4 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %4, @length(%result) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %5 = classical.wait %future, @length : f64
    %cst_7 = arith.constant 8.000000e+01 : f64
    %6 = arith.mulf %cst_7, %5 : f64
    %cst_8 = arith.constant 5.000000e-01 : f64
    %7 = arith.addf %6, %cst_8 : f64
    %8 = arith.fptosi %7 : f64 to i64
    %9 = pulse.duration_from_int %8 : (i64) -> !pulse.duration
    %10 = pulse.wait %line, %9 {classical.variable, pulse.break_line = 0 : i64, pulse.break_site = 0 : i64, pulse.max_cycles = 80 : i64, pulse.min_cycles = 8 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %11:6 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %10, %arg2 = %tone, %arg3 = %line_0, %arg4 = %tone_1, %arg5 = %line_2, %arg6 = %tone_3) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %c0_9 = arith.constant 0 : index
      %c4_10 = arith.constant 4 : index
      %c1_11 = arith.constant 1 : index
      %12:6 = scf.for %arg7 = %c0_9 to %c4_10 step %c1_11 iter_args(%arg8 = %arg1, %arg9 = %arg2, %arg10 = %arg3, %arg11 = %arg4, %arg12 = %arg5, %arg13 = %arg6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %c0_12 = arith.constant 0 : index
        %c4_13 = arith.constant 4 : index
        %c1_14 = arith.constant 1 : index
        %13:4 = scf.for %arg14 = %c0_12 to %c4_13 step %c1_14 iter_args(%arg15 = %arg10, %arg16 = %arg11, %arg17 = %arg12, %arg18 = %arg13) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
          %c20_i64 = arith.constant 20 : i64
          %cst_20 = arith.constant 2.000000e-01 : f64
          %cst_21 = arith.constant 0.000000e+00 : f64
          %15 = pulse.square %c20_i64, %cst_20, %cst_21 : i64, f64, f64 -> !pulse.waveform
          %updated_line_22, %updated_tone_23 = pulse.drive %arg15, %15, %arg16 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          %c12_i64 = arith.constant 12 : i64
          %cst_24 = arith.constant 2.000000e-01 : f64
          %cst_25 = arith.constant 0.000000e+00 : f64
          %16 = pulse.square %c12_i64, %cst_24, %cst_25 : i64, f64, f64 -> !pulse.waveform
          %updated_line_26, %updated_tone_27 = pulse.drive %arg17, %16, %arg18 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_22, %updated_tone_23, %updated_line_26, %updated_tone_27 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
        }
        %c16_i64_15 = arith.constant 16 : i64
        %cst_16 = arith.constant 2.000000e-01 : f64
        %cst_17 = arith.constant 0.000000e+00 : f64
        %14 = pulse.square %c16_i64_15, %cst_16, %cst_17 : i64, f64, f64 -> !pulse.waveform
        %updated_line_18, %updated_tone_19 = pulse.drive %arg8, %14, %arg9 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_18, %updated_tone_19, %13#0, %13#1, %13#2, %13#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %12#0, %12#1, %12#2, %12#3, %12#4, %12#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}
