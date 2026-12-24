// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py):
// a kept loop of 16 rounds of requests in an arm, a request on the same link
// in the other arm, 3 slots.
module @k attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 3 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09]>, pulse.qudit_count = 1 : i64} {
  classical.callable @ask_brief__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = 931416938 : i64, latency_max_ns = 1.000000e+01 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 1.000000e+01 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @main() {
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_0, %tone_1 = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c48_i64 = arith.constant 48 : i64
    %cst = arith.constant 5.000000e-02 : f64
    %cst_2 = arith.constant 0.000000e+00 : f64
    %1 = pulse.square %c48_i64, %cst, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_0, %1, %tone_1, iq {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %2 = classical.get_link {device = 0 : i64} : !classical.link
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %3:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %result, %arg4 = %updated_line, %arg5 = %updated_tone, %arg6 = %2) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link) {
      %c8_i64 = arith.constant 8 : i64
      %cst_3 = arith.constant 5.000000e-02 : f64
      %cst_4 = arith.constant 0.000000e+00 : f64
      %4 = pulse.square %c8_i64, %cst_3, %cst_4 : i64, f64, f64 -> !pulse.waveform
      %updated_line_5, %updated_tone_6, %result_7 = pulse.readout %arg4, %4, %arg5, iq {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %5 = pulse.is_set %result_7 : !pulse.measurement -> i1
      %6:5 = scf.if %5 -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link) {
        %7 = ub.poison : !pulse.measurement
        %c0_8 = arith.constant 0 : index
        %c16 = arith.constant 16 : index
        %c1_9 = arith.constant 1 : index
        %8:6 = scf.for %arg7 = %c0_8 to %c16 step %c1_9 iter_args(%arg8 = %arg1, %arg9 = %arg2, %arg10 = %7, %arg11 = %updated_line_5, %arg12 = %updated_tone_6, %arg13 = %arg6) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link) {
          %c16_i64 = arith.constant 16 : i64
          %cst_10 = arith.constant 5.000000e-02 : f64
          %cst_11 = arith.constant 0.000000e+00 : f64
          %9 = pulse.square %c16_i64, %cst_10, %cst_11 : i64, f64, f64 -> !pulse.waveform
          %updated_line_12, %updated_tone_13, %result_14 = pulse.readout %arg11, %9, %arg12, iq {pulse.readout_number = 2 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
          %updated_link, %future = classical.submit %arg13, @ask_brief__1(%result_14) : (!pulse.measurement) -> (!classical.link, !classical.future)
          %10 = classical.wait %future, @ask_brief__1 : i1
          %11:2 = scf.if %10 -> (!pulse.drive_line, !pulse.tone) {
            %c12_i64 = arith.constant 12 : i64
            %cst_15 = arith.constant 1.000000e-01 : f64
            %cst_16 = arith.constant 0.000000e+00 : f64
            %12 = pulse.square %c12_i64, %cst_15, %cst_16 : i64, f64, f64 -> !pulse.waveform
            %updated_line_17, %updated_tone_18 = pulse.drive %arg8, %12, %arg9 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %updated_line_17, %updated_tone_18 : !pulse.drive_line, !pulse.tone
          } else {
            scf.yield %arg8, %arg9 : !pulse.drive_line, !pulse.tone
          }
          scf.yield %11#0, %11#1, %result_14, %updated_line_12, %updated_tone_13, %updated_link : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link
        }
        scf.yield %8#0, %8#1, %8#3, %8#4, %8#5 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
      } else {
        %c16_i64 = arith.constant 16 : i64
        %cst_8 = arith.constant 5.000000e-02 : f64
        %cst_9 = arith.constant 0.000000e+00 : f64
        %7 = pulse.square %c16_i64, %cst_8, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_10, %updated_tone_11, %result_12 = pulse.readout %updated_line_5, %7, %updated_tone_6, iq {pulse.readout_number = 3 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %updated_link, %future = classical.submit %arg6, @ask_brief__1(%result_12) : (!pulse.measurement) -> (!classical.link, !classical.future)
        %8 = classical.wait %future, @ask_brief__1 : i1
        %9:2 = scf.if %8 -> (!pulse.drive_line, !pulse.tone) {
          %c4_i64 = arith.constant 4 : i64
          %cst_13 = arith.constant 2.000000e-01 : f64
          %cst_14 = arith.constant 0.000000e+00 : f64
          %10 = pulse.square %c4_i64, %cst_13, %cst_14 : i64, f64, f64 -> !pulse.waveform
          %updated_line_15, %updated_tone_16 = pulse.drive %arg1, %10, %arg2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
        } else {
          scf.yield %arg1, %arg2 : !pulse.drive_line, !pulse.tone
        }
        scf.yield %9#0, %9#1, %updated_line_10, %updated_tone_11, %updated_link : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
      }
      scf.yield %6#0, %6#1, %result_7, %6#2, %6#3, %6#4 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link
    }
    return
  }
}
