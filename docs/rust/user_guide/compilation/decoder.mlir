// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module @decoded attributes {classical.links = {"0" = {name = "host"}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [3884968867.2938495, 3993948484.9568615, 3951966795.8750968]>, pulse.qudit_count = 3 : i64} {
  classical.callable @enqueue_syndromes__3_2 {args = ["i64", "i64", "i64", "i64", "bits:2"], device = 0 : i64, dispatch_key = 2128133762 : i64, dispatch_key_override, latency_max_ns = 0.000000e+00 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 0.000000e+00 : f64, mode = "bounded", results = [], submit = "eager"}
  classical.callable @get_corrections__3_1 {args = ["i64", "i64", "u8"], device = 0 : i64, dispatch_key = 2284673953 : i64, dispatch_key_override, latency_max_ns = 1.000000e+03 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 1.000000e+03 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @main(%1: !pulse.qudit, %2: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 5.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c0_i64 = arith.constant 0 : i64
    %c7_i64 = arith.constant 7 : i64
    %c3_i64 = arith.constant 3 : i64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 5.000000e-02 : f64
    %c100_i64 = arith.constant 100 : i64
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %line, %tone = pulse.get_readout_line %1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_readout_line %2 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_drive_line %2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %3 = classical.get_link {device = 0 : i64} : !classical.link
    %4:8 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %line_4, %arg2 = %line, %arg3 = %tone, %arg4 = %line_2, %arg5 = %tone_3, %arg6 = %0, %arg7 = %0, %arg8 = %3) -> (!pulse.drive_line, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement, !pulse.measurement, !classical.link) {
      %8 = pulse.square %c100_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line, %updated_tone, %result = pulse.readout %arg2, %8, %arg3, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %9 = pulse.square %c100_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line_6, %updated_tone_7, %result_8 = pulse.readout %arg4, %9, %arg5, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %updated_link_9, %future_10 = classical.submit %arg8, @enqueue_syndromes__3_2(%c3_i64, %c7_i64, %c0_i64, %c2_i64, %result, %result_8) <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 100 : i64}> {classical.budget_cycles = 200 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 100 : i64} : (i64, i64, i64, i64, !pulse.measurement, !pulse.measurement) -> (!classical.link, !classical.future)
      %10:3 = pulse.sync %arg1, %updated_line, %updated_line_6 : !pulse.drive_line, !pulse.readout_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line, !pulse.readout_line
      scf.yield %10#0, %10#1, %updated_tone, %10#2, %updated_tone_7, %result, %result_8, %updated_link_9 : !pulse.drive_line, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement, !pulse.measurement, !classical.link
    }
    %updated_link, %future = classical.submit %4#7, @get_corrections__3_1(%c3_i64, %c1_i64, %c1_i64) <{duration_cycles = 100 : i64, start_cycles = 500 : i64}> {classical.budget_cycles = 2200 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 100 : i64} : (i64, i64, i64) -> (!classical.link, !classical.future)
    %5 = classical.wait %future, @get_corrections__3_1 <{duration_cycles = 0 : i64, start_cycles = 2800 : i64}> {classical.device = 0 : i64} : i1
    %6:3 = pulse.sync %4#0, %4#1, %4#3 : !pulse.drive_line, !pulse.readout_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line, !pulse.readout_line
    %7:2 = scf.if %5 -> (!pulse.drive_line, !pulse.tone) {
      %8 = pulse.square %c16_i64, %cst, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line, %updated_tone = pulse.drive %6#0, %8, %tone_5 <{duration_cycles = 16 : i64, start_cycles = 2800 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line, %updated_tone : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %6#0, %tone_5 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
