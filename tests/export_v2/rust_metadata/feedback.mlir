// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
module @feedback attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 8.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09]>, pulse.qudit_count = 1 : i64} {
  classical.callable @decide__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = 1522877098 : i64, latency_max_ns = 2.000000e+01 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+01 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.500000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 5.000000e-02 : f64
    %c80_i64 = arith.constant 80 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.square %c80_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line, %1, %tone, iq <{duration_cycles = 80 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %2 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %2, @decide__1(%result) <{duration_cycles = 8 : i64, start_cycles = 80 : i64}> {classical.budget_cycles = 56 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 8 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
    %3 = classical.wait %future, @decide__1 <{duration_cycles = 0 : i64, start_cycles = 144 : i64}> {classical.device = 0 : i64} : i1
    %4:2 = pulse.sync %updated_line, %line_2 : !pulse.readout_line, !pulse.drive_line -> !pulse.readout_line, !pulse.drive_line
    %5:2 = scf.if %3 -> (!pulse.drive_line, !pulse.tone) {
      %6 = pulse.square %c40_i64, %cst, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line_4, %updated_tone_5 = pulse.drive %4#1, %6, %tone_3 <{duration_cycles = 40 : i64, start_cycles = 144 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line_4, %updated_tone_5 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %4#1, %tone_3 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
