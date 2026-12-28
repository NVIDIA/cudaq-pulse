// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A two-slot link still holds the previous round's requests when the
// next round's first request is ready. ALAP must retain that delay
// when it writes the repeated request times.
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-classical-check %s > /dev/null
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap' --pulse-classical-check %s > /dev/null

module @kept attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 2 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09]>, pulse.qudit_count = 1 : i64} {
  classical.callable @perf_gate_ask {args = ["bits:1"], device = 0 : i64, dispatch_key = 339076942 : i64, latency_max_ns = 1.000000e+01 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 1.000000e+01 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @main() {
    %cst = arith.constant 2.000000e-01 : f64
    %cst_0 = arith.constant 1.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %c5 = arith.constant 5 : index
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c8_i64 = arith.constant 8 : i64
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0 = arith.constant 0 : index
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = classical.get_link {device = 0 : i64} : !classical.link
    %2:5 = scf.for %arg0 = %c0 to %c8 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %line_3, %arg4 = %tone_4, %arg5 = %1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link) {
      %3 = pulse.square %c8_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line, %updated_tone, %result = pulse.readout %arg3, %3, %arg4, iq {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %4 = pulse.is_set %result : !pulse.measurement -> i1
      %5:5 = scf.if %4 -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link) {
        %6:5 = scf.for %arg6 = %c0 to %c5 step %c1 iter_args(%arg7 = %arg1, %arg8 = %arg2, %arg9 = %updated_line, %arg10 = %updated_tone, %arg11 = %arg5) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link) {
          %7 = pulse.square %c16_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
          %updated_line_5, %updated_tone_6, %result_7 = pulse.readout %arg9, %7, %arg10, iq {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
          %updated_link, %future = classical.submit %arg11, @perf_gate_ask(%result_7) : (!pulse.measurement) -> (!classical.link, !classical.future)
          %8 = classical.wait %future, @perf_gate_ask : i1
          %9:2 = scf.if %8 -> (!pulse.drive_line, !pulse.tone) {
            %10 = pulse.square %c8_i64, %cst_0, %cst_1 : i64, f64, f64 -> !pulse.waveform
            %updated_line_8, %updated_tone_9 = pulse.drive %arg7, %10, %arg8 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %updated_line_8, %updated_tone_9 : !pulse.drive_line, !pulse.tone
          } else {
            scf.yield %arg7, %arg8 : !pulse.drive_line, !pulse.tone
          }
          scf.yield %9#0, %9#1, %updated_line_5, %updated_tone_6, %updated_link : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
        }
        scf.yield %6#0, %6#1, %6#2, %6#3, %6#4 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
      } else {
        %6 = pulse.square %c16_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_5, %updated_tone_6, %result_7 = pulse.readout %updated_line, %6, %updated_tone, iq {pulse.readout_number = 2 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %updated_link, %future = classical.submit %arg5, @perf_gate_ask(%result_7) : (!pulse.measurement) -> (!classical.link, !classical.future)
        %7 = classical.wait %future, @perf_gate_ask : i1
        %8:2 = scf.if %7 -> (!pulse.drive_line, !pulse.tone) {
          %9 = pulse.square %c8_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
          %updated_line_8, %updated_tone_9 = pulse.drive %arg1, %9, %arg2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_8, %updated_tone_9 : !pulse.drive_line, !pulse.tone
        } else {
          scf.yield %arg1, %arg2 : !pulse.drive_line, !pulse.tone
        }
        scf.yield %8#0, %8#1, %updated_line_5, %updated_tone_6, %updated_link : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
      }
      scf.yield %5#0, %5#1, %5#2, %5#3, %5#4 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
    }
    return
  }
}
