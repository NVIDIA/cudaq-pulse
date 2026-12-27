// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
module @multiplexed attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 5.000000e-02 : f64
    %c80_i64 = arith.constant 80 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_1, %tone_2 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:2 = pulse.sync %line, %line_1 : !pulse.readout_line, !pulse.readout_line -> !pulse.readout_line, !pulse.readout_line
    %3 = pulse.square %c80_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %2#0, %3, %tone, iq <{duration_cycles = 80 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %4 = pulse.square %c80_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line_3, %updated_tone_4, %result_5 = pulse.readout %2#1, %4, %tone_2, iq <{duration_cycles = 80 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
