// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["amplitude"]} {
  func.func @mz(%arg0: f64, %arg1: !pulse.qudit) -> !pulse.measurement attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %c64_i64 = arith.constant 64 : i64
    %line, %tone = pulse.get_readout_line %arg1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %0 = pulse.square %c64_i64, %arg0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line, %0, %tone, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return %result : !pulse.measurement
  }
}
