// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["amplitude"]} {
  func.func @x_q1(%arg0: f64, %arg1: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %c48_i64 = arith.constant 48 : i64
    %line, %tone = pulse.get_drive_line %arg1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %0 = pulse.square %c48_i64, %arg0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %0, %tone <{duration_cycles = 48 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
