// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.length_defaults = {width = 40 : i64}, pulse.param_names = ["amplitude", "width"]} {
  func.func @x_wide(%arg0: f64, %arg1: i64, %arg2: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %0 = arith.sitofp %arg1 : i64 to f64
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 5.000000e-01 : f64
    %line, %tone = pulse.get_drive_line %arg2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = arith.fptosi %0 : f64 to i64
    %2 = pulse.square %1, %arg0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %2, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
