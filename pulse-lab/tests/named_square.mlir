// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Named Surface-17 definition used interchangeably by the test frontends.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
                   pulse.param_names = ["amplitude"]} {
  func.func @x(%amplitude: f64, %qudit: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %zero = arith.constant 0.0 : f64
    %length = arith.constant 40 : i64
    %line, %tone = pulse.get_drive_line %qudit : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %wave = pulse.square %length, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %played, %tone_after = pulse.drive %line, %wave, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
