// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["amplitude"]} {
  func.func @shot(%amplitude: f64, %a: !pulse.qudit, %b: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
        !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %db1, %tb1 = pulse.drive %db, %w, %tb <{duration_cycles = 16 : i64, start_cycles = 16 : i64}> :
        !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
