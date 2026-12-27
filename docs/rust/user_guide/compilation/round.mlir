// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module {
  func.func @round(%qa: !pulse.qudit, %qb: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %wave = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %a, %wave, %at <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %b1, %bt1 = pulse.drive %b, %wave, %bt <{duration_cycles = 16 : i64, start_cycles = 16 : i64}>
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
