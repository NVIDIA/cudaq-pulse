// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module {
  func.func @x(%n: i64, %amp: f64, %q: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %zero = arith.constant 0.0 : f64
    %drive, %tone = pulse.get_drive_line %q
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %wave = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %updated, %next = pulse.drive %drive, %wave, %tone
        <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
