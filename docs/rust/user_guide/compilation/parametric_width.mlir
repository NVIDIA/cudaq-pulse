// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["width", "amplitude", "gap_cycles"]} {
  func.func @shot(%width: i64, %amp: f64, %gap: i64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %zero = arith.constant 0.0 : f64
    %wave = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %wave, %t
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %gap_duration = pulse.duration_from_int %gap : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %gap_duration : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %d3, %t2 = pulse.drive %d2, %wave, %t1
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
