// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["width"]} {
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit, %width: i64) {
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %a, %w, %at :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %b1, %bt1 = pulse.drive %b, %w, %bt :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
