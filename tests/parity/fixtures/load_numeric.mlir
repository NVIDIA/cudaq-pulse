// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["first", "width", "second"]} {
  func.func @shot(%first: f64, %qa: !pulse.qudit, %width: i64, %qb: !pulse.qudit, %second: f64) {
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %zero = arith.constant 0.0 : f64
    %w1 = pulse.square %width, %first, %zero : i64, f64, f64 -> !pulse.waveform
    %w2 = pulse.square %width, %second, %zero : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %a, %w1, %at :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %b1, %bt1 = pulse.drive %b, %w2, %bt :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
