// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module {
  func.func @shot(%q: !pulse.qudit) {
    %amp = arith.constant 0.25 : f64
    %line, %tone = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %next_line, %next_tone = pulse.call @x(%amp, %line, %tone)
      : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %end_line, %end_tone = pulse.call @x(%amp, %next_line, %next_tone)
      : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}
