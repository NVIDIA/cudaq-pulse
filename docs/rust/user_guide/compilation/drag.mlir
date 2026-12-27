// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["q0.pi_amplitude", "q0.drag_beta"]} {
  func.func @shot(%amp: f64, %beta: f64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %sigma = arith.constant 10.0 : f64
    %wave = pulse.drag %n, %amp, %sigma, %beta : i64, f64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %wave, %t
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
