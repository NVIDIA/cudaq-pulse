// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["width", "amplitude"]} {
  func.func @shot(%width: i64, %amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) {
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %da1, %ta1 = pulse.call @x(%width, %amp, %da, %ta)
        : (i64, f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %db1, %tb1 = pulse.call @x(%width, %amp, %db, %tb)
        : (i64, f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}
