// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop that swaps two lines, from -9223372036854775801 to 9 by 2: the
// bounds are further apart than a signed 64-bit number holds, its rounds
// (4611686018427387905) are not; they run past the program clock: refused.
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 0>, #pulse.line<drive, qudits = [4], controller = 0>, #pulse.line<drive, qudits = [5], controller = 0>, #pulse.line<drive, qudits = [6], controller = 0>, #pulse.line<drive, qudits = [7], controller = 0>]>} {
  func.func @kernel() {
    %q1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %l2, %t3 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %q4 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %l5, %t6 = pulse.get_drive_line %q4 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c7 = arith.constant 4 : i64
    %c8 = arith.constant 0.1 : f64
    %c9 = arith.constant 0.0 : f64
    %w10 = pulse.square %c7, %c8, %c9 : i64, f64, f64 -> !pulse.waveform
    %c11 = arith.constant 8 : i64
    %c12 = arith.constant 0.1 : f64
    %c13 = arith.constant 0.0 : f64
    %w14 = pulse.square %c11, %c12, %c13 : i64, f64, f64 -> !pulse.waveform
    %c15 = arith.constant -9223372036854775801 : index
    %c16 = arith.constant 9 : index
    %c17 = arith.constant 2 : index
    %o23:4 = scf.for %i22 = %c15 to %c16 step %c17 iter_args(%a18 = %l2, %a19 = %t3, %a20 = %l5, %a21 = %t6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %d24, %u25 = pulse.drive %a18, %w10, %a19 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d26, %u27 = pulse.drive %a20, %w14, %a21 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c28 = arith.constant 3 : i64
      %p29 = pulse.duration_from_int %c28 : (i64) -> !pulse.duration
      %e30 = pulse.wait %d24, %p29 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      scf.yield %d26, %u27, %e30, %u25 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %d31, %u32 = pulse.drive %o23#0, %w10, %o23#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
