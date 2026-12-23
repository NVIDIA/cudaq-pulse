// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop whose branch swaps two lines in one arm only: refused.
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 0>, #pulse.line<drive, qudits = [4], controller = 0>, #pulse.line<drive, qudits = [5], controller = 0>, #pulse.line<drive, qudits = [6], controller = 0>, #pulse.line<drive, qudits = [7], controller = 0>]>} {
  func.func @kernel() {
    %q1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %l2, %t3 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %q4 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %l5, %t6 = pulse.get_drive_line %q4 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %q7 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %l8, %t9 = pulse.get_readout_line %q7 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c10 = arith.constant 4 : i64
    %c11 = arith.constant 0.1 : f64
    %c12 = arith.constant 0.0 : f64
    %w13 = pulse.square %c10, %c11, %c12 : i64, f64, f64 -> !pulse.waveform
    %c14 = arith.constant 8 : i64
    %c15 = arith.constant 0.1 : f64
    %c16 = arith.constant 0.0 : f64
    %w17 = pulse.square %c14, %c15, %c16 : i64, f64, f64 -> !pulse.waveform
    %c18 = arith.constant 64 : i64
    %c19 = arith.constant 0.1 : f64
    %c20 = arith.constant 0.0 : f64
    %w21 = pulse.square %c18, %c19, %c20 : i64, f64, f64 -> !pulse.waveform
    %c22 = arith.constant 0 : index
    %c23 = arith.constant 3 : index
    %c24 = arith.constant 1 : index
    %o32:6 = scf.for %i31 = %c22 to %c23 step %c24 iter_args(%a25 = %l2, %a26 = %t3, %a27 = %l5, %a28 = %t6, %a29 = %l8, %a30 = %t9) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %d33, %u34, %m35 = pulse.readout %a29, %w21, %a30, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %bit36 = pulse.is_set %m35 : !pulse.measurement -> i1
      %if37:4 = scf.if %bit36 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %d38, %u39 = pulse.drive %a25, %w13, %a26 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %a27, %a28, %d38, %u39 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      } else {
        %d40, %u41 = pulse.drive %a25, %w17, %a26 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %d40, %u41, %a27, %a28 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %if37#0, %if37#1, %if37#2, %if37#3, %d33, %u34 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %d42, %u43 = pulse.drive %o32#0, %w13, %o32#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
