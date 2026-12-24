// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop of 3 rounds whose round is a schedule block holding a kept loop
// that swaps two lines 3 times (block_in_loop_written.mlir writes it out).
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
    %c15 = arith.constant 0 : index
    %c16 = arith.constant 3 : index
    %c17 = arith.constant 1 : index
    %o23:4 = scf.for %i22 = %c15 to %c16 step %c17 iter_args(%a18 = %l2, %a19 = %t3, %a20 = %l5, %a21 = %t6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %k28:4 = pulse.schedule_block asap (%a18, %a19, %a20, %a21) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      ^bb0(%x24: !pulse.drive_line, %x25: !pulse.tone, %x26: !pulse.drive_line, %x27: !pulse.tone):
        %c29 = arith.constant 0 : index
        %c30 = arith.constant 3 : index
        %c31 = arith.constant 1 : index
        %o37:4 = scf.for %i36 = %c29 to %c30 step %c31 iter_args(%a32 = %x24, %a33 = %x25, %a34 = %x26, %a35 = %x27) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
          %d38, %u39 = pulse.drive %a32, %w10, %a33 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          %d40, %u41 = pulse.drive %a34, %w14, %a35 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %d40, %u41, %d38, %u39 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
        }
        pulse.yield %o37#0, %o37#1, %o37#2, %o37#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %k28#0, %k28#1, %k28#2, %k28#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %d42, %u43 = pulse.drive %o23#0, %w10, %o23#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
