// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop of 3 rounds whose round is a schedule block holding a loop of 3
// rounds around a loop that swaps two lines 3 times (block_loop_in_loop_written.mlir
// writes them out).
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>]>} {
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
      %k39:6 = pulse.schedule_block asap (%a25, %a26, %a27, %a28, %a29, %a30) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      ^bb0(%x33: !pulse.drive_line, %x34: !pulse.tone, %x35: !pulse.drive_line, %x36: !pulse.tone, %x37: !pulse.readout_line, %x38: !pulse.tone):
        %c40 = arith.constant 0 : index
        %c41 = arith.constant 3 : index
        %c42 = arith.constant 1 : index
        %o50:6 = scf.for %i49 = %c40 to %c41 step %c42 iter_args(%a43 = %x33, %a44 = %x34, %a45 = %x35, %a46 = %x36, %a47 = %x37, %a48 = %x38) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
          %c51 = arith.constant 0 : index
          %c52 = arith.constant 3 : index
          %c53 = arith.constant 1 : index
          %o61:6 = scf.for %i60 = %c51 to %c52 step %c53 iter_args(%a54 = %a43, %a55 = %a44, %a56 = %a45, %a57 = %a46, %a58 = %a47, %a59 = %a48) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
            %d62, %u63 = pulse.drive %a54, %w13, %a55 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            %d64, %u65 = pulse.drive %a56, %w17, %a57 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %d64, %u65, %d62, %u63, %a58, %a59 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
          }
          scf.yield %o61#0, %o61#1, %o61#2, %o61#3, %o61#4, %o61#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
        }
        pulse.yield %o50#0, %o50#1, %o50#2, %o50#3, %o50#4, %o50#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %k39#0, %k39#1, %k39#2, %k39#3, %k39#4, %k39#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %d66, %u67 = pulse.drive %o32#0, %w13, %o32#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
