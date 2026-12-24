// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// block_in_loop.mlir with both loops written out.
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
    %k20:4 = pulse.schedule_block asap (%l2, %t3, %l5, %t6) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    ^bb0(%x16: !pulse.drive_line, %x17: !pulse.tone, %x18: !pulse.drive_line, %x19: !pulse.tone):
      %c21 = arith.constant 0 : index
      %d22, %u23 = pulse.drive %x16, %w10, %x17 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d24, %u25 = pulse.drive %x18, %w14, %x19 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c26 = arith.constant 1 : index
      %d27, %u28 = pulse.drive %d24, %w10, %u25 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d29, %u30 = pulse.drive %d22, %w14, %u23 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c31 = arith.constant 2 : index
      %d32, %u33 = pulse.drive %d29, %w10, %u30 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d34, %u35 = pulse.drive %d27, %w14, %u28 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d34, %u35, %d32, %u33 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %c36 = arith.constant 1 : index
    %k41:4 = pulse.schedule_block asap (%k20#0, %k20#1, %k20#2, %k20#3) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    ^bb0(%x37: !pulse.drive_line, %x38: !pulse.tone, %x39: !pulse.drive_line, %x40: !pulse.tone):
      %c42 = arith.constant 0 : index
      %d43, %u44 = pulse.drive %x37, %w10, %x38 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d45, %u46 = pulse.drive %x39, %w14, %x40 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c47 = arith.constant 1 : index
      %d48, %u49 = pulse.drive %d45, %w10, %u46 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d50, %u51 = pulse.drive %d43, %w14, %u44 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c52 = arith.constant 2 : index
      %d53, %u54 = pulse.drive %d50, %w10, %u51 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d55, %u56 = pulse.drive %d48, %w14, %u49 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d55, %u56, %d53, %u54 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %c57 = arith.constant 2 : index
    %k62:4 = pulse.schedule_block asap (%k41#0, %k41#1, %k41#2, %k41#3) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    ^bb0(%x58: !pulse.drive_line, %x59: !pulse.tone, %x60: !pulse.drive_line, %x61: !pulse.tone):
      %c63 = arith.constant 0 : index
      %d64, %u65 = pulse.drive %x58, %w10, %x59 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d66, %u67 = pulse.drive %x60, %w14, %x61 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c68 = arith.constant 1 : index
      %d69, %u70 = pulse.drive %d66, %w10, %u67 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d71, %u72 = pulse.drive %d64, %w14, %u65 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c73 = arith.constant 2 : index
      %d74, %u75 = pulse.drive %d71, %w10, %u72 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d76, %u77 = pulse.drive %d69, %w14, %u70 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d76, %u77, %d74, %u75 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %d78, %u79 = pulse.drive %k62#0, %w10, %k62#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
