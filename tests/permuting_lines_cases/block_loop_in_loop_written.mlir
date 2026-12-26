// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// block_loop_in_loop.mlir with every loop written out.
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
    %k29:6 = pulse.schedule_block asap (%l2, %t3, %l5, %t6, %l8, %t9) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
    ^bb0(%x23: !pulse.drive_line, %x24: !pulse.tone, %x25: !pulse.drive_line, %x26: !pulse.tone, %x27: !pulse.readout_line, %x28: !pulse.tone):
      %c30 = arith.constant 0 : index
      %c31 = arith.constant 0 : index
      %d32, %u33 = pulse.drive %x23, %w13, %x24 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d34, %u35 = pulse.drive %x25, %w17, %x26 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c36 = arith.constant 1 : index
      %d37, %u38 = pulse.drive %d34, %w13, %u35 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d39, %u40 = pulse.drive %d32, %w17, %u33 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c41 = arith.constant 2 : index
      %d42, %u43 = pulse.drive %d39, %w13, %u40 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d44, %u45 = pulse.drive %d37, %w17, %u38 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c46 = arith.constant 1 : index
      %c47 = arith.constant 0 : index
      %d48, %u49 = pulse.drive %d44, %w13, %u45 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d50, %u51 = pulse.drive %d42, %w17, %u43 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c52 = arith.constant 1 : index
      %d53, %u54 = pulse.drive %d50, %w13, %u51 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d55, %u56 = pulse.drive %d48, %w17, %u49 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c57 = arith.constant 2 : index
      %d58, %u59 = pulse.drive %d55, %w13, %u56 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d60, %u61 = pulse.drive %d53, %w17, %u54 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c62 = arith.constant 2 : index
      %c63 = arith.constant 0 : index
      %d64, %u65 = pulse.drive %d60, %w13, %u61 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d66, %u67 = pulse.drive %d58, %w17, %u59 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c68 = arith.constant 1 : index
      %d69, %u70 = pulse.drive %d66, %w13, %u67 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d71, %u72 = pulse.drive %d64, %w17, %u65 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c73 = arith.constant 2 : index
      %d74, %u75 = pulse.drive %d71, %w13, %u72 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d76, %u77 = pulse.drive %d69, %w17, %u70 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d76, %u77, %d74, %u75, %x27, %x28 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %c78 = arith.constant 1 : index
    %k85:6 = pulse.schedule_block asap (%k29#0, %k29#1, %k29#2, %k29#3, %k29#4, %k29#5) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
    ^bb0(%x79: !pulse.drive_line, %x80: !pulse.tone, %x81: !pulse.drive_line, %x82: !pulse.tone, %x83: !pulse.readout_line, %x84: !pulse.tone):
      %c86 = arith.constant 0 : index
      %c87 = arith.constant 0 : index
      %d88, %u89 = pulse.drive %x79, %w13, %x80 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d90, %u91 = pulse.drive %x81, %w17, %x82 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c92 = arith.constant 1 : index
      %d93, %u94 = pulse.drive %d90, %w13, %u91 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d95, %u96 = pulse.drive %d88, %w17, %u89 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c97 = arith.constant 2 : index
      %d98, %u99 = pulse.drive %d95, %w13, %u96 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d100, %u101 = pulse.drive %d93, %w17, %u94 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c102 = arith.constant 1 : index
      %c103 = arith.constant 0 : index
      %d104, %u105 = pulse.drive %d100, %w13, %u101 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d106, %u107 = pulse.drive %d98, %w17, %u99 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c108 = arith.constant 1 : index
      %d109, %u110 = pulse.drive %d106, %w13, %u107 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d111, %u112 = pulse.drive %d104, %w17, %u105 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c113 = arith.constant 2 : index
      %d114, %u115 = pulse.drive %d111, %w13, %u112 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d116, %u117 = pulse.drive %d109, %w17, %u110 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c118 = arith.constant 2 : index
      %c119 = arith.constant 0 : index
      %d120, %u121 = pulse.drive %d116, %w13, %u117 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d122, %u123 = pulse.drive %d114, %w17, %u115 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c124 = arith.constant 1 : index
      %d125, %u126 = pulse.drive %d122, %w13, %u123 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d127, %u128 = pulse.drive %d120, %w17, %u121 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c129 = arith.constant 2 : index
      %d130, %u131 = pulse.drive %d127, %w13, %u128 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d132, %u133 = pulse.drive %d125, %w17, %u126 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d132, %u133, %d130, %u131, %x83, %x84 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %c134 = arith.constant 2 : index
    %k141:6 = pulse.schedule_block asap (%k85#0, %k85#1, %k85#2, %k85#3, %k85#4, %k85#5) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
    ^bb0(%x135: !pulse.drive_line, %x136: !pulse.tone, %x137: !pulse.drive_line, %x138: !pulse.tone, %x139: !pulse.readout_line, %x140: !pulse.tone):
      %c142 = arith.constant 0 : index
      %c143 = arith.constant 0 : index
      %d144, %u145 = pulse.drive %x135, %w13, %x136 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d146, %u147 = pulse.drive %x137, %w17, %x138 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c148 = arith.constant 1 : index
      %d149, %u150 = pulse.drive %d146, %w13, %u147 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d151, %u152 = pulse.drive %d144, %w17, %u145 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c153 = arith.constant 2 : index
      %d154, %u155 = pulse.drive %d151, %w13, %u152 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d156, %u157 = pulse.drive %d149, %w17, %u150 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c158 = arith.constant 1 : index
      %c159 = arith.constant 0 : index
      %d160, %u161 = pulse.drive %d156, %w13, %u157 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d162, %u163 = pulse.drive %d154, %w17, %u155 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c164 = arith.constant 1 : index
      %d165, %u166 = pulse.drive %d162, %w13, %u163 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d167, %u168 = pulse.drive %d160, %w17, %u161 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c169 = arith.constant 2 : index
      %d170, %u171 = pulse.drive %d167, %w13, %u168 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d172, %u173 = pulse.drive %d165, %w17, %u166 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c174 = arith.constant 2 : index
      %c175 = arith.constant 0 : index
      %d176, %u177 = pulse.drive %d172, %w13, %u173 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d178, %u179 = pulse.drive %d170, %w17, %u171 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c180 = arith.constant 1 : index
      %d181, %u182 = pulse.drive %d178, %w13, %u179 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d183, %u184 = pulse.drive %d176, %w17, %u177 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %c185 = arith.constant 2 : index
      %d186, %u187 = pulse.drive %d183, %w13, %u184 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %d188, %u189 = pulse.drive %d181, %w17, %u182 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %d188, %u189, %d186, %u187, %x139, %x140 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %d190, %u191 = pulse.drive %k141#0, %w13, %k141#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
