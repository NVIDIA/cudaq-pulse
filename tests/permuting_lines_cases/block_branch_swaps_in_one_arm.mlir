// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop whose round is a schedule block with a branch whose second arm
// swaps two lines 3 times and whose first arm does not: refused.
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
        %d40, %u41, %m42 = pulse.readout %x37, %w21, %x38, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %bit43 = pulse.is_set %m42 : !pulse.measurement -> i1
        %f44:6 = scf.if %bit43 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
          %d45, %u46 = pulse.drive %x33, %w13, %x34 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %d45, %u46, %x35, %x36, %d40, %u41 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
        } else {
          %c47 = arith.constant 0 : index
          %c48 = arith.constant 3 : index
          %c49 = arith.constant 1 : index
          %o57:6 = scf.for %i56 = %c47 to %c48 step %c49 iter_args(%a50 = %x33, %a51 = %x34, %a52 = %x35, %a53 = %x36, %a54 = %d40, %a55 = %u41) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
            %d58, %u59 = pulse.drive %a50, %w13, %a51 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            %d60, %u61 = pulse.drive %a52, %w17, %a53 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %d60, %u61, %d58, %u59, %a54, %a55 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
          }
          scf.yield %o57#0, %o57#1, %o57#2, %o57#3, %o57#4, %o57#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
        }
        pulse.yield %f44#0, %f44#1, %f44#2, %f44#3, %f44#4, %f44#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %k39#0, %k39#1, %k39#2, %k39#3, %k39#4, %k39#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %d62, %u63 = pulse.drive %o32#0, %w13, %o32#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
