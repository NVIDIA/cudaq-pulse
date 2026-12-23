// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A kept loop with a branch whose second arm is a schedule block that swaps
// two lines 3 times and whose first arm does not: refused.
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
      %d33, %u34, %m35 = pulse.readout %a29, %w21, %a30, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %bit36 = pulse.is_set %m35 : !pulse.measurement -> i1
      %f37:6 = scf.if %bit36 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        %d38, %u39 = pulse.drive %a25, %w13, %a26 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %d38, %u39, %a27, %a28, %d33, %u34 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      } else {
        %k46:6 = pulse.schedule_block asap (%a25, %a26, %a27, %a28, %d33, %u34) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        ^bb0(%x40: !pulse.drive_line, %x41: !pulse.tone, %x42: !pulse.drive_line, %x43: !pulse.tone, %x44: !pulse.readout_line, %x45: !pulse.tone):
          %c47 = arith.constant 0 : index
          %c48 = arith.constant 3 : index
          %c49 = arith.constant 1 : index
          %o57:6 = scf.for %i56 = %c47 to %c48 step %c49 iter_args(%a50 = %x40, %a51 = %x41, %a52 = %x42, %a53 = %x43, %a54 = %x44, %a55 = %x45) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
            %d58, %u59 = pulse.drive %a50, %w13, %a51 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            %d60, %u61 = pulse.drive %a52, %w17, %a53 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %d60, %u61, %d58, %u59, %a54, %a55 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
          }
          pulse.yield %o57#0, %o57#1, %o57#2, %o57#3, %o57#4, %o57#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
        }
        scf.yield %k46#0, %k46#1, %k46#2, %k46#3, %k46#4, %k46#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %f37#0, %f37#1, %f37#2, %f37#3, %f37#4, %f37#5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %d62, %u63 = pulse.drive %o32#0, %w13, %o32#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
