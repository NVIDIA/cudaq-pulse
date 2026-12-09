// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Lines on one controller of grid 2. Before the loop, qudit 0's line waits
// 2000 cycles and syncs with qudit 2's: an end at 2000 that the first rounds
// of the loop stay below. Each of the loop's 200 rounds drives qudit 1 for
// 13 cycles and syncs its drive and readout lines, which the grid rounds up
// to 14 cycles: a sync one cycle past the drive. The forward pass skips the
// rounds after the third; the syncs of the rounds it skips end past the
// last drive, so the backward pass ends no drive after the last drive's
// end, as when every round is gone through: qudit 0's wait starts at 798,
// not 800.
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s > /dev/null

// CHECK: pulse.wait {{.*}}<{duration_cycles = 2000 : i64, start_cycles = 798 : i64}>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>], controllers = [#pulse.controller<grid_cycles = 2>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n2000 = arith.constant 2000 : i64
    %u2000 = pulse.duration_from_int %n2000 : (i64) -> !pulse.duration
    %w0 = pulse.wait %d0, %u2000 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %s:2 = pulse.sync %w0, %d2 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %a = arith.constant 0.2 : f64
    %z = arith.constant 0.0 : f64
    %n13 = arith.constant 13 : i64
    %w13 = pulse.square %n13, %a, %z : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 200 : index
    %o:3 = scf.for %i = %c0 to %cn step %c1 iter_args(%x = %d1, %xt = %t1, %y = %r1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %x2, %xt2 = pulse.drive %x, %w13, %xt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %e:2 = pulse.sync %x2, %y : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %e#0, %xt2, %e#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    return
  }
}
