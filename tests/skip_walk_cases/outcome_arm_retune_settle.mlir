// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Each round drives, reads out and, if the outcome is set, retunes the
// drive tone; then the line waits 200 cycles to settle and drives: the
// wait starts once the outcome is in, in every round.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>]>} {
  func.func @kernel() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000 : index
    %n32 = arith.constant 32 : i64
    %n40 = arith.constant 40 : i64
    %n200 = arith.constant 200 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %shift = arith.constant 1.0e5 : f64
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %settle = pulse.duration_from_int %n200 : (i64) -> !pulse.duration
    %w32 = pulse.square %n32, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %s0 = %tr) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %d1, %t1 = pulse.drive %d0, %w32, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %r1, %s1, %m = pulse.readout %r0, %w40, %s0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %b = pulse.is_set %m : !pulse.measurement -> i1
      %t2 = scf.if %b -> (!pulse.tone) {
        %t3 = pulse.shift_frequency %t1, %shift : !pulse.tone, f64 -> !pulse.tone
        scf.yield %t3 : !pulse.tone
      } else {
        scf.yield %t1 : !pulse.tone
      }
      %d2 = pulse.wait %d1, %settle : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %d3, %t4 = pulse.drive %d2, %w32, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d3, %t4, %r1, %s1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
