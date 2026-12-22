// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Each of 4 rounds drives, then an inner loop of 12 rounds that does not
// carry the drive line reads out and, if the outcome is set, shifts the
// drive tone's phase; then the line waits 50 cycles and drives. The wait
// starts once the inner loop's last change is made, in every outer round.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>]>} {
  func.func @kernel() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cout = arith.constant 4 : index
    %cin = arith.constant 12 : index
    %n32 = arith.constant 32 : i64
    %n40 = arith.constant 40 : i64
    %n50 = arith.constant 50 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %quarter = arith.constant 0.25 : f64
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %settle = pulse.duration_from_int %n50 : (i64) -> !pulse.duration
    %w32 = pulse.square %n32, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %o:4 = scf.for %i = %c0 to %cout step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %s0 = %tr) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %d1, %t1 = pulse.drive %d0, %w32, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %n:3 = scf.for %j = %c0 to %cin step %c1 iter_args(%u0 = %t1, %r1 = %r0, %s1 = %s0) -> (!pulse.tone, !pulse.readout_line, !pulse.tone) {
        %r2, %s2, %m = pulse.readout %r1, %w40, %s1, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %b = pulse.is_set %m : !pulse.measurement -> i1
        %u1 = scf.if %b -> (!pulse.tone) {
          %u2 = pulse.shift_phase %u0, %quarter : !pulse.tone, f64 -> !pulse.tone
          scf.yield %u2 : !pulse.tone
        } else {
          scf.yield %u0 : !pulse.tone
        }
        scf.yield %u1, %r2, %s2 : !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      %d2 = pulse.wait %d1, %settle : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %d3, %t3 = pulse.drive %d2, %w32, %n#0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d3, %t3, %n#1, %n#2 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
