// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A loop whose inner loop drives on a readout and holds the readout line in
// that arm: the drive line falls further behind the readout line each round.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cn = arith.constant 1000 : index
    %n3 = arith.constant 3 : i64
    %n4 = arith.constant 4 : i64
    %n7 = arith.constant 7 : i64
    %n9 = arith.constant 9 : i64
    %n10 = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w3 = pulse.duration_from_int %n3 : (i64) -> !pulse.duration
    %w7 = pulse.duration_from_int %n7 : (i64) -> !pulse.duration
    %p4 = pulse.square %n4, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p9 = pulse.square %n9, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p10 = pulse.square %n10, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %rt0 = %tr) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %u:4 = scf.for %j = %c0 to %c2 step %c1 iter_args(%di = %d0, %ti = %t0, %ri = %r0, %rti = %rt0) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        %dw = pulse.wait %di, %w7 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        %rj, %rtj, %m = pulse.readout %ri, %p10, %rti, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %b = pulse.is_set %m : !pulse.measurement -> i1
        %x:3 = scf.if %b -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
          %d2, %t2 = pulse.drive %dw, %p9, %ti : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          %r2 = pulse.wait %rj, %w3 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
          scf.yield %d2, %t2, %r2 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
        } else {
          scf.yield %dw, %ti, %rj : !pulse.drive_line, !pulse.tone, !pulse.readout_line
        }
        scf.yield %x#0, %x#1, %x#2, %rtj : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %u#0, %u#1, %u#2, %u#3 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %e, %et = pulse.drive %o#0, %p4, %o#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
