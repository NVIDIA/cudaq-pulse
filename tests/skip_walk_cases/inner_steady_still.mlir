// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A loop whose inner loop of 500 rounds drives while it branches on a
// readout of the round, from before it, with a value nothing takes.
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
    %ci = arith.constant 500 : index
    %n4 = arith.constant 4 : i64
    %n10 = arith.constant 10 : i64
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %n6000 = arith.constant 6000 : i64
    %n1e6 = arith.constant 1000000 : i64
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %quarter = arith.constant 0.25 : f64
    %p4 = pulse.square %n4, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p10 = pulse.square %n10, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p40 = pulse.square %n40, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p100 = pulse.square %n100, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p6000 = pulse.square %n6000, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %w1e6 = pulse.duration_from_int %n1e6 : (i64) -> !pulse.duration
    %dw = pulse.wait %d, %w1e6 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %dw, %t0 = %td, %r0 = %r, %rt0 = %tr) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %r1, %rt1, %m = pulse.readout %r0, %p6000, %rt0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %u:2 = scf.for %j = %c0 to %ci step %c1 iter_args(%di = %d0, %ti = %t0) -> (!pulse.drive_line, !pulse.tone) {
        %d2, %t2 = pulse.drive %di, %p4, %ti : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %b = pulse.is_set %m : !pulse.measurement -> i1
        %x = scf.if %b -> (f64) {
          scf.yield %half : f64
        } else {
          scf.yield %quarter : f64
        }
        scf.yield %d2, %t2 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %u#0, %u#1, %r1, %rt1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
