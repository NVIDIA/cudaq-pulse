// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A branch on the measurement the iteration before took (carried by the
// loop), with a value nothing takes.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %n0 = arith.constant 100 : i64
    %a0 = arith.constant 0.1 : f64
    %z0 = arith.constant 0.0 : f64
    %w0 = pulse.square %n0, %a0, %z0 : i64, f64, f64 -> !pulse.waveform
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000 : index
    %r00, %rt00, %m00 = pulse.readout %r, %w0, %tr, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %o:5 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r00, %rt0 = %rt00, %mc = %m00) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement) {
      %n40 = arith.constant 40 : i64
      %n100 = arith.constant 100 : i64
      %amp = arith.constant 0.1 : f64
      %z = arith.constant 0.0 : f64
      %w40 = pulse.square %n40, %amp, %z : i64, f64, f64 -> !pulse.waveform
      %w100 = pulse.square %n100, %amp, %z : i64, f64, f64 -> !pulse.waveform
      %d1, %t1 = pulse.drive %d0, %w40, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %r1, %rt1, %m = pulse.readout %r0, %w100, %rt0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %b = pulse.is_set %mc : !pulse.measurement -> i1
      %x = scf.if %b -> (f64) {
        %p = arith.constant 0.5 : f64
        scf.yield %p : f64
      } else {
        %q = arith.constant 0.25 : f64
        scf.yield %q : f64
      }
      scf.yield %d1, %t1, %r1, %rt1, %m : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    return
  }
}
