// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A branch whose condition reads a measurement an inner branch yields (a
// readout in each arm), with a value nothing takes.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000 : index
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %rt0 = %tr) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %n40 = arith.constant 40 : i64
      %n100 = arith.constant 100 : i64
      %amp = arith.constant 0.1 : f64
      %z = arith.constant 0.0 : f64
      %w40 = pulse.square %n40, %amp, %z : i64, f64, f64 -> !pulse.waveform
      %w100 = pulse.square %n100, %amp, %z : i64, f64, f64 -> !pulse.waveform
      %d1, %t1 = pulse.drive %d0, %w40, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %flag = arith.cmpi slt, %i, %c1 : index
      %r1, %rt1, %m = scf.if %flag -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
        %ra, %rta, %ma = pulse.readout %r0, %w100, %rt0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        scf.yield %ra, %rta, %ma : !pulse.readout_line, !pulse.tone, !pulse.measurement
      } else {
        %rb, %rtb, %mb = pulse.readout %r0, %w40, %rt0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        scf.yield %rb, %rtb, %mb : !pulse.readout_line, !pulse.tone, !pulse.measurement
      }
      %b = pulse.is_set %m : !pulse.measurement -> i1
      %x = scf.if %b -> (f64) {
        %p = arith.constant 0.5 : f64
        scf.yield %p : f64
      } else {
        %q = arith.constant 0.25 : f64
        scf.yield %q : f64
      }
      scf.yield %d1, %t1, %r1, %rt1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
