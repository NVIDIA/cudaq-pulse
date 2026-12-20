// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A loop whose inner loop branches on two readouts, one branch in the other,
// with a wait in the else arm: the drive line moves apart from the readouts.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %s, %ts = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cn = arith.constant 1000 : index
    %n4 = arith.constant 4 : i64
    %n7 = arith.constant 7 : i64
    %n9 = arith.constant 9 : i64
    %n10 = arith.constant 10 : i64
    %n12 = arith.constant 12 : i64
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w4 = pulse.duration_from_int %n4 : (i64) -> !pulse.duration
    %w7 = pulse.duration_from_int %n7 : (i64) -> !pulse.duration
    %p4 = pulse.square %n4, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p9 = pulse.square %n9, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p10 = pulse.square %n10, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %p12 = pulse.square %n12, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %rt0 = %tr, %s0 = %s, %st0 = %ts) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %u:6 = scf.for %j = %c0 to %c2 step %c1 iter_args(%di = %d0, %ti = %t0, %ri = %r0, %rti = %rt0, %si = %s0, %sti = %st0) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        %dw = pulse.wait %di, %w7 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        %rj, %rtj, %m = pulse.readout %ri, %p10, %rti, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %sj, %stj, %m2 = pulse.readout %si, %p12, %sti, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %b = pulse.is_set %m : !pulse.measurement -> i1
        %b2 = pulse.is_set %m2 : !pulse.measurement -> i1
        %x:2 = scf.if %b -> (!pulse.drive_line, !pulse.tone) {
          %y:2 = scf.if %b2 -> (!pulse.drive_line, !pulse.tone) {
            %d2, %t2 = pulse.drive %dw, %p9, %ti : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
            scf.yield %d2, %t2 : !pulse.drive_line, !pulse.tone
          } else {
            scf.yield %dw, %ti : !pulse.drive_line, !pulse.tone
          }
          scf.yield %y#0, %y#1 : !pulse.drive_line, !pulse.tone
        } else {
          %d3 = pulse.wait %dw, %w4 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
          scf.yield %d3, %ti : !pulse.drive_line, !pulse.tone
        }
        scf.yield %x#0, %x#1, %rj, %rtj, %sj, %stj : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %u#0, %u#1, %u#2, %u#3, %u#4, %u#5 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %e, %et = pulse.drive %o#0, %p4, %o#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
