// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module attributes {pulse.param_names = ["amplitude", "readout_amplitude"]} {
  func.func @shot(%amp: f64, %ra: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {
    %zero = arith.constant 0.0 : f64
    %n40 = arith.constant 40 : i64
    %n64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %trips = arith.constant 1000 : index
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %w = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %v = pulse.square %n64, %ra, %zero : i64, f64, f64 -> !pulse.waveform
    %o:4 = scf.for %i = %c0 to %trips step %c1
        iter_args(%x = %d0, %y = %t0, %r = %r1, %rt = %rt1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %x1, %y1 = pulse.drive %x, %w, %y : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %s:2 = pulse.sync %x1, %r : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %r2, %rt2, %m = pulse.readout %s#1, %v, %rt, iq
          : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %u:2 = pulse.sync %s#0, %r2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %bit = pulse.is_set %m : !pulse.measurement -> i1
      %k:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
        %z0, %z1 = pulse.drive %u#0, %w, %y1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %z0, %z1 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %u#0, %y1 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %k#0, %k#1, %u#1, %rt2 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
