// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Each round drives, reads out, retunes the drive tone by the answer of a
// call on the outcome, waits 200 cycles to settle and drives again: the
// wait starts once the answer is in, in every round.
module attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>]>} {
  classical.callable @detuning {args = ["bits:1"], device = 0 : i64, dispatch_key = 1572394783 : i64, latency_max_ns = 1.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 1.000000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @kernel() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000 : index
    %n32 = arith.constant 32 : i64
    %n40 = arith.constant 40 : i64
    %n200 = arith.constant 200 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %link = classical.get_link {device = 0 : i64} : !classical.link
    %settle = pulse.duration_from_int %n200 : (i64) -> !pulse.duration
    %o:5 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %s0 = %tr, %k0 = %link) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link) {
      %w32 = pulse.square %n32, %a, %z : i64, f64, f64 -> !pulse.waveform
      %d1, %t1 = pulse.drive %d0, %w32, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
      %r1, %s1, %m = pulse.readout %r0, %w40, %s0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %k1, %f = classical.submit %k0, @detuning(%m) {classical.budget_cycles = 100 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 8 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
      %x = classical.wait %f, @detuning {classical.device = 0 : i64} : f64
      %t2 = pulse.shift_frequency %t1, %x : !pulse.tone, f64 -> !pulse.tone
      %d2 = pulse.wait %d1, %settle : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %d3, %t3 = pulse.drive %d2, %w32, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d3, %t3, %r1, %s1, %k1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !classical.link
    }
    return
  }
}
