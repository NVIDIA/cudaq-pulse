// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Two controllers on timesteps of 2 and 3 cycles. Each round drives d0 for
// 8 cycles, reads r0 (controller 0) for 20 and r1 (controller 1) for 21,
// sends both outcomes in one request, drives d2 (controller 1) if its answer
// is 1, and syncs every line. The request is ready off a timestep of either
// controller and starts on one of both (6 cycles), as each controller's
// export lists it; a round left out moves it by whole steps of 6. The
// program schedules the same with loop iterations left out and walked
// (tests/test_skip_walk_agree.py), and at 10**9 rounds in bounded time
// (tests/test_scheduler_1e9.py).
module attributes {pulse.qudit_count = 3 : i64,
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>,
               #pulse.line<readout, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [2], controller = 1>],
      controllers = [#pulse.controller<grid_cycles = 2>, #pulse.controller<grid_cycles = 3>]>,
    classical.links = {"0" = {fixed_ns = 1.0 : f64, bytes_per_ns = 0.0 : f64,
      feedback_ns = 0.0 : f64, slots = 2 : i64, slot_bytes = 1024 : i64}}} {
  classical.callable @flag {dispatch_key = 1, device = 0 : i64,
      args = ["bits:2"], results = ["bits:1"], latency_min_ns = 0.0,
      latency_nominal_ns = 25.0, latency_max_ns = 25.0, mode = "bounded",
      submit = "eager", dispatch_key_override}
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %s0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %r1, %s1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %link = classical.get_link {device = 0 : i64} : !classical.link
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 40 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n8 = arith.constant 8 : i64
    %w8 = pulse.square %n8, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n12 = arith.constant 12 : i64
    %w12 = pulse.square %n12, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n20 = arith.constant 20 : i64
    %w20 = pulse.square %n20, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n21 = arith.constant 21 : i64
    %w21 = pulse.square %n21, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n30 = arith.constant 30 : i64
    %w30 = pulse.square %n30, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %o:9 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d0, %ta = %t0, %ra = %r0, %sa = %s0, %rb = %r1, %sb = %s1, %b = %d2, %tb = %t2, %l = %link) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link) {
      %a1, %ta1 = pulse.drive %a, %w8, %ta : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %a2, %ra1 = pulse.sync %a1, %ra : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %ra2, %sa1, %m0 = pulse.readout %ra1, %w20, %sa, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %rb1, %sb1, %m1 = pulse.readout %rb, %w21, %sb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %l1, %f = classical.submit %l, @flag(%m0, %m1) : (!pulse.measurement, !pulse.measurement) -> (!classical.link, !classical.future)
      %x = classical.wait %f, @flag : i1
      %b1, %tb1 = scf.if %x -> (!pulse.drive_line, !pulse.tone) {
        %y, %yt = pulse.drive %b, %w12, %tb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %y, %yt : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %b, %tb : !pulse.drive_line, !pulse.tone
      }
      %z:4 = pulse.sync %a2, %ra2, %rb1, %b1 : !pulse.drive_line, !pulse.readout_line, !pulse.readout_line, !pulse.drive_line -> !pulse.drive_line, !pulse.readout_line, !pulse.readout_line, !pulse.drive_line
      scf.yield %z#0, %ta1, %z#1, %sa1, %z#2, %sb1, %z#3, %tb1, %l1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
    }
    %e1, %f1 = pulse.drive %o#0, %w30, %o#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %e2, %f2 = pulse.drive %o#6, %w30, %o#7 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
