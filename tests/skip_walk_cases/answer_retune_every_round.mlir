// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Each round reads a qudit out and asks, on a link of one slot, for a
// detuning and for whether to drive another qudit; that qudit's line waits
// 10 cycles, its tone is shifted by the detuning and, if asked, it drives;
// the first qudit's lines sync around a drive. The shift and the drive
// line's ops after it wait for the answer in every round.
module attributes {classical.links = {"0" = {bytes_per_ns = 1.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 1 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>} {
  classical.callable @detuning__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = 3755430452 : i64, latency_max_ns = 2.500000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.500000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  classical.callable @decide__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = 1522877098 : i64, latency_max_ns = 2.500000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.500000e+02 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @kernel() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000 : index
    %n10 = arith.constant 10 : i64
    %n40 = arith.constant 40 : i64
    %n48 = arith.constant 48 : i64
    %n200 = arith.constant 200 : i64
    %a = arith.constant 0.1 : f64
    %ar = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %q = pulse.qudit_alloc {qudit = 9 : i64} : !pulse.qudit
    %p = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r, %tr = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %o, %to = pulse.get_drive_line %p : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %link = classical.get_link {device = 0 : i64} : !classical.link
    %w10 = pulse.duration_from_int %n10 : (i64) -> !pulse.duration
    %w200 = pulse.square %n200, %ar, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %ar, %z : i64, f64, f64 -> !pulse.waveform
    %w48 = pulse.square %n48, %a, %z : i64, f64, f64 -> !pulse.waveform
    %e:7 = scf.for %i = %c0 to %cn step %c1 iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %s0 = %tr, %o0 = %o, %u0 = %to, %k0 = %link) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link) {
      %r1, %s1, %m = pulse.readout %r0, %w200, %s0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %k1, %f = classical.submit %k0, @detuning__1(%m) {classical.budget_cycles = 500 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 1 : i64, classical.submit_cycles = 58 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
      %k2, %g = classical.submit %k1, @decide__1(%m) {classical.budget_cycles = 500 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 1 : i64, classical.submit_cycles = 58 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
      %o1 = pulse.wait %o0, %w10 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %x = classical.wait %f, @detuning__1 {classical.device = 0 : i64} : f64
      %u1 = pulse.shift_frequency %u0, %x : !pulse.tone, f64 -> !pulse.tone
      %b = classical.wait %g, @decide__1 {classical.device = 0 : i64} : i1
      %y:2 = scf.if %b -> (!pulse.drive_line, !pulse.tone) {
        %o2, %u2 = pulse.drive %o1, %w48, %u1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %o2, %u2 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %o1, %u1 : !pulse.drive_line, !pulse.tone
      }
      %v:2 = pulse.sync %d0, %r1 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %d1, %t1 = pulse.drive %v#0, %w40, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %h:2 = pulse.sync %d1, %v#1 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %h#0, %t1, %h#1, %s1, %y#0, %y#1, %k2 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
    }
    return
  }
}
