// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Lines on a grid of 4 cycles and two drive lanes. Line 0 drives 6 cycles
// and waits 12 each round; line 1 drives 5 cycles, so the call of @f after
// it is ready off the grid and starts on it, then waits 8: the two move
// apart. The call's drives pick their lanes by when they are ready, as
// written in place; the margins the skip compares are taken from then.
// The program schedules the same with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>],
    controllers = [#pulse.controller<grid_cycles = 4>]>} {
  func.func private @f(%b: !pulse.drive_line, %bt: !pulse.tone, %c: !pulse.drive_line, %ct: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 12 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 4 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %b1, %bt1 = pulse.drive %b, %w, %bt <{duration_cycles = 4 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c1, %ct1 = pulse.drive %c, %w, %ct <{duration_cycles = 4 : i64, start_cycles = 8 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %b1, %bt1, %c1, %ct1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %la, %ta = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %lb, %tb = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %lc, %tc = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 40 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n5 = arith.constant 5 : i64
    %w5 = pulse.square %n5, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n6 = arith.constant 6 : i64
    %w6 = pulse.square %n6, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %n30 = arith.constant 30 : i64
    %w30 = pulse.square %n30, %amp, %zz : i64, f64, f64 -> !pulse.waveform
    %ipa = arith.constant 12 : i64
    %pa = pulse.duration_from_int %ipa : (i64) -> !pulse.duration
    %ipb = arith.constant 8 : i64
    %pb = pulse.duration_from_int %ipb : (i64) -> !pulse.duration
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %la, %at0 = %ta, %b0 = %lb, %bt0 = %tb, %x0 = %lc, %xt0 = %tc) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %a1, %at1 = pulse.drive %a0, %w6, %at0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %a2 = pulse.wait %a1, %pa : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %b1, %bt1 = pulse.drive %b0, %w5, %bt0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %r:4 = pulse.call @f(%b1, %bt1, %x0, %xt0) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
      %b2 = pulse.wait %r#0, %pb : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      scf.yield %a2, %at1, %b2, %r#1, %r#2, %r#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %e1, %f1 = pulse.drive %o#0, %w30, %o#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %e2, %f2 = pulse.drive %o#2, %w30, %o#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %e3, %f3 = pulse.drive %o#4, %w30, %o#5 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %e4, %f4 = pulse.drive %e1, %w30, %f1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
