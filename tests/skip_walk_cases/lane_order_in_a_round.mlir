// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Two drive lanes. Line 0 drives 2 cycles every 18; line 1 waits 6,
// then drives X and Z, 2 cycles each, every 16. In each round X picks
// between two free lanes, one whose time the previous round's drive on
// line 0 (Y, last in the body) wrote; Z then takes that lane again. The
// lanes after a round do not show the order X saw, which changes as the
// two lines move apart; four drives after the loop on two lanes show
// where the rounds left the lanes. The program schedules the same with
// loop iterations left out and walked (tests/test_skip_walk_agree.py).
!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>,
               #pulse.line<drive, qudits = [1], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %ta = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %b, %tb = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 40 : index
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %n2 = arith.constant 2 : i64
    %w2 = pulse.square %n2, %amp, %z : i64, f64, f64 -> !w
    %n30 = arith.constant 30 : i64
    %w30 = pulse.square %n30, %amp, %z : i64, f64, f64 -> !w
    %ia = arith.constant 16 : i64
    %ib = arith.constant 6 : i64
    %wa = pulse.duration_from_int %ia : (i64) -> !pulse.duration
    %wb = pulse.duration_from_int %ib : (i64) -> !pulse.duration
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %a, %t0 = %ta, %b0 = %b, %u0 = %tb) -> (!d, !t, !d, !t) {
      %b1 = pulse.wait %b0, %wb : (!d, !pulse.duration) -> !d
      %b2, %u1 = pulse.drive %b1, %w2, %u0 : !d, !w, !t -> !d, !t
      %b3, %u2 = pulse.drive %b2, %w2, %u1 : !d, !w, !t -> !d, !t
      %a1, %t1 = pulse.drive %a0, %w2, %t0 : !d, !w, !t -> !d, !t
      %a2 = pulse.wait %a1, %wa : (!d, !pulse.duration) -> !d
      %ipb = arith.constant 6 : i64
      %pb = pulse.duration_from_int %ipb : (i64) -> !pulse.duration
      %b4 = pulse.wait %b3, %pb : (!d, !pulse.duration) -> !d
      scf.yield %a2, %t1, %b4, %u2 : !d, !t, !d, !t
    }
    %e1, %f1 = pulse.drive %o#0, %w30, %o#1 : !d, !w, !t -> !d, !t
    %e2, %f2 = pulse.drive %o#2, %w30, %o#3 : !d, !w, !t -> !d, !t
    %e3, %f3 = pulse.drive %e1, %w30, %f1 : !d, !w, !t -> !d, !t
    %e4, %f4 = pulse.drive %e2, %w30, %f2 : !d, !w, !t -> !d, !t
    return
  }
}
