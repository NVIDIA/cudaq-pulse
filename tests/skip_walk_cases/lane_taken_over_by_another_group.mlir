// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Three drive lines on two drive lanes, each its own group: line 0
// drives 3 cycles each round with no wait, held back by the lanes the
// other two lines (every 24 and 25 cycles) leave. The lane line 0 waits
// on is taken over by the other group between two rounds; the lanes
// after them moved by the groups' shifts, but line 0 moves with the new
// group only from the round after. Two drives on each line follow.
!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>,
               #pulse.line<drive, qudits = [1], controller = 0>,
               #pulse.line<drive, qudits = [2], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %l0_0, %t0_0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %l1_0, %t1_0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %l2_0, %t2_0 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 27 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n3 = arith.constant 3 : i64
    %w3 = pulse.square %n3, %amp, %zz : i64, f64, f64 -> !w
    %n4 = arith.constant 4 : i64
    %w4 = pulse.square %n4, %amp, %zz : i64, f64, f64 -> !w
    %n30 = arith.constant 30 : i64
    %w30 = pulse.square %n30, %amp, %zz : i64, f64, f64 -> !w
    %i1 = arith.constant 1 : i64
    %p1 = pulse.duration_from_int %i1 : (i64) -> !pulse.duration
    %i4 = arith.constant 4 : i64
    %p4 = pulse.duration_from_int %i4 : (i64) -> !pulse.duration
    %i10 = arith.constant 10 : i64
    %p10 = pulse.duration_from_int %i10 : (i64) -> !pulse.duration
    %i11 = arith.constant 11 : i64
    %p11 = pulse.duration_from_int %i11 : (i64) -> !pulse.duration
    %i12 = arith.constant 12 : i64
    %p12 = pulse.duration_from_int %i12 : (i64) -> !pulse.duration
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %l0_0, %u0 = %t0_0, %a1 = %l1_0, %u1 = %t1_0, %a2 = %l2_0, %u2 = %t2_0) -> (!d, !t, !d, !t, !d, !t) {
      %x1, %y1 = pulse.drive %a0, %w3, %u0 : !d, !w, !t -> !d, !t
      %x2 = pulse.wait %a1, %p12 : (!d, !pulse.duration) -> !d
      %x3 = pulse.wait %x2, %p4 : (!d, !pulse.duration) -> !d
      %x4 = pulse.wait %x3, %p4 : (!d, !pulse.duration) -> !d
      %x5, %y5 = pulse.drive %x4, %w4, %u1 : !d, !w, !t -> !d, !t
      %x6 = pulse.wait %a2, %p11 : (!d, !pulse.duration) -> !d
      %x7 = pulse.wait %x6, %p1 : (!d, !pulse.duration) -> !d
      %x8 = pulse.wait %x7, %p10 : (!d, !pulse.duration) -> !d
      %x9, %y9 = pulse.drive %x8, %w3, %u2 : !d, !w, !t -> !d, !t
      scf.yield %x1, %y1, %x5, %y5, %x9, %y9 : !d, !t, !d, !t, !d, !t
    }
    %e0_0, %f0_0 = pulse.drive %o#0, %w30, %o#1 : !d, !w, !t -> !d, !t
    %e1_0, %f1_0 = pulse.drive %o#2, %w30, %o#3 : !d, !w, !t -> !d, !t
    %e2_0, %f2_0 = pulse.drive %o#4, %w30, %o#5 : !d, !w, !t -> !d, !t
    %e0_1, %f0_1 = pulse.drive %e0_0, %w30, %f0_0 : !d, !w, !t -> !d, !t
    %e1_1, %f1_1 = pulse.drive %e1_0, %w30, %f1_0 : !d, !w, !t -> !d, !t
    %e2_1, %f2_1 = pulse.drive %e2_0, %w30, %f2_0 : !d, !w, !t -> !d, !t
    return
  }
}
