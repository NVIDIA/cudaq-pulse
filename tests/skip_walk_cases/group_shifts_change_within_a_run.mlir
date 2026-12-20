// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Four drive lines on two drive lanes, each its own group, under
// alap_rcp. The lanes and the margins of the ops repeat every 9 rounds
// while the groups' shifts change from round to round within them; a
// skip that moves each group by its last shift per round is wrong. Two
// drives on each line follow the loop.
!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>,
               #pulse.line<drive, qudits = [1], controller = 0>,
               #pulse.line<drive, qudits = [2], controller = 0>,
               #pulse.line<drive, qudits = [3], controller = 0>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %l0_0, %t0_0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %l1_0, %t1_0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %l2_0, %t2_0 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %l3_0, %t3_0 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 82 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n1 = arith.constant 1 : i64
    %w1 = pulse.square %n1, %amp, %zz : i64, f64, f64 -> !w
    %n2 = arith.constant 2 : i64
    %w2 = pulse.square %n2, %amp, %zz : i64, f64, f64 -> !w
    %n3 = arith.constant 3 : i64
    %w3 = pulse.square %n3, %amp, %zz : i64, f64, f64 -> !w
    %n4 = arith.constant 4 : i64
    %w4 = pulse.square %n4, %amp, %zz : i64, f64, f64 -> !w
    %n6 = arith.constant 6 : i64
    %w6 = pulse.square %n6, %amp, %zz : i64, f64, f64 -> !w
    %n30 = arith.constant 30 : i64
    %w30 = pulse.square %n30, %amp, %zz : i64, f64, f64 -> !w
    %i6 = arith.constant 6 : i64
    %p6 = pulse.duration_from_int %i6 : (i64) -> !pulse.duration
    %i9 = arith.constant 9 : i64
    %p9 = pulse.duration_from_int %i9 : (i64) -> !pulse.duration
    %i10 = arith.constant 10 : i64
    %p10 = pulse.duration_from_int %i10 : (i64) -> !pulse.duration
    %i11 = arith.constant 11 : i64
    %p11 = pulse.duration_from_int %i11 : (i64) -> !pulse.duration
    %i12 = arith.constant 12 : i64
    %p12 = pulse.duration_from_int %i12 : (i64) -> !pulse.duration
    %o:8 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %l0_0, %u0 = %t0_0, %a1 = %l1_0, %u1 = %t1_0, %a2 = %l2_0, %u2 = %t2_0, %a3 = %l3_0, %u3 = %t3_0) -> (!d, !t, !d, !t, !d, !t, !d, !t) {
      %x1, %y1 = pulse.drive %a1, %w3, %u1 : !d, !w, !t -> !d, !t
      %x2 = pulse.wait %x1, %p9 : (!d, !pulse.duration) -> !d
      %x3, %y3 = pulse.drive %a0, %w3, %u0 : !d, !w, !t -> !d, !t
      %x4, %y4 = pulse.drive %x3, %w6, %y3 : !d, !w, !t -> !d, !t
      %x5, %y5 = pulse.drive %a2, %w6, %u2 : !d, !w, !t -> !d, !t
      %x6, %y6 = pulse.drive %a3, %w2, %u3 : !d, !w, !t -> !d, !t
      %x7, %y7 = pulse.drive %x6, %w2, %y6 : !d, !w, !t -> !d, !t
      %x8, %y8 = pulse.drive %x2, %w4, %y1 : !d, !w, !t -> !d, !t
      %x9 = pulse.wait %x8, %p11 : (!d, !pulse.duration) -> !d
      %x10 = pulse.wait %x4, %p6 : (!d, !pulse.duration) -> !d
      %x11 = pulse.wait %x7, %p10 : (!d, !pulse.duration) -> !d
      %x12 = pulse.wait %x5, %p12 : (!d, !pulse.duration) -> !d
      %x13, %y13 = pulse.drive %x12, %w1, %y5 : !d, !w, !t -> !d, !t
      scf.yield %x10, %y4, %x9, %y8, %x13, %y13, %x11, %y7 : !d, !t, !d, !t, !d, !t, !d, !t
    }
    %e0_0, %f0_0 = pulse.drive %o#0, %w30, %o#1 : !d, !w, !t -> !d, !t
    %e1_0, %f1_0 = pulse.drive %o#2, %w30, %o#3 : !d, !w, !t -> !d, !t
    %e2_0, %f2_0 = pulse.drive %o#4, %w30, %o#5 : !d, !w, !t -> !d, !t
    %e3_0, %f3_0 = pulse.drive %o#6, %w30, %o#7 : !d, !w, !t -> !d, !t
    %e0_1, %f0_1 = pulse.drive %e0_0, %w30, %f0_0 : !d, !w, !t -> !d, !t
    %e1_1, %f1_1 = pulse.drive %e1_0, %w30, %f1_0 : !d, !w, !t -> !d, !t
    %e2_1, %f2_1 = pulse.drive %e2_0, %w30, %f2_0 : !d, !w, !t -> !d, !t
    %e3_1, %f3_1 = pulse.drive %e3_0, %w30, %f3_0 : !d, !w, !t -> !d, !t
    return
  }
}
