// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Three drive lines on three drive lanes, each its own group: line 0
// waits 2 and drives 6, line 1 waits 3 and drives 1, line 2 waits 18
// and drives 6. An op's margin from a lane goes from above 0 to below
// it between two rounds the scheduler compares, which a margin that
// only nears 0 does not show; two drives on each line after the loop
// show where its rounds left the lanes.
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
    %cn = arith.constant 120 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n1 = arith.constant 1 : i64
    %w1 = pulse.square %n1, %amp, %zz : i64, f64, f64 -> !w
    %n5 = arith.constant 5 : i64
    %w5 = pulse.square %n5, %amp, %zz : i64, f64, f64 -> !w
    %n6 = arith.constant 6 : i64
    %w6 = pulse.square %n6, %amp, %zz : i64, f64, f64 -> !w
    %i2 = arith.constant 2 : i64
    %p2 = pulse.duration_from_int %i2 : (i64) -> !pulse.duration
    %i3 = arith.constant 3 : i64
    %p3 = pulse.duration_from_int %i3 : (i64) -> !pulse.duration
    %i6 = arith.constant 6 : i64
    %p6 = pulse.duration_from_int %i6 : (i64) -> !pulse.duration
    %i12 = arith.constant 12 : i64
    %p12 = pulse.duration_from_int %i12 : (i64) -> !pulse.duration
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %l0_0, %u0 = %t0_0, %a1 = %l1_0, %u1 = %t1_0, %a2 = %l2_0, %u2 = %t2_0) -> (!d, !t, !d, !t, !d, !t) {
      %x1 = pulse.wait %a0, %p2 : (!d, !pulse.duration) -> !d
      %x2 = pulse.wait %a1, %p3 : (!d, !pulse.duration) -> !d
      %x3 = pulse.wait %a2, %p12 : (!d, !pulse.duration) -> !d
      %x4, %y4 = pulse.drive %x2, %w1, %u1 : !d, !w, !t -> !d, !t
      %x5 = pulse.wait %x3, %p6 : (!d, !pulse.duration) -> !d
      %x6, %y6 = pulse.drive %x5, %w6, %u2 : !d, !w, !t -> !d, !t
      %x7, %y7 = pulse.drive %x1, %w6, %u0 : !d, !w, !t -> !d, !t
      scf.yield %x7, %y7, %x4, %y4, %x6, %y6 : !d, !t, !d, !t, !d, !t
    }
    %e0_0, %f0_0 = pulse.drive %o#0, %w5, %o#1 : !d, !w, !t -> !d, !t
    %e1_0, %f1_0 = pulse.drive %o#2, %w5, %o#3 : !d, !w, !t -> !d, !t
    %e2_0, %f2_0 = pulse.drive %o#4, %w5, %o#5 : !d, !w, !t -> !d, !t
    %e0_1, %f0_1 = pulse.drive %e0_0, %w5, %f0_0 : !d, !w, !t -> !d, !t
    %e1_1, %f1_1 = pulse.drive %e1_0, %w5, %f1_0 : !d, !w, !t -> !d, !t
    %e2_1, %f2_1 = pulse.drive %e2_0, %w5, %f2_0 : !d, !w, !t -> !d, !t
    return
  }
}
