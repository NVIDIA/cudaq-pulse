// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Three drive lines on two drive lanes, each its own group, under
// alap_rcp. The backward schedule cannot be written, so the forward one
// stands; the first forward pass of the round jumped over rounds where
// the jump did not hold, and the forward pass that stands must not make
// it again. Two drives on each line follow the loop.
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
    %cn = arith.constant 7 : index
    %amp = arith.constant 0.1 : f64
    %zz = arith.constant 0.0 : f64
    %n2 = arith.constant 2 : i64
    %w2 = pulse.square %n2, %amp, %zz : i64, f64, f64 -> !w
    %n5 = arith.constant 5 : i64
    %w5 = pulse.square %n5, %amp, %zz : i64, f64, f64 -> !w
    %n6 = arith.constant 6 : i64
    %w6 = pulse.square %n6, %amp, %zz : i64, f64, f64 -> !w
    %i8 = arith.constant 8 : i64
    %p8 = pulse.duration_from_int %i8 : (i64) -> !pulse.duration
    %i11 = arith.constant 11 : i64
    %p11 = pulse.duration_from_int %i11 : (i64) -> !pulse.duration
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %l0_0, %u0 = %t0_0, %a1 = %l1_0, %u1 = %t1_0, %a2 = %l2_0, %u2 = %t2_0) -> (!d, !t, !d, !t, !d, !t) {
      %x1, %y1 = pulse.drive %a2, %w6, %u2 : !d, !w, !t -> !d, !t
      %x2, %y2 = pulse.drive %x1, %w2, %y1 : !d, !w, !t -> !d, !t
      %x3 = pulse.wait %a0, %p11 : (!d, !pulse.duration) -> !d
      %x4, %y4 = pulse.drive %x3, %w2, %u0 : !d, !w, !t -> !d, !t
      %x5, %y5 = pulse.drive %x4, %w6, %y4 : !d, !w, !t -> !d, !t
      %x6, %y6 = pulse.drive %a1, %w6, %u1 : !d, !w, !t -> !d, !t
      %x7 = pulse.wait %x6, %p8 : (!d, !pulse.duration) -> !d
      %x8, %y8 = pulse.drive %x7, %w6, %y6 : !d, !w, !t -> !d, !t
      scf.yield %x5, %y5, %x8, %y8, %x2, %y2 : !d, !t, !d, !t, !d, !t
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
