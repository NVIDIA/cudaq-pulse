// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Requests on a link of one slot taking turns with lanes that take turns:
// the rounds move the lines alike, but the requests hold each other back
// through the one slot, which a jump over runs of rounds did not follow.
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
!k = !classical.link
!f = !classical.future
module attributes {classical.links = {"0" = {bytes_per_ns = 0.0 : f64, feedback_ns = 0.0 : f64, fixed_ns = 4.0 : f64, slot_bytes = 1024 : i64, slots = 1 : i64}}, pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 0>, #pulse.line<drive, qudits = [4], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>]>,
    pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.0e+09, 5.1e+09, 5.2e+09, 5.3e+09, 5.4e+09]>, pulse.qudit_count = 5 : i64} {
  classical.callable @ask {args = ["bits:1"], device = 0 : i64, dispatch_key = 443730450 : i64, latency_max_ns = 30.0 : f64, latency_min_ns = 0.0 : f64, latency_nominal_ns = 30.0 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
  func.func @kernel() {
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 66 : index
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %q4 = pulse.qudit_alloc {qudit = 4 : i64} : !pulse.qudit
    %l0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %dn0 = arith.constant 16 : i64
    %dw0 = pulse.square %dn0, %amp, %z : i64, f64, f64 -> !w
    %dp0n = arith.constant 3 : i64
    %dp0 = pulse.duration_from_int %dp0n : (i64) -> !pulse.duration
    %dhp0n = arith.constant 60 : i64
    %dhp0 = pulse.duration_from_int %dhp0n : (i64) -> !pulse.duration
    %dh0 = pulse.wait %l0, %dhp0 : (!d, !pulse.duration) -> !d
    %l1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %dn1 = arith.constant 40 : i64
    %dw1 = pulse.square %dn1, %amp, %z : i64, f64, f64 -> !w
    %dp1n = arith.constant 0 : i64
    %dp1 = pulse.duration_from_int %dp1n : (i64) -> !pulse.duration
    %l2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %dn2 = arith.constant 20 : i64
    %dw2 = pulse.square %dn2, %amp, %z : i64, f64, f64 -> !w
    %dp2n = arith.constant 2 : i64
    %dp2 = pulse.duration_from_int %dp2n : (i64) -> !pulse.duration
    %dhp2n = arith.constant 150 : i64
    %dhp2 = pulse.duration_from_int %dhp2n : (i64) -> !pulse.duration
    %dh2 = pulse.wait %l2, %dhp2 : (!d, !pulse.duration) -> !d
    %l3, %t3 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
    %dn3 = arith.constant 24 : i64
    %dw3 = pulse.square %dn3, %amp, %z : i64, f64, f64 -> !w
    %dp3n = arith.constant 0 : i64
    %dp3 = pulse.duration_from_int %dp3n : (i64) -> !pulse.duration
    %dhp3n = arith.constant 300 : i64
    %dhp3 = pulse.duration_from_int %dhp3n : (i64) -> !pulse.duration
    %dh3 = pulse.wait %l3, %dhp3 : (!d, !pulse.duration) -> !d
    %l4, %t4 = pulse.get_drive_line %q4 : (!pulse.qudit) -> (!d, !t)
    %dn4 = arith.constant 8 : i64
    %dw4 = pulse.square %dn4, %amp, %z : i64, f64, f64 -> !w
    %dp4n = arith.constant 2 : i64
    %dp4 = pulse.duration_from_int %dp4n : (i64) -> !pulse.duration
    %dhp4n = arith.constant 20 : i64
    %dhp4 = pulse.duration_from_int %dhp4n : (i64) -> !pulse.duration
    %dh4 = pulse.wait %l4, %dhp4 : (!d, !pulse.duration) -> !d
    %rr0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %rn0 = arith.constant 48 : i64
    %rw0 = pulse.square %rn0, %amp, %z : i64, f64, f64 -> !w
    %rp0n = arith.constant 8 : i64
    %rp0 = pulse.duration_from_int %rp0n : (i64) -> !pulse.duration
    %rhp0n = arith.constant 120 : i64
    %rhp0 = pulse.duration_from_int %rhp0n : (i64) -> !pulse.duration
    %rh0 = pulse.wait %rr0, %rhp0 : (!r, !pulse.duration) -> !r
    %rr1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %rn1 = arith.constant 32 : i64
    %rw1 = pulse.square %rn1, %amp, %z : i64, f64, f64 -> !w
    %rp1n = arith.constant 0 : i64
    %rp1 = pulse.duration_from_int %rp1n : (i64) -> !pulse.duration
    %rhp1n = arith.constant 300 : i64
    %rhp1 = pulse.duration_from_int %rhp1n : (i64) -> !pulse.duration
    %rh1 = pulse.wait %rr1, %rhp1 : (!r, !pulse.duration) -> !r
    %rr2, %rt2 = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!r, !t)
    %rn2 = arith.constant 8 : i64
    %rw2 = pulse.square %rn2, %amp, %z : i64, f64, f64 -> !w
    %rp2n = arith.constant 8 : i64
    %rp2 = pulse.duration_from_int %rp2n : (i64) -> !pulse.duration
    %rhp2n = arith.constant 600 : i64
    %rhp2 = pulse.duration_from_int %rhp2n : (i64) -> !pulse.duration
    %rh2 = pulse.wait %rr2, %rhp2 : (!r, !pulse.duration) -> !r
    %k0 = classical.get_link {device = 0 : i64} : !k
    %res:17 = scf.for %j = %c0 to %cn step %c1 iter_args(%a0 = %dh0, %b0 = %t0, %a1 = %l1, %b1 = %t1, %a2 = %dh2, %b2 = %t2, %a3 = %dh3, %b3 = %t3, %a4 = %dh4, %b4 = %t4, %x0 = %rh0, %y0 = %rt0, %x1 = %rh1, %y1 = %rt1, %x2 = %rh2, %y2 = %rt2, %kk = %k0) -> (!d, !t, !d, !t, !d, !t, !d, !t, !d, !t, !r, !t, !r, !t, !r, !t, !k) {
      %d1, %u1 = pulse.drive %a1, %dw1, %b1 : !d, !w, !t -> !d, !t
      %e1 = pulse.wait %d1, %dp1 : (!d, !pulse.duration) -> !d
      %d0, %u0 = pulse.drive %a0, %dw0, %b0 : !d, !w, !t -> !d, !t
      %e0 = pulse.wait %d0, %dp0 : (!d, !pulse.duration) -> !d
      %d4, %u4 = pulse.drive %a4, %dw4, %b4 : !d, !w, !t -> !d, !t
      %e4 = pulse.wait %d4, %dp4 : (!d, !pulse.duration) -> !d
      %o1, %v1, %m1 = pulse.readout %x1, %rw1, %y1, iq : !r, !w, !t -> !r, !t, !m
      %g1 = pulse.wait %o1, %rp1 : (!r, !pulse.duration) -> !r
      %o0, %v0, %m0 = pulse.readout %x0, %rw0, %y0, iq : !r, !w, !t -> !r, !t, !m
      %g0 = pulse.wait %o0, %rp0 : (!r, !pulse.duration) -> !r
      %d3, %u3 = pulse.drive %a3, %dw3, %b3 : !d, !w, !t -> !d, !t
      %e3 = pulse.wait %d3, %dp3 : (!d, !pulse.duration) -> !d
      %o2, %v2, %m2 = pulse.readout %x2, %rw2, %y2, iq : !r, !w, !t -> !r, !t, !m
      %g2 = pulse.wait %o2, %rp2 : (!r, !pulse.duration) -> !r
      %d2, %u2 = pulse.drive %a2, %dw2, %b2 : !d, !w, !t -> !d, !t
      %e2 = pulse.wait %d2, %dp2 : (!d, !pulse.duration) -> !d
      %kn, %fu = classical.submit %kk, @ask(%m0) : (!m) -> (!k, !f)
      scf.yield %e0, %u0, %e1, %u1, %e2, %u2, %e3, %u3, %e4, %u4, %g0, %v0, %g1, %v1, %g2, %v2, %kn : !d, !t, !d, !t, !d, !t, !d, !t, !d, !t, !r, !t, !r, !t, !r, !t, !k
    }
    return
  }
}
