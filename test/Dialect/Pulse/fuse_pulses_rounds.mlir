// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-fuse-rounds="spacing=-1,100000" %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-fuse-rounds="spacing=-1,100000" %s | cudaq-pulse-opt --pulse-schedule-asap --pulse-verify > /dev/null

// With pulse-fuse-rounds, a loop kept as a loop fuses as its rounds written
// out do where its drives meet closer than its spacing allows (here any
// distance below 100000 cycles): drives that meet across the loop's
// start, its end or the boundary between two rounds fuse into one.


// Every round drives the line once, at the amplitude of the drive before
// the loop: written out, the five drives are one.
// CHECK-LABEL: func.func @train
// CHECK-NOT: scf.for
// CHECK: %[[N:.*]] = arith.constant 250 : i64
// CHECK: %[[W:.*]] = pulse.square %[[N]]
// CHECK: pulse.drive %{{.*}}, %[[W]], %{{.*}} {fused}
// CHECK-NOT: pulse.drive %
// CHECK-NOT: scf.for
// CHECK: return
func.func @train() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d1, %t1 = pulse.drive %d0, %x, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d1, %t = %t1) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  }
  return
}

// The drive before the loop meets the first round's: that round is written
// out before the loop, which runs the other two.
// CHECK-LABEL: func.func @before_the_loop
// CHECK: arith.constant 100 : i64
// CHECK: pulse.drive %{{.*}} {fused}
// CHECK: pulse.wait
// CHECK: scf.for
// CHECK-NEXT: pulse.drive %
// CHECK-NOT: fused
// CHECK-NEXT: pulse.wait
// CHECK-NEXT: scf.yield
func.func @before_the_loop() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 3 : index
  %d1, %t1 = pulse.drive %d0, %x, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d1, %t = %t1) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c = pulse.wait %a, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    scf.yield %c, %b : !pulse.drive_line, !pulse.tone
  }
  return
}

// The last drive of a round meets the first of the next: the loop is turned
// so that the two stand next to each other in it, the first round's first
// drive before it and the last round's wait and drive after it.
// CHECK-LABEL: func.func @round_boundary
// CHECK: pulse.drive %
// CHECK-NOT: fused
// CHECK: scf.for
// CHECK-NEXT: pulse.wait
// CHECK-NEXT: arith.constant 100 : i64
// CHECK-NEXT: pulse.square
// CHECK-NEXT: pulse.drive %{{.*}} {fused}
// CHECK: scf.yield
// CHECK: pulse.wait
// CHECK: pulse.drive %
// CHECK-NOT: fused
// CHECK: return
func.func @round_boundary() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c = pulse.wait %a, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %e, %f = pulse.drive %c, %x, %b : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %e, %f : !pulse.drive_line, !pulse.tone
  }
  return
}

// The drive after the loop meets the last round's: that round is written
// out after the loop.
// CHECK-LABEL: func.func @after_the_loop
// CHECK: scf.for
// CHECK: scf.yield
// CHECK: pulse.wait
// CHECK: arith.constant 100 : i64
// CHECK: pulse.drive %{{.*}} {fused}
// CHECK-NOT: pulse.drive %
// CHECK: return
func.func @after_the_loop() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 3 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %c = pulse.wait %d, %w40 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %a, %b = pulse.drive %c, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  }
  %d3, %t3 = pulse.drive %d2, %x, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// Drives of different amplitudes do not fuse: the loop stays as it is.
// CHECK-LABEL: func.func @other_amplitude
// CHECK: pulse.drive %
// CHECK: scf.for
// CHECK-NEXT: pulse.drive %
// CHECK-NEXT: pulse.drive %
// CHECK-NEXT: scf.yield
// CHECK-NOT: fused
// CHECK: return
func.func @other_amplitude() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %amp2 = arith.constant 3.000000e-01 : f64
  %y = pulse.square %c50, %amp2, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d0, %y, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d1, %t = %t1) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %e, %f = pulse.drive %a, %y, %b : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %e, %f : !pulse.drive_line, !pulse.tone
  }
  %d3, %t3 = pulse.drive %d2, %x, %t2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// An amplitude the counter sets differs from round to round: nothing fuses.
// CHECK-LABEL: func.func @counter_amplitude
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @counter_amplitude() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %n = arith.index_cast %i : index to i64
    %g = arith.sitofp %n : i64 to f64
    %v = pulse.square %c50, %g, %zero : i64, f64, f64 -> !pulse.waveform
    %a, %b = pulse.drive %d, %v, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  }
  return
}

// Two lines, each driven once a round: each line's drives fuse into one,
// and no loop is left.
// CHECK-LABEL: func.func @two_lines
// CHECK-COUNT-2: arith.constant 150 : i64
// CHECK-NOT: scf.for
// CHECK: return
func.func @two_lines() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 3 : index
  %p = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %e0, %u0 = pulse.get_drive_line %p : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %d2:4 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0, %e = %e0, %u = %u0) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %g, %h = pulse.drive %e, %x, %u : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b, %g, %h : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  return
}

// A loop in a loop, one drive a round: one drive of all twelve.
// CHECK-LABEL: func.func @nested
// CHECK-NOT: scf.for
// CHECK: arith.constant 600 : i64
// CHECK-NOT: scf.for
// CHECK: return
func.func @nested() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 3 : index
  %ub4 = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = scf.for %j = %lb to %ub4 step %step iter_args(%e = %d, %f = %t) -> (!pulse.drive_line, !pulse.tone) {
      %g, %h = pulse.drive %e, %x, %f : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %g, %h : !pulse.drive_line, !pulse.tone
    }
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  }
  return
}

// A billion rounds of one drive do not fuse: the pulse would last longer
// than any check that samples it could hold.
// CHECK-LABEL: func.func @billion
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @billion() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 1000000000 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  }
  return
}

// A loop that states its period keeps its rounds.
// CHECK-LABEL: func.func @stated_period
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @stated_period() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %d2, %t2 = scf.for %i = %lb to %ub step %step iter_args(%d = %d0, %t = %t0) -> (!pulse.drive_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    scf.yield %a, %b : !pulse.drive_line, !pulse.tone
  } {pulse.period_cycles = 100 : i64}
  return
}

// A round that reads out is not copied: its readout is one of its own.
// CHECK-LABEL: func.func @reads_out
// CHECK: scf.for
// CHECK-NOT: fused
// CHECK: return
func.func @reads_out() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c50 = arith.constant 50 : i64
  %c40 = arith.constant 40 : i64
  %amp = arith.constant 2.000000e-01 : f64
  %zero = arith.constant 0.000000e+00 : f64
  %x = pulse.square %c50, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w40 = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %lb = arith.constant 0 : index
  %step = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %r0, %v0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d1, %t1 = pulse.drive %d0, %x, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2:4 = scf.for %i = %lb to %ub step %step iter_args(%d = %d1, %t = %t1, %r = %r0, %v = %v0) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
    %a, %b = pulse.drive %d, %x, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %r1, %v1, %m = pulse.readout %r, %x, %v, iq {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    scf.yield %a, %b, %r1, %v1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
  }
  return
}
