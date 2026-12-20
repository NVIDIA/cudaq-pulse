// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop of 10**6 rounds carries a bit read out on one controller to a
// branch the next round that drives on the other. Forward, the drive waits
// for the bit each round and keeps the readout's 100 cycles a round;
// backward, each drive is as late as the end allows, 16 cycles a round,
// still after the bit of the round before. Every policy keeps the loop one
// loop, and verifies. With the drive held 8400000 cycles first, it keeps
// its own 16 cycles a round until the bits catch up with it, 100000 rounds
// in: forward, the loop is two loops, jumped over rather than walked.
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s | FileCheck %s --check-prefix=FWD
// RUN: cudaq-pulse-opt "--pulse-schedule-rcp=max-drives=2 max-readouts=1" --pulse-verify %s | FileCheck %s --check-prefix=FWD
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s | FileCheck %s --check-prefix=HELD
// RUN: cudaq-pulse-opt "--pulse-schedule-rcp=max-drives=2 max-readouts=1" --pulse-verify %s | FileCheck %s --check-prefix=HELD
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s | FileCheck %s --check-prefix=BWD
// RUN: cudaq-pulse-opt "--pulse-schedule-rcp=alap=true max-drives=2 max-readouts=1" --pulse-verify %s | FileCheck %s --check-prefix=BWD

// FWD-LABEL: func.func @kernel
// FWD: scf.for
// FWD: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
// FWD: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
// FWD-NOT: scf.for
// FWD-LABEL: func.func @held

// BWD-LABEL: func.func @kernel
// BWD: scf.for
// BWD: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 16>, start_cycles = 84000000 : i64}>
// BWD: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
// BWD-NOT: scf.for
// BWD-LABEL: func.func @held

// HELD-LABEL: func.func @held
// HELD: scf.for %{{.*}} = %{{.*}} to %c100000
// HELD: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 16>, start_cycles = 8400000 : i64}>
// HELD: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}>
// HELD: scf.for %{{.*}} = %c100000 to %c1000000
// HELD: pulse.drive {{.*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 100>, start_cycles = 10000000 : i64}>
// HELD: pulse.readout {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 10000000 : i64}>
// HELD-NOT: scf.for

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0], controller = 0>,
             #pulse.line<readout, qudits = [1], controller = 1>],
    controllers = [#pulse.controller<>, #pulse.controller<>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %k16 = arith.constant 16 : i64
    %w16 = pulse.square %k16, %amp, %zero : i64, f64, f64 -> !w
    %k100 = arith.constant 100 : i64
    %w100 = pulse.square %k100, %amp, %zero : i64, f64, f64 -> !w
    %false = arith.constant false
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000000 : index
    %o:5 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a = %d, %ta = %td, %b = %r, %tb = %tr, %bit = %false)
        -> (!d, !t, !r, !t, i1) {
      %a2, %ta2 = scf.if %bit -> (!d, !t) {
        %a1, %ta1 = pulse.drive %a, %w16, %ta : !d, !w, !t -> !d, !t
        scf.yield %a1, %ta1 : !d, !t
      } else {
        scf.yield %a, %ta : !d, !t
      }
      %b2, %tb2, %m = pulse.readout %b, %w100, %tb, discriminated : !r, !w, !t -> !r, !t, !m
      %bit2 = pulse.is_set %m : !m -> i1
      scf.yield %a2, %ta2, %b2, %tb2, %bit2 : !d, !t, !r, !t, i1
    }
    return
  }

  func.func @held() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %k16 = arith.constant 16 : i64
    %w16 = pulse.square %k16, %amp, %zero : i64, f64, f64 -> !w
    %k100 = arith.constant 100 : i64
    %w100 = pulse.square %k100, %amp, %zero : i64, f64, f64 -> !w
    %false = arith.constant false
    %h = arith.constant 8400000 : i64
    %length = pulse.duration_from_int %h : (i64) -> !pulse.duration
    %d0 = pulse.wait %d, %length : (!d, !pulse.duration) -> !d
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1000000 : index
    %o:5 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a = %d0, %ta = %td, %b = %r, %tb = %tr, %bit = %false)
        -> (!d, !t, !r, !t, i1) {
      %a2, %ta2 = scf.if %bit -> (!d, !t) {
        %a1, %ta1 = pulse.drive %a, %w16, %ta : !d, !w, !t -> !d, !t
        scf.yield %a1, %ta1 : !d, !t
      } else {
        scf.yield %a, %ta : !d, !t
      }
      %b2, %tb2, %m = pulse.readout %b, %w100, %tb, discriminated : !r, !w, !t -> !r, !t, !m
      %bit2 = pulse.is_set %m : !m -> i1
      scf.yield %a2, %ta2, %b2, %tb2, %bit2 : !d, !t, !r, !t, i1
    }
    return
  }
}
