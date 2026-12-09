// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A branch on a readout whose arms hold no pulse yields its lines once the
// outcome reaches their controllers; the schedule passes note that instant
// as they note a sync's. A classical barrier after the branch, a blocking
// wait or a submission on a controller that blocks on calls, waits for every
// line it holds, the branch's ones too, so under asap and rcp it starts at
// that instant.
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-asap %s | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt --split-input-file '--pulse-schedule-rcp=max-drives=2 max-readouts=1' %s | FileCheck %s --check-prefix=RCP
// RUN: cudaq-pulse-opt --split-input-file '--pulse-schedule-asap=readout-latency=30' %s | FileCheck %s --check-prefix=LAT
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-asap --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-alap --pulse-verify %s > /dev/null

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
// The outcome reaches qudit 1's controller at 150, 100 cycles of readout
// and its controllers' 20 and 30 cycles of latency; the blocking wait after
// the branch waits for it under asap and rcp, as a sync would. Before, the
// wait and qudit 0's drive started at 100 under asap, and at 120 under rcp.
// ASAP-LABEL: func.func @blocking
// ASAP: classical.wait {{.*}}start_cycles = 150 : i64
// ASAP: pulse.drive {{.*}}start_cycles = 150 : i64
// ASAP: pulse.drive {{.*}}start_cycles = 180 : i64
// RCP-LABEL: func.func @blocking
// RCP: classical.wait {{.*}}start_cycles = 150 : i64
// RCP: pulse.drive {{.*}}start_cycles = 150 : i64
// RCP: pulse.drive {{.*}}start_cycles = 180 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0], controller = 0>,
             #pulse.line<readout, qudits = [0], controller = 0>,
             #pulse.line<drive, qudits = [1], controller = 1>],
    controllers = [#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>,
                   #pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>]>} {
  classical.callable @f {dispatch_key = 1 : i64, device = 0 : i64,
      args = [], results = ["i64"], latency_min_ns = 0.0,
      latency_nominal_ns = 10.0, latency_max_ns = 10.0, mode = "blocking",
      submit = "eager", dispatch_key_override}
func.func @blocking() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.25 : f64
  %z = arith.constant 0.0 : f64
  %n40 = arith.constant 40 : i64
  %n100 = arith.constant 100 : i64
  %w = pulse.square %n40, %a, %z : i64, f64, f64 -> !w
  %wr = pulse.square %n100, %a, %z : i64, f64, f64 -> !w
  %r0b, %u0b, %m = pulse.readout %r0, %wr, %u0, iq : !r, !w, !t -> !r, !t, !m
  %c = pulse.is_set %m : !m -> i1
  %y:2 = scf.if %c -> (!d, !t) {
    scf.yield %d1, %t1 : !d, !t
  } else {
    scf.yield %d1, %t1 : !d, !t
  }
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @f() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @f : i64
  %d0b, %t0b = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %y1, %y2 = pulse.drive %y#0, %w, %y#1 : !d, !w, !t -> !d, !t
  return
}
}

// -----

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
// The same after ten rounds of a drive and a readout branching on its
// outcome: the wait starts at the last outcome's instant whether the pass
// skips rounds or walks them (before, walking them gave 1000 under asap).
// Under rcp each round's readout holds its line for the outcome, 120 cycles.
// ASAP-LABEL: func.func @blocking_after_a_loop
// ASAP: classical.wait {{.*}}start_cycles = 1050 : i64
// RCP-LABEL: func.func @blocking_after_a_loop
// RCP: classical.wait {{.*}}start_cycles = 1230 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0], controller = 0>,
             #pulse.line<readout, qudits = [0], controller = 0>,
             #pulse.line<drive, qudits = [1], controller = 1>],
    controllers = [#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>,
                   #pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>]>} {
  classical.callable @f {dispatch_key = 1 : i64, device = 0 : i64,
      args = [], results = ["i64"], latency_min_ns = 0.0,
      latency_nominal_ns = 10.0, latency_max_ns = 10.0, mode = "blocking",
      submit = "eager", dispatch_key_override}
func.func @blocking_after_a_loop() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.25 : f64
  %z = arith.constant 0.0 : f64
  %n40 = arith.constant 40 : i64
  %n100 = arith.constant 100 : i64
  %w = pulse.square %n40, %a, %z : i64, f64, f64 -> !w
  %wr = pulse.square %n100, %a, %z : i64, f64, f64 -> !w
  %lo = arith.constant 0 : index
  %hi = arith.constant 10 : index
  %one = arith.constant 1 : index
  %out:6 = scf.for %i = %lo to %hi step %one
      iter_args(%dl = %d0, %dt = %t0, %rl = %r0, %rt = %u0, %hl = %d1, %ht = %t1)
      -> (!d, !t, !r, !t, !d, !t) {
    %dl2, %dt2 = pulse.drive %dl, %w, %dt : !d, !w, !t -> !d, !t
    %rl2, %rt2, %m = pulse.readout %rl, %wr, %rt, iq : !r, !w, !t -> !r, !t, !m
    %c = pulse.is_set %m : !m -> i1
    %yy:2 = scf.if %c -> (!d, !t) {
      scf.yield %hl, %ht : !d, !t
    } else {
      scf.yield %hl, %ht : !d, !t
    }
    scf.yield %dl2, %dt2, %rl2, %rt2, %yy#0, %yy#1 : !d, !t, !r, !t, !d, !t
  }
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @f() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @f : i64
  %d0b, %t0b = pulse.drive %out#0, %w, %out#1 : !d, !w, !t -> !d, !t
  %y1, %y2 = pulse.drive %out#4, %w, %out#5 : !d, !w, !t -> !d, !t
  return
}
}

// -----

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
// On one controller, with 30 cycles of readout latency: the outcome is
// there at 130, and the blocking wait and the drives wait for it (before,
// the wait started at 100).
// LAT-LABEL: func.func @blocking_on_one_controller
// LAT: classical.wait {{.*}}start_cycles = 130 : i64
// LAT: pulse.drive {{.*}}start_cycles = 130 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    controllers = [#pulse.controller<feedback_latency_cycles = 20>]>} {
  classical.callable @f {dispatch_key = 1 : i64, device = 0 : i64,
      args = [], results = ["i64"], latency_min_ns = 0.0,
      latency_nominal_ns = 10.0, latency_max_ns = 10.0, mode = "blocking",
      submit = "eager", dispatch_key_override}
func.func @blocking_on_one_controller() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.25 : f64
  %z = arith.constant 0.0 : f64
  %n40 = arith.constant 40 : i64
  %n100 = arith.constant 100 : i64
  %w = pulse.square %n40, %a, %z : i64, f64, f64 -> !w
  %wr = pulse.square %n100, %a, %z : i64, f64, f64 -> !w
  %r0b, %u0b, %m = pulse.readout %r0, %wr, %u0, iq : !r, !w, !t -> !r, !t, !m
  %c = pulse.is_set %m : !m -> i1
  %y:2 = scf.if %c -> (!d, !t) {
    scf.yield %d1, %t1 : !d, !t
  } else {
    scf.yield %d1, %t1 : !d, !t
  }
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @f() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @f : i64
  %d0b, %t0b = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %y1, %y2 = pulse.drive %y#0, %w, %y#1 : !d, !w, !t -> !d, !t
  return
}
}

// -----

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
// A controller that blocks on calls submits once every line it holds is
// done, the branch's lines with the outcome: at 130 (before, 100).
// LAT-LABEL: func.func @submit_on_a_controller_that_blocks_on_calls
// LAT: classical.submit {{.*}}start_cycles = 130 : i64
// LAT: classical.wait {{.*}}start_cycles = 141 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    controllers = [#pulse.controller<feedback_latency_cycles = 20, blocks_on_calls>]>} {
  classical.callable @f {dispatch_key = 1 : i64, device = 0 : i64,
      args = [], results = ["i64"], latency_min_ns = 0.0,
      latency_nominal_ns = 10.0, latency_max_ns = 10.0, mode = "bounded",
      submit = "eager", dispatch_key_override}
func.func @submit_on_a_controller_that_blocks_on_calls() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.25 : f64
  %z = arith.constant 0.0 : f64
  %n40 = arith.constant 40 : i64
  %n100 = arith.constant 100 : i64
  %w = pulse.square %n40, %a, %z : i64, f64, f64 -> !w
  %wr = pulse.square %n100, %a, %z : i64, f64, f64 -> !w
  %r0b, %u0b, %m = pulse.readout %r0, %wr, %u0, iq : !r, !w, !t -> !r, !t, !m
  %c = pulse.is_set %m : !m -> i1
  %y:2 = scf.if %c -> (!d, !t) {
    scf.yield %d1, %t1 : !d, !t
  } else {
    scf.yield %d1, %t1 : !d, !t
  }
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @f() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @f : i64
  %d0b, %t0b = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %y1, %y2 = pulse.drive %y#0, %w, %y#1 : !d, !w, !t -> !d, !t
  return
}
}
