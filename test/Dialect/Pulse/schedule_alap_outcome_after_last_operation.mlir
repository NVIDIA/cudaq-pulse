// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A branch on a readout yields qudit 1's drive line, on controllers[1], once
// the outcome reaches that controller: after the readout's end and the
// controllers' start uncertainties, past the program's last operation. Its
// arms hold no pulse, so the instant counts as a sync's does: the makespan
// reaches it, and alap ends no operation after the forward schedule's last
// one. Qudit 0's 40-cycle drive ends with the 100-cycle readout, at 100.
// Before, the walked program's makespan stopped at 100, the readout had to
// start before 0 for the outcome to reach qudit 1's controller by it, and
// alap gave the forward schedule: the drive at 0. The same program in a
// loop whose rounds the pass skipped had the outcome in its makespan, and
// ended qudit 0's drive after the last readout.
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s | FileCheck %s --check-prefix=ASAP

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [#pulse.line<drive, qudits = [0], controller = 0>,
             #pulse.line<readout, qudits = [0], controller = 0>,
             #pulse.line<drive, qudits = [1], controller = 1>],
    controllers = [#pulse.controller<start_uncertainty_cycles = 1>,
                   #pulse.controller<start_uncertainty_cycles = 1>]>} {

// CHECK-LABEL: func.func @once
// CHECK: pulse.drive {{.*}}start_cycles = 60 : i64
// CHECK: pulse.readout {{.*}}start_cycles = 0 : i64
// ASAP-LABEL: func.func @once
// ASAP: pulse.drive {{.*}}start_cycles = 0 : i64
// ASAP: pulse.readout {{.*}}start_cycles = 0 : i64
func.func @once() {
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
  %d0b, %t0b = pulse.drive %d0, %w, %t0 : !d, !w, !t -> !d, !t
  %r0b, %u0b, %m = pulse.readout %r0, %wr, %u0, iq : !r, !w, !t -> !r, !t, !m
  %c = pulse.is_set %m : !m -> i1
  %y:2 = scf.if %c -> (!d, !t) {
    scf.yield %d1, %t1 : !d, !t
  } else {
    scf.yield %d1, %t1 : !d, !t
  }
  return
}

// Ten rounds of a 40-cycle drive of qudit 0 and a 100-cycle readout, each
// branching on its outcome with qudit 1's line: the drives run back to
// back and move apart from the readouts every round, so the pass skips
// rounds. Walked or skipped, the last drive ends with the last readout, at
// 1000. Before, the skipped rounds ended it at 1002, past the readout.
// CHECK-LABEL: func.func @in_a_loop
// CHECK: scf.for
// CHECK: pulse.drive {{.*}}period_cycles = array<i64: 40>, start_cycles = 600 : i64
// CHECK: pulse.readout {{.*}}period_cycles = array<i64: 100>, start_cycles = 0 : i64
func.func @in_a_loop() {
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
    %y:2 = scf.if %c -> (!d, !t) {
      scf.yield %hl, %ht : !d, !t
    } else {
      scf.yield %hl, %ht : !d, !t
    }
    scf.yield %dl2, %dt2, %rl2, %rt2, %y#0, %y#1 : !d, !t, !r, !t, !d, !t
  }
  return
}
}
