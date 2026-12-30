// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A drive held 105 cycles before a loop of five rounds, each a readout of
// 40 cycles and, on its bit, a drive of 10: the drive keeps its own pace of
// 10 a round, then waits for each bit, 40 a round. The pass jumps over the
// rounds on the first paces; the round that checks the jump comes out late
// (the readouts took over right after the round the jump started from), and
// the loop is split rather than the jump kept: every failed check is
// redone (pulse.test_jump_checks: failed, redone). The induction indices
// are wide enough that the split offset from the lower bound exceeds
// INT64_MAX, even though the split index itself fits.
// RUN: env CUDAQ_PULSE_TEST_JUMP_CHECKS=1 cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s | FileCheck %s

// CHECK: func.func @main(){{.*}}pulse.test_jump_checks = array<i64: [[N:[1-9][0-9]*]], [[N]]>
// CHECK: [[LOW:%[^ ]+]] = arith.constant -9000000000000000000 : index
// CHECK: [[STEP:%[^ ]+]] = arith.constant 3500000000000000000 : index
// CHECK: [[HIGH:%[^ ]+]] = arith.constant 8500000000000000000 : index
// CHECK: [[SPLIT:%[^ ]+]] = arith.constant 1500000000000000000 : index
// CHECK: scf.for {{%[^ ]+}} = [[LOW]] to [[SPLIT]] step [[STEP]]
// CHECK: scf.for {{%[^ ]+}} = [[SPLIT]] to [[HIGH]] step [[STEP]]

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %p, %tp = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %b, %tb = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %k10 = arith.constant 10 : i64
  %w10 = pulse.square %k10, %amp, %zero : i64, f64, f64 -> !w
  %k40 = arith.constant 40 : i64
  %w40 = pulse.square %k40, %amp, %zero : i64, f64, f64 -> !w
  %held = arith.constant 105 : i64
  %length = pulse.duration_from_int %held : (i64) -> !pulse.duration
  %b0 = pulse.wait %b, %length : (!d, !pulse.duration) -> !d
  %lb = arith.constant -9000000000000000000 : index
  %step = arith.constant 3500000000000000000 : index
  %ub = arith.constant 8500000000000000000 : index
  %o:4 = scf.for %i = %lb to %ub step %step
      iter_args(%rl = %p, %rt = %tp, %dl = %b0, %dt = %tb) -> (!r, !t, !d, !t) {
    %rl2, %rt2, %m = pulse.readout %rl, %w40, %rt, discriminated : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %dl2, %dt2 = scf.if %bit -> (!d, !t) {
      %dl1, %dt1 = pulse.drive %dl, %w10, %dt : !d, !w, !t -> !d, !t
      scf.yield %dl1, %dt1 : !d, !t
    } else {
      scf.yield %dl, %dt : !d, !t
    }
    scf.yield %rl2, %rt2, %dl2, %dt2 : !r, !t, !d, !t
  }
  return
}
