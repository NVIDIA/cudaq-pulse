// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-alap
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-rcp

// The schedule passes refuse an expectation that is not at the top level of
// its function, by name, until they place one there.

func.func @in_a_loop() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %d9 = scf.for %i = %c0 to %c3 step %c1 iter_args(%d = %d0) -> (!pulse.drive_line) {
    // expected-error @+1 {{an expectation in a loop, an arm of an if or a schedule block is not scheduled yet}}
    %d1 = simulation.expectation %d {number = 0 : i64, operator_name = "z__0"} : !pulse.drive_line -> !pulse.drive_line
    scf.yield %d1 : !pulse.drive_line
  }
  return
}
