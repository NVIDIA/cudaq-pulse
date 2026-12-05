// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s | cudaq-pulse-opt | FileCheck %s
// RUN: cudaq-pulse-opt %s --emit-bytecode | cudaq-pulse-opt | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | cudaq-pulse-opt | FileCheck %s --check-prefix=ASAP

// A statement that takes no line of its own names its qudits
// (simulation.qudits): its printed form reads back, in text and bytecode,
// before and after it is placed.

// CHECK-LABEL: func.func @lineless
// CHECK: simulation.expectation {number = 0 : i64, operator_name = "number__0", simulation.qudits = array<i64: 1>}
// CHECK-NEXT: simulation.expectation %{{.*}} {number = 1 : i64, operator_name = "number__1", simulation.qudits = array<i64: 0, 1>} : !pulse.drive_line -> !pulse.drive_line
// ASAP: simulation.expectation <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> {number = 0 : i64, operator_name = "number__0", simulation.qudits = array<i64: 1>}
module attributes {pulse.qudit_count = 2 : i64} {
  func.func @lineless() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    simulation.expectation {number = 0 : i64, operator_name = "number__0", simulation.qudits = array<i64: 1>}
    %d1 = simulation.expectation %d0 {number = 1 : i64, operator_name = "number__1", simulation.qudits = array<i64: 0, 1>} : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
