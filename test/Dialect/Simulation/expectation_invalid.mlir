// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

// The verifier of simulation.expectation.

func.func @no_number() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  // expected-error @+1 {{requires attribute 'number'}}
  %d1 = simulation.expectation %d0 {operator_name = "z__0"} : !pulse.drive_line -> !pulse.drive_line
  return
}

// -----

func.func @takes_time() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  // expected-error @+1 {{lasts 4 cycles; an expectation takes no time}}
  %d1 = simulation.expectation %d0 <{duration_cycles = 4 : i64, start_cycles = 0 : i64}> {number = 0 : i64, operator_name = "z__0"} : !pulse.drive_line -> !pulse.drive_line
  return
}

// -----

func.func @no_line_and_no_qudits() {
  // expected-error @+1 {{takes at least one line of its qudit, or names its qudits (simulation.qudits)}}
  simulation.expectation {number = 0 : i64, operator_name = "z__0"}
  return
}

// -----

func.func @qudits_not_an_array() {
  // expected-error @+1 {{simulation.qudits is an array of i64}}
  simulation.expectation {number = 0 : i64, operator_name = "z__0", simulation.qudits = 1 : i64}
  return
}

// -----

func.func @qudits_empty() {
  // expected-error @+1 {{simulation.qudits names no qudit}}
  simulation.expectation {number = 0 : i64, operator_name = "z__0", simulation.qudits = array<i64>}
  return
}

// -----

func.func @qudit_negative() {
  // expected-error @+1 {{simulation.qudits names qudit -1, which the program does not have}}
  simulation.expectation {number = 0 : i64, operator_name = "z__0", simulation.qudits = array<i64: -1>}
  return
}

// -----

module attributes {pulse.qudit_count = 2 : i64} {
  func.func @qudit_out_of_range() {
    // expected-error @+1 {{simulation.qudits names qudit 2, which the program does not have}}
    simulation.expectation {number = 0 : i64, operator_name = "z__0", simulation.qudits = array<i64: 2>}
    return
  }
}

// -----

func.func @qudit_twice() {
  // expected-error @+1 {{simulation.qudits names qudit 1 twice}}
  simulation.expectation {number = 0 : i64, operator_name = "z__0", simulation.qudits = array<i64: 1, 0, 1>}
  return
}
