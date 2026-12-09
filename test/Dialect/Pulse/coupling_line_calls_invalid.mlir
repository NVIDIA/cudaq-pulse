// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-verify

// A function a pulse.call runs takes its coupling lines as arguments, as it
// takes its drive and readout lines: it cannot fetch one, nor can a function
// that only a called function calls.

module attributes {pulse.coupling_lines} {
func.func private @tune()
    attributes {pulse.length_cycles = 60 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  // expected-error @+1 {{@tune is run by pulse.call, and takes its lines and links as arguments; it cannot acquire one}}
  %c = pulse.get_coupling_line %q : (!pulse.qudit) -> !pulse.coupling_line
  %n = arith.constant 60 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
  %c1 = pulse.drive_baseband %c, %w <{duration_cycles = 60 : i64, start_cycles = 0 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
  return
}
func.func @fetched_in_a_callee() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  pulse.call @tune() <{duration_cycles = 60 : i64, start_cycles = 0 : i64}> : () -> ()
  return
}
}

// -----

module attributes {pulse.coupling_lines} {
func.func private @inner()
    attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  // expected-error @+1 {{@inner is run by pulse.call, and takes its lines and links as arguments; it cannot acquire one}}
  %c = pulse.get_coupling_line %q : (!pulse.qudit) -> !pulse.coupling_line
  return
}
func.func private @outer()
    attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  pulse.call @inner() <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : () -> ()
  return
}
func.func @fetched_two_calls_down() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  pulse.call @outer() <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : () -> ()
  return
}
}
