// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-make-callees

// What pulse-make-callees refuses of a definition that gets coupling lines.

module attributes {pulse.coupling_lines} {
  // expected-error @+1 {{the definition twice gets the coupling line of its qudits 0, 1 twice}}
  func.func private @twice(%a: !pulse.qudit, %b: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %e = pulse.get_coupling_line %b, %a : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    return
  }
}

// -----

module attributes {pulse.coupling_lines} {
  // expected-error @+1 {{the definition toned drives a coupling line at a tone; a definition drives a coupling line at baseband (pulse.drive_baseband) only, yet}}
  func.func private @toned(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %c = pulse.get_coupling_line %q : (!pulse.qudit) -> !pulse.coupling_line
    %f = arith.constant 1.0e8 : f64
    %z = arith.constant 0.0 : f64
    %t = pulse.tone %f, %z : f64, f64 -> !pulse.tone
    %w = pulse.square %n, %a, %a : i64, f64, f64 -> !pulse.waveform
    %c1, %t1 = pulse.drive %c, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
    return
  }
}

// -----

module attributes {pulse.coupling_lines} {
  // expected-error @+1 {{the definition loose holds a 'pulse.drive_baseband' that is not placed: a definition is scheduled on its own}}
  func.func private @loose(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %a = arith.constant 0.1 : f64
    %c = pulse.get_coupling_line %q : (!pulse.qudit) -> !pulse.coupling_line
    %w = pulse.square %n, %a, %a : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %w : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    return
  }
}
