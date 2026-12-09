// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-make-callees | FileCheck %s

// pulse-make-callees of a definition that gets coupling lines: each is an
// argument of the callee after the lines of every qudit, in the order the
// definition gets them, and the callee returns its last version.
// pulse.coupling_qudits states, for each, the places of the qudits it
// reaches. A qudit reached through coupling lines alone has no line
// argument of its own.

!d = !pulse.drive_line
!t = !pulse.tone
!c = !pulse.coupling_line

module attributes {pulse.coupling_lines} {
  // CHECK-LABEL: func.func private @cz.a0da9c4a(
  // CHECK-SAME: %arg0: f64, %arg1: f64, %arg2: f64, %arg3: !pulse.drive_line, %arg4: !pulse.tone, %arg5: !pulse.drive_line, %arg6: !pulse.tone, %arg7: !pulse.coupling_line, %arg8: !pulse.coupling_line)
  // CHECK-SAME: -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.coupling_line, !pulse.coupling_line)
  // CHECK-SAME: pulse.coupling_qudits = [array<i64: 0, 1>, array<i64: 0>], pulse.length_cycles = 24 : i64
  // CHECK: %[[CAB:.*]] = pulse.drive_baseband %arg7, %{{.*}} <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
  // CHECK: %[[CA:.*]] = pulse.drive_baseband %arg8, %{{.*}} <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
  // CHECK: return %{{.*}}, %{{.*}}, %{{.*}}, %arg6, %[[CAB]], %[[CA]]
  // CHECK-LABEL: func.func private @flux.148ce39b(%arg0: f64, %arg1: !pulse.coupling_line) -> !pulse.coupling_line
  // CHECK-SAME: pulse.coupling_qudits = [array<i64: 0>], pulse.length_cycles = 16 : i64
  // CHECK: %[[F:.*]] = pulse.drive_baseband %arg1
  // CHECK: return %[[F]] : !pulse.coupling_line

  // A flux CZ: the coupler's pulse, the first qudit's own tuning pulse, a
  // turn of each drive tone, both drive lines held for the gate.
  func.func private @cz(%coupler: f64, %tuning: f64, %rz: f64, %a: !pulse.qudit, %b: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 24 : i64
    %zero = arith.constant 0.0 : f64
    %len = pulse.duration_from_int %n : (i64) -> !pulse.duration
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!d, !t)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!d, !t)
    %cab = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !c
    %ca = pulse.get_coupling_line %a : (!pulse.qudit) -> !c
    %wc = pulse.square %n, %coupler, %zero : i64, f64, f64 -> !pulse.waveform
    %wq = pulse.square %n, %tuning, %zero : i64, f64, f64 -> !pulse.waveform
    %cab1 = pulse.drive_baseband %cab, %wc <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : !c, !pulse.waveform -> !c
    %ca1 = pulse.drive_baseband %ca, %wq <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : !c, !pulse.waveform -> !c
    %ta1 = pulse.shift_phase %ta, %rz <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !t, f64 -> !t
    %da1 = pulse.wait %da, %len <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : (!d, !pulse.duration) -> !d
    %db1 = pulse.wait %db, %len <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : (!d, !pulse.duration) -> !d
    return
  }

  // A pulse on a qudit's own tuning alone: the qudit has no line argument.
  func.func private @flux(%amp: f64, %q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %c = pulse.get_coupling_line %q : (!pulse.qudit) -> !c
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %w <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !c, !pulse.waveform -> !c
    return
  }
}
