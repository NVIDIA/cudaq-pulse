// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pass-pipeline='builtin.module(pulse-schedule-asap)' | FileCheck %s
// RUN: cudaq-pulse-opt %s --pass-pipeline='builtin.module(pulse-schedule-asap,pulse-expand-calls,pulse-verify)' | FileCheck %s --check-prefix=WRITTEN

// The schedule passes place a call that takes a coupling line as any call:
// by the function it runs, line by line. @flux drives the coupling line of
// qudit 0 from its cycle 0 and holds qudit 0's drive line for its 24 cycles;
// the caller drives that line for 40 cycles first, so the call starts at 40,
// and the caller's next pulse on the coupling line follows the call.

// CHECK: pulse.call @flux({{.*}}) <{duration_cycles = 24 : i64, start_cycles = 40 : i64}>
// CHECK: pulse.drive_baseband {{.*}}<{duration_cycles = 16 : i64, start_cycles = 64 : i64}>

// WRITTEN-LABEL: func.func @shot
// WRITTEN-NOT: pulse.call
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// WRITTEN: pulse.drive_baseband {{.*}}<{duration_cycles = 24 : i64, start_cycles = 40 : i64}>
// WRITTEN: pulse.wait {{.*}}<{duration_cycles = 24 : i64, start_cycles = 40 : i64}>
// WRITTEN: pulse.drive_baseband {{.*}}<{duration_cycles = 16 : i64, start_cycles = 64 : i64}>

module attributes {pulse.coupling_lines} {
func.func private @flux(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone, %c: !pulse.coupling_line)
    -> (!pulse.drive_line, !pulse.tone, !pulse.coupling_line)
    attributes {pulse.length_cycles = 24 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 24 : i64
  %z = arith.constant 0.0 : f64
  %len = pulse.duration_from_int %n : (i64) -> !pulse.duration
  %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %c1 = pulse.drive_baseband %c, %w <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
  %d1 = pulse.wait %d, %len <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  return %d1, %t, %c1 : !pulse.drive_line, !pulse.tone, !pulse.coupling_line
}
func.func @shot() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c0 = pulse.get_coupling_line %q : (!pulse.qudit) -> !pulse.coupling_line
  %n = arith.constant 40 : i64
  %m = arith.constant 16 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
  %v = pulse.square %m, %a, %z : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d0, %w, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d2, %t2, %c1 = pulse.call @flux(%a, %d1, %t1, %c0) : (f64, !pulse.drive_line, !pulse.tone, !pulse.coupling_line) -> (!pulse.drive_line, !pulse.tone, !pulse.coupling_line)
  %c2 = pulse.drive_baseband %c1, %v : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
  return
}
}
