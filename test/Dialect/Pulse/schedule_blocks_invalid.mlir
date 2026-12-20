// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @unknown_policy(%d0: !d) {
  // expected-error @+2 {{expected one of [asap, alap] for schedule policy, got: rcp}}
  // expected-error @+1 {{invalid value for property policy, expected schedule policy}}
  %d1 = pulse.schedule_block rcp (%d0) : (!d) -> (!d) {
  ^bb0(%d: !d):
    pulse.yield %d : !d
  }
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A line from outside the block must come in as an operand.
func.func @captured_line(%d0: !d, %t0: !t, %x: !w) {
  %t1 = pulse.schedule_block asap (%t0) : (!t) -> (!t) {
  ^bb0(%t: !t):
    // expected-error @+1 {{uses a line, tone, measurement or link from outside its pulse.schedule_block}}
    %d1, %t2 = pulse.drive %d0, %x, %t : !d, !w, !t -> !d, !t
    pulse.yield %t2 : !t
  }
  return
}

// -----

// A coupling line from outside the block must come in as an operand too.
module attributes {pulse.coupling_lines} {
func.func @captured_coupling_line(%d0: !pulse.drive_line, %c0: !pulse.coupling_line) -> !pulse.drive_line {
  %d1 = pulse.schedule_block asap (%d0) : (!pulse.drive_line) -> (!pulse.drive_line) {
  ^bb0(%d: !pulse.drive_line):
    %n = arith.constant 20 : i64
    %a = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    // expected-error @+1 {{uses a line, tone, measurement or link from outside its pulse.schedule_block}}
    %c1 = pulse.drive_baseband %c0, %w : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    pulse.yield %d : !pulse.drive_line
  }
  return %d1 : !pulse.drive_line
}
}

// -----

// So must a probe: pulse.acquire anchors its window to the probe it names.
func.func @captured_probe(%q: !pulse.qudit) -> (!pulse.readout_line, !pulse.tone) {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %n = arith.constant 16 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %u2 = pulse.schedule_block asap (%u1) : (!pulse.tone) -> (!pulse.tone) {
  ^bb0(%ub: !pulse.tone):
    %off = arith.constant 4 : i64
    %m8 = arith.constant 8 : i64
    %wt = pulse.square %m8, %one, %z : i64, f64, f64 -> !pulse.waveform
    // expected-error @+1 {{uses a line, tone, measurement or link from outside its pulse.schedule_block}}
    %m = pulse.acquire %p, %off, %wt, levels(%z, %z, %z, %one, %z, %z) : i64 -> !pulse.measurement
    pulse.yield %ub : !pulse.tone
  }
  return %r1, %u2 : !pulse.readout_line, !pulse.tone
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @argument_types(%d0: !d) {
  // expected-error @+2 {{successor operand type #0 '!pulse.drive_line' should match successor input type #0 '!pulse.tone'}}
  // expected-note @+1 {{region branch point}}
  %d1 = pulse.schedule_block asap (%d0) : (!d) -> (!d) {
  ^bb0(%t: !t):
    pulse.yield %t : !t
  }
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @result_types(%d0: !d, %t0: !t) {
  // expected-error @+1 {{region branch point has 2 operands, but region successor needs 1 inputs}}
  %d1 = pulse.schedule_block alap (%d0, %t0) : (!d, !t) -> (!d) {
  ^bb0(%d: !d, %t: !t):
    // expected-note @+1 {{region branch point}}
    pulse.yield %d, %t : !d, !t
  }
  return
}

// -----

// Waveforms are not timed: they may be used from outside the block.
!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func @captured_waveform(%d0: !d, %t0: !t, %x: !w) {
  %d1, %t1 = pulse.schedule_block alap (%d0, %t0) : (!d, !t) -> (!d, !t) {
  ^bb0(%d: !d, %t: !t):
    %d2, %t2 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t
    pulse.yield %d2, %t2 : !d, !t
  }
  return
}

// -----

// A classical link is timed like a line, so it crosses the boundary only as
// an operand too.
func.func @captured_link(%l: !classical.link, %d: !pulse.drive_line) -> (!pulse.drive_line, !classical.link) {
  %d1, %l1 = pulse.schedule_block asap (%d) : (!pulse.drive_line) -> (!pulse.drive_line, !classical.link) {
  ^bb0(%d_in: !pulse.drive_line):
    // expected-error @+1 {{uses a line, tone, measurement or link from outside its pulse.schedule_block; pass it as an operand}}
    pulse.yield %d_in, %l : !pulse.drive_line, !classical.link
  }
  return %d1, %l1 : !pulse.drive_line, !classical.link
}

// -----

func.func @block_without_a_yield(%d: !pulse.drive_line) {
  // expected-error @+1 {{'pulse.schedule_block' op body must end in pulse.yield}}
  %d1 = pulse.schedule_block asap (%d) : (!pulse.drive_line) -> (!pulse.drive_line) {
  ^bb0(%d_in: !pulse.drive_line):
    llvm.unreachable
  }
  return
}
