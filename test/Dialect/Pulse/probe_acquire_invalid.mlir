// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

// A window is anchored to a pulse.probe of its own function.
func.func @probe_from_an_argument(%p: !pulse.probe, %w: !pulse.waveform, %t: f64) -> !pulse.measurement {
  %c4 = arith.constant 4 : i64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  // expected-error @+1 {{'pulse.acquire' op takes the !pulse.probe of a pulse.probe in its own function}}
  %m = pulse.acquire %p, %c4, %w, levels(%z, %z, %t, %one, %z, %z) : i64 -> !pulse.measurement
  return %m : !pulse.measurement
}

// -----

// Three numbers per level, and two levels at least.
func.func @one_level(%q: !pulse.qudit, %w: !pulse.waveform, %t: f64) -> !pulse.measurement {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %c4 = arith.constant 4 : i64
  %z = arith.constant 0.0 : f64
  // expected-error @+1 {{'pulse.acquire' op takes three numbers (a, b, c) per level and at least two levels, got 4 numbers}}
  %m = pulse.acquire %p, %c4, %w, levels(%z, %z, %t, %z) : i64 -> !pulse.measurement
  return %m : !pulse.measurement
}

// -----

// The derivative of samples is not exact.
func.func @derivative_of_samples() -> !pulse.waveform {
  %s = pulse.custom_samples [0.0, 1.0] : !pulse.waveform
  // expected-error @+1 {{'pulse.derivative' op takes an analytic waveform (square, gaussian, gaussian_square, cosine, tanh_ramp, and their sums, differences, multiples and negations); its waveform is made with 'pulse.custom_samples'}}
  %d = pulse.derivative %s : !pulse.waveform
  return %d : !pulse.waveform
}

// -----

func.func @derivative_of_a_product(%a: !pulse.waveform, %b: !pulse.waveform) -> !pulse.waveform {
  %p = pulse.mul %a, %b : !pulse.waveform
  // expected-error @+1 {{its waveform is made with 'pulse.mul'}}
  %d = pulse.derivative %p : !pulse.waveform
  return %d : !pulse.waveform
}

// -----

// A window's start and end are counted exactly from its probe's: an offset
// of more than 2**53 cycles either way is refused as written, as a duration
// of more is.
func.func @offset_past_the_last_cycle(%q: !pulse.qudit, %w: !pulse.waveform, %t: f64) -> !pulse.measurement {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %off = arith.constant 9223372036854775803 : i64
  %c8 = arith.constant 8 : i64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %wt = pulse.square %c8, %one, %z : i64, f64, f64 -> !pulse.waveform
  // expected-error @+1 {{'pulse.acquire' op offset 9223372036854775803 cycles is more than 2**53 cycles from its probe; an offset, as a duration, is at most 2**53 cycles}}
  %m = pulse.acquire %p, %off, %wt, levels(%z, %z, %t, %one, %z, %z) : i64 -> !pulse.measurement
  return %m : !pulse.measurement
}

// -----

func.func @offset_of_the_least_i64(%q: !pulse.qudit, %w: !pulse.waveform, %t: f64) -> !pulse.measurement {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %off = arith.constant -9223372036854775808 : i64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  // expected-error @+1 {{'pulse.acquire' op offset -9223372036854775808 cycles is more than 2**53 cycles from its probe; an offset, as a duration, is at most 2**53 cycles}}
  %m = pulse.acquire %p, %off, %w, levels(%z, %z, %t, %one, %z, %z) : i64 -> !pulse.measurement
  return %m : !pulse.measurement
}

// -----

// Weights whose end past the offset does not fit in an i64.
func.func @window_past_the_last_cycle(%q: !pulse.qudit, %w: !pulse.waveform, %t: f64) -> !pulse.measurement {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %off = arith.constant 9007199254740992 : i64
  %long = arith.constant 9223372036854775800 : i64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %wt = pulse.square %long, %one, %z : i64, f64, f64 -> !pulse.waveform
  // expected-error @+1 {{'pulse.acquire' op offset 9007199254740992 cycles puts the window outside the cycles an i64 counts}}
  %m = pulse.acquire %p, %off, %wt, levels(%z, %z, %t, %one, %z, %z) : i64 -> !pulse.measurement
  return %m : !pulse.measurement
}
