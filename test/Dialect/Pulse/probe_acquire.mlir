// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s | cudaq-pulse-opt | FileCheck %s

// A probe on a readout line, and two windows anchored to it: one inside the
// probe, one after it, each with its weights and a two-level discriminator.

// CHECK-LABEL: func.func @two_windows
// CHECK: %{{.*}}, %{{.*}}, %[[P:.*]] = pulse.probe %{{.*}}, %{{.*}}, %{{.*}} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
// CHECK: pulse.acquire %[[P]], %{{.*}}, %{{.*}}, levels(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : i64 -> !pulse.measurement
// CHECK: pulse.acquire %[[P]], %{{.*}}, %{{.*}}, levels(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : i64 -> !pulse.measurement
func.func @two_windows(%q: !pulse.qudit, %t: f64) -> (!pulse.measurement, !pulse.measurement) {
  %r, %u = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %n = arith.constant 16 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %one = arith.constant 1.0 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
  %r1, %u1, %p = pulse.probe %r, %w, %u : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
  %c4 = arith.constant 4 : i64
  %c20 = arith.constant 20 : i64
  %m8 = arith.constant 8 : i64
  %wt = pulse.square %m8, %one, %z : i64, f64, f64 -> !pulse.waveform
  %m1 = pulse.acquire %p, %c4, %wt, levels(%z, %z, %t, %one, %z, %z) : i64 -> !pulse.measurement
  %m2 = pulse.acquire %p, %c20, %wt, levels(%z, %z, %t, %one, %z, %z, %one, %one, %z) : i64 -> !pulse.measurement
  return %m1, %m2 : !pulse.measurement, !pulse.measurement
}

// CHECK-LABEL: func.func @drag_of_a_cosine
// CHECK: %[[C:.*]] = pulse.cosine
// CHECK: %[[D:.*]] = pulse.derivative %[[C]] : !pulse.waveform
// CHECK: %[[I:.*]] = complex.create %{{.*}}, %{{.*}} : complex<f64>
// CHECK: pulse.scale %[[D]], %[[I]] : !pulse.waveform, complex<f64> -> !pulse.waveform
func.func @drag_of_a_cosine(%beta: f64) -> !pulse.waveform {
  %n = arith.constant 32 : i64
  %a = arith.constant 0.2 : f64
  %z = arith.constant 0.0 : f64
  %c = pulse.cosine %n, %a : i64, f64 -> !pulse.waveform
  %d = pulse.derivative %c : !pulse.waveform
  %ib = complex.create %z, %beta : complex<f64>
  %q = pulse.scale %d, %ib : !pulse.waveform, complex<f64> -> !pulse.waveform
  %w = pulse.add %c, %q : !pulse.waveform
  return %w : !pulse.waveform
}
