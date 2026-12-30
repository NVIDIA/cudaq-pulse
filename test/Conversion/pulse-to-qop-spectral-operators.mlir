// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --split-input-file --pulse-to-qop %s | FileCheck %s

// A spectral carrier has adjacent elements 1 and 2. Both the rotating
// exchange and scalar T1 collapse must use them. A full-ladder pulse
// calibrated to 0.06 rad/ns on |1>-|2> divides its envelope by 2.
// The spectrum also supplies the entire static energy of |2>.
// An explicitly supplied collapse amplitude stays at 0.4.
module attributes {
  pulse.collapse_operators = array<f64: 0.0, 1.0, 1.0, 2.0, 0.4>,
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.coupling_pairs = array<i64: 0, 1>,
  pulse.coupling_strength_hz = array<f64: 5.0e6>,
  pulse.modes = array<i64: 0, 1>,
  pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.0e9, 5.1e9], level_counts = [3, 2], anharmonicity_hz = [-2.5e8, 0.0], t1_ns = [100.0, 0.0]>,
  pulse.qudit_spectra = array<f64: 0.0, 3.0, 0.0, 0.0, -2.0e8, 1.0, 2.0>
} {
  func.func @main() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q {frequency_hz = 4.8e9 : f64,
        transition = array<i64: 1, 2>, drive_scale_rad_per_ns = 0.06 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %cycles = arith.constant 40 : i64
    %amp = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %x = pulse.square %cycles, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d0, %x, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// CHECK-LABEL: module
// CHECK: arith.constant dense<{{.*}}[-2.000000e+08, 0.000000e+00]{{.*}}> : tensor<3x3x2xf64>
// CHECK: qop.callback_scalar @coupling_0_0
// CHECK-NEXT: %[[EXCHANGE:.*]] = arith.constant dense<{{.*}}[2.000000e+00, 0.000000e+00]{{.*}}> : tensor<3x3x2xf64>
// CHECK-NEXT: qop.matrix_leaf(%[[EXCHANGE]]) {dimensions = array<i64: 3>, targets = array<i64: 0>}
// CHECK-NOT: qop.const_scalar {imag = 0.000000e+00 : f64, real = -0.785398
// CHECK: qop.callback_scalar @drive_envelope_0_x {{.*}}array<f64: 0.000000e+00, 4.000000e+01, 3.000000e-02,
// CHECK: qop.make_sum
// CHECK-NEXT: %[[LOWERING:.*]] = arith.constant dense<{{.*}}[2.000000e+00, 0.000000e+00]{{.*}}> : tensor<3x3x2xf64>
// CHECK-NEXT: qop.matrix_leaf(%[[LOWERING]]) {dimensions = array<i64: 3>, targets = array<i64: 0>}
// CHECK-NEXT: qop.const_scalar {imag = 0.000000e+00 : f64, real = 1.000000e-01 : f64}
// CHECK: %[[STATED:.*]] = arith.constant dense<{{.*}}[4.000000e-01, 0.000000e+00]{{.*}}> : tensor<3x3x2xf64>
// CHECK-NEXT: qop.matrix_leaf(%[[STATED]]) {dimensions = array<i64: 3>, targets = array<i64: 0>}
// CHECK-NEXT: qop.const_scalar {imag = 0.000000e+00 : f64, real = 1.000000e+00 : f64}

// -----

// A line that drives its calibrated transition alone uses a unit transition
// factor, so its Rabi rate comes entirely from the 0.06 rad/ns calibration.
module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.0e9], level_counts = [3]>,
  pulse.qudit_spectra = array<f64: 0.0, 3.0, 0.0, 0.0, -2.0e8, 1.0, 2.0>
} {
  func.func @main() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q {frequency_hz = 4.8e9 : f64,
        transition = array<i64: 1, 2>, drive_scale_rad_per_ns = 0.06 : f64,
        drives_one_transition}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %cycles = arith.constant 40 : i64
    %amp = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %x = pulse.square %cycles, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d0, %x, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// CHECK-LABEL: module
// CHECK: qop.callback_scalar @drive_envelope_0_x {{.*}}array<f64: 0.000000e+00, 4.000000e+01, 6.000000e-02,
// CHECK-NEXT: %[[ISOLATED:.*]] = arith.constant dense<{{.*}}[1.000000e+00, 0.000000e+00]{{.*}}> : tensor<3x3x2xf64>
// CHECK-NEXT: qop.matrix_leaf(%[[ISOLATED]]) {dimensions = array<i64: 3>, targets = array<i64: 0>}
