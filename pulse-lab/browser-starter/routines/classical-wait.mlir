// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sweep the returned delay. The entry already allocates its physical carrier.
// The classical reply sets the wait length and selects whether to
// apply a drive afterward.
module @parity_classical_numeric attributes {
  classical.links = {
    "0" = {
      bytes_per_ns = 0.000000e+00 : f64,
      feedback_ns = 5.000000e+01 : f64,
      fixed_ns = 0.000000e+00 : f64,
      slot_bytes = 1024 : i64,
      slots = 64 : i64
    }
  },
  pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
  pulse.param_names = ["delay_command"],
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [3884968867.2938495]
  >,
  pulse.qudit_count = 1 : i64
} {
  classical.callable @provide_delay
      {
        args = ["f64"],
        device = 0 : i64,
        dispatch_key = 1399124986 : i64,
        latency_max_ns = 1.200000e+02 : f64,
        latency_min_ns = 8.000000e+00 : f64,
        latency_nominal_ns = 1.200000e+02 : f64,
        mode = "bounded",
        results = ["f64"],
        submit = "eager"
      }
  func.func @main(%arg0: f64) {
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0
        {frequency_hz = 3884968867.2938495 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %1, @provide_delay(%arg0)
        : (f64) -> (!classical.link, !classical.future)
    %2 = classical.wait %future, @provide_delay : f64
    %cst = arith.constant 2.000000e+00 : f64
    %3 = arith.mulf %2, %cst : f64
    %cst_0 = arith.constant 5.000000e-01 : f64
    %4 = arith.addf %3, %cst_0 : f64
    %5 = arith.fptosi %4 : f64 to i64
    %6 = pulse.duration_from_int %5 : (i64) -> !pulse.duration
    %7 = pulse.wait %line, %6
        {
          classical.variable,
          pulse.break_site = 0 : i64,
          pulse.max_cycles = 128 : i64,
          pulse.min_cycles = 8 : i64,
          pulse.variable_wait
        }
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %cst_1 = arith.constant 8.000000e+00 : f64
    %8 = arith.cmpf oge, %2, %cst_1 : f64
    %9:2 = scf.if %8 -> (!pulse.drive_line, !pulse.tone) {
      %c64_i64 = arith.constant 64 : i64
      %cst_2 = arith.constant 1.200000e-01 : f64
      %cst_3 = arith.constant 0.000000e+00 : f64
      %10 = pulse.square %c64_i64, %cst_2, %cst_3
          : i64, f64, f64 -> !pulse.waveform
      %updated_line, %updated_tone = pulse.drive %7, %10, %tone
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
            -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line, %updated_tone : !pulse.drive_line, !pulse.tone
    } else {
      %c32_i64 = arith.constant 32 : i64
      %10 = pulse.duration_from_int %c32_i64 : (i64) -> !pulse.duration
      %11 = pulse.wait %7, %10
          : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      scf.yield %11, %tone : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
