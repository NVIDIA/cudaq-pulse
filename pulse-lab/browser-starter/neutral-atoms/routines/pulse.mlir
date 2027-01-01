// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The initial 250 ns optical drive uses zero detuning and a fixed
// amplitude. Scheduled times are in 1 ns cycles.

module @rydberg_rabi attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.param_names = ["amplitude", "detuning_hz"],
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [0.000000e+00]
  >,
  pulse.qudit_count = 1 : i64
} {
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %c250_i64 = arith.constant 250 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0
        {frequency_hz = 0.000000e+00 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.shift_frequency %tone, %cst_0
        <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    %2 = pulse.square %c250_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %2, %1
        <{duration_cycles = 250 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    return
  }
}
