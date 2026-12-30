// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Displace storage mode C0 with a resonant 32 ns square drive.

module @storage_displacement attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.param_names = ["drive_amplitude"],
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [4.000000e+09]
  >,
  pulse.qudit_count = 1 : i64
} {
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 3.500000e-01 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %c32_i64 = arith.constant 32 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0
        {frequency_hz = 4.000000e+09 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.square %c32_i64, %cst, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %1, %tone
        <{duration_cycles = 32 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    return
  }
}
