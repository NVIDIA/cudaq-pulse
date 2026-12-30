// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A resonant square drive on one transmon, timed at 0.5 ns per cycle.

module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
  pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.0e+9]>,
  pulse.qudit_count = 1 : i64
} {
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %q {frequency_hz = 5.0e+9 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %duration = arith.constant 40 : i64
    %amplitude = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %waveform = pulse.square %duration, %amplitude, %zero
      : i64, f64, f64 -> !pulse.waveform
    %end, %finish = pulse.drive %line, %waveform, %tone
      <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line,
          !pulse.tone
    return
  }
}
