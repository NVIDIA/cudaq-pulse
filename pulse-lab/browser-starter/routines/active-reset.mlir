// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Read out the prepared transmon, correct on a 1, then read out again
// to inspect the result of the reset.

module @active_reset attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [3884968867.2938495]
  >,
  pulse.qudit_count = 1 : i64
} {
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.13130586525163929 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+00 : f64
    %c600_i64 = arith.constant 600 : i64
    %cst_1 = arith.constant 1.0277299890703711 : f64
    %cst_2 = arith.constant 2.000000e+01 : f64
    %cst_3 = arith.constant 0.065652932625819643 : f64
    %c80_i64 = arith.constant 80 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0
        {frequency_hz = 3884968867.2938495 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %0
        {frequency_hz = 6.769000e+09 : f64}
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.drag %c80_i64, %cst_3, %cst_2, %cst_1
        : i64, f64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %1, %tone
        <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    %2:2 = pulse.sync %updated_line, %line_4
        : !pulse.drive_line, !pulse.readout_line
          -> !pulse.drive_line, !pulse.readout_line
    %3 = pulse.gaussian_square %c600_i64, %cst_0, %cst_2, %c40_i64
        : i64, f64, f64, i64 -> !pulse.waveform
    %updated_line_6, %updated_tone_7, %result = pulse.readout %2#1, %3, %tone_5,
        iq
        <{duration_cycles = 600 : i64, start_cycles = 80 : i64}>
        {pulse.readout_number = 0 : i64}
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %4:2 = pulse.sync %2#0, %updated_line_6
        : !pulse.drive_line, !pulse.readout_line
          -> !pulse.drive_line, !pulse.readout_line
    %5 = pulse.is_set %result : !pulse.measurement -> i1
    %6:2 = scf.if %5 -> (!pulse.drive_line, !pulse.tone) {
      %9 = pulse.drag %c80_i64, %cst, %cst_2, %cst_1
          : i64, f64, f64, f64 -> !pulse.waveform
      %updated_line_11, %updated_tone_12 = pulse.drive %4#0, %9, %updated_tone
          <{duration_cycles = 80 : i64, start_cycles = 680 : i64}>
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
            -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line_11, %updated_tone_12
          : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %4#0, %updated_tone : !pulse.drive_line, !pulse.tone
    }
    %7:2 = pulse.sync %6#0, %4#1
        : !pulse.drive_line, !pulse.readout_line
          -> !pulse.drive_line, !pulse.readout_line
    %8 = pulse.gaussian_square %c600_i64, %cst_0, %cst_2, %c40_i64
        : i64, f64, f64, i64 -> !pulse.waveform
    %updated_line_8, %updated_tone_9, %result_10 = pulse.readout %7#1, %8,
        %updated_tone_7, iq
        <{duration_cycles = 600 : i64, start_cycles = 760 : i64}>
        {pulse.readout_number = 1 : i64}
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
