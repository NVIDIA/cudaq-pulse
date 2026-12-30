// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Ideal storage oscillator. Compare Number and Parity in the vacuum, after a
// resonant displacement, and after an equal displacement with opposite phase.
// Inspect the expectation checkpoints in Run.
module @oscillator_observations attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [4.000000e+09]
  >,
  pulse.qudit_count = 1 : i64
} {
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 3.1415926535897931 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_1 = arith.constant 9.9471839432434594e-02 : f64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0
        {frequency_hz = 4.000000e+09 : f64}
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = simulation.expectation %line
        <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        {number = 0 : i64, operator_name = "vacuum_number__0"}
        : !pulse.drive_line -> !pulse.drive_line
    %2 = simulation.expectation %1
        <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        {number = 1 : i64, operator_name = "vacuum_parity__1"}
        : !pulse.drive_line -> !pulse.drive_line
    %3 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2, %3, %tone
        <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    %4 = simulation.expectation %updated_line
        <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 2 : i64, operator_name = "driven_number__2"}
        : !pulse.drive_line -> !pulse.drive_line
    %5 = simulation.expectation %4
        <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 3 : i64, operator_name = "driven_parity__3"}
        : !pulse.drive_line -> !pulse.drive_line
    %6 = pulse.set_phase %updated_tone, %cst
        <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    %7 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line_2, %updated_tone_3 = pulse.drive %5, %7, %6
        <{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone
          -> !pulse.drive_line, !pulse.tone
    %8 = simulation.expectation %updated_line_2
        <{duration_cycles = 0 : i64, start_cycles = 80 : i64}>
        {number = 4 : i64, operator_name = "restored_number__4"}
        : !pulse.drive_line -> !pulse.drive_line
    %9 = simulation.expectation %8
        <{duration_cycles = 0 : i64, start_cycles = 80 : i64}>
        {number = 5 : i64, operator_name = "restored_parity__5"}
        : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
