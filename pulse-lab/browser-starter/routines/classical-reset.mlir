// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The registered decode_bit handler inverts the measured bit. The recorded
// branch shows the call, its reply and the next pulse.
// A verification readout follows the conditional correction.
module @parity_classical attributes {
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
  pulse.quantum_system = #pulse.quantum_system<
    qudit_frequency_hz = [3884968867.2938495]
  >,
  pulse.qudit_count = 1 : i64
} {
  classical.callable @decode_bit
      {
        args = ["bits:1"],
        device = 0 : i64,
        dispatch_key = 3628230875 : i64,
        latency_max_ns = 1.200000e+02 : f64,
        latency_min_ns = 0.000000e+00 : f64,
        latency_nominal_ns = 1.200000e+02 : f64,
        mode = "bounded",
        results = ["bits:1"],
        submit = "eager"
      }
  func.func @main()
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c16_i64 = arith.constant 16 : i64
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
    %5 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %5, @decode_bit(%result)
        <{duration_cycles = 1 : i64, start_cycles = 680 : i64}>
        {
          classical.budget_cycles = 340 : i64,
          classical.device = 0 : i64,
          classical.eager,
          classical.slots = 64 : i64,
          classical.submit_cycles = 1 : i64
        }
        : (!pulse.measurement) -> (!classical.link, !classical.future)
    %6 = classical.wait %future, @decode_bit
        <{duration_cycles = 0 : i64, start_cycles = 1021 : i64}>
        {classical.device = 0 : i64}
        : i1
    %7:2 = scf.if %6 -> (!pulse.drive_line, !pulse.tone) {
      %10 = pulse.drag %c80_i64, %cst, %cst_2, %cst_1
          : i64, f64, f64, f64 -> !pulse.waveform
      %updated_line_11, %updated_tone_12 = pulse.drive %4#0, %10, %updated_tone
          <{duration_cycles = 80 : i64, start_cycles = 1021 : i64}>
          : !pulse.drive_line, !pulse.waveform, !pulse.tone
            -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line_11, %updated_tone_12
          : !pulse.drive_line, !pulse.tone
    } else {
      %10 = pulse.duration_from_int %c16_i64 : (i64) -> !pulse.duration
      %11 = pulse.wait %4#0, %10
          <{duration_cycles = 16 : i64, start_cycles = 1085 : i64}>
          : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      scf.yield %11, %updated_tone : !pulse.drive_line, !pulse.tone
    }
    %8:2 = pulse.sync %7#0, %4#1
        : !pulse.drive_line, !pulse.readout_line
          -> !pulse.drive_line, !pulse.readout_line
    %9 = pulse.gaussian_square %c600_i64, %cst_0, %cst_2, %c40_i64
        : i64, f64, f64, i64 -> !pulse.waveform
    %updated_line_8, %updated_tone_9, %result_10 = pulse.readout %8#1, %9,
        %updated_tone_7, iq
        <{duration_cycles = 600 : i64, start_cycles = 1101 : i64}>
        {pulse.readout_number = 1 : i64}
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
