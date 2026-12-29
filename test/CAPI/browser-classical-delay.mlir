// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

module @parity_classical_numeric attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 5.000000e+01 : f64, fixed_ns = 0.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["delay_command"], pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [3884968867.2938495]>, pulse.qudit_count = 1 : i64} {
  classical.callable @provide_delay {args = ["f64"], device = 0 : i64, dispatch_key = 1399124986 : i64, latency_max_ns = 1.200000e+02 : f64, latency_min_ns = 8.000000e+00 : f64, latency_nominal_ns = 1.200000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c32_i64 = arith.constant 32 : i64
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 1.200000e-01 : f64
    %c64_i64 = arith.constant 64 : i64
    %cst_1 = arith.constant 8.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-01 : f64
    %cst_3 = arith.constant 2.000000e+00 : f64
    %cst_4 = arith.constant 4.000000e+00 : f64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 3884968867.2938495 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %1, @provide_delay(%cst_4) <{duration_cycles = 1 : i64, start_cycles = 0 : i64}> {classical.budget_cycles = 340 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 1 : i64} : (f64) -> (!classical.link, !classical.future)
    %2 = classical.wait %future, @provide_delay <{duration_cycles = 0 : i64, start_cycles = 341 : i64}> {classical.device = 0 : i64} : f64
    %3 = arith.mulf %2, %cst_3 : f64
    %4 = arith.addf %3, %cst_2 : f64
    %5 = arith.fptosi %4 : f64 to i64
    %6 = pulse.duration_from_int %5 : (i64) -> !pulse.duration
    %7 = pulse.wait %line, %6 <{duration_cycles = 8 : i64, start_cycles = 341 : i64}> {classical.variable, pulse.break_site = 0 : i64, pulse.max_cycles = 128 : i64, pulse.min_cycles = 8 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %8 = arith.cmpf oge, %2, %cst_1 : f64
    scf.if %8 {
      %9 = pulse.square %c64_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
      %updated_line, %updated_tone = pulse.drive %7, %9, %tone <{duration_cycles = 64 : i64, start_cycles = 349 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    } else {
      %9 = pulse.duration_from_int %c32_i64 : (i64) -> !pulse.duration
      %10 = pulse.wait %7, %9 <{duration_cycles = 32 : i64, start_cycles = 381 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    }
    return
  }
}
