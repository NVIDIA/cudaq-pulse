// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py):
// a kept loop of kept loops after an answer taken when it comes, on two
// controllers.
module @rounds attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 0.000000e+00 : f64, fixed_ns = 1.000000e+01 : f64, slot_bytes = 1024 : i64, slots = 4 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1]>, #pulse.line<drive, qudits = [2], controller = 1>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1]>, #pulse.line<readout, qudits = [2], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<peer_latency_cycles = 50>, #pulse.controller<peer_latency_cycles = 8>]>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09, 5.200000e+09, 5.300000e+09]>, pulse.qudit_count = 4 : i64} {
  classical.callable @when_it_comes {args = ["bits:1"], device = 0 : i64, dispatch_key = 445387633 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "blocking", results = ["bits:1"], submit = "eager"}
  func.func @main() {
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_readout_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %line_0, %tone_1 = pulse.get_readout_line %1 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_4, %tone_5 = pulse.get_drive_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_6, %tone_7 = pulse.get_drive_line %1 {frequency_hz = 5.200000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %line_8, %tone_9 = pulse.get_drive_line %3 {frequency_hz = 5.300000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c16_i64 = arith.constant 16 : i64
    %cst = arith.constant 5.000000e-02 : f64
    %cst_10 = arith.constant 0.000000e+00 : f64
    %4 = pulse.square %c16_i64, %cst, %cst_10 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line, %4, %tone, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %5 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %5, @when_it_comes(%result) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %6 = classical.wait %future, @when_it_comes : i1
    %7:4 = scf.if %6 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %8:4 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %line_4, %arg2 = %tone_5, %arg3 = %line_6, %arg4 = %tone_7) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %c12_i64 = arith.constant 12 : i64
        %cst_11 = arith.constant 2.000000e-01 : f64
        %cst_12 = arith.constant 0.000000e+00 : f64
        %9 = pulse.square %c12_i64, %cst_11, %cst_12 : i64, f64, f64 -> !pulse.waveform
        %updated_line_13, %updated_tone_14 = pulse.drive %arg3, %9, %arg4 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %c0_15 = arith.constant 0 : index
        %c3 = arith.constant 3 : index
        %c1_16 = arith.constant 1 : index
        %10:2 = scf.for %arg5 = %c0_15 to %c3 step %c1_16 iter_args(%arg6 = %arg1, %arg7 = %arg2) -> (!pulse.drive_line, !pulse.tone) {
          %c20_i64 = arith.constant 20 : i64
          %cst_22 = arith.constant 1.500000e-01 : f64
          %cst_23 = arith.constant 0.000000e+00 : f64
          %12 = pulse.square %c20_i64, %cst_22, %cst_23 : i64, f64, f64 -> !pulse.waveform
          %updated_line_24, %updated_tone_25 = pulse.drive %arg6, %12, %arg7 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_24, %updated_tone_25 : !pulse.drive_line, !pulse.tone
        }
        %c12_i64_17 = arith.constant 12 : i64
        %cst_18 = arith.constant 2.000000e-01 : f64
        %cst_19 = arith.constant 0.000000e+00 : f64
        %11 = pulse.square %c12_i64_17, %cst_18, %cst_19 : i64, f64, f64 -> !pulse.waveform
        %updated_line_20, %updated_tone_21 = pulse.drive %10#0, %11, %10#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_20, %updated_tone_21, %updated_line_13, %updated_tone_14 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %8#0, %8#1, %8#2, %8#3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %line_4, %tone_5, %line_6, %tone_7 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}
