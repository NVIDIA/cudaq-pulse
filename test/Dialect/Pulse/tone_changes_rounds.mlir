// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-frame-changes --split-input-file %s | FileCheck %s

// A loop kept rolled makes each tone change where its rounds written out
// make it. Each module is a scheduled kernel with its loop kept; the kernel
// is quoted above it.

// A change before a conditional drive follows the drive of the round before: the
// first round, where the tone is free at the start, is written out before the
// loop, which runs from 1 with the change one period after the round before.

// CHECK-LABEL: module @before_a_conditional_drive
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 240 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         shift_frequency(db.tone, 1e6)
//         if m:
//             drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @before_a_conditional_drive attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:5 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %0, %arg4 = %line_3, %arg5 = %tone_4) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %4 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_5, %updated_tone_6, %result = pulse.readout %arg4, %4, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %5 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %6 = pulse.is_set %result : !pulse.measurement -> i1
      %7:2 = scf.if %6 -> (!pulse.drive_line, !pulse.tone) {
        %8 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_7, %updated_tone_8 = pulse.drive %arg1, %8, %5 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_7, %updated_tone_8 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %5 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %7#0, %7#1, %result, %updated_line_5, %updated_tone_6 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The same with a shift of phase, in a loop that changes its tones by
// shift_phase alone: the loop stays one loop, the change at the drive.

// CHECK-LABEL: module @a_phase_shift_before_a_conditional_drive
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     shift_frequency(db.tone, 1e6)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         shift_phase(db.tone, 0.25)
//         if m:
//             drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @a_phase_shift_before_a_conditional_drive attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 2.500000e-01 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %cst_3 = arith.constant 1.000000e+06 : f64
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.shift_frequency %tone, %cst_3 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
    %3:5 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %2, %arg3 = %0, %arg4 = %line_4, %arg5 = %tone_5) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %5 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_6, %updated_tone_7, %result = pulse.readout %arg4, %5, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %6 = pulse.shift_phase %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7 = pulse.is_set %result : !pulse.measurement -> i1
      %8:2 = scf.if %7 -> (!pulse.drive_line, !pulse.tone) {
        %9 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_8, %updated_tone_9 = pulse.drive %arg1, %9, %6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_8, %updated_tone_9 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %6 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %8#0, %8#1, %result, %updated_line_6, %updated_tone_7 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %4 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %3#0, %4, %3#1 <{duration_cycles = 40 : i64, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The same with a set_phase on a tone retuned before the loop: where the phase is
// set decides the phase of the next drive, so the first round is written out.

// CHECK-LABEL: module @a_phase_set_before_a_conditional_drive
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.set_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.set_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 240 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     shift_frequency(db.tone, 1e6)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         set_phase(db.tone, 0.4)
//         if m:
//             drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @a_phase_set_before_a_conditional_drive attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 4.000000e-01 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %cst_3 = arith.constant 1.000000e+06 : f64
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.shift_frequency %tone, %cst_3 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
    %3:5 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %2, %arg3 = %0, %arg4 = %line_4, %arg5 = %tone_5) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %5 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_6, %updated_tone_7, %result = pulse.readout %arg4, %5, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %6 = pulse.set_phase %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7 = pulse.is_set %result : !pulse.measurement -> i1
      %8:2 = scf.if %7 -> (!pulse.drive_line, !pulse.tone) {
        %9 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_8, %updated_tone_9 = pulse.drive %arg1, %9, %6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_8, %updated_tone_9 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %6 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %8#0, %8#1, %result, %updated_line_6, %updated_tone_7 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %4 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %3#0, %4, %3#1 <{duration_cycles = 40 : i64, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A loop of one round is its first round: the change where the tone is free.

// CHECK-LABEL: module @one_round
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c1{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         shift_frequency(db.tone, 1e6)
//         if m:
//             drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @one_round attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:5 = scf.for %arg0 = %c0 to %c1 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %0, %arg4 = %line_3, %arg5 = %tone_4) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %4 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_5, %updated_tone_6, %result = pulse.readout %arg4, %4, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %5 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %6 = pulse.is_set %result : !pulse.measurement -> i1
      %7:2 = scf.if %6 -> (!pulse.drive_line, !pulse.tone) {
        %8 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_7, %updated_tone_8 = pulse.drive %arg1, %8, %5 <{duration_cycles = 40 : i64, period_cycles = array<i64: 0>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_7, %updated_tone_8 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %5 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %7#0, %7#1, %result, %updated_line_5, %updated_tone_6 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 240 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// Two rounds are one pattern whatever the step from the first to the second:
// the change at 0, then 240.

// CHECK-LABEL: module @two_rounds
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 240>, start_cycles = 0 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         shift_frequency(db.tone, 1e6)
//         if m:
//             drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @two_rounds attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:5 = scf.for %arg0 = %c0 to %c2 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %0, %arg4 = %line_3, %arg5 = %tone_4) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %4 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_5, %updated_tone_6, %result = pulse.readout %arg4, %4, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %5 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %6 = pulse.is_set %result : !pulse.measurement -> i1
      %7:2 = scf.if %6 -> (!pulse.drive_line, !pulse.tone) {
        %8 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_7, %updated_tone_8 = pulse.drive %arg1, %8, %5 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_7, %updated_tone_8 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %5 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %7#0, %7#1, %result, %updated_line_5, %updated_tone_6 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 440 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A loop that is left at run time is not written out, although its first
// round differs (the tone is free at 40 before the loop, and 240 cycles
// after the round before from then on): its changes are placed as one
// pattern, at the readout of each round.

// CHECK-LABEL: module @left_at_run_time
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 240>, start_cycles = 200 : i64}>
// def k(a, b):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     drive(db, square(40, 0.2))
//     for _ in range(3):
//         shift_frequency(db.tone, 1e6)
//         m = readout(rb, square(200, 0.05))
//         sync(db, rb)
//         if not m:
//             break
//         drive(db, square(40, 0.2))
//         sync(db, rb)
//     drive(db, square(40, 0.2))
module @left_at_run_time attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %true = arith.constant true
    %false = arith.constant false
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.square %c40_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %2, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %3:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %updated_line, %arg2 = %updated_tone, %arg3 = %0, %arg4 = %line_3, %arg5 = %tone_4, %arg6 = %false) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1) {
      %5:6 = scf.if %arg6 -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1) {
        scf.yield %arg1, %arg2, %arg3, %arg4, %arg5, %true : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1
      } else {
        %6 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 240>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
        %7 = pulse.square %c200_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_7, %updated_tone_8, %result = pulse.readout %arg4, %7, %arg5, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 240>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %8:2 = pulse.sync %arg1, %updated_line_7 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
        %9 = pulse.is_set %result : !pulse.measurement -> i1
        %10:6 = scf.if %9 -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1) {
          %11 = pulse.square %c40_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
          %updated_line_9, %updated_tone_10 = pulse.drive %8#0, %11, %6 <{duration_cycles = 40 : i64, period_cycles = array<i64: 240>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          %12:2 = pulse.sync %updated_line_9, %8#1 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
          scf.yield %12#0, %updated_tone_10, %result, %12#1, %updated_tone_8, %false : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1
        } else {
          scf.yield %8#0, %6, %result, %8#1, %updated_tone_8, %true : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1
        }
        scf.yield %10#0, %10#1, %10#2, %10#3, %10#4, %10#5 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1
      }
      scf.yield %5#0, %5#1, %5#2, %5#3, %5#4, %5#5 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, i1
    } {pulse.run_out}
    %4 = pulse.square %c40_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line_5, %updated_tone_6 = pulse.drive %3#0, %4, %3#1 <{duration_cycles = 40 : i64, start_cycles = 720 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// Every loop of a function has its first round written out, however many
// there are.

// CHECK-LABEL: module @five_loops
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 200 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 440 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 840 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 1080 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 1480 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 1720 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 2120 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 2360 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 2760 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 3000 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     m = readout(rb, square(200, 0.05))
//     sync(db, rb)
//     for _ in range(n):
//         wait(rb, 200)
//         shift_frequency(db.tone, 1000000.0)
//         sync(db, rb)
//         if m:
//             drive(db, square(40, 0.2))
//     sync(db, rb)
//     for _ in range(n):
//         wait(rb, 200)
//         shift_frequency(db.tone, 2000000.0)
//         sync(db, rb)
//         if m:
//             drive(db, square(40, 0.19))
//     sync(db, rb)
//     for _ in range(n):
//         wait(rb, 200)
//         shift_frequency(db.tone, 3000000.0)
//         sync(db, rb)
//         if m:
//             drive(db, square(40, 0.18000000000000002))
//     sync(db, rb)
//     for _ in range(n):
//         wait(rb, 200)
//         shift_frequency(db.tone, 4000000.0)
//         sync(db, rb)
//         if m:
//             drive(db, square(40, 0.17))
//     sync(db, rb)
//     for _ in range(n):
//         wait(rb, 200)
//         shift_frequency(db.tone, 5000000.0)
//         sync(db, rb)
//         if m:
//             drive(db, square(40, 0.16))
//     sync(db, rb)
//     drive(db, square(40, 0.2))
module @five_loops attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 1.600000e-01 : f64
    %cst_0 = arith.constant 5.000000e+06 : f64
    %cst_1 = arith.constant 1.700000e-01 : f64
    %cst_2 = arith.constant 4.000000e+06 : f64
    %cst_3 = arith.constant 0.18000000000000002 : f64
    %cst_4 = arith.constant 3.000000e+06 : f64
    %cst_5 = arith.constant 1.900000e-01 : f64
    %cst_6 = arith.constant 2.000000e+06 : f64
    %cst_7 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_8 = arith.constant 1.000000e+06 : f64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %cst_9 = arith.constant 0.000000e+00 : f64
    %cst_10 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %0 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_11, %tone_12 = pulse.get_readout_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.square %c200_i64, %cst_10, %cst_9 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_11, %1, %tone_12, iq <{duration_cycles = 200 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %2:2 = pulse.sync %line, %updated_line : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %3:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %2#0, %arg2 = %tone, %arg3 = %2#1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %14 = pulse.duration_from_int %c200_i64 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg3, %14 <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      %16 = pulse.shift_frequency %arg2, %cst_8 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 400 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %17:2 = pulse.sync %arg1, %15 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %18 = pulse.is_set %result : !pulse.measurement -> i1
      %19:2 = scf.if %18 -> (!pulse.drive_line, !pulse.tone) {
        %20 = pulse.square %c40_i64, %cst_7, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_15, %updated_tone_16 = pulse.drive %17#0, %20, %16 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 400 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %17#0, %16 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %19#0, %19#1, %17#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %4:2 = pulse.sync %3#0, %3#2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %5:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %4#0, %arg2 = %3#1, %arg3 = %4#1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %14 = pulse.duration_from_int %c200_i64 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg3, %14 <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 840 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      %16 = pulse.shift_frequency %arg2, %cst_6 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 1040 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %17:2 = pulse.sync %arg1, %15 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %18 = pulse.is_set %result : !pulse.measurement -> i1
      %19:2 = scf.if %18 -> (!pulse.drive_line, !pulse.tone) {
        %20 = pulse.square %c40_i64, %cst_5, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_15, %updated_tone_16 = pulse.drive %17#0, %20, %16 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 1040 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %17#0, %16 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %19#0, %19#1, %17#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %6:2 = pulse.sync %5#0, %5#2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %7:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %6#0, %arg2 = %5#1, %arg3 = %6#1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %14 = pulse.duration_from_int %c200_i64 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg3, %14 <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 1480 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      %16 = pulse.shift_frequency %arg2, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 1680 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %17:2 = pulse.sync %arg1, %15 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %18 = pulse.is_set %result : !pulse.measurement -> i1
      %19:2 = scf.if %18 -> (!pulse.drive_line, !pulse.tone) {
        %20 = pulse.square %c40_i64, %cst_3, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_15, %updated_tone_16 = pulse.drive %17#0, %20, %16 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 1680 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %17#0, %16 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %19#0, %19#1, %17#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %8:2 = pulse.sync %7#0, %7#2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %9:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %8#0, %arg2 = %7#1, %arg3 = %8#1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %14 = pulse.duration_from_int %c200_i64 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg3, %14 <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 2120 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      %16 = pulse.shift_frequency %arg2, %cst_2 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 2320 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %17:2 = pulse.sync %arg1, %15 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %18 = pulse.is_set %result : !pulse.measurement -> i1
      %19:2 = scf.if %18 -> (!pulse.drive_line, !pulse.tone) {
        %20 = pulse.square %c40_i64, %cst_1, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_15, %updated_tone_16 = pulse.drive %17#0, %20, %16 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 2320 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %17#0, %16 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %19#0, %19#1, %17#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %10:2 = pulse.sync %9#0, %9#2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %11:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %10#0, %arg2 = %9#1, %arg3 = %10#1) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %14 = pulse.duration_from_int %c200_i64 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg3, %14 <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 2760 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      %16 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 2960 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %17:2 = pulse.sync %arg1, %15 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      %18 = pulse.is_set %result : !pulse.measurement -> i1
      %19:2 = scf.if %18 -> (!pulse.drive_line, !pulse.tone) {
        %20 = pulse.square %c40_i64, %cst, %cst_9 : i64, f64, f64 -> !pulse.waveform
        %updated_line_15, %updated_tone_16 = pulse.drive %17#0, %20, %16 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 2960 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_15, %updated_tone_16 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %17#0, %16 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %19#0, %19#1, %17#1 : !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %12:2 = pulse.sync %11#0, %11#2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    %13 = pulse.square %c40_i64, %cst_7, %cst_9 : i64, f64, f64 -> !pulse.waveform
    %updated_line_13, %updated_tone_14 = pulse.drive %12#0, %13, %11#1 <{duration_cycles = 40 : i64, start_cycles = 3400 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A round starts in the segment the round before ended in: the change is no
// earlier than the wait of the round before, with the period of its own line.

// CHECK-LABEL: module @before_a_wait_for_an_answer
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c4{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 864>, start_cycles = 0 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         shift_frequency(db.tone, 1e6)
//         wait(da, 100)
//         m = readout(rb, square(400, 0.05))
//         t = gap.submit([m]).result()
//         wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
//         sync(db, rb)
//     drive(db, square(40, 0.2))
module @before_a_wait_for_an_answer attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 8.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  classical.callable @gap__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = 2084198372 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 5.000000e-01 : f64
    %cst_1 = arith.constant 2.000000e+00 : f64
    %cst_2 = arith.constant 0.000000e+00 : f64
    %cst_3 = arith.constant 5.000000e-02 : f64
    %c400_i64 = arith.constant 400 : i64
    %c100_i64 = arith.constant 100 : i64
    %cst_4 = arith.constant 1.000000e+06 : f64
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {classical.timeline = 0 : i64, frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_5, %tone_6 = pulse.get_drive_line %2 {classical.timeline = 1 : i64, frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_7, %tone_8 = pulse.get_readout_line %2 {classical.timeline = 1 : i64, frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3 = classical.get_link {device = 0 : i64} : !classical.link
    %4:7 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %line, %arg2 = %line_5, %arg3 = %tone_6, %arg4 = %0, %arg5 = %line_7, %arg6 = %tone_8, %arg7 = %3) -> (!pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link) {
      %6 = pulse.shift_frequency %arg3, %cst_4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7 = pulse.duration_from_int %c100_i64 : (i64) -> !pulse.duration
      %8 = pulse.wait %arg1, %7 <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %9 = pulse.square %c400_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
      %updated_line_9, %updated_tone_10, %result = pulse.readout %arg5, %9, %arg6, iq <{duration_cycles = 400 : i64, period_cycles = array<i64: 864>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %updated_link, %future = classical.submit %arg7, @gap__1(%result) <{duration_cycles = 8 : i64, period_cycles = array<i64: 864>, start_cycles = 400 : i64}> {classical.budget_cycles = 416 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 8 : i64, classical.timeline = 1 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
      %10 = classical.wait %future, @gap__1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 864>, start_cycles = 824 : i64}> {classical.device = 0 : i64, classical.timeline = 1 : i64} : f64
      %11 = arith.mulf %10, %cst_1 : f64
      %12 = arith.addf %11, %cst_0 : f64
      %13 = arith.fptosi %12 : f64 to i64
      %14 = pulse.duration_from_int %13 : (i64) -> !pulse.duration
      %15 = pulse.wait %arg2, %14 <{duration_cycles = 40 : i64, period_cycles = array<i64: 864>, start_cycles = 824 : i64}> {classical.variable, pulse.break_line = 0 : i64, pulse.break_site = 0 : i64, pulse.max_cycles = 200 : i64, pulse.min_cycles = 40 : i64, pulse.variable_wait} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %16:2 = pulse.sync %15, %updated_line_9 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %8, %16#0, %6, %result, %16#1, %updated_tone_10, %updated_link : !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone, !classical.link
    }
    %5 = pulse.square %c40_i64, %cst, %cst_2 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %4#1, %5, %4#2 <{duration_cycles = 40 : i64, start_cycles = 3456 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A change of a tone the loop does not drive, which a drive after the loop
// takes: where the tone is free, in every round at that one cycle.

// CHECK-LABEL: module @a_tone_the_loop_does_not_drive
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         if m:
//             drive(da, square(40, 0.2))
//         shift_frequency(db.tone, 1e6)
//     drive(db, square(40, 0.2))
module @a_tone_the_loop_does_not_drive attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 1.000000e+06 : f64
    %cst_0 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_3, %tone_4 = pulse.get_drive_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_5, %tone_6 = pulse.get_readout_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %tone_4, %arg4 = %0, %arg5 = %line_5, %arg6 = %tone_6) -> (!pulse.drive_line, !pulse.tone, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %5 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_7, %updated_tone_8, %result = pulse.readout %arg5, %5, %arg6, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %6 = pulse.is_set %result : !pulse.measurement -> i1
      %7:2 = scf.if %6 -> (!pulse.drive_line, !pulse.tone) {
        %9 = pulse.square %c40_i64, %cst_0, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_9, %updated_tone_10 = pulse.drive %arg1, %9, %arg2 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_9, %updated_tone_10 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %arg2 : !pulse.drive_line, !pulse.tone
      }
      %8 = pulse.shift_frequency %arg3, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      scf.yield %7#0, %7#1, %8, %result, %updated_line_7, %updated_tone_8 : !pulse.drive_line, !pulse.tone, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %4 = pulse.square %c40_i64, %cst_0, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line_3, %4, %3#2 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The same where the loop syncs the tone's line: once a round, the first
// round where the drive before the loop ends.

// CHECK-LABEL: module @a_loop_that_syncs_the_line_of_the_tone
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 20 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 40 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     drive(da, square(20, 0.2))
//     for _ in range(n):
//         wait(db, 40)
//         shift_frequency(da.tone, 0.5e6)
//         sync(da, db)
//     drive(da, square(40, 0.2))
module @a_loop_that_syncs_the_line_of_the_tone attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 5.000000e+05 : f64
    %c40_i64 = arith.constant 40 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 2.000000e-01 : f64
    %c20_i64 = arith.constant 20 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_2, %tone_3 = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.square %c20_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %2, %tone <{duration_cycles = 20 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %3:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %updated_line, %arg2 = %updated_tone, %arg3 = %line_2) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line) {
      %5 = pulse.duration_from_int %c40_i64 : (i64) -> !pulse.duration
      %6 = pulse.wait %arg3, %5 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %7 = pulse.shift_frequency %arg2, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %8:2 = pulse.sync %arg1, %6 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      scf.yield %8#0, %7, %8#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line
    }
    %4 = pulse.square %c40_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line_4, %updated_tone_5 = pulse.drive %3#0, %4, %3#1 <{duration_cycles = 40 : i64, start_cycles = 120 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A wait on another line does not move the change: every round at cycle 0.

// CHECK-LABEL: module @a_loop_that_waits_on_another_line
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         wait(da, 100)
//         shift_frequency(db.tone, -2e6)
//         sync(db, rb)
//     drive(db, square(40, 0.2))
module @a_loop_that_waits_on_another_line attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_1 = arith.constant -2.000000e+06 : f64
    %c100_i64 = arith.constant 100 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_2, %tone_3 = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:4 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %line_2, %arg3 = %tone_3, %arg4 = %line_4) -> (!pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.readout_line) {
      %4 = pulse.duration_from_int %c100_i64 : (i64) -> !pulse.duration
      %5 = pulse.wait %arg1, %4 <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %6 = pulse.shift_frequency %arg3, %cst_1 <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7:2 = pulse.sync %arg2, %arg4 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %5, %7#0, %6, %7#1 : !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.readout_line
    }
    %3 = pulse.square %c40_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#1, %3, %2#2 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A change that no drive or readout takes keeps the start of each round.

// CHECK-LABEL: module @a_change_nothing_takes
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c4{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 0 : i64}> {pulse.unconsumed}
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     drive(da, square(16, 0.1))
//     for _ in range(n):
//         drive(db, square(16, 0.1))
//         shift_frequency(da.tone, 1e6)
module @a_change_nothing_takes attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 1.000000e+06 : f64
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 1.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_2, %tone_3 = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.square %c16_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %line, %2, %tone <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %3:3 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %updated_tone, %arg2 = %line_2, %arg3 = %tone_3) -> (!pulse.tone, !pulse.drive_line, !pulse.tone) {
      %4 = pulse.square %c16_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
      %updated_line_4, %updated_tone_5 = pulse.drive %arg2, %4, %arg3 <{duration_cycles = 16 : i64, period_cycles = array<i64: 16>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %5 = pulse.shift_frequency %arg1, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 0 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
      scf.yield %5, %updated_line_4, %updated_tone_5 : !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// A change whose value is the answer of a classical call keeps its place; the
// change beside it is placed by its rounds, the first round written out.

// CHECK-LABEL: module @beside_a_change_by_an_answer
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}>
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 240 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     x = detuning.submit().result()
//     for _ in range(n):
//         m = readout(rb, square(200, 0.05))
//         shift_frequency(da.tone, x)
//         shift_frequency(db.tone, 1e6)
//         if m:
//             drive(db, square(40, 0.2))
//     sync(da, db, rb)
//     drive(da, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @beside_a_change_by_an_answer attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 8.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  classical.callable @detuning {args = [], device = 0 : i64, dispatch_key = 1572394783 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "bounded", results = ["f64"], submit = "eager"}
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_3, %tone_4 = pulse.get_drive_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_5, %tone_6 = pulse.get_readout_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %3, @detuning() <{duration_cycles = 8 : i64, start_cycles = 0 : i64}> {classical.budget_cycles = 416 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 8 : i64} : () -> (!classical.link, !classical.future)
    %4 = classical.wait %future, @detuning <{duration_cycles = 0 : i64, start_cycles = 424 : i64}> {classical.device = 0 : i64} : f64
    %5:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %tone, %arg2 = %line_3, %arg3 = %tone_4, %arg4 = %0, %arg5 = %line_5, %arg6 = %tone_6) -> (!pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %9 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_9, %updated_tone_10, %result = pulse.readout %arg5, %9, %arg6, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %10 = pulse.shift_frequency %arg1, %4 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %11 = pulse.shift_frequency %arg3, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %12 = pulse.is_set %result : !pulse.measurement -> i1
      %13:2 = scf.if %12 -> (!pulse.drive_line, !pulse.tone) {
        %14 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_11, %updated_tone_12 = pulse.drive %arg2, %14, %11 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_11, %updated_tone_12 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg2, %11 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %10, %13#0, %13#1, %result, %updated_line_9, %updated_tone_10 : !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %6:3 = pulse.sync %line, %5#1, %5#4 : !pulse.drive_line, !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.drive_line, !pulse.readout_line
    %7 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %6#0, %7, %5#0 <{duration_cycles = 40 : i64, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %8 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line_7, %updated_tone_8 = pulse.drive %6#1, %8, %5#2 <{duration_cycles = 40 : i64, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A change in an inner loop and one in the outer loop: the first round of the
// inner loop inside the outer body, the first round of the outer loop
// before it with its own copy of the inner loop.

// CHECK-LABEL: module @an_inner_and_an_outer_loop
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 140>, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 240 : i64}>
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0, 100>, start_cycles = 240 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     for _ in range(n):
//         shift_frequency(db.tone, 1e6)
//         for _ in range(2):
//             m = readout(rb, square(100, 0.05))
//             shift_frequency(db.tone, -0.5e6)
//             if m:
//                 drive(db, square(40, 0.2))
//     drive(db, square(40, 0.2))
module @an_inner_and_an_outer_loop attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant -5.000000e+05 : f64
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c100_i64 = arith.constant 100 : i64
    %cst_3 = arith.constant 1.000000e+06 : f64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_4, %tone_5 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2:5 = scf.for %arg0 = %c0 to %c2 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %0, %arg4 = %line_4, %arg5 = %tone_5) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %4 = pulse.shift_frequency %arg2, %cst_3 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %5:5 = scf.for %arg6 = %c0 to %c2 step %c1 iter_args(%arg7 = %arg1, %arg8 = %4, %arg9 = %0, %arg10 = %arg4, %arg11 = %arg5) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
        %6 = pulse.square %c100_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_6, %updated_tone_7, %result = pulse.readout %arg10, %6, %arg11, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 200, 100>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %7 = pulse.shift_frequency %arg8, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200, 100>, start_cycles = 100 : i64}> : !pulse.tone, f64 -> !pulse.tone
        %8 = pulse.is_set %result : !pulse.measurement -> i1
        %9:2 = scf.if %8 -> (!pulse.drive_line, !pulse.tone) {
          %10 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
          %updated_line_8, %updated_tone_9 = pulse.drive %arg7, %10, %7 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200, 100>, start_cycles = 100 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
          scf.yield %updated_line_8, %updated_tone_9 : !pulse.drive_line, !pulse.tone
        } else {
          scf.yield %arg7, %7 : !pulse.drive_line, !pulse.tone
        }
        scf.yield %9#0, %9#1, %result, %updated_line_6, %updated_tone_7 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
      }
      scf.yield %5#0, %5#1, %5#2, %5#3, %5#4 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 440 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A change in an arm on a measurement of the round before is made once that
// readout has ended.

// CHECK-LABEL: module @in_an_arm_on_a_carried_measurement
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}>
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     m = readout(rb, square(200, 0.05))
//     for _ in range(n):
//         if m:
//             shift_frequency(db.tone, 1e6)
//             drive(db, square(40, 0.2))
//         m = readout(rb, square(100, 0.05))
//     drive(db, square(40, 0.2))
module @in_an_arm_on_a_carried_measurement attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c100_i64 = arith.constant 100 : i64
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %0 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_3, %tone_4 = pulse.get_readout_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.square %c200_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_3, %1, %tone_4, iq <{duration_cycles = 200 : i64, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %2:5 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %result, %arg4 = %updated_line, %arg5 = %updated_tone) -> (!pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %4 = pulse.is_set %arg3 : !pulse.measurement -> i1
      %5:2 = scf.if %4 -> (!pulse.drive_line, !pulse.tone) {
        %7 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
        %8 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
        %updated_line_10, %updated_tone_11 = pulse.drive %arg1, %8, %7 <{duration_cycles = 40 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_10, %updated_tone_11 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg1, %arg2 : !pulse.drive_line, !pulse.tone
      }
      %6 = pulse.square %c100_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
      %updated_line_7, %updated_tone_8, %result_9 = pulse.readout %arg4, %6, %arg5, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}> {pulse.readout_number = 1 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %5#0, %5#1, %result_9, %updated_line_7, %updated_tone_8 : !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line_5, %updated_tone_6 = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 440 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A function whose changes are all outside loops and branches.

// CHECK-LABEL: module @at_the_top_only
// CHECK: pulse.set_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// def k(a, b, n: int):
//     da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
//     set_frequency(db.tone, 5.101e9)
//     for _ in range(n):
//         drive(db, square(40, 0.2))
//     shift_phase(db.tone, 0.25)
//     drive(db, square(40, 0.2))
module @at_the_top_only attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 0.000000e+00 : f64
    %cst_0 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %cst_1 = arith.constant 5.101000e+09 : f64
    %0 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.set_frequency %tone, %cst_1 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
    %2:2 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %1) -> (!pulse.drive_line, !pulse.tone) {
      %4 = pulse.square %c40_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
      %updated_line_2, %updated_tone_3 = pulse.drive %arg1, %4, %arg2 <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line_2, %updated_tone_3 : !pulse.drive_line, !pulse.tone
    }
    %3 = pulse.square %c40_i64, %cst_0, %cst : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %2#0, %3, %2#1 <{duration_cycles = 40 : i64, start_cycles = 120 : i64}> {frame_phase_offset = 2.500000e-01 : f64} : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// A loop whose changes nothing takes is still taken round by round, for where
// its last round leaves its tones and lines: the retune of the loop after it
// is where the sync of that last round leaves the line, not at cycle 0.

// CHECK-LABEL: module @after_a_loop_whose_changes_nothing_takes
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 100 : i64}> {pulse.unconsumed}
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 100 : i64}>
// def k(a, b):
//     da = get_drive_line(a)
//     db = get_drive_line(b)
//     rb = get_readout_line(b)
//     mc = readout(rb, square(100, 0.05))
//     for _ in range(3):
//         shift_frequency(rb.tone, 0.5e6)
//         sync(da, rb)
//     for _ in range(3):
//         shift_frequency(da.tone, 0.5e6)
//         if mc:
//             wait(da, 16)
//     drive(da, square(40, 0.2))
module @after_a_loop_whose_changes_nothing_takes attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %c16_i64 = arith.constant 16 : i64
    %cst_0 = arith.constant 5.000000e+05 : f64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %cst_1 = arith.constant 0.000000e+00 : f64
    %cst_2 = arith.constant 5.000000e-02 : f64
    %c100_i64 = arith.constant 100 : i64
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_3, %tone_4 = pulse.get_readout_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %2 = pulse.square %c100_i64, %cst_2, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_3, %2, %tone_4, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %3:3 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %updated_line, %arg3 = %updated_tone) -> (!pulse.drive_line, !pulse.readout_line, !pulse.tone) {
      %6 = pulse.shift_frequency %arg3, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 100 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
      %7:2 = pulse.sync %arg1, %arg2 : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
      scf.yield %7#0, %7#1, %6 : !pulse.drive_line, !pulse.readout_line, !pulse.tone
    }
    %4:2 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %3#0, %arg2 = %tone) -> (!pulse.drive_line, !pulse.tone) {
      %6 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 100 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7 = pulse.is_set %result : !pulse.measurement -> i1
      %8 = scf.if %7 -> (!pulse.drive_line) {
        %9 = pulse.duration_from_int %c16_i64 : (i64) -> !pulse.duration
        %10 = pulse.wait %arg1, %9 <{duration_cycles = 16 : i64, period_cycles = array<i64: 16>, start_cycles = 100 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        scf.yield %10 : !pulse.drive_line
      } else {
        scf.yield %arg1 : !pulse.drive_line
      }
      scf.yield %8, %6 : !pulse.drive_line, !pulse.tone
    }
    %5 = pulse.square %c40_i64, %cst, %cst_1 : i64, f64, f64 -> !pulse.waveform
    %updated_line_5, %updated_tone_6 = pulse.drive %4#0, %5, %4#1 <{duration_cycles = 40 : i64, start_cycles = 148 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The same after a loop whose rounds differ only in where a shift_phase is
// made, which keeps the one-pattern placement: what follows it finds its
// line where its last round leaves it.

// CHECK-LABEL: module @after_a_loop_placed_as_before_for_a_phase_shift
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> {pulse.unconsumed}
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c3{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 640 : i64}>
// def k(a, b):
//     da = get_drive_line(a)
//     db = get_drive_line(b)
//     rb = get_readout_line(b)
//     for _ in range(3):
//         m = readout(rb, square(200, 0.05))
//         shift_phase(db.tone, 0.4)
//         if m:
//             drive(db, square(40, 0.2))
//         sync(da, db)
//     for _ in range(3):
//         shift_frequency(da.tone, 0.5e6)
//         drive(da, square(16, 0.1))
//     drive(da, square(40, 0.2))
module @after_a_loop_placed_as_before_for_a_phase_shift attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 1.000000e-01 : f64
    %c16_i64 = arith.constant 16 : i64
    %cst_0 = arith.constant 5.000000e+05 : f64
    %cst_1 = arith.constant 2.000000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %cst_2 = arith.constant 4.000000e-01 : f64
    %cst_3 = arith.constant 0.000000e+00 : f64
    %cst_4 = arith.constant 5.000000e-02 : f64
    %c200_i64 = arith.constant 200 : i64
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = ub.poison : !pulse.measurement
    %1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_5, %tone_6 = pulse.get_drive_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_7, %tone_8 = pulse.get_readout_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3:6 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %line, %arg2 = %line_5, %arg3 = %tone_6, %arg4 = %0, %arg5 = %line_7, %arg6 = %tone_8) -> (!pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone) {
      %6 = pulse.square %c200_i64, %cst_4, %cst_3 : i64, f64, f64 -> !pulse.waveform
      %updated_line_9, %updated_tone_10, %result = pulse.readout %arg5, %6, %arg6, iq <{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %7 = pulse.shift_phase %arg3, %cst_2 <{duration_cycles = 0 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
      %8 = pulse.is_set %result : !pulse.measurement -> i1
      %9:2 = scf.if %8 -> (!pulse.drive_line, !pulse.tone) {
        %11 = pulse.square %c40_i64, %cst_1, %cst_3 : i64, f64, f64 -> !pulse.waveform
        %updated_line_11, %updated_tone_12 = pulse.drive %arg2, %11, %7 <{duration_cycles = 40 : i64, period_cycles = array<i64: 200>, start_cycles = 200 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %updated_line_11, %updated_tone_12 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %arg2, %7 : !pulse.drive_line, !pulse.tone
      }
      %10:2 = pulse.sync %arg1, %9#0 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      scf.yield %10#0, %10#1, %9#1, %result, %updated_line_9, %updated_tone_10 : !pulse.drive_line, !pulse.drive_line, !pulse.tone, !pulse.measurement, !pulse.readout_line, !pulse.tone
    }
    %4:2 = scf.for %arg0 = %c0 to %c3 step %c1 iter_args(%arg1 = %3#0, %arg2 = %tone) -> (!pulse.drive_line, !pulse.tone) {
      %6 = pulse.shift_frequency %arg2, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 16>, start_cycles = 640 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %7 = pulse.square %c16_i64, %cst, %cst_3 : i64, f64, f64 -> !pulse.waveform
      %updated_line_9, %updated_tone_10 = pulse.drive %arg1, %7, %6 <{duration_cycles = 16 : i64, period_cycles = array<i64: 16>, start_cycles = 640 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %updated_line_9, %updated_tone_10 : !pulse.drive_line, !pulse.tone
    }
    %5 = pulse.square %c40_i64, %cst_1, %cst_3 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %4#0, %5, %4#1 <{duration_cycles = 40 : i64, start_cycles = 688 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The first round of the outer loop is written out. Its set_phase, now
// outside every loop, is taken by the drive in the first round of the loop
// after it, which starts before the sync before the set_phase ends: it
// stays where its tone is free, as with the rounds written out.

// CHECK-LABEL: module @a_set_phase_after_an_inner_loop_of_one_round
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c1{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 40, 0>, start_cycles = 26 : i64}> {pulse.unconsumed}
// CHECK: pulse.set_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 66 : i64}> {pulse.unconsumed}
// CHECK: scf.for %{{.*}} = %c1{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c1{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0, 66, 0>, start_cycles = 106 : i64}> {pulse.unconsumed}
// CHECK: pulse.set_phase
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 172 : i64}> {pulse.unconsumed}
// def k(a, b):
//     da = get_drive_line(a)
//     db = get_drive_line(b)
//     rb = get_readout_line(b)
//     for _ in range(2):
//         for _ in range(2):
//             drive(da, square(40, 0.11))
//             drive(db, square(20, 0.17))
//             for _ in range(1):
//                 sync(da, db)
//                 shift_frequency(db.tone, 1e6)
//         set_phase(db.tone, 0.5)
module @a_set_phase_after_an_inner_loop_of_one_round attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 12>, #pulse.line<drive, qudits = [1], delay_cycles = 6>, #pulse.line<readout, qudits = [1], delay_cycles = 20>]>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<placed>} {
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 1.000000e+06 : f64
    %cst_1 = arith.constant 1.700000e-01 : f64
    %c20_i64 = arith.constant 20 : i64
    %cst_2 = arith.constant 0.000000e+00 : f64
    %cst_3 = arith.constant 1.100000e-01 : f64
    %c40_i64 = arith.constant 40 : i64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_4, %tone_5 = pulse.get_drive_line %1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2:4 = scf.for %arg0 = %c0 to %c2 step %c1 iter_args(%arg1 = %line, %arg2 = %tone, %arg3 = %line_4, %arg4 = %tone_5) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %3:4 = scf.for %arg5 = %c0 to %c2 step %c1 iter_args(%arg6 = %arg1, %arg7 = %arg2, %arg8 = %arg3, %arg9 = %arg4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %5 = pulse.square %c40_i64, %cst_3, %cst_2 : i64, f64, f64 -> !pulse.waveform
        %updated_line, %updated_tone = pulse.drive %arg6, %5, %arg7 <{duration_cycles = 40 : i64, period_cycles = array<i64: 80, 40>, start_cycles = 12 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %6 = pulse.square %c20_i64, %cst_1, %cst_2 : i64, f64, f64 -> !pulse.waveform
        %updated_line_6, %updated_tone_7 = pulse.drive %arg8, %6, %arg9 <{duration_cycles = 20 : i64, period_cycles = array<i64: 80, 40>, start_cycles = 6 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %7:3 = scf.for %arg10 = %c0 to %c1 step %c1 iter_args(%arg11 = %updated_line, %arg12 = %updated_line_6, %arg13 = %updated_tone_7) -> (!pulse.drive_line, !pulse.drive_line, !pulse.tone) {
          %8:2 = pulse.sync %arg11, %arg12 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
          %9 = pulse.shift_frequency %arg13, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 80, 40, 0>, start_cycles = 26 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
          scf.yield %8#0, %8#1, %9 : !pulse.drive_line, !pulse.drive_line, !pulse.tone
        }
        scf.yield %7#0, %updated_tone, %7#1, %7#2 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      %4 = pulse.set_phase %3#3, %cst <{duration_cycles = 0 : i64, period_cycles = array<i64: 80>, start_cycles = 66 : i64}> {pulse.unconsumed} : !pulse.tone, f64 -> !pulse.tone
      scf.yield %3#0, %3#1, %3#2, %4 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// A tone of its own is on the line it drives on: in the first round of the
// second loop no drive takes it before the next round, so it has no line
// there and the set_frequency is where the tone is free; in the last round
// the drive after the loop takes it, on the line of that drive.

// CHECK-LABEL: module @a_second_tone_in_loops_of_one_and_two_rounds
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c1{{(_[0-9]+)?}} step
// CHECK: pulse.set_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}>
// CHECK: scf.for %{{.*}} = %c0{{(_[0-9]+)?}} to %c2{{(_[0-9]+)?}} step
// CHECK: pulse.shift_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}>
// CHECK: pulse.set_frequency
// CHECK-SAME: <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}>
// def k(a, b):
//     da = get_drive_line(a)
//     db = get_drive_line(b)
//     rb = get_readout_line(b)
//     t12 = da.tones[(1, 2)]
//     for _ in range(1):
//         wait(da, 16)
//         set_frequency(t12, 4.699e9)
//         wait(rb, 100)
//     for _ in range(2):
//         m0 = readout(rb, square(100, 0.05))
//         if m0:
//             shift_frequency(t12, -2e6)
//         set_frequency(t12, 4.699e9)
//     drive(da, square(20, 0.1), tone=t12)
module @a_second_tone_in_loops_of_one_and_two_rounds attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 1.000000e-01 : f64
    %c20_i64 = arith.constant 20 : i64
    %cst_0 = arith.constant -2.000000e+06 : f64
    %cst_1 = arith.constant 5.000000e-02 : f64
    %c2 = arith.constant 2 : index
    %0 = ub.poison : !pulse.measurement
    %c100_i64 = arith.constant 100 : i64
    %cst_2 = arith.constant 4.699000e+09 : f64
    %c16_i64 = arith.constant 16 : i64
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %cst_4 = arith.constant 4.700000e+09 : f64
    %1 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %2 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line_5, %tone_6 = pulse.get_readout_line %2 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %3 = pulse.tone %cst_4, %cst_3 : f64, f64 -> !pulse.tone
    %4:3 = scf.for %arg0 = %c0 to %c1 step %c1 iter_args(%arg1 = %line, %arg2 = %line_5, %arg3 = %3) -> (!pulse.drive_line, !pulse.readout_line, !pulse.tone) {
      %7 = pulse.duration_from_int %c16_i64 : (i64) -> !pulse.duration
      %8 = pulse.wait %arg1, %7 <{duration_cycles = 16 : i64, period_cycles = array<i64: 0>, start_cycles = 284 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
      %9 = pulse.set_frequency %arg3, %cst_2 <{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
      %10 = pulse.duration_from_int %c100_i64 : (i64) -> !pulse.duration
      %11 = pulse.wait %arg2, %10 <{duration_cycles = 100 : i64, period_cycles = array<i64: 0>, start_cycles = 0 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
      scf.yield %8, %11, %9 : !pulse.drive_line, !pulse.readout_line, !pulse.tone
    }
    %5:4 = scf.for %arg0 = %c0 to %c2 step %c1 iter_args(%arg1 = %0, %arg2 = %4#1, %arg3 = %tone_6, %arg4 = %4#2) -> (!pulse.measurement, !pulse.readout_line, !pulse.tone, !pulse.tone) {
      %7 = pulse.square %c100_i64, %cst_1, %cst_3 : i64, f64, f64 -> !pulse.waveform
      %updated_line_7, %updated_tone_8, %result = pulse.readout %arg2, %7, %arg3, iq <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 100 : i64}> {pulse.readout_number = 0 : i64} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %8 = pulse.is_set %result : !pulse.measurement -> i1
      %9 = scf.if %8 -> (!pulse.tone) {
        %11 = pulse.shift_frequency %arg4, %cst_0 <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 200 : i64}> : !pulse.tone, f64 -> !pulse.tone
        scf.yield %11 : !pulse.tone
      } else {
        scf.yield %arg4 : !pulse.tone
      }
      %10 = pulse.set_frequency %9, %cst_2 <{duration_cycles = 0 : i64, period_cycles = array<i64: 100>, start_cycles = 100 : i64}> : !pulse.tone, f64 -> !pulse.tone
      scf.yield %result, %updated_line_7, %updated_tone_8, %10 : !pulse.measurement, !pulse.readout_line, !pulse.tone, !pulse.tone
    }
    %6 = pulse.square %c20_i64, %cst, %cst_3 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone = pulse.drive %4#0, %6, %5#3 <{duration_cycles = 20 : i64, start_cycles = 300 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
