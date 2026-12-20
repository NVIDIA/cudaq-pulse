// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Nested kept loops read qudits 0 and 1 and branch on each outcome with
// qudit 2's line, on controllers[1]; qudit 1's drive line is 3 cycles late.
// Under alap_rcp the round under the last end (the forward schedule's last
// operation, the readout ending at 540) keeps to it: each op takes the lane
// freed last of those free when it is ready, so qudit 1's last drive runs
// 503 to 543, 540 net of its line's delay, ending with the last readout.
// Under rcp it starts at 243, as under asap. Before, ops took the lane freed
// first: the round under the last end did not keep to it and was scheduled
// again without it (the drive at 516), and under rcp the drive was at 488.
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap max-drives=2 max-readouts=1' %s | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=max-drives=2 max-readouts=1' %s | FileCheck %s --check-prefix=RCP
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap max-drives=2 max-readouts=1' --pulse-verify %s > /dev/null

// ALAP: pulse.drive {{.*}}duration_cycles = 40 : i64, start_cycles = 503 : i64
// RCP: pulse.drive {{.*}}duration_cycles = 40 : i64, start_cycles = 243 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 1>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1, delay_cycles = 3>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 1>], controllers = [#pulse.controller<start_uncertainty_cycles = 2, feedback_latency_cycles = 10>, #pulse.controller<start_uncertainty_cycles = 1, feedback_latency_cycles = 10, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %r1, %u1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %a = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %n8 = arith.constant 8 : i64
    %w8 = pulse.square %n8, %a, %z : i64, f64, f64 -> !pulse.waveform
    %n24 = arith.constant 24 : i64
    %w24 = pulse.square %n24, %a, %z : i64, f64, f64 -> !pulse.waveform
    %n40 = arith.constant 40 : i64
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %n100 = arith.constant 100 : i64
    %w100 = pulse.square %n100, %a, %z : i64, f64, f64 -> !pulse.waveform
    %lo = arith.constant 0 : index
    %one = arith.constant 1 : index
    %v0, %v1 = pulse.drive %d1, %w24, %t1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v2 = arith.constant 3 : index
    %v3:10 = scf.for %i14 = %lo to %v2 step %one iter_args(%v4 = %d0, %v5 = %t0, %v6 = %v0, %v7 = %v1, %v8 = %d2, %v9 = %t2, %v10 = %r0, %v11 = %u0, %v12 = %r1, %v13 = %u1) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %v15, %v16, %v17 = pulse.readout %v10, %w40, %v11, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v18 = pulse.is_set %v17 : !pulse.measurement -> i1
      %v19:2 = scf.if %v18 -> (!pulse.drive_line, !pulse.tone) {
        scf.yield %v8, %v9 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %v8, %v9 : !pulse.drive_line, !pulse.tone
      }
      %v20 = arith.constant 3 : index
      %v21:10 = scf.for %i32 = %lo to %v20 step %one iter_args(%v22 = %v4, %v23 = %v5, %v24 = %v6, %v25 = %v7, %v26 = %v19#0, %v27 = %v19#1, %v28 = %v15, %v29 = %v16, %v30 = %v12, %v31 = %v13) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
        %v33, %v34 = pulse.drive %v26, %w8, %v27 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v35, %v36, %v37 = pulse.readout %v30, %w40, %v31, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
        %v38 = pulse.is_set %v37 : !pulse.measurement -> i1
        %v39:2 = scf.if %v38 -> (!pulse.drive_line, !pulse.tone) {
          scf.yield %v33, %v34 : !pulse.drive_line, !pulse.tone
        } else {
          scf.yield %v33, %v34 : !pulse.drive_line, !pulse.tone
        }
        %v40, %v41 = pulse.drive %v24, %w24, %v25 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v22, %v23, %v40, %v41, %v39#0, %v39#1, %v28, %v29, %v35, %v36 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
      }
      scf.yield %v21#0, %v21#1, %v21#2, %v21#3, %v21#4, %v21#5, %v21#6, %v21#7, %v21#8, %v21#9 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    %v42, %v43 = pulse.drive %v3#2, %w40, %v3#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
