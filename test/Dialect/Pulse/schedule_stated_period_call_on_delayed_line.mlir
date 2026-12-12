// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1" --pulse-frame-changes --pulse-verify 2>/dev/null | FileCheck %s
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-frame-changes --pulse-verify > /dev/null 2>&1
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=3 max-readouts=1 alap" --pulse-frame-changes --pulse-verify > /dev/null 2>&1

// A loop that states a period of 240 cycles calls @h on qudit 2's drive
// line, which has a delay of 3 cycles: the call runs a copy of @h whose
// drive starts 3 cycles late, and the call lasts until the copy ends (43
// cycles from its start). On that line it is done 3 cycles before its end:
// the last round is done with the line at 143800 before the delay, where
// the next call on it starts. Read to the call's end, the round was done at
// 143803 and the program was refused, where the loop after it was written
// out round by round; where it stayed a loop, pulse-verify did not read its
// start, and the same schedule passed.

// CHECK-LABEL: func.func @kernel
// CHECK: pulse.call @h.delay3.3({{.*}}duration_cycles = 43 : i64, period_cycles = array<i64: 240>, start_cycles = 0 : i64
// CHECK: } {pulse.period_cycles = 240 : i64}
// CHECK: pulse.shift_phase %{{.*}}start_cycles = 143803 : i64
// CHECK: pulse.call @h.delay3.3({{.*}}start_cycles = 143800 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [2], controller = 0, delay_cycles = 3>, #pulse.line<readout, qudits = [2], controller = 0>], controllers = [#pulse.controller<grid_cycles = 4>, #pulse.controller<grid_cycles = 3>]>} {
  func.func private @h(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1 = arith.constant 1.5707963267948966 : f64
    %v2 = pulse.shift_phase %t0, %v1 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !pulse.tone, f64 -> !pulse.tone
    %v3 = arith.constant 40 : i64
    %v4 = arith.constant 0.0 : f64
    %v5 = pulse.square %v3, %amplitude, %v4 : i64, f64, f64 -> !pulse.waveform
    %v6, %v7 = pulse.drive %l0, %v5, %v2 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v8 = arith.constant 1.5707963267948966 : f64
    %v9 = pulse.shift_phase %v7, %v8 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}> : !pulse.tone, f64 -> !pulse.tone
    return %v6, %v9 : !pulse.drive_line, !pulse.tone
  }
  func.func private @x(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1 = arith.constant 40 : i64
    %v2 = arith.constant 0.0 : f64
    %v3 = pulse.square %v1, %amplitude, %v2 : i64, f64, f64 -> !pulse.waveform
    %v4, %v5 = pulse.drive %l0, %v3, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %v4, %v5 : !pulse.drive_line, !pulse.tone
  }
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %v1, %v2 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v3, %v4 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v5, %v6 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v7, %v8 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v9, %v10 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v11, %v12 = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v13 = arith.constant 0.0 : f64
    %v14 = arith.constant 700 : i64
    %v15 = pulse.duration_from_int %v14 : (i64) -> !pulse.duration
    %v16 = pulse.wait %v7, %v15 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v17 = arith.constant 40 : i64
    %v18 = arith.constant 0.256 : f64
    %v19 = arith.constant 0.0 : f64
    %v20 = pulse.square %v17, %v18, %v19 : i64, f64, f64 -> !pulse.waveform
    %v21, %v22, %v23 = pulse.readout %v16, %v20, %v8, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v24 = arith.constant 0 : index
    %v25 = arith.constant 1 : index
    %v26 = arith.constant 600 : index
    %v34:7 = scf.for %v35 = %v24 to %v26 step %v25 iter_args(%v27 = %v9, %v28 = %v10, %v29 = %v5, %v30 = %v6, %v31 = %v21, %v32 = %v22, %v33 = %v13) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v36 = pulse.shift_phase %v28, %v33 : !pulse.tone, f64 -> !pulse.tone
      %v37 = arith.constant 0.465 : f64
      %v38 = arith.addf %v33, %v37 : f64
      %v39 = arith.constant 0.125 : f64
      %v40:2 = pulse.call @h(%v39, %v27, %v36) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v41 = arith.constant 0.25 : f64
      %v42:2 = pulse.call @x(%v41, %v29, %v30) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v43 = arith.constant 40 : i64
      %v44 = arith.constant 0.286 : f64
      %v45 = arith.constant 0.0 : f64
      %v46 = pulse.square %v43, %v44, %v45 : i64, f64, f64 -> !pulse.waveform
      %v47, %v48, %v49 = pulse.readout %v31, %v46, %v32, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %v40#0, %v40#1, %v42#0, %v42#1, %v47, %v48, %v38 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 240 : i64}
    %v50 = arith.constant 0 : index
    %v51 = arith.constant 1 : index
    %v52 = arith.constant 2000 : index
    %v58:5 = scf.for %v59 = %v50 to %v52 step %v51 iter_args(%v53 = %v34#0, %v54 = %v34#1, %v55 = %v34#2, %v56 = %v34#3, %v57 = %v34#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v60 = pulse.shift_phase %v54, %v57 : !pulse.tone, f64 -> !pulse.tone
      %v61 = arith.constant 0.024 : f64
      %v62 = arith.addf %v57, %v61 : f64
      %v63 = arith.constant 0.125 : f64
      %v64:2 = pulse.call @h(%v63, %v53, %v60) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v65 = arith.constant 0.25 : f64
      %v66:2 = pulse.call @x(%v65, %v55, %v56) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      scf.yield %v64#0, %v64#1, %v66#0, %v66#1, %v62 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v67 = arith.constant 9002 : i64
    %v68 = pulse.duration_from_int %v67 : (i64) -> !pulse.duration
    %v69 = pulse.wait %v58#2, %v68 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v70 = arith.constant 24 : i64
    %v71 = arith.constant 0.176 : f64
    %v72 = arith.constant 0.0 : f64
    %v73 = pulse.square %v70, %v71, %v72 : i64, f64, f64 -> !pulse.waveform
    %v74, %v75 = pulse.drive %v69, %v73, %v58#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v76 = arith.constant 300 : i64
    %v77 = pulse.duration_from_int %v76 : (i64) -> !pulse.duration
    %v78 = pulse.wait %v58#0, %v77 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v79 = arith.constant 24 : i64
    %v80 = arith.constant 0.181 : f64
    %v81 = arith.constant 0.0 : f64
    %v82 = pulse.square %v79, %v80, %v81 : i64, f64, f64 -> !pulse.waveform
    %v83, %v84 = pulse.drive %v78, %v82, %v58#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v85 = arith.constant 0 : index
    %v86 = arith.constant 1 : index
    %v87 = arith.constant 600 : index
    %v93:5 = scf.for %v94 = %v85 to %v87 step %v86 iter_args(%v88 = %v74, %v89 = %v75, %v90 = %v83, %v91 = %v84, %v92 = %v58#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v95 = pulse.shift_phase %v89, %v92 : !pulse.tone, f64 -> !pulse.tone
      %v96 = arith.constant 0.321 : f64
      %v97 = arith.addf %v92, %v96 : f64
      %v98 = arith.constant 0.25 : f64
      %v99:2 = pulse.call @x(%v98, %v88, %v95) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v100 = arith.constant 0.125 : f64
      %v101:2 = pulse.call @h(%v100, %v90, %v91) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      scf.yield %v99#0, %v99#1, %v101#0, %v101#1, %v97 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    } {pulse.period_cycles = 1200 : i64}
    %v102 = arith.constant 9000 : i64
    %v103 = pulse.duration_from_int %v102 : (i64) -> !pulse.duration
    %v104 = pulse.wait %v34#4, %v103 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v105 = arith.constant 40 : i64
    %v106 = arith.constant 0.317 : f64
    %v107 = arith.constant 0.0 : f64
    %v108 = pulse.square %v105, %v106, %v107 : i64, f64, f64 -> !pulse.waveform
    %v109, %v110, %v111 = pulse.readout %v104, %v108, %v34#5, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v112 = arith.constant 100 : i64
    %v113 = arith.constant 0.273 : f64
    %v114 = arith.constant 0.0 : f64
    %v115 = pulse.square %v112, %v113, %v114 : i64, f64, f64 -> !pulse.waveform
    %v116, %v117, %v118 = pulse.readout %v11, %v115, %v12, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
