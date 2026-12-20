// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0, delay_cycles = 7>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0, delay_cycles = 3>, #pulse.line<drive, qudits = [3], controller = 0>, #pulse.line<readout, qudits = [3], controller = 0, delay_cycles = 1>], controllers = [#pulse.controller<grid_cycles = 4>]>} {

  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %v1, %v2 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v3, %v4 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v5, %v6 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v7, %v8 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v9, %v10 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v11, %v12 = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v13, %v14 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v15, %v16 = pulse.get_readout_line %q3 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v17 = arith.constant 0.0 : f64
    %v18 = arith.constant 0 : index
    %v19 = arith.constant 1 : index
    %v20 = arith.constant 2000 : index
    %v26:5 = scf.for %v27 = %v18 to %v20 step %v19 iter_args(%v21 = %v5, %v22 = %v6, %v23 = %v13, %v24 = %v14, %v25 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v28 = pulse.shift_phase %v22, %v25 : !pulse.tone, f64 -> !pulse.tone
      %v29 = arith.constant 0.204 : f64
      %v30 = arith.addf %v25, %v29 : f64
      %v31 = arith.constant 0.125 : f64
      %v32 = arith.constant 1.5707963267948966 : f64
      %v33 = pulse.shift_phase %v28, %v32 : !pulse.tone, f64 -> !pulse.tone
      %v34 = arith.constant 40 : i64
      %v35 = arith.constant 0.0 : f64
      %v36 = pulse.square %v34, %v31, %v35 : i64, f64, f64 -> !pulse.waveform
      %v37, %v38 = pulse.drive %v21, %v36, %v33 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v39 = arith.constant 1.5707963267948966 : f64
      %v40 = pulse.shift_phase %v38, %v39 : !pulse.tone, f64 -> !pulse.tone
      %v41 = arith.constant 0.25 : f64
      %v42 = arith.constant 40 : i64
      %v43 = arith.constant 0.0 : f64
      %v44 = pulse.square %v42, %v41, %v43 : i64, f64, f64 -> !pulse.waveform
      %v45, %v46 = pulse.drive %v23, %v44, %v24 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v37, %v40, %v45, %v46, %v30 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v47 = arith.constant 0 : index
    %v48 = arith.constant 1 : index
    %v49 = arith.constant 2000 : index
    %v55:5 = scf.for %v56 = %v47 to %v49 step %v48 iter_args(%v50 = %v26#0, %v51 = %v26#1, %v52 = %v9, %v53 = %v10, %v54 = %v26#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v57 = pulse.shift_phase %v51, %v54 : !pulse.tone, f64 -> !pulse.tone
      %v58 = arith.constant 0.204 : f64
      %v59 = arith.addf %v54, %v58 : f64
      %v60 = arith.constant 0.21 : f64
      %v61:2 = pulse.sync %v50, %v52 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v62 = arith.constant 120 : i64
      %v63 = arith.constant 0.0 : f64
      %v64 = pulse.square %v62, %v60, %v63 : i64, f64, f64 -> !pulse.waveform
      %v65, %v66 = pulse.drive %v61#1, %v64, %v53 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v67:2 = pulse.sync %v61#0, %v65 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v68 = arith.constant 0.25 : f64
      %v69 = arith.constant 40 : i64
      %v70 = arith.constant 0.0 : f64
      %v71 = pulse.square %v69, %v68, %v70 : i64, f64, f64 -> !pulse.waveform
      %v72, %v73 = pulse.drive %v67#1, %v71, %v66 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v67#0, %v57, %v72, %v73, %v59 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    } {pulse.period_cycles = 240 : i64}
    %v74 = arith.constant 9002 : i64
    %v75 = pulse.duration_from_int %v74 : (i64) -> !pulse.duration
    %v76 = pulse.wait %v55#0, %v75 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v77 = arith.constant 24 : i64
    %v78 = arith.constant 0.237 : f64
    %v79 = arith.constant 0.0 : f64
    %v80 = pulse.square %v77, %v78, %v79 : i64, f64, f64 -> !pulse.waveform
    %v81, %v82 = pulse.drive %v76, %v80, %v55#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v83 = arith.constant 0 : index
    %v84 = arith.constant 1 : index
    %v85 = arith.constant 600 : index
    %v93:7 = scf.for %v94 = %v83 to %v85 step %v84 iter_args(%v86 = %v26#2, %v87 = %v26#3, %v88 = %v55#2, %v89 = %v55#3, %v90 = %v7, %v91 = %v8, %v92 = %v55#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v95 = pulse.shift_phase %v87, %v92 : !pulse.tone, f64 -> !pulse.tone
      %v96 = arith.constant 0.061 : f64
      %v97 = arith.addf %v92, %v96 : f64
      %v98 = arith.constant 0.25 : f64
      %v99 = arith.constant 40 : i64
      %v100 = arith.constant 0.0 : f64
      %v101 = pulse.square %v99, %v98, %v100 : i64, f64, f64 -> !pulse.waveform
      %v102, %v103 = pulse.drive %v86, %v101, %v95 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v104 = arith.constant 100 : i64
      %v105 = arith.constant 0.181 : f64
      %v106 = arith.constant 0.0 : f64
      %v107 = pulse.square %v104, %v105, %v106 : i64, f64, f64 -> !pulse.waveform
      %v108, %v109, %v110 = pulse.readout %v90, %v107, %v91, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v111 = pulse.is_set %v110 : !pulse.measurement -> i1
      %v112:2 = scf.if %v111 -> (!pulse.drive_line, !pulse.tone) {
        %v113 = arith.constant 30 : i64
        %v114 = arith.constant 0.32 : f64
        %v115 = arith.constant 0.0 : f64
        %v116 = pulse.square %v113, %v114, %v115 : i64, f64, f64 -> !pulse.waveform
        %v117, %v118 = pulse.drive %v102, %v116, %v103 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v119 = arith.constant 0.847 : f64
        %v120 = pulse.shift_phase %v118, %v119 : !pulse.tone, f64 -> !pulse.tone
        %v121 = arith.constant 12 : i64
        %v122 = arith.constant 0.368 : f64
        %v123 = arith.constant 0.0 : f64
        %v124 = pulse.square %v121, %v122, %v123 : i64, f64, f64 -> !pulse.waveform
        %v125, %v126 = pulse.drive %v117, %v124, %v120 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v125, %v126 : !pulse.drive_line, !pulse.tone
      } else {
        %v127 = arith.constant 0.25 : f64
        %v128 = arith.constant 40 : i64
        %v129 = arith.constant 0.0 : f64
        %v130 = pulse.square %v128, %v127, %v129 : i64, f64, f64 -> !pulse.waveform
        %v131, %v132 = pulse.drive %v102, %v130, %v103 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v133 = arith.constant 20 : i64
        %v134 = pulse.duration_from_int %v133 : (i64) -> !pulse.duration
        %v135 = pulse.wait %v131, %v134 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        scf.yield %v135, %v132 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v112#0, %v112#1, %v88, %v89, %v108, %v109, %v97 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 360 : i64}
    %v136 = arith.constant 100 : i64
    %v137 = arith.constant 0.068 : f64
    %v138 = arith.constant 0.0 : f64
    %v139 = pulse.square %v136, %v137, %v138 : i64, f64, f64 -> !pulse.waveform
    %v140, %v141, %v142 = pulse.readout %v11, %v139, %v12, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
