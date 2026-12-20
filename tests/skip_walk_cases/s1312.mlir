// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 1>, #pulse.line<readout, qudits = [0], controller = 1>, #pulse.line<drive, qudits = [1], controller = 0, delay_cycles = 1>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0, delay_cycles = 3>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 1>, #pulse.controller<grid_cycles = 6, start_uncertainty_cycles = 3>]>} {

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
    %v18 = arith.constant 300 : i64
    %v19 = pulse.duration_from_int %v18 : (i64) -> !pulse.duration
    %v20 = pulse.wait %v15, %v19 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v21 = arith.constant 200 : i64
    %v22 = arith.constant 0.311 : f64
    %v23 = arith.constant 0.0 : f64
    %v24 = pulse.square %v21, %v22, %v23 : i64, f64, f64 -> !pulse.waveform
    %v25, %v26, %v27 = pulse.readout %v20, %v24, %v16, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v28 = arith.constant 0 : index
    %v29 = arith.constant 1 : index
    %v30 = arith.constant 600 : index
    %v36:5 = scf.for %v37 = %v28 to %v30 step %v29 iter_args(%v31 = %v1, %v32 = %v2, %v33 = %v9, %v34 = %v10, %v35 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v38 = pulse.shift_phase %v32, %v35 : !pulse.tone, f64 -> !pulse.tone
      %v39 = arith.constant 0.244 : f64
      %v40 = arith.addf %v35, %v39 : f64
      %v41 = arith.constant 0.125 : f64
      %v42 = arith.constant 1.5707963267948966 : f64
      %v43 = pulse.shift_phase %v38, %v42 : !pulse.tone, f64 -> !pulse.tone
      %v44 = arith.constant 40 : i64
      %v45 = arith.constant 0.0 : f64
      %v46 = pulse.square %v44, %v41, %v45 : i64, f64, f64 -> !pulse.waveform
      %v47, %v48 = pulse.drive %v31, %v46, %v43 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v49 = arith.constant 1.5707963267948966 : f64
      %v50 = pulse.shift_phase %v48, %v49 : !pulse.tone, f64 -> !pulse.tone
      %v51 = arith.constant 0.25 : f64
      %v52 = arith.constant 40 : i64
      %v53 = arith.constant 0.0 : f64
      %v54 = pulse.square %v52, %v51, %v53 : i64, f64, f64 -> !pulse.waveform
      %v55, %v56 = pulse.drive %v33, %v54, %v34 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v57 = arith.constant 0 : index
      %v58 = arith.constant 1 : index
      %v59 = arith.constant 20 : index
      %v62:2 = scf.for %v63 = %v57 to %v59 step %v58 iter_args(%v60 = %v47, %v61 = %v50) -> (!pulse.drive_line, !pulse.tone) {
        %v64 = arith.constant 41 : i64
        %v65 = arith.constant 0.329 : f64
        %v66 = arith.constant 0.0 : f64
        %v67 = pulse.square %v64, %v65, %v66 : i64, f64, f64 -> !pulse.waveform
        %v68, %v69 = pulse.drive %v60, %v67, %v61 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v70 = arith.constant 30 : i64
        %v71 = arith.constant 0.257 : f64
        %v72 = arith.constant 0.0 : f64
        %v73 = pulse.square %v70, %v71, %v72 : i64, f64, f64 -> !pulse.waveform
        %v74, %v75 = pulse.drive %v68, %v73, %v69 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v76 = arith.constant 41 : i64
        %v77 = arith.constant 0.118 : f64
        %v78 = arith.constant 0.0 : f64
        %v79 = pulse.square %v76, %v77, %v78 : i64, f64, f64 -> !pulse.waveform
        %v80, %v81 = pulse.drive %v74, %v79, %v75 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v80, %v81 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v62#0, %v62#1, %v55, %v56, %v40 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v82 = arith.constant 0 : index
    %v83 = arith.constant 1 : index
    %v84 = arith.constant 5000 : index
    %v90:5 = scf.for %v91 = %v82 to %v84 step %v83 iter_args(%v85 = %v5, %v86 = %v6, %v87 = %v13, %v88 = %v14, %v89 = %v36#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v92 = pulse.shift_phase %v86, %v89 : !pulse.tone, f64 -> !pulse.tone
      %v93 = arith.constant 0.054 : f64
      %v94 = arith.addf %v89, %v93 : f64
      %v95 = arith.constant 0.125 : f64
      %v96 = arith.constant 1.5707963267948966 : f64
      %v97 = pulse.shift_phase %v92, %v96 : !pulse.tone, f64 -> !pulse.tone
      %v98 = arith.constant 40 : i64
      %v99 = arith.constant 0.0 : f64
      %v100 = pulse.square %v98, %v95, %v99 : i64, f64, f64 -> !pulse.waveform
      %v101, %v102 = pulse.drive %v85, %v100, %v97 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v103 = arith.constant 1.5707963267948966 : f64
      %v104 = pulse.shift_phase %v102, %v103 : !pulse.tone, f64 -> !pulse.tone
      %v105 = arith.constant 0.25 : f64
      %v106 = arith.constant 40 : i64
      %v107 = arith.constant 0.0 : f64
      %v108 = pulse.square %v106, %v105, %v107 : i64, f64, f64 -> !pulse.waveform
      %v109, %v110 = pulse.drive %v87, %v108, %v88 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v101, %v104, %v109, %v110, %v94 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    } {pulse.period_cycles = 360 : i64}
    %v111 = arith.constant 0 : index
    %v112 = arith.constant 1 : index
    %v113 = arith.constant 2000 : index
    %v121:7 = scf.for %v122 = %v111 to %v113 step %v112 iter_args(%v114 = %v90#0, %v115 = %v90#1, %v116 = %v36#0, %v117 = %v36#1, %v118 = %v25, %v119 = %v26, %v120 = %v90#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v123 = pulse.shift_phase %v115, %v120 : !pulse.tone, f64 -> !pulse.tone
      %v124 = arith.constant 0.215 : f64
      %v125 = arith.addf %v120, %v124 : f64
      %v126 = arith.constant 0.2 : f64
      %v127:2 = pulse.sync %v114, %v116 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v128 = arith.constant 96 : i64
      %v129 = arith.constant 0.0 : f64
      %v130 = pulse.square %v128, %v126, %v129 : i64, f64, f64 -> !pulse.waveform
      %v131, %v132 = pulse.drive %v127#1, %v130, %v117 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v133:2 = pulse.sync %v127#0, %v131 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v134 = arith.constant 200 : i64
      %v135 = arith.constant 0.318 : f64
      %v136 = arith.constant 0.0 : f64
      %v137 = pulse.square %v134, %v135, %v136 : i64, f64, f64 -> !pulse.waveform
      %v138, %v139, %v140 = pulse.readout %v118, %v137, %v119, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v141 = arith.constant 0 : index
      %v142 = arith.constant 1 : index
      %v143 = arith.constant 20 : index
      %v148:4 = scf.for %v149 = %v141 to %v143 step %v142 iter_args(%v144 = %v133#1, %v145 = %v132, %v146 = %v133#0, %v147 = %v123) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %v150 = arith.constant 0.25 : f64
        %v151 = arith.constant 40 : i64
        %v152 = arith.constant 0.0 : f64
        %v153 = pulse.square %v151, %v150, %v152 : i64, f64, f64 -> !pulse.waveform
        %v154, %v155 = pulse.drive %v144, %v153, %v145 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v156 = arith.constant 12 : i64
        %v157 = arith.constant 0.229 : f64
        %v158 = arith.constant 0.0 : f64
        %v159 = pulse.square %v156, %v157, %v158 : i64, f64, f64 -> !pulse.waveform
        %v160, %v161 = pulse.drive %v146, %v159, %v147 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v154, %v155, %v160, %v161 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %v148#2, %v148#3, %v148#0, %v148#1, %v138, %v139, %v125 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 1200 : i64}
    return
  }
}
