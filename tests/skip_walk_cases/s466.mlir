// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0, delay_cycles = 3>, #pulse.line<drive, qudits = [3], controller = 0>, #pulse.line<readout, qudits = [3], controller = 0>], controllers = [#pulse.controller<grid_cycles = 4, peer_latency_cycles = 10>]>} {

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
    %v20 = arith.constant 40 : index
    %v38:17 = scf.for %v39 = %v18 to %v20 step %v19 iter_args(%v21 = %v1, %v22 = %v2, %v23 = %v5, %v24 = %v6, %v25 = %v9, %v26 = %v10, %v27 = %v13, %v28 = %v14, %v29 = %v3, %v30 = %v4, %v31 = %v7, %v32 = %v8, %v33 = %v11, %v34 = %v12, %v35 = %v15, %v36 = %v16, %v37 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v40 = arith.constant 0 : index
      %v41 = arith.constant 1 : index
      %v42 = arith.constant 40 : index
      %v50:7 = scf.for %v51 = %v40 to %v42 step %v41 iter_args(%v43 = %v21, %v44 = %v22, %v45 = %v27, %v46 = %v28, %v47 = %v33, %v48 = %v34, %v49 = %v37) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
        %v52 = pulse.shift_phase %v44, %v49 : !pulse.tone, f64 -> !pulse.tone
        %v53 = arith.constant 0.232 : f64
        %v54 = arith.addf %v49, %v53 : f64
        %v55 = arith.constant 0.125 : f64
        %v56 = arith.constant 1.5707963267948966 : f64
        %v57 = pulse.shift_phase %v52, %v56 : !pulse.tone, f64 -> !pulse.tone
        %v58 = arith.constant 40 : i64
        %v59 = arith.constant 0.0 : f64
        %v60 = pulse.square %v58, %v55, %v59 : i64, f64, f64 -> !pulse.waveform
        %v61, %v62 = pulse.drive %v43, %v60, %v57 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v63 = arith.constant 1.5707963267948966 : f64
        %v64 = pulse.shift_phase %v62, %v63 : !pulse.tone, f64 -> !pulse.tone
        %v65 = arith.constant 0.25 : f64
        %v66 = arith.constant 40 : i64
        %v67 = arith.constant 0.0 : f64
        %v68 = pulse.square %v66, %v65, %v67 : i64, f64, f64 -> !pulse.waveform
        %v69, %v70 = pulse.drive %v45, %v68, %v46 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v61, %v64, %v69, %v70, %v47, %v48, %v54 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
      }
      %v71 = arith.constant 100 : i64
      %v72 = arith.constant 0.244 : f64
      %v73 = arith.constant 0.0 : f64
      %v74 = pulse.square %v71, %v72, %v73 : i64, f64, f64 -> !pulse.waveform
      %v75, %v76, %v77 = pulse.readout %v31, %v74, %v32, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %v50#0, %v50#1, %v23, %v24, %v25, %v26, %v50#2, %v50#3, %v29, %v30, %v75, %v76, %v50#4, %v50#5, %v35, %v36, %v50#6 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v78 = arith.constant 0 : index
    %v79 = arith.constant 1 : index
    %v80 = arith.constant 2000 : index
    %v88:7 = scf.for %v89 = %v78 to %v80 step %v79 iter_args(%v81 = %v38#4, %v82 = %v38#5, %v83 = %v38#6, %v84 = %v38#7, %v85 = %v38#8, %v86 = %v38#9, %v87 = %v38#16) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v90 = pulse.shift_phase %v82, %v87 : !pulse.tone, f64 -> !pulse.tone
      %v91 = arith.constant 0.148 : f64
      %v92 = arith.addf %v87, %v91 : f64
      %v93 = arith.constant 0.125 : f64
      %v94 = arith.constant 1.5707963267948966 : f64
      %v95 = pulse.shift_phase %v90, %v94 : !pulse.tone, f64 -> !pulse.tone
      %v96 = arith.constant 40 : i64
      %v97 = arith.constant 0.0 : f64
      %v98 = pulse.square %v96, %v93, %v97 : i64, f64, f64 -> !pulse.waveform
      %v99, %v100 = pulse.drive %v81, %v98, %v95 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v101 = arith.constant 1.5707963267948966 : f64
      %v102 = pulse.shift_phase %v100, %v101 : !pulse.tone, f64 -> !pulse.tone
      %v103 = arith.constant 0.25 : f64
      %v104 = arith.constant 40 : i64
      %v105 = arith.constant 0.0 : f64
      %v106 = pulse.square %v104, %v103, %v105 : i64, f64, f64 -> !pulse.waveform
      %v107, %v108 = pulse.drive %v83, %v106, %v84 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v99, %v102, %v107, %v108, %v85, %v86, %v92 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v109 = arith.constant 9003 : i64
    %v110 = pulse.duration_from_int %v109 : (i64) -> !pulse.duration
    %v111 = pulse.wait %v38#10, %v110 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v112 = arith.constant 100 : i64
    %v113 = arith.constant 0.257 : f64
    %v114 = arith.constant 0.0 : f64
    %v115 = pulse.square %v112, %v113, %v114 : i64, f64, f64 -> !pulse.waveform
    %v116, %v117, %v118 = pulse.readout %v111, %v115, %v38#11, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v119 = arith.constant 0 : index
    %v120 = arith.constant 1 : index
    %v121 = arith.constant 2000 : index
    %v129:7 = scf.for %v130 = %v119 to %v121 step %v120 iter_args(%v122 = %v88#2, %v123 = %v88#3, %v124 = %v38#2, %v125 = %v38#3, %v126 = %v38#14, %v127 = %v38#15, %v128 = %v88#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v131 = pulse.shift_phase %v123, %v128 : !pulse.tone, f64 -> !pulse.tone
      %v132 = arith.constant 0.428 : f64
      %v133 = arith.addf %v128, %v132 : f64
      %v134 = arith.constant 0.25 : f64
      %v135 = arith.constant 40 : i64
      %v136 = arith.constant 0.0 : f64
      %v137 = pulse.square %v135, %v134, %v136 : i64, f64, f64 -> !pulse.waveform
      %v138, %v139 = pulse.drive %v122, %v137, %v131 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v140 = arith.constant 0.15 : f64
      %v141 = arith.constant 40 : i64
      %v142 = arith.constant 0.0 : f64
      %v143 = pulse.square %v141, %v140, %v142 : i64, f64, f64 -> !pulse.waveform
      %v144, %v145 = pulse.drive %v124, %v143, %v125 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v146:2 = pulse.sync %v138, %v144 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v147 = arith.constant 24 : i64
      %v148 = arith.constant 0.0 : f64
      %v149 = pulse.square %v147, %v140, %v148 : i64, f64, f64 -> !pulse.waveform
      %v150, %v151 = pulse.drive %v146#0, %v149, %v139 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v152 = arith.constant 100 : i64
      %v153 = arith.constant 0.282 : f64
      %v154 = arith.constant 0.0 : f64
      %v155 = pulse.square %v152, %v153, %v154 : i64, f64, f64 -> !pulse.waveform
      %v156, %v157, %v158 = pulse.readout %v126, %v155, %v127, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v159 = pulse.is_set %v158 : !pulse.measurement -> i1
      %v160:4 = scf.if %v159 -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %v161 = arith.constant 20 : i64
        %v162 = arith.constant 0.225 : f64
        %v163 = arith.constant 0.0 : f64
        %v164 = pulse.square %v161, %v162, %v163 : i64, f64, f64 -> !pulse.waveform
        %v165, %v166 = pulse.drive %v146#1, %v164, %v145 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v150, %v151, %v165, %v166 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      } else {
        %v167 = arith.constant 24 : i64
        %v168 = arith.constant 0.182 : f64
        %v169 = arith.constant 0.0 : f64
        %v170 = pulse.square %v167, %v168, %v169 : i64, f64, f64 -> !pulse.waveform
        %v171, %v172 = pulse.drive %v146#1, %v170, %v145 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v173:2 = pulse.sync %v150, %v171 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
        %v174:2 = pulse.sync %v173#0, %v173#1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
        scf.yield %v174#0, %v151, %v174#1, %v172 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %v160#0, %v160#1, %v160#2, %v160#3, %v156, %v157, %v133 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 600 : i64}
    return
  }
}
