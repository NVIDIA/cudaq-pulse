// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0, delay_cycles = 7>, #pulse.line<drive, qudits = [3], controller = 0, delay_cycles = 7>, #pulse.line<readout, qudits = [3], controller = 0>], controllers = [#pulse.controller<grid_cycles = 3, peer_latency_cycles = 45>]>} {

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
    %v18 = arith.constant 700 : i64
    %v19 = pulse.duration_from_int %v18 : (i64) -> !pulse.duration
    %v20 = pulse.wait %v5, %v19 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v21 = arith.constant 40 : i64
    %v22 = arith.constant 0.277 : f64
    %v23 = arith.constant 0.0 : f64
    %v24 = pulse.square %v21, %v22, %v23 : i64, f64, f64 -> !pulse.waveform
    %v25, %v26 = pulse.drive %v20, %v24, %v6 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v27 = arith.constant 0 : index
    %v28 = arith.constant 1 : index
    %v29 = arith.constant 3 : index
    %v47:17 = scf.for %v48 = %v27 to %v29 step %v28 iter_args(%v30 = %v1, %v31 = %v2, %v32 = %v25, %v33 = %v26, %v34 = %v9, %v35 = %v10, %v36 = %v13, %v37 = %v14, %v38 = %v3, %v39 = %v4, %v40 = %v7, %v41 = %v8, %v42 = %v11, %v43 = %v12, %v44 = %v15, %v45 = %v16, %v46 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v49 = arith.constant 0 : index
      %v50 = arith.constant 1 : index
      %v51 = arith.constant 200 : index
      %v57:5 = scf.for %v58 = %v49 to %v51 step %v50 iter_args(%v52 = %v36, %v53 = %v37, %v54 = %v30, %v55 = %v31, %v56 = %v46) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
        %v59 = pulse.shift_phase %v53, %v56 : !pulse.tone, f64 -> !pulse.tone
        %v60 = arith.constant 0.403 : f64
        %v61 = arith.addf %v56, %v60 : f64
        %v62 = arith.constant 0.125 : f64
        %v63 = arith.constant 1.5707963267948966 : f64
        %v64 = pulse.shift_phase %v59, %v63 : !pulse.tone, f64 -> !pulse.tone
        %v65 = arith.constant 40 : i64
        %v66 = arith.constant 0.0 : f64
        %v67 = pulse.square %v65, %v62, %v66 : i64, f64, f64 -> !pulse.waveform
        %v68, %v69 = pulse.drive %v52, %v67, %v64 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v70 = arith.constant 1.5707963267948966 : f64
        %v71 = pulse.shift_phase %v69, %v70 : !pulse.tone, f64 -> !pulse.tone
        %v72 = arith.constant 0.25 : f64
        %v73 = arith.constant 40 : i64
        %v74 = arith.constant 0.0 : f64
        %v75 = pulse.square %v73, %v72, %v74 : i64, f64, f64 -> !pulse.waveform
        %v76, %v77 = pulse.drive %v54, %v75, %v55 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v68, %v71, %v76, %v77, %v61 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
      }
      %v78 = arith.constant 200 : i64
      %v79 = arith.constant 0.256 : f64
      %v80 = arith.constant 0.0 : f64
      %v81 = pulse.square %v78, %v79, %v80 : i64, f64, f64 -> !pulse.waveform
      %v82, %v83, %v84 = pulse.readout %v44, %v81, %v45, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %v57#2, %v57#3, %v32, %v33, %v34, %v35, %v57#0, %v57#1, %v38, %v39, %v40, %v41, %v42, %v43, %v82, %v83, %v57#4 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 3600000 : i64}
    %v85 = arith.constant 0 : index
    %v86 = arith.constant 1 : index
    %v87 = arith.constant 600 : index
    %v95:7 = scf.for %v96 = %v85 to %v87 step %v86 iter_args(%v88 = %v47#0, %v89 = %v47#1, %v90 = %v47#4, %v91 = %v47#5, %v92 = %v47#8, %v93 = %v47#9, %v94 = %v47#16) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v97 = pulse.shift_phase %v89, %v94 : !pulse.tone, f64 -> !pulse.tone
      %v98 = arith.constant 0.422 : f64
      %v99 = arith.addf %v94, %v98 : f64
      %v100 = arith.constant 0.125 : f64
      %v101 = arith.constant 1.5707963267948966 : f64
      %v102 = pulse.shift_phase %v97, %v101 : !pulse.tone, f64 -> !pulse.tone
      %v103 = arith.constant 40 : i64
      %v104 = arith.constant 0.0 : f64
      %v105 = pulse.square %v103, %v100, %v104 : i64, f64, f64 -> !pulse.waveform
      %v106, %v107 = pulse.drive %v88, %v105, %v102 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v108 = arith.constant 1.5707963267948966 : f64
      %v109 = pulse.shift_phase %v107, %v108 : !pulse.tone, f64 -> !pulse.tone
      %v110 = arith.constant 0.25 : f64
      %v111 = arith.constant 40 : i64
      %v112 = arith.constant 0.0 : f64
      %v113 = pulse.square %v111, %v110, %v112 : i64, f64, f64 -> !pulse.waveform
      %v114, %v115 = pulse.drive %v90, %v113, %v91 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v106, %v109, %v114, %v115, %v92, %v93, %v99 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 600 : i64}
    %v116 = arith.constant 0 : index
    %v117 = arith.constant 1 : index
    %v118 = arith.constant 600 : index
    %v126:7 = scf.for %v127 = %v116 to %v118 step %v117 iter_args(%v119 = %v95#0, %v120 = %v95#1, %v121 = %v47#6, %v122 = %v47#7, %v123 = %v95#4, %v124 = %v95#5, %v125 = %v95#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v128 = pulse.shift_phase %v120, %v125 : !pulse.tone, f64 -> !pulse.tone
      %v129 = arith.constant 0.054 : f64
      %v130 = arith.addf %v125, %v129 : f64
      %v131 = arith.constant 0.125 : f64
      %v132 = arith.constant 1.5707963267948966 : f64
      %v133 = pulse.shift_phase %v122, %v132 : !pulse.tone, f64 -> !pulse.tone
      %v134 = arith.constant 40 : i64
      %v135 = arith.constant 0.0 : f64
      %v136 = pulse.square %v134, %v131, %v135 : i64, f64, f64 -> !pulse.waveform
      %v137, %v138 = pulse.drive %v121, %v136, %v133 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v139 = arith.constant 1.5707963267948966 : f64
      %v140 = pulse.shift_phase %v138, %v139 : !pulse.tone, f64 -> !pulse.tone
      %v141 = arith.constant 0.15 : f64
      %v142 = arith.constant 40 : i64
      %v143 = arith.constant 0.0 : f64
      %v144 = pulse.square %v142, %v141, %v143 : i64, f64, f64 -> !pulse.waveform
      %v145, %v146 = pulse.drive %v119, %v144, %v128 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v147:2 = pulse.sync %v137, %v145 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v148 = arith.constant 24 : i64
      %v149 = arith.constant 0.0 : f64
      %v150 = pulse.square %v148, %v141, %v149 : i64, f64, f64 -> !pulse.waveform
      %v151, %v152 = pulse.drive %v147#0, %v150, %v140 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v153 = arith.constant 0.15 : f64
      %v154 = arith.constant 40 : i64
      %v155 = arith.constant 0.0 : f64
      %v156 = pulse.square %v154, %v153, %v155 : i64, f64, f64 -> !pulse.waveform
      %v157, %v158 = pulse.drive %v147#1, %v156, %v146 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v159:2 = pulse.sync %v151, %v157 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v160 = arith.constant 24 : i64
      %v161 = arith.constant 0.0 : f64
      %v162 = pulse.square %v160, %v153, %v161 : i64, f64, f64 -> !pulse.waveform
      %v163, %v164 = pulse.drive %v159#0, %v162, %v152 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v165 = arith.constant 200 : i64
      %v166 = arith.constant 0.213 : f64
      %v167 = arith.constant 0.0 : f64
      %v168 = pulse.square %v165, %v166, %v167 : i64, f64, f64 -> !pulse.waveform
      %v169, %v170, %v171 = pulse.readout %v123, %v168, %v124, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v172 = pulse.is_set %v171 : !pulse.measurement -> i1
      %v173:2 = scf.if %v172 -> (!pulse.drive_line, !pulse.tone) {
        scf.yield %v163, %v164 : !pulse.drive_line, !pulse.tone
      } else {
        %v174 = arith.constant 0.125 : f64
        %v175 = arith.constant 1.5707963267948966 : f64
        %v176 = pulse.shift_phase %v164, %v175 : !pulse.tone, f64 -> !pulse.tone
        %v177 = arith.constant 40 : i64
        %v178 = arith.constant 0.0 : f64
        %v179 = pulse.square %v177, %v174, %v178 : i64, f64, f64 -> !pulse.waveform
        %v180, %v181 = pulse.drive %v163, %v179, %v176 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v182 = arith.constant 1.5707963267948966 : f64
        %v183 = pulse.shift_phase %v181, %v182 : !pulse.tone, f64 -> !pulse.tone
        %v184 = arith.constant 0.25 : f64
        %v185 = arith.constant 40 : i64
        %v186 = arith.constant 0.0 : f64
        %v187 = pulse.square %v185, %v184, %v186 : i64, f64, f64 -> !pulse.waveform
        %v188, %v189 = pulse.drive %v180, %v187, %v183 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v190 = arith.constant 0.2 : f64
        %v191 = arith.constant 24 : i64
        %v192 = arith.constant 0.0 : f64
        %v193 = pulse.square %v191, %v190, %v192 : i64, f64, f64 -> !pulse.waveform
        %v194, %v195 = pulse.drive %v188, %v193, %v189 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v196 = arith.constant 16 : i64
        %v197 = pulse.duration_from_int %v196 : (i64) -> !pulse.duration
        %v198 = pulse.wait %v194, %v197 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        %v199 = arith.constant 24 : i64
        %v200 = arith.constant 0.0 : f64
        %v201 = pulse.square %v199, %v190, %v200 : i64, f64, f64 -> !pulse.waveform
        %v202, %v203 = pulse.drive %v198, %v201, %v195 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v202, %v203 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v159#1, %v158, %v173#0, %v173#1, %v169, %v170, %v130 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 360 : i64}
    return
  }
}
