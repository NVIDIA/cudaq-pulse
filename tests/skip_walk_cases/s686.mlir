// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 1, delay_cycles = 1>, #pulse.line<readout, qudits = [0], controller = 1>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 1>, #pulse.line<readout, qudits = [2], controller = 1>, #pulse.line<drive, qudits = [3], controller = 0, delay_cycles = 1>, #pulse.line<readout, qudits = [3], controller = 0>], controllers = [#pulse.controller<grid_cycles = 4>, #pulse.controller<grid_cycles = 3>]>} {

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
    %v18 = arith.constant 303 : i64
    %v19 = pulse.duration_from_int %v18 : (i64) -> !pulse.duration
    %v20 = pulse.wait %v7, %v19 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v21 = arith.constant 40 : i64
    %v22 = arith.constant 0.172 : f64
    %v23 = arith.constant 0.0 : f64
    %v24 = pulse.square %v21, %v22, %v23 : i64, f64, f64 -> !pulse.waveform
    %v25, %v26, %v27 = pulse.readout %v20, %v24, %v8, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v28 = arith.constant 0 : index
    %v29 = arith.constant 1 : index
    %v30 = arith.constant 3 : index
    %v48:17 = scf.for %v49 = %v28 to %v30 step %v29 iter_args(%v31 = %v1, %v32 = %v2, %v33 = %v5, %v34 = %v6, %v35 = %v9, %v36 = %v10, %v37 = %v13, %v38 = %v14, %v39 = %v3, %v40 = %v4, %v41 = %v25, %v42 = %v26, %v43 = %v11, %v44 = %v12, %v45 = %v15, %v46 = %v16, %v47 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v50 = arith.constant 0 : index
      %v51 = arith.constant 1 : index
      %v52 = arith.constant 40 : index
      %v58:5 = scf.for %v59 = %v50 to %v52 step %v51 iter_args(%v53 = %v31, %v54 = %v32, %v55 = %v37, %v56 = %v38, %v57 = %v47) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
        %v60 = pulse.shift_phase %v54, %v57 : !pulse.tone, f64 -> !pulse.tone
        %v61 = arith.constant 0.035 : f64
        %v62 = arith.addf %v57, %v61 : f64
        %v63 = arith.constant 0.125 : f64
        %v64 = arith.constant 1.5707963267948966 : f64
        %v65 = pulse.shift_phase %v60, %v64 : !pulse.tone, f64 -> !pulse.tone
        %v66 = arith.constant 40 : i64
        %v67 = arith.constant 0.0 : f64
        %v68 = pulse.square %v66, %v63, %v67 : i64, f64, f64 -> !pulse.waveform
        %v69, %v70 = pulse.drive %v53, %v68, %v65 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v71 = arith.constant 1.5707963267948966 : f64
        %v72 = pulse.shift_phase %v70, %v71 : !pulse.tone, f64 -> !pulse.tone
        %v73 = arith.constant 0.25 : f64
        %v74 = arith.constant 40 : i64
        %v75 = arith.constant 0.0 : f64
        %v76 = pulse.square %v74, %v73, %v75 : i64, f64, f64 -> !pulse.waveform
        %v77, %v78 = pulse.drive %v55, %v76, %v56 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v69, %v72, %v77, %v78, %v62 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
      }
      %v79 = arith.constant 40 : i64
      %v80 = arith.constant 0.268 : f64
      %v81 = arith.constant 0.0 : f64
      %v82 = pulse.square %v79, %v80, %v81 : i64, f64, f64 -> !pulse.waveform
      %v83, %v84, %v85 = pulse.readout %v39, %v82, %v40, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %v58#0, %v58#1, %v33, %v34, %v35, %v36, %v58#2, %v58#3, %v83, %v84, %v41, %v42, %v43, %v44, %v45, %v46, %v58#4 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 3600000 : i64}
    %v86 = arith.constant 9003 : i64
    %v87 = pulse.duration_from_int %v86 : (i64) -> !pulse.duration
    %v88 = pulse.wait %v48#8, %v87 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v89 = arith.constant 200 : i64
    %v90 = arith.constant 0.337 : f64
    %v91 = arith.constant 0.0 : f64
    %v92 = pulse.square %v89, %v90, %v91 : i64, f64, f64 -> !pulse.waveform
    %v93, %v94, %v95 = pulse.readout %v88, %v92, %v48#9, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v96 = arith.constant 0 : index
    %v97 = arith.constant 1 : index
    %v98 = arith.constant 600 : index
    %v104:5 = scf.for %v105 = %v96 to %v98 step %v97 iter_args(%v99 = %v48#0, %v100 = %v48#1, %v101 = %v48#6, %v102 = %v48#7, %v103 = %v48#16) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v106 = pulse.shift_phase %v100, %v103 : !pulse.tone, f64 -> !pulse.tone
      %v107 = arith.constant 0.364 : f64
      %v108 = arith.addf %v103, %v107 : f64
      %v109 = arith.constant 0.21 : f64
      %v110:2 = pulse.sync %v99, %v101 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v111 = arith.constant 120 : i64
      %v112 = arith.constant 0.0 : f64
      %v113 = pulse.square %v111, %v109, %v112 : i64, f64, f64 -> !pulse.waveform
      %v114, %v115 = pulse.drive %v110#1, %v113, %v102 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v116:2 = pulse.sync %v110#0, %v114 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v117 = arith.constant 0.2 : f64
      %v118:2 = pulse.sync %v116#0, %v116#1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v119 = arith.constant 96 : i64
      %v120 = arith.constant 0.0 : f64
      %v121 = pulse.square %v119, %v117, %v120 : i64, f64, f64 -> !pulse.waveform
      %v122, %v123 = pulse.drive %v118#1, %v121, %v115 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v124:2 = pulse.sync %v118#0, %v122 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
      %v125 = arith.constant 0.25 : f64
      %v126 = arith.constant 40 : i64
      %v127 = arith.constant 0.0 : f64
      %v128 = pulse.square %v126, %v125, %v127 : i64, f64, f64 -> !pulse.waveform
      %v129, %v130 = pulse.drive %v124#1, %v128, %v123 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v124#0, %v106, %v129, %v130, %v108 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    } {pulse.period_cycles = 1200 : i64}
    %v131 = arith.constant 300 : i64
    %v132 = pulse.duration_from_int %v131 : (i64) -> !pulse.duration
    %v133 = pulse.wait %v93, %v132 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v134 = arith.constant 200 : i64
    %v135 = arith.constant 0.234 : f64
    %v136 = arith.constant 0.0 : f64
    %v137 = pulse.square %v134, %v135, %v136 : i64, f64, f64 -> !pulse.waveform
    %v138, %v139, %v140 = pulse.readout %v133, %v137, %v94, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v141 = arith.constant 2000 : i64
    %v142 = pulse.duration_from_int %v141 : (i64) -> !pulse.duration
    %v143 = pulse.wait %v48#2, %v142 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v144 = arith.constant 40 : i64
    %v145 = arith.constant 0.117 : f64
    %v146 = arith.constant 0.0 : f64
    %v147 = pulse.square %v144, %v145, %v146 : i64, f64, f64 -> !pulse.waveform
    %v148, %v149 = pulse.drive %v143, %v147, %v48#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v150 = arith.constant 0 : index
    %v151 = arith.constant 1 : index
    %v152 = arith.constant 2000 : index
    %v158:5 = scf.for %v159 = %v150 to %v152 step %v151 iter_args(%v153 = %v148, %v154 = %v149, %v155 = %v104#0, %v156 = %v104#1, %v157 = %v104#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v160 = pulse.shift_phase %v154, %v157 : !pulse.tone, f64 -> !pulse.tone
      %v161 = arith.constant 0.117 : f64
      %v162 = arith.addf %v157, %v161 : f64
      %v163 = arith.constant 0.25 : f64
      %v164 = arith.constant 40 : i64
      %v165 = arith.constant 0.0 : f64
      %v166 = pulse.square %v164, %v163, %v165 : i64, f64, f64 -> !pulse.waveform
      %v167, %v168 = pulse.drive %v153, %v166, %v160 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v169 = arith.constant 0.125 : f64
      %v170 = arith.constant 1.5707963267948966 : f64
      %v171 = pulse.shift_phase %v156, %v170 : !pulse.tone, f64 -> !pulse.tone
      %v172 = arith.constant 40 : i64
      %v173 = arith.constant 0.0 : f64
      %v174 = pulse.square %v172, %v169, %v173 : i64, f64, f64 -> !pulse.waveform
      %v175, %v176 = pulse.drive %v155, %v174, %v171 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v177 = arith.constant 1.5707963267948966 : f64
      %v178 = pulse.shift_phase %v176, %v177 : !pulse.tone, f64 -> !pulse.tone
      scf.yield %v167, %v168, %v175, %v178, %v162 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v179 = arith.constant 300 : i64
    %v180 = pulse.duration_from_int %v179 : (i64) -> !pulse.duration
    %v181 = pulse.wait %v158#0, %v180 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v182 = arith.constant 24 : i64
    %v183 = arith.constant 0.096 : f64
    %v184 = arith.constant 0.0 : f64
    %v185 = pulse.square %v182, %v183, %v184 : i64, f64, f64 -> !pulse.waveform
    %v186, %v187 = pulse.drive %v181, %v185, %v158#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v188 = arith.constant 2003 : i64
    %v189 = pulse.duration_from_int %v188 : (i64) -> !pulse.duration
    %v190 = pulse.wait %v48#14, %v189 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v191 = arith.constant 100 : i64
    %v192 = arith.constant 0.362 : f64
    %v193 = arith.constant 0.0 : f64
    %v194 = pulse.square %v191, %v192, %v193 : i64, f64, f64 -> !pulse.waveform
    %v195, %v196, %v197 = pulse.readout %v190, %v194, %v48#15, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v198 = arith.constant 40 : i64
    %v199 = arith.constant 0.202 : f64
    %v200 = arith.constant 0.0 : f64
    %v201 = pulse.square %v198, %v199, %v200 : i64, f64, f64 -> !pulse.waveform
    %v202, %v203, %v204 = pulse.readout %v138, %v201, %v139, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
