// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0, delay_cycles = 7>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0, delay_cycles = 1>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 0, delay_cycles = 1>, #pulse.line<readout, qudits = [3], controller = 0>], controllers = [#pulse.controller<grid_cycles = 3>]>} {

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
    %v18 = arith.constant 9000 : i64
    %v19 = pulse.duration_from_int %v18 : (i64) -> !pulse.duration
    %v20 = pulse.wait %v13, %v19 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v21 = arith.constant 40 : i64
    %v22 = arith.constant 0.336 : f64
    %v23 = arith.constant 0.0 : f64
    %v24 = pulse.square %v21, %v22, %v23 : i64, f64, f64 -> !pulse.waveform
    %v25, %v26 = pulse.drive %v20, %v24, %v14 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v27 = arith.constant 0 : index
    %v28 = arith.constant 1 : index
    %v29 = arith.constant 40 : index
    %v47:17 = scf.for %v48 = %v27 to %v29 step %v28 iter_args(%v30 = %v1, %v31 = %v2, %v32 = %v5, %v33 = %v6, %v34 = %v9, %v35 = %v10, %v36 = %v25, %v37 = %v26, %v38 = %v3, %v39 = %v4, %v40 = %v7, %v41 = %v8, %v42 = %v11, %v43 = %v12, %v44 = %v15, %v45 = %v16, %v46 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v49 = arith.constant 0 : index
      %v50 = arith.constant 1 : index
      %v51 = arith.constant 40 : index
      %v59:7 = scf.for %v60 = %v49 to %v51 step %v50 iter_args(%v52 = %v32, %v53 = %v33, %v54 = %v34, %v55 = %v35, %v56 = %v40, %v57 = %v41, %v58 = %v46) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
        %v61 = pulse.shift_phase %v53, %v58 : !pulse.tone, f64 -> !pulse.tone
        %v62 = arith.constant 0.486 : f64
        %v63 = arith.addf %v58, %v62 : f64
        %v64 = arith.constant 0.125 : f64
        %v65 = arith.constant 1.5707963267948966 : f64
        %v66 = pulse.shift_phase %v61, %v65 : !pulse.tone, f64 -> !pulse.tone
        %v67 = arith.constant 40 : i64
        %v68 = arith.constant 0.0 : f64
        %v69 = pulse.square %v67, %v64, %v68 : i64, f64, f64 -> !pulse.waveform
        %v70, %v71 = pulse.drive %v52, %v69, %v66 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v72 = arith.constant 1.5707963267948966 : f64
        %v73 = pulse.shift_phase %v71, %v72 : !pulse.tone, f64 -> !pulse.tone
        %v74 = arith.constant 0.25 : f64
        %v75 = arith.constant 40 : i64
        %v76 = arith.constant 0.0 : f64
        %v77 = pulse.square %v75, %v74, %v76 : i64, f64, f64 -> !pulse.waveform
        %v78, %v79 = pulse.drive %v54, %v77, %v55 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v70, %v73, %v78, %v79, %v56, %v57, %v63 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
      } {pulse.period_cycles = 240 : i64}
      scf.yield %v30, %v31, %v59#0, %v59#1, %v59#2, %v59#3, %v36, %v37, %v38, %v39, %v59#4, %v59#5, %v42, %v43, %v44, %v45, %v59#6 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v80 = arith.constant 0 : index
    %v81 = arith.constant 1 : index
    %v82 = arith.constant 2000 : index
    %v90:7 = scf.for %v91 = %v80 to %v82 step %v81 iter_args(%v83 = %v47#6, %v84 = %v47#7, %v85 = %v47#0, %v86 = %v47#1, %v87 = %v47#10, %v88 = %v47#11, %v89 = %v47#16) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v92 = pulse.shift_phase %v84, %v89 : !pulse.tone, f64 -> !pulse.tone
      %v93 = arith.constant 0.303 : f64
      %v94 = arith.addf %v89, %v93 : f64
      %v95 = arith.constant 0.125 : f64
      %v96 = arith.constant 1.5707963267948966 : f64
      %v97 = pulse.shift_phase %v92, %v96 : !pulse.tone, f64 -> !pulse.tone
      %v98 = arith.constant 40 : i64
      %v99 = arith.constant 0.0 : f64
      %v100 = pulse.square %v98, %v95, %v99 : i64, f64, f64 -> !pulse.waveform
      %v101, %v102 = pulse.drive %v83, %v100, %v97 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v103 = arith.constant 1.5707963267948966 : f64
      %v104 = pulse.shift_phase %v102, %v103 : !pulse.tone, f64 -> !pulse.tone
      %v105 = arith.constant 0.25 : f64
      %v106 = arith.constant 40 : i64
      %v107 = arith.constant 0.0 : f64
      %v108 = pulse.square %v106, %v105, %v107 : i64, f64, f64 -> !pulse.waveform
      %v109, %v110 = pulse.drive %v85, %v108, %v86 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v101, %v104, %v109, %v110, %v87, %v88, %v94 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v111 = arith.constant 0 : index
    %v112 = arith.constant 1 : index
    %v113 = arith.constant 3 : index
    %v131:17 = scf.for %v132 = %v111 to %v113 step %v112 iter_args(%v114 = %v90#2, %v115 = %v90#3, %v116 = %v47#2, %v117 = %v47#3, %v118 = %v47#4, %v119 = %v47#5, %v120 = %v90#0, %v121 = %v90#1, %v122 = %v47#8, %v123 = %v47#9, %v124 = %v90#4, %v125 = %v90#5, %v126 = %v47#12, %v127 = %v47#13, %v128 = %v47#14, %v129 = %v47#15, %v130 = %v90#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v133 = arith.constant 0 : index
      %v134 = arith.constant 1 : index
      %v135 = arith.constant 40 : index
      %v141:5 = scf.for %v142 = %v133 to %v135 step %v134 iter_args(%v136 = %v114, %v137 = %v115, %v138 = %v120, %v139 = %v121, %v140 = %v130) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
        %v143 = pulse.shift_phase %v137, %v140 : !pulse.tone, f64 -> !pulse.tone
        %v144 = arith.constant 0.221 : f64
        %v145 = arith.addf %v140, %v144 : f64
        %v146 = arith.constant 0.125 : f64
        %v147 = arith.constant 1.5707963267948966 : f64
        %v148 = pulse.shift_phase %v143, %v147 : !pulse.tone, f64 -> !pulse.tone
        %v149 = arith.constant 40 : i64
        %v150 = arith.constant 0.0 : f64
        %v151 = pulse.square %v149, %v146, %v150 : i64, f64, f64 -> !pulse.waveform
        %v152, %v153 = pulse.drive %v136, %v151, %v148 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v154 = arith.constant 1.5707963267948966 : f64
        %v155 = pulse.shift_phase %v153, %v154 : !pulse.tone, f64 -> !pulse.tone
        %v156 = arith.constant 0.25 : f64
        %v157 = arith.constant 40 : i64
        %v158 = arith.constant 0.0 : f64
        %v159 = pulse.square %v157, %v156, %v158 : i64, f64, f64 -> !pulse.waveform
        %v160, %v161 = pulse.drive %v138, %v159, %v139 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v152, %v155, %v160, %v161, %v145 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
      } {pulse.period_cycles = 4800 : i64}
      scf.yield %v141#0, %v141#1, %v116, %v117, %v118, %v119, %v141#2, %v141#3, %v122, %v123, %v124, %v125, %v126, %v127, %v128, %v129, %v141#4 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v162 = arith.constant 9003 : i64
    %v163 = pulse.duration_from_int %v162 : (i64) -> !pulse.duration
    %v164 = pulse.wait %v131#6, %v163 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v165 = arith.constant 40 : i64
    %v166 = arith.constant 0.069 : f64
    %v167 = arith.constant 0.0 : f64
    %v168 = pulse.square %v165, %v166, %v167 : i64, f64, f64 -> !pulse.waveform
    %v169, %v170 = pulse.drive %v164, %v168, %v131#7 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v171 = arith.constant 200 : i64
    %v172 = arith.constant 0.332 : f64
    %v173 = arith.constant 0.0 : f64
    %v174 = pulse.square %v171, %v172, %v173 : i64, f64, f64 -> !pulse.waveform
    %v175, %v176, %v177 = pulse.readout %v131#8, %v174, %v131#9, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
