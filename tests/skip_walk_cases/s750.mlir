// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0, delay_cycles = 3>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [1], controller = 0>, #pulse.line<drive, qudits = [2], controller = 1>, #pulse.line<readout, qudits = [2], controller = 1>], controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 1, peer_latency_cycles = 45>, #pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 2>]>} {
  func.func private @cx_tuned(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone, %l1: !pulse.drive_line, %t1: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 120 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1:2 = pulse.sync %l0, %l1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %v2 = arith.constant 120 : i64
    %v3 = arith.constant 0.0 : f64
    %v4 = pulse.square %v2, %amplitude, %v3 : i64, f64, f64 -> !pulse.waveform
    %v5, %v6 = pulse.drive %v1#1, %v4, %t1 <{duration_cycles = 120 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v7:2 = pulse.sync %v1#0, %v5 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    return %v7#0, %t0, %v7#1, %v6 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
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
  func.func private @twice(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1 = arith.constant 24 : i64
    %v2 = arith.constant 0.0 : f64
    %v3 = pulse.square %v1, %amplitude, %v2 : i64, f64, f64 -> !pulse.waveform
    %v4, %v5 = pulse.drive %l0, %v3, %t0 <{duration_cycles = 24 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v6 = arith.constant 16 : i64
    %v7 = pulse.duration_from_int %v6 : (i64) -> !pulse.duration
    %v8 = pulse.wait %v4, %v7 <{duration_cycles = 16 : i64, start_cycles = 24 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v9 = arith.constant 24 : i64
    %v10 = arith.constant 0.0 : f64
    %v11 = pulse.square %v9, %amplitude, %v10 : i64, f64, f64 -> !pulse.waveform
    %v12, %v13 = pulse.drive %v8, %v11, %v5 <{duration_cycles = 24 : i64, start_cycles = 40 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %v12, %v13 : !pulse.drive_line, !pulse.tone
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
    %v14 = arith.constant 0 : index
    %v15 = arith.constant 1 : index
    %v16 = arith.constant 600 : index
    %v24:7 = scf.for %v25 = %v14 to %v16 step %v15 iter_args(%v17 = %v5, %v18 = %v6, %v19 = %v9, %v20 = %v10, %v21 = %v3, %v22 = %v4, %v23 = %v13) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v26 = pulse.shift_phase %v18, %v23 : !pulse.tone, f64 -> !pulse.tone
      %v27 = arith.constant 0.028 : f64
      %v28 = arith.addf %v23, %v27 : f64
      %v29 = arith.constant 0.125 : f64
      %v30:2 = pulse.call @h(%v29, %v17, %v26) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v31 = arith.constant 0.25 : f64
      %v32:2 = pulse.call @x(%v31, %v19, %v20) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v33 = arith.constant 0 : index
      %v34 = arith.constant 1 : index
      %v35 = arith.constant 7 : index
      %v40:4 = scf.for %v41 = %v33 to %v35 step %v34 iter_args(%v36 = %v30#0, %v37 = %v30#1, %v38 = %v32#0, %v39 = %v32#1) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %v42 = arith.constant 40 : i64
        %v43 = pulse.duration_from_int %v42 : (i64) -> !pulse.duration
        %v44 = pulse.wait %v38, %v43 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        %v45 = arith.constant 24 : i64
        %v46 = arith.constant 0.282 : f64
        %v47 = arith.constant 0.0 : f64
        %v48 = pulse.square %v45, %v46, %v47 : i64, f64, f64 -> !pulse.waveform
        %v49, %v50 = pulse.drive %v36, %v48, %v37 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v51 = arith.constant 24 : i64
        %v52 = arith.constant 0.22 : f64
        %v53 = arith.constant 0.0 : f64
        %v54 = pulse.square %v51, %v52, %v53 : i64, f64, f64 -> !pulse.waveform
        %v55, %v56 = pulse.drive %v44, %v54, %v39 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v57 = arith.constant 41 : i64
        %v58 = arith.constant 0.151 : f64
        %v59 = arith.constant 0.0 : f64
        %v60 = pulse.square %v57, %v58, %v59 : i64, f64, f64 -> !pulse.waveform
        %v61, %v62 = pulse.drive %v49, %v60, %v50 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v61, %v62, %v55, %v56 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %v40#0, %v40#1, %v40#2, %v40#3, %v21, %v22, %v28 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v63 = arith.constant 2002 : i64
    %v64 = pulse.duration_from_int %v63 : (i64) -> !pulse.duration
    %v65 = pulse.wait %v11, %v64 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v66 = arith.constant 40 : i64
    %v67 = arith.constant 0.367 : f64
    %v68 = arith.constant 0.0 : f64
    %v69 = pulse.square %v66, %v67, %v68 : i64, f64, f64 -> !pulse.waveform
    %v70, %v71, %v72 = pulse.readout %v65, %v69, %v12, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v73 = arith.constant 9003 : i64
    %v74 = pulse.duration_from_int %v73 : (i64) -> !pulse.duration
    %v75 = pulse.wait %v7, %v74 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v76 = arith.constant 200 : i64
    %v77 = arith.constant 0.344 : f64
    %v78 = arith.constant 0.0 : f64
    %v79 = pulse.square %v76, %v77, %v78 : i64, f64, f64 -> !pulse.waveform
    %v80, %v81, %v82 = pulse.readout %v75, %v79, %v8, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v83 = arith.constant 0 : index
    %v84 = arith.constant 1 : index
    %v85 = arith.constant 600 : index
    %v91:5 = scf.for %v92 = %v83 to %v85 step %v84 iter_args(%v86 = %v1, %v87 = %v2, %v88 = %v24#2, %v89 = %v24#3, %v90 = %v24#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v93 = pulse.shift_phase %v87, %v90 : !pulse.tone, f64 -> !pulse.tone
      %v94 = arith.constant 0.215 : f64
      %v95 = arith.addf %v90, %v94 : f64
      %v96 = arith.constant 0.2 : f64
      %v97:2 = pulse.call @twice(%v96, %v88, %v89) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v98 = arith.constant 0.21 : f64
      %v99:4 = pulse.call @cx_tuned(%v98, %v97#0, %v97#1, %v86, %v93) : (f64, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
      scf.yield %v99#2, %v99#3, %v99#0, %v99#1, %v95 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v100 = arith.constant 301 : i64
    %v101 = pulse.duration_from_int %v100 : (i64) -> !pulse.duration
    %v102 = pulse.wait %v70, %v101 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v103 = arith.constant 40 : i64
    %v104 = arith.constant 0.286 : f64
    %v105 = arith.constant 0.0 : f64
    %v106 = pulse.square %v103, %v104, %v105 : i64, f64, f64 -> !pulse.waveform
    %v107, %v108, %v109 = pulse.readout %v102, %v106, %v71, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v110 = arith.constant 0 : index
    %v111 = arith.constant 1 : index
    %v112 = arith.constant 2000 : index
    %v118:5 = scf.for %v119 = %v110 to %v112 step %v111 iter_args(%v113 = %v91#2, %v114 = %v91#3, %v115 = %v91#0, %v116 = %v91#1, %v117 = %v91#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v120 = pulse.shift_phase %v114, %v117 : !pulse.tone, f64 -> !pulse.tone
      %v121 = arith.constant 0.272 : f64
      %v122 = arith.addf %v117, %v121 : f64
      %v123 = arith.constant 0.125 : f64
      %v124:2 = pulse.call @h(%v123, %v113, %v120) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v125 = arith.constant 0.25 : f64
      %v126:2 = pulse.call @x(%v125, %v115, %v116) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v127 = arith.constant 0 : index
      %v128 = arith.constant 1 : index
      %v129 = arith.constant 20 : index
      %v132:2 = scf.for %v133 = %v127 to %v129 step %v128 iter_args(%v130 = %v126#0, %v131 = %v126#1) -> (!pulse.drive_line, !pulse.tone) {
        %v134 = arith.constant 2.238 : f64
        %v135 = pulse.shift_phase %v131, %v134 : !pulse.tone, f64 -> !pulse.tone
        %v136 = arith.constant 66 : i64
        %v137 = arith.constant 0.223 : f64
        %v138 = arith.constant 0.0 : f64
        %v139 = pulse.square %v136, %v137, %v138 : i64, f64, f64 -> !pulse.waveform
        %v140, %v141 = pulse.drive %v130, %v139, %v135 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v142 = arith.constant 0.25 : f64
        %v143:2 = pulse.call @x(%v142, %v140, %v141) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %v144 = arith.constant 100 : i64
        %v145 = arith.constant 0.161 : f64
        %v146 = arith.constant 0.0 : f64
        %v147 = pulse.square %v144, %v145, %v146 : i64, f64, f64 -> !pulse.waveform
        %v148, %v149 = pulse.drive %v143#0, %v147, %v143#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v150 = arith.constant 20 : i64
        %v151 = arith.constant 0.271 : f64
        %v152 = arith.constant 0.0 : f64
        %v153 = pulse.square %v150, %v151, %v152 : i64, f64, f64 -> !pulse.waveform
        %v154, %v155 = pulse.drive %v148, %v153, %v149 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v154, %v155 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v124#0, %v124#1, %v132#0, %v132#1, %v122 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v156 = arith.constant 0 : index
    %v157 = arith.constant 1 : index
    %v158 = arith.constant 2000 : index
    %v166:7 = scf.for %v167 = %v156 to %v158 step %v157 iter_args(%v159 = %v118#0, %v160 = %v118#1, %v161 = %v118#2, %v162 = %v118#3, %v163 = %v24#4, %v164 = %v24#5, %v165 = %v118#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v168 = pulse.shift_phase %v160, %v165 : !pulse.tone, f64 -> !pulse.tone
      %v169 = arith.constant 0.263 : f64
      %v170 = arith.addf %v165, %v169 : f64
      %v171 = arith.constant 0.125 : f64
      %v172:2 = pulse.call @h(%v171, %v159, %v168) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v173 = arith.constant 0.25 : f64
      %v174:2 = pulse.call @x(%v173, %v161, %v162) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v175 = arith.constant 40 : i64
      %v176 = arith.constant 0.33 : f64
      %v177 = arith.constant 0.0 : f64
      %v178 = pulse.square %v175, %v176, %v177 : i64, f64, f64 -> !pulse.waveform
      %v179, %v180, %v181 = pulse.readout %v163, %v178, %v164, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %v182 = pulse.is_set %v181 : !pulse.measurement -> i1
      %v183:2 = scf.if %v182 -> (!pulse.drive_line, !pulse.tone) {
        %v184 = arith.constant 12 : i64
        %v185 = arith.constant 0.363 : f64
        %v186 = arith.constant 0.0 : f64
        %v187 = pulse.square %v184, %v185, %v186 : i64, f64, f64 -> !pulse.waveform
        %v188, %v189 = pulse.drive %v174#0, %v187, %v174#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v188, %v189 : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %v174#0, %v174#1 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v172#0, %v172#1, %v183#0, %v183#1, %v179, %v180, %v170 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    }
    %v190 = arith.constant 303 : i64
    %v191 = pulse.duration_from_int %v190 : (i64) -> !pulse.duration
    %v192 = pulse.wait %v24#0, %v191 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v193 = arith.constant 40 : i64
    %v194 = arith.constant 0.146 : f64
    %v195 = arith.constant 0.0 : f64
    %v196 = pulse.square %v193, %v194, %v195 : i64, f64, f64 -> !pulse.waveform
    %v197, %v198 = pulse.drive %v192, %v196, %v24#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v199 = arith.constant 703 : i64
    %v200 = pulse.duration_from_int %v199 : (i64) -> !pulse.duration
    %v201 = pulse.wait %v166#0, %v200 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v202 = arith.constant 24 : i64
    %v203 = arith.constant 0.113 : f64
    %v204 = arith.constant 0.0 : f64
    %v205 = pulse.square %v202, %v203, %v204 : i64, f64, f64 -> !pulse.waveform
    %v206, %v207 = pulse.drive %v201, %v205, %v166#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
