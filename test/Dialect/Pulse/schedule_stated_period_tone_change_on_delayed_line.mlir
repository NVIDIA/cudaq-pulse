// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=3 max-readouts=2 readout-latency=30" --pulse-frame-changes --pulse-verify 2>/dev/null | FileCheck %s
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=3 max-readouts=2 readout-latency=30 alap" --pulse-frame-changes --pulse-verify > /dev/null 2>&1

// A loop that states a period of 240 cycles plays on qudit 1's drive line,
// which has a delay of 7 cycles, and changes the phase of its tone after the
// drive. A change of a tone stands on its line's timeline, which starts the
// line's delay late (the tone-changes pass): pulse-verify reads it that
// delay early, as it reads the drive. The line's last round is done with it
// at 563800 before the delay (563807 as played), and the ops after the loop
// on that line start at 563802 (563809 as played). (The loop starts where
// alap places it, at 84000 before the delay: each op takes the lane freed
// last of those free when it is ready, so the loops before it hold no lane
// it waits for; before, it started at 1559982.) Read
// without the delay on the change alone, the round was done at 2039789 and
// the program was refused where the 5000 rounds after it began written out;
// where they stayed a loop, pulse-verify did not read its start, and the
// same schedule passed.

// CHECK-LABEL: func.func @kernel
// CHECK: pulse.drive %{{.*}}period_cycles = array<i64: 240>, start_cycles = 84007 : i64
// CHECK: pulse.shift_phase %{{.*}}period_cycles = array<i64: 240>, start_cycles = 84047 : i64
// CHECK: } {pulse.period_cycles = 240 : i64}
// CHECK: pulse.drive %{{.*}}start_cycles = 563809 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1, delay_cycles = 7>, #pulse.line<readout, qudits = [1], controller = 1, delay_cycles = 1>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 1, delay_cycles = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 3>, #pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 1>]>} {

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
    %v26:5 = scf.for %v27 = %v18 to %v20 step %v19 iter_args(%v21 = %v5, %v22 = %v6, %v23 = %v1, %v24 = %v2, %v25 = %v17) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v28 = pulse.shift_phase %v22, %v25 : !pulse.tone, f64 -> !pulse.tone
      %v29 = arith.constant 0.281 : f64
      %v30 = arith.addf %v25, %v29 : f64
      %v31 = arith.constant 0.25 : f64
      %v32 = arith.constant 40 : i64
      %v33 = arith.constant 0.0 : f64
      %v34 = pulse.square %v32, %v31, %v33 : i64, f64, f64 -> !pulse.waveform
      %v35, %v36 = pulse.drive %v21, %v34, %v28 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v37 = arith.constant 0.125 : f64
      %v38 = arith.constant 1.5707963267948966 : f64
      %v39 = pulse.shift_phase %v24, %v38 : !pulse.tone, f64 -> !pulse.tone
      %v40 = arith.constant 40 : i64
      %v41 = arith.constant 0.0 : f64
      %v42 = pulse.square %v40, %v37, %v41 : i64, f64, f64 -> !pulse.waveform
      %v43, %v44 = pulse.drive %v23, %v42, %v39 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v45 = arith.constant 1.5707963267948966 : f64
      %v46 = pulse.shift_phase %v44, %v45 : !pulse.tone, f64 -> !pulse.tone
      %v47 = arith.constant 0 : index
      %v48 = arith.constant 1 : index
      %v49 = arith.constant 5 : index
      %v52:2 = scf.for %v53 = %v47 to %v49 step %v48 iter_args(%v50 = %v43, %v51 = %v46) -> (!pulse.drive_line, !pulse.tone) {
        %v54 = arith.constant 100 : i64
        %v55 = pulse.duration_from_int %v54 : (i64) -> !pulse.duration
        %v56 = pulse.wait %v50, %v55 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
        %v57 = arith.constant 16 : i64
        %v58 = arith.constant 0.078 : f64
        %v59 = arith.constant 0.0 : f64
        %v60 = pulse.square %v57, %v58, %v59 : i64, f64, f64 -> !pulse.waveform
        %v61, %v62 = pulse.drive %v56, %v60, %v51 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v63 = arith.constant 8 : i64
        %v64 = arith.constant 0.321 : f64
        %v65 = arith.constant 0.0 : f64
        %v66 = pulse.square %v63, %v64, %v65 : i64, f64, f64 -> !pulse.waveform
        %v67, %v68 = pulse.drive %v61, %v66, %v62 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        %v69 = arith.constant 24 : i64
        %v70 = arith.constant 0.132 : f64
        %v71 = arith.constant 0.0 : f64
        %v72 = pulse.square %v69, %v70, %v71 : i64, f64, f64 -> !pulse.waveform
        %v73, %v74 = pulse.drive %v67, %v72, %v68 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %v73, %v74 : !pulse.drive_line, !pulse.tone
      }
      scf.yield %v35, %v36, %v52#0, %v52#1, %v30 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v75 = arith.constant 702 : i64
    %v76 = pulse.duration_from_int %v75 : (i64) -> !pulse.duration
    %v77 = pulse.wait %v9, %v76 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v78 = arith.constant 40 : i64
    %v79 = arith.constant 0.28 : f64
    %v80 = arith.constant 0.0 : f64
    %v81 = pulse.square %v78, %v79, %v80 : i64, f64, f64 -> !pulse.waveform
    %v82, %v83 = pulse.drive %v77, %v81, %v10 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v84 = arith.constant 0 : index
    %v85 = arith.constant 1 : index
    %v86 = arith.constant 2000 : index
    %v94:7 = scf.for %v95 = %v84 to %v86 step %v85 iter_args(%v87 = %v26#0, %v88 = %v26#1, %v89 = %v82, %v90 = %v83, %v91 = %v11, %v92 = %v12, %v93 = %v26#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v96 = pulse.shift_phase %v88, %v93 : !pulse.tone, f64 -> !pulse.tone
      %v97 = arith.constant 0.057 : f64
      %v98 = arith.addf %v93, %v97 : f64
      %v99 = arith.constant 0.125 : f64
      %v100 = arith.constant 1.5707963267948966 : f64
      %v101 = pulse.shift_phase %v96, %v100 : !pulse.tone, f64 -> !pulse.tone
      %v102 = arith.constant 40 : i64
      %v103 = arith.constant 0.0 : f64
      %v104 = pulse.square %v102, %v99, %v103 : i64, f64, f64 -> !pulse.waveform
      %v105, %v106 = pulse.drive %v87, %v104, %v101 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v107 = arith.constant 1.5707963267948966 : f64
      %v108 = pulse.shift_phase %v106, %v107 : !pulse.tone, f64 -> !pulse.tone
      %v109 = arith.constant 0.25 : f64
      %v110 = arith.constant 40 : i64
      %v111 = arith.constant 0.0 : f64
      %v112 = pulse.square %v110, %v109, %v111 : i64, f64, f64 -> !pulse.waveform
      %v113, %v114 = pulse.drive %v89, %v112, %v90 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v115 = arith.constant 100 : i64
      %v116 = arith.constant 0.094 : f64
      %v117 = arith.constant 0.0 : f64
      %v118 = pulse.square %v115, %v116, %v117 : i64, f64, f64 -> !pulse.waveform
      %v119, %v120, %v121 = pulse.readout %v91, %v118, %v92, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %v105, %v108, %v113, %v114, %v119, %v120, %v98 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 240 : i64}
    %v122 = arith.constant 2001 : i64
    %v123 = pulse.duration_from_int %v122 : (i64) -> !pulse.duration
    %v124 = pulse.wait %v13, %v123 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v125 = arith.constant 24 : i64
    %v126 = arith.constant 0.319 : f64
    %v127 = arith.constant 0.0 : f64
    %v128 = pulse.square %v125, %v126, %v127 : i64, f64, f64 -> !pulse.waveform
    %v129, %v130 = pulse.drive %v124, %v128, %v14 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v131 = arith.constant 0 : index
    %v132 = arith.constant 1 : index
    %v133 = arith.constant 5000 : index
    %v139:5 = scf.for %v140 = %v131 to %v133 step %v132 iter_args(%v134 = %v94#0, %v135 = %v94#1, %v136 = %v26#2, %v137 = %v26#3, %v138 = %v94#6) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v141 = pulse.shift_phase %v135, %v138 : !pulse.tone, f64 -> !pulse.tone
      %v142 = arith.constant 0.285 : f64
      %v143 = arith.addf %v138, %v142 : f64
      %v144 = arith.constant 0.125 : f64
      %v145 = arith.constant 1.5707963267948966 : f64
      %v146 = pulse.shift_phase %v141, %v145 : !pulse.tone, f64 -> !pulse.tone
      %v147 = arith.constant 40 : i64
      %v148 = arith.constant 0.0 : f64
      %v149 = pulse.square %v147, %v144, %v148 : i64, f64, f64 -> !pulse.waveform
      %v150, %v151 = pulse.drive %v134, %v149, %v146 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v152 = arith.constant 1.5707963267948966 : f64
      %v153 = pulse.shift_phase %v151, %v152 : !pulse.tone, f64 -> !pulse.tone
      %v154 = arith.constant 0.25 : f64
      %v155 = arith.constant 40 : i64
      %v156 = arith.constant 0.0 : f64
      %v157 = pulse.square %v155, %v154, %v156 : i64, f64, f64 -> !pulse.waveform
      %v158, %v159 = pulse.drive %v136, %v157, %v137 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %v150, %v153, %v158, %v159, %v143 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v160 = arith.constant 0 : index
    %v161 = arith.constant 1 : index
    %v162 = arith.constant 600 : index
    %v168:5 = scf.for %v169 = %v160 to %v162 step %v161 iter_args(%v163 = %v139#2, %v164 = %v139#3, %v165 = %v139#0, %v166 = %v139#1, %v167 = %v139#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v170 = pulse.shift_phase %v164, %v167 : !pulse.tone, f64 -> !pulse.tone
      %v171 = arith.constant 0.05 : f64
      %v172 = arith.addf %v167, %v171 : f64
      %v173 = arith.constant 0.25 : f64
      %v174 = arith.constant 40 : i64
      %v175 = arith.constant 0.0 : f64
      %v176 = pulse.square %v174, %v173, %v175 : i64, f64, f64 -> !pulse.waveform
      %v177, %v178 = pulse.drive %v163, %v176, %v170 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v179 = arith.constant 0.125 : f64
      %v180 = arith.constant 1.5707963267948966 : f64
      %v181 = pulse.shift_phase %v166, %v180 : !pulse.tone, f64 -> !pulse.tone
      %v182 = arith.constant 40 : i64
      %v183 = arith.constant 0.0 : f64
      %v184 = pulse.square %v182, %v179, %v183 : i64, f64, f64 -> !pulse.waveform
      %v185, %v186 = pulse.drive %v165, %v184, %v181 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %v187 = arith.constant 1.5707963267948966 : f64
      %v188 = pulse.shift_phase %v186, %v187 : !pulse.tone, f64 -> !pulse.tone
      scf.yield %v177, %v178, %v185, %v188, %v172 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v189 = arith.constant 9002 : i64
    %v190 = pulse.duration_from_int %v189 : (i64) -> !pulse.duration
    %v191 = pulse.wait %v3, %v190 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v192 = arith.constant 200 : i64
    %v193 = arith.constant 0.389 : f64
    %v194 = arith.constant 0.0 : f64
    %v195 = pulse.square %v192, %v193, %v194 : i64, f64, f64 -> !pulse.waveform
    %v196, %v197, %v198 = pulse.readout %v191, %v195, %v4, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v199 = arith.constant 303 : i64
    %v200 = pulse.duration_from_int %v199 : (i64) -> !pulse.duration
    %v201 = pulse.wait %v7, %v200 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v202 = arith.constant 100 : i64
    %v203 = arith.constant 0.321 : f64
    %v204 = arith.constant 0.0 : f64
    %v205 = pulse.square %v202, %v203, %v204 : i64, f64, f64 -> !pulse.waveform
    %v206, %v207, %v208 = pulse.readout %v201, %v205, %v8, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v209 = arith.constant 303 : i64
    %v210 = pulse.duration_from_int %v209 : (i64) -> !pulse.duration
    %v211 = pulse.wait %v168#0, %v210 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v212 = arith.constant 40 : i64
    %v213 = arith.constant 0.218 : f64
    %v214 = arith.constant 0.0 : f64
    %v215 = pulse.square %v212, %v213, %v214 : i64, f64, f64 -> !pulse.waveform
    %v216, %v217 = pulse.drive %v211, %v215, %v168#1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
