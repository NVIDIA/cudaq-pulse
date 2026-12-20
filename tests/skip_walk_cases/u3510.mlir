// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0, delay_cycles = 7>, #pulse.line<readout, qudits = [0], controller = 0, delay_cycles = 3>, #pulse.line<drive, qudits = [1], controller = 1, delay_cycles = 1>, #pulse.line<readout, qudits = [1], controller = 1, delay_cycles = 7>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 1>, #pulse.controller<grid_cycles = 2, start_uncertainty_cycles = 2>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    %v1, %v2 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %v3, %v4 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %v5, %v6 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %v7, %v8 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %v9, %v10 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %v11, %v12 = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!r, !t)
    %v13, %v14 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
    %v15, %v16 = pulse.get_readout_line %q3 : (!pulse.qudit) -> (!r, !t)
    %v17 = arith.constant 0 : i64
    %v18 = pulse.duration_from_int %v17 : (i64) -> !pulse.duration
    %v19 = pulse.wait %v5, %v18 : (!d, !pulse.duration) -> !d
    %v20 = arith.constant 100 : i64
    %v21 = arith.constant 0.25 : f64
    %v22 = arith.constant 0.0 : f64
    %v23 = pulse.square %v20, %v21, %v22 : i64, f64, f64 -> !w
    %v24, %v25 = pulse.drive %v19, %v23, %v6 : !d, !w, !t -> !d, !t
    %v26 = arith.constant 24 : i64
    %v27 = arith.constant 0.25 : f64
    %v28 = arith.constant 0.0 : f64
    %v29 = pulse.square %v26, %v27, %v28 : i64, f64, f64 -> !w
    %v30, %v31 = pulse.drive %v24, %v29, %v25 : !d, !w, !t -> !d, !t
    %v32 = arith.constant 100 : i64
    %v33 = arith.constant 0.25 : f64
    %v34 = arith.constant 0.0 : f64
    %v35 = pulse.square %v32, %v33, %v34 : i64, f64, f64 -> !w
    %v36, %v37 = pulse.drive %v30, %v35, %v31 : !d, !w, !t -> !d, !t
    %v38 = arith.constant 100 : i64
    %v39 = arith.constant 0.25 : f64
    %v40 = arith.constant 0.0 : f64
    %v41 = pulse.square %v38, %v39, %v40 : i64, f64, f64 -> !w
    %v42, %v43 = pulse.drive %v36, %v41, %v37 : !d, !w, !t -> !d, !t
    %v44 = arith.constant 24 : i64
    %v45 = arith.constant 0.25 : f64
    %v46 = arith.constant 0.0 : f64
    %v47 = pulse.square %v44, %v45, %v46 : i64, f64, f64 -> !w
    %v48, %v49 = pulse.drive %v42, %v47, %v43 : !d, !w, !t -> !d, !t
    %v50 = arith.constant 100 : i64
    %v51 = arith.constant 0.25 : f64
    %v52 = arith.constant 0.0 : f64
    %v53 = pulse.square %v50, %v51, %v52 : i64, f64, f64 -> !w
    %v54, %v55 = pulse.drive %v48, %v53, %v49 : !d, !w, !t -> !d, !t
    %v56 = arith.constant 40 : i64
    %v57 = arith.constant 0.25 : f64
    %v58 = arith.constant 0.0 : f64
    %v59 = pulse.square %v56, %v57, %v58 : i64, f64, f64 -> !w
    %v60, %v61 = pulse.drive %v54, %v59, %v55 : !d, !w, !t -> !d, !t
    %v62 = arith.constant 100 : i64
    %v63 = arith.constant 0.25 : f64
    %v64 = arith.constant 0.0 : f64
    %v65 = pulse.square %v62, %v63, %v64 : i64, f64, f64 -> !w
    %v66, %v67 = pulse.drive %v60, %v65, %v61 : !d, !w, !t -> !d, !t
    %v68 = arith.constant 0.0 : f64
    %v69 = arith.constant 0 : index
    %v70 = arith.constant 1 : index
    %v71 = arith.constant 5 : index
    %v79:7 = scf.for %v80 = %v69 to %v71 step %v70 iter_args(%v72 = %v1, %v73 = %v2, %v74 = %v66, %v75 = %v67, %v76 = %v13, %v77 = %v14, %v78 = %v68) -> (!d, !t, !d, !t, !d, !t, f64) {
      %v81 = arith.constant 0.284 : f64
      %v82 = arith.addf %v78, %v81 : f64
      %v83 = arith.constant 100 : i64
      %v84 = arith.constant 0.25 : f64
      %v85 = arith.constant 0.0 : f64
      %v86 = pulse.square %v83, %v84, %v85 : i64, f64, f64 -> !w
      %v87, %v88 = pulse.drive %v74, %v86, %v75 : !d, !w, !t -> !d, !t
      %v89 = arith.constant 40 : i64
      %v90 = arith.constant 0.25 : f64
      %v91 = arith.constant 0.0 : f64
      %v92 = pulse.square %v89, %v90, %v91 : i64, f64, f64 -> !w
      %v93, %v94 = pulse.drive %v87, %v92, %v88 : !d, !w, !t -> !d, !t
      %v95 = arith.constant 0 : index
      %v96 = arith.constant 1 : index
      %v97 = arith.constant 120 : index
      %v103:5 = scf.for %v104 = %v95 to %v97 step %v96 iter_args(%v98 = %v76, %v99 = %v77, %v100 = %v72, %v101 = %v73, %v102 = %v78) -> (!d, !t, !d, !t, f64) {
        %v105 = arith.constant 0.424 : f64
        %v106 = arith.addf %v102, %v105 : f64
        %v107 = pulse.shift_phase %v99, %v102 : !t, f64 -> !t
        %v108 = arith.constant 16 : i64
        %v109 = arith.constant 0.25 : f64
        %v110 = arith.constant 0.0 : f64
        %v111 = pulse.square %v108, %v109, %v110 : i64, f64, f64 -> !w
        %v112, %v113 = pulse.drive %v98, %v111, %v107 : !d, !w, !t -> !d, !t
        %v114 = arith.constant 13 : i64
        %v115 = arith.constant 0.25 : f64
        %v116 = arith.constant 0.0 : f64
        %v117 = pulse.square %v114, %v115, %v116 : i64, f64, f64 -> !w
        %v118, %v119 = pulse.drive %v100, %v117, %v101 : !d, !w, !t -> !d, !t
        scf.yield %v112, %v113, %v118, %v119, %v106 : !d, !t, !d, !t, f64
      }
      scf.yield %v103#2, %v103#3, %v93, %v94, %v103#0, %v103#1, %v82 : !d, !t, !d, !t, !d, !t, f64
    } {pulse.period_cycles = 600000 : i64}
    %v120 = arith.constant 40 : i64
    %v121 = arith.constant 0.25 : f64
    %v122 = arith.constant 0.0 : f64
    %v123 = pulse.square %v120, %v121, %v122 : i64, f64, f64 -> !w
    %v124, %v125 = pulse.drive %v79#4, %v123, %v79#5 : !d, !w, !t -> !d, !t
    return
  }
}
