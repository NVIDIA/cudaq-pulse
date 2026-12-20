// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0, delay_cycles = 1>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [2], controller = 0, delay_cycles = 3>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 2, start_uncertainty_cycles = 2>, #pulse.controller<grid_cycles = 2, start_uncertainty_cycles = 2>]>} {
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
    %v17 = arith.constant 0.0 : f64
    %v18 = arith.constant 0 : index
    %v19 = arith.constant 1 : index
    %v20 = arith.constant 5 : index
    %v28:7 = scf.for %v29 = %v18 to %v20 step %v19 iter_args(%v21 = %v1, %v22 = %v2, %v23 = %v5, %v24 = %v6, %v25 = %v9, %v26 = %v10, %v27 = %v17) -> (!d, !t, !d, !t, !d, !t, f64) {
      %v30 = arith.constant 0.024 : f64
      %v31 = arith.addf %v27, %v30 : f64
      %v32 = arith.constant 40 : i64
      %v33 = arith.constant 0.25 : f64
      %v34 = arith.constant 0.0 : f64
      %v35 = pulse.square %v32, %v33, %v34 : i64, f64, f64 -> !w
      %v36, %v37 = pulse.drive %v21, %v35, %v22 : !d, !w, !t -> !d, !t
      %v38 = arith.constant 100 : i64
      %v39 = arith.constant 0.25 : f64
      %v40 = arith.constant 0.0 : f64
      %v41 = pulse.square %v38, %v39, %v40 : i64, f64, f64 -> !w
      %v42, %v43 = pulse.drive %v25, %v41, %v26 : !d, !w, !t -> !d, !t
      %v44 = arith.constant 24 : i64
      %v45 = arith.constant 0.25 : f64
      %v46 = arith.constant 0.0 : f64
      %v47 = pulse.square %v44, %v45, %v46 : i64, f64, f64 -> !w
      %v48, %v49 = pulse.drive %v42, %v47, %v43 : !d, !w, !t -> !d, !t
      %v50 = arith.constant 24 : i64
      %v51 = arith.constant 0.25 : f64
      %v52 = arith.constant 0.0 : f64
      %v53 = pulse.square %v50, %v51, %v52 : i64, f64, f64 -> !w
      %v54, %v55 = pulse.drive %v48, %v53, %v49 : !d, !w, !t -> !d, !t
      %v56 = arith.constant 100 : i64
      %v57 = arith.constant 0.25 : f64
      %v58 = arith.constant 0.0 : f64
      %v59 = pulse.square %v56, %v57, %v58 : i64, f64, f64 -> !w
      %v60, %v61 = pulse.drive %v54, %v59, %v55 : !d, !w, !t -> !d, !t
      %v62 = arith.constant 0 : index
      %v63 = arith.constant 1 : index
      %v64 = arith.constant 120 : index
      %v70:5 = scf.for %v71 = %v62 to %v64 step %v63 iter_args(%v65 = %v36, %v66 = %v37, %v67 = %v23, %v68 = %v24, %v69 = %v27) -> (!d, !t, !d, !t, f64) {
        %v72 = arith.constant 0.131 : f64
        %v73 = arith.addf %v69, %v72 : f64
        %v74 = pulse.shift_phase %v66, %v69 : !t, f64 -> !t
        %v75 = arith.constant 24 : i64
        %v76 = arith.constant 0.25 : f64
        %v77 = arith.constant 0.0 : f64
        %v78 = pulse.square %v75, %v76, %v77 : i64, f64, f64 -> !w
        %v79, %v80 = pulse.drive %v65, %v78, %v74 : !d, !w, !t -> !d, !t
        %v81 = arith.constant 16 : i64
        %v82 = arith.constant 0.25 : f64
        %v83 = arith.constant 0.0 : f64
        %v84 = pulse.square %v81, %v82, %v83 : i64, f64, f64 -> !w
        %v85, %v86 = pulse.drive %v67, %v84, %v68 : !d, !w, !t -> !d, !t
        scf.yield %v79, %v80, %v85, %v86, %v73 : !d, !t, !d, !t, f64
      }
      scf.yield %v70#0, %v70#1, %v70#2, %v70#3, %v60, %v61, %v31 : !d, !t, !d, !t, !d, !t, f64
    } {pulse.period_cycles = 20000 : i64}
    %v87 = arith.constant 40 : i64
    %v88 = arith.constant 0.25 : f64
    %v89 = arith.constant 0.0 : f64
    %v90 = pulse.square %v87, %v88, %v89 : i64, f64, f64 -> !w
    %v91, %v92 = pulse.drive %v28#0, %v90, %v28#1 : !d, !w, !t -> !d, !t
    return
  }
}
