// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0, delay_cycles = 7>, #pulse.line<drive, qudits = [1], controller = 1, delay_cycles = 3>, #pulse.line<readout, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0>, #pulse.line<drive, qudits = [3], controller = 1>, #pulse.line<readout, qudits = [3], controller = 1>], controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 1>, #pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 2>]>} {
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
    %v20 = arith.constant 2 : index
    %v28:7 = scf.for %v29 = %v18 to %v20 step %v19 iter_args(%v21 = %v1, %v22 = %v2, %v23 = %v9, %v24 = %v10, %v25 = %v13, %v26 = %v14, %v27 = %v17) -> (!d, !t, !d, !t, !d, !t, f64) {
      %v30 = arith.constant 0.357 : f64
      %v31 = arith.addf %v27, %v30 : f64
      %v32 = arith.constant 0 : index
      %v33 = arith.constant 1 : index
      %v34 = arith.constant 120 : index
      %v40:5 = scf.for %v41 = %v32 to %v34 step %v33 iter_args(%v35 = %v25, %v36 = %v26, %v37 = %v21, %v38 = %v22, %v39 = %v27) -> (!d, !t, !d, !t, f64) {
        %v42 = arith.constant 0.327 : f64
        %v43 = arith.addf %v39, %v42 : f64
        %v44 = pulse.shift_phase %v36, %v39 : !t, f64 -> !t
        %v45 = arith.constant 16 : i64
        %v46 = arith.constant 0.25 : f64
        %v47 = arith.constant 0.0 : f64
        %v48 = pulse.square %v45, %v46, %v47 : i64, f64, f64 -> !w
        %v49, %v50 = pulse.drive %v35, %v48, %v44 : !d, !w, !t -> !d, !t
        %v51 = arith.constant 22 : i64
        %v52 = arith.constant 0.25 : f64
        %v53 = arith.constant 0.0 : f64
        %v54 = pulse.square %v51, %v52, %v53 : i64, f64, f64 -> !w
        %v55, %v56 = pulse.drive %v37, %v54, %v38 : !d, !w, !t -> !d, !t
        scf.yield %v49, %v50, %v55, %v56, %v43 : !d, !t, !d, !t, f64
      }
      %v57 = arith.constant 40 : i64
      %v58 = arith.constant 0.25 : f64
      %v59 = arith.constant 0.0 : f64
      %v60 = pulse.square %v57, %v58, %v59 : i64, f64, f64 -> !w
      %v61, %v62 = pulse.drive %v23, %v60, %v24 : !d, !w, !t -> !d, !t
      scf.yield %v40#2, %v40#3, %v61, %v62, %v40#0, %v40#1, %v31 : !d, !t, !d, !t, !d, !t, f64
    } {pulse.period_cycles = 600000 : i64}
    return
  }
}
