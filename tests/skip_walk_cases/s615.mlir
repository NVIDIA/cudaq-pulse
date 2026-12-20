// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A program whose schedule differed with loop iterations left out and walked
// (tests/test_skip_walk_agree.py).
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 2>, #pulse.line<readout, qudits = [0], controller = 2, delay_cycles = 3>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>, #pulse.line<drive, qudits = [2], controller = 0>, #pulse.line<readout, qudits = [2], controller = 0, delay_cycles = 3>], controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>, #pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 1>, #pulse.controller<grid_cycles = 5, start_uncertainty_cycles = 2>]>} {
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
    %v16 = arith.constant 5000 : index
    %v22:5 = scf.for %v23 = %v14 to %v16 step %v15 iter_args(%v17 = %v1, %v18 = %v2, %v19 = %v9, %v20 = %v10, %v21 = %v13) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v24 = pulse.shift_phase %v18, %v21 : !pulse.tone, f64 -> !pulse.tone
      %v25 = arith.constant 0.461 : f64
      %v26 = arith.addf %v21, %v25 : f64
      %v27 = arith.constant 0.125 : f64
      %v28:2 = pulse.call @h(%v27, %v17, %v24) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v29 = arith.constant 0.25 : f64
      %v30:2 = pulse.call @x(%v29, %v19, %v20) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      scf.yield %v28#0, %v28#1, %v30#0, %v30#1, %v26 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    } {pulse.period_cycles = 360 : i64}
    %v31 = arith.constant 2000 : i64
    %v32 = pulse.duration_from_int %v31 : (i64) -> !pulse.duration
    %v33 = pulse.wait %v3, %v32 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v34 = arith.constant 100 : i64
    %v35 = arith.constant 0.229 : f64
    %v36 = arith.constant 0.0 : f64
    %v37 = pulse.square %v34, %v35, %v36 : i64, f64, f64 -> !pulse.waveform
    %v38, %v39, %v40 = pulse.readout %v33, %v37, %v4, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v41 = arith.constant 0 : index
    %v42 = arith.constant 1 : index
    %v43 = arith.constant 5000 : index
    %v49:5 = scf.for %v50 = %v41 to %v43 step %v42 iter_args(%v44 = %v5, %v45 = %v6, %v46 = %v22#2, %v47 = %v22#3, %v48 = %v22#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
      %v51 = pulse.shift_phase %v45, %v48 : !pulse.tone, f64 -> !pulse.tone
      %v52 = arith.constant 0.036 : f64
      %v53 = arith.addf %v48, %v52 : f64
      %v54 = arith.constant 0.125 : f64
      %v55:2 = pulse.call @h(%v54, %v44, %v51) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v56 = arith.constant 0.25 : f64
      %v57:2 = pulse.call @x(%v56, %v46, %v47) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      scf.yield %v55#0, %v55#1, %v57#0, %v57#1, %v53 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
    }
    %v58 = arith.constant 0 : index
    %v59 = arith.constant 1 : index
    %v60 = arith.constant 3 : index
    %v74:13 = scf.for %v75 = %v58 to %v60 step %v59 iter_args(%v61 = %v22#0, %v62 = %v22#1, %v63 = %v49#0, %v64 = %v49#1, %v65 = %v49#2, %v66 = %v49#3, %v67 = %v38, %v68 = %v39, %v69 = %v7, %v70 = %v8, %v71 = %v11, %v72 = %v12, %v73 = %v49#4) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64) {
      %v76 = arith.constant 0 : index
      %v77 = arith.constant 1 : index
      %v78 = arith.constant 40 : index
      %v84:5 = scf.for %v85 = %v76 to %v78 step %v77 iter_args(%v79 = %v65, %v80 = %v66, %v81 = %v63, %v82 = %v64, %v83 = %v73) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64) {
        %v86 = pulse.shift_phase %v80, %v83 : !pulse.tone, f64 -> !pulse.tone
        %v87 = arith.constant 0.352 : f64
        %v88 = arith.addf %v83, %v87 : f64
        %v89 = arith.constant 0.125 : f64
        %v90:2 = pulse.call @h(%v89, %v79, %v86) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %v91 = arith.constant 0.25 : f64
        %v92:2 = pulse.call @x(%v91, %v81, %v82) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        scf.yield %v90#0, %v90#1, %v92#0, %v92#1, %v88 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, f64
      }
      scf.yield %v61, %v62, %v84#2, %v84#3, %v84#0, %v84#1, %v67, %v68, %v69, %v70, %v71, %v72, %v84#4 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.readout_line, !pulse.tone, f64
    } {pulse.period_cycles = 600000 : i64}
    %v93 = arith.constant 2000 : i64
    %v94 = pulse.duration_from_int %v93 : (i64) -> !pulse.duration
    %v95 = pulse.wait %v74#6, %v94 : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    %v96 = arith.constant 200 : i64
    %v97 = arith.constant 0.084 : f64
    %v98 = arith.constant 0.0 : f64
    %v99 = pulse.square %v96, %v97, %v98 : i64, f64, f64 -> !pulse.waveform
    %v100, %v101, %v102 = pulse.readout %v95, %v99, %v74#7, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %v103 = arith.constant 702 : i64
    %v104 = pulse.duration_from_int %v103 : (i64) -> !pulse.duration
    %v105 = pulse.wait %v74#2, %v104 : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %v106 = arith.constant 24 : i64
    %v107 = arith.constant 0.315 : f64
    %v108 = arith.constant 0.0 : f64
    %v109 = pulse.square %v106, %v107, %v108 : i64, f64, f64 -> !pulse.waveform
    %v110, %v111 = pulse.drive %v105, %v109, %v74#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v112 = arith.constant 200 : i64
    %v113 = arith.constant 0.051 : f64
    %v114 = arith.constant 0.0 : f64
    %v115 = pulse.square %v112, %v113, %v114 : i64, f64, f64 -> !pulse.waveform
    %v116, %v117, %v118 = pulse.readout %v74#8, %v115, %v74#9, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
