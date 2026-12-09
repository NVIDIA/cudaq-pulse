// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Branches on readouts and schedule blocks. A block keeps its shape, so a
// branch in a block's body does not add the instant its outcome reaches
// another controller to the body's makespan; a region that holds a block
// keeps its makespan as the forward schedule ends it, outcome instants
// included, without the alap cap at the last operation.
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-asap %s | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-alap %s | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt --split-input-file --pulse-schedule-alap --pulse-verify %s > /dev/null

// An alap block drives qudit 0 for 40 cycles and reads it for 100, and
// branches on the outcome with qudit 1's line, on controllers[1]. The block
// keeps its shape in an asap program and in an alap one: its drive starts
// at 0 with the readout.
// ASAP-LABEL: func.func @alap_block_in_a_program
// ASAP: pulse.drive {{.*}}start_cycles = 0 : i64
// ASAP: pulse.readout {{.*}}start_cycles = 0 : i64
// ASAP: pulse.drive {{.*}}start_cycles = 40 : i64
// ALAP-LABEL: func.func @alap_block_in_a_program
// ALAP: pulse.drive {{.*}}start_cycles = 0 : i64
// ALAP: pulse.readout {{.*}}start_cycles = 0 : i64
// ALAP: pulse.drive {{.*}}start_cycles = 112 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30, start_uncertainty_cycles = 1>, #pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30, start_uncertainty_cycles = 1>]>} {
  func.func @alap_block_in_a_program() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %e, %et = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %n40 = arith.constant 40 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %d1, %dt1, %e1, %et1 = pulse.schedule_block alap (%r, %rt, %d, %dt, %e, %et) : (!pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone, %db: !pulse.drive_line, %dtb: !pulse.tone, %eb: !pulse.drive_line, %etb: !pulse.tone):
      %db2, %dtb2 = pulse.drive %db, %w40, %dtb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %bit = pulse.is_set %m2 : !pulse.measurement -> i1
      %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
        scf.yield %eb, %etb : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %eb, %etb : !pulse.drive_line, !pulse.tone
      }
      pulse.yield %r2, %t2, %db2, %dtb2, %o#0, %o#1 : !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %d3, %dt3 = pulse.drive %d1, %w40, %dt1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// The program holds a block (qudit 1's 8-cycle drive), so alap ends its
// operations by the makespan, which the outcome's instant reaches (152),
// and not by the forward schedule's last operation (the readout, at 100):
// qudit 0's drive runs 112 to 152, and the block's drive 144 to 152.
// ALAP-LABEL: func.func @with_a_block
// ALAP: pulse.drive {{.*}}start_cycles = 144 : i64
// ALAP: pulse.drive {{.*}}start_cycles = 112 : i64
// ALAP: pulse.readout {{.*}}start_cycles = 0 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30, start_uncertainty_cycles = 1>, #pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30, start_uncertainty_cycles = 1>]>} {
  func.func @with_a_block() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %e, %et = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %n40 = arith.constant 40 : i64
    %n8 = arith.constant 8 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !pulse.waveform
    %w8 = pulse.square %n8, %a, %z : i64, f64, f64 -> !pulse.waveform
    %e1, %et1 = pulse.schedule_block asap (%e, %et) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    ^bb0(%eb: !pulse.drive_line, %etb: !pulse.tone):
      %eb2, %etb2 = pulse.drive %eb, %w8, %etb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %eb2, %etb2 : !pulse.drive_line, !pulse.tone
    }
    %d1, %dt1 = pulse.drive %d, %w40, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %r1, %t1, %m = pulse.readout %r, %w, %rt, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      scf.yield %e1, %et1 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %e1, %et1 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
