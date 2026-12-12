// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-make-callees

// What pulse-make-callees refuses of a definition, each by name.

// expected-error @+1 {{the definition unscheduled is not scheduled (pulse.schedule_state = #pulse.schedule_state<timed>): a definition is scheduled on its own}}
func.func private @unscheduled(%q: !pulse.qudit) {
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  return
}

// -----

// expected-error @+1 {{the definition flag takes a 'i1'; a definition takes qudits, f64, i64 and waveforms}}
func.func private @flag(%b: i1, %q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  return
}

// -----

// expected-error @+1 {{the definition bit returns a 'i1'; a definition returns nothing, or the measurements its readouts make}}
func.func private @bit(%q: !pulse.qudit) -> i1 attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %b = arith.constant true
  return %b : i1
}

// -----

// expected-error @+1 {{the definition rounds holds a 'scf.for'; a definition holds drives, readouts, waits, syncs, changes of a tone's phase or frequency, pulses on coupling lines and the values they read}}
func.func private @rounds(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  scf.for %i = %c0 to %c1 step %c1 {
  }
  return
}

// -----

// expected-error @+1 {{the definition loose holds a 'pulse.drive' that is not placed: a definition is scheduled on its own}}
func.func private @loose(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %a = arith.constant 0.1 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %w = pulse.square %n, %a, %a : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// -----

// expected-error @+1 {{the definition twice gets the drive line of its qudit 0 twice}}
func.func private @twice(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %e, %u = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  return
}

// -----

// expected-error @+1 {{the definition idle gets no line of its qudit 1; a definition plays on each qudit it takes}}
func.func private @idle(%a: !pulse.qudit, %b: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  return
}

// -----

// The callee syncs a qudit's drive line with its readout line before the
// readout: a readout that starts while its qudit is driven is refused.
// expected-error @+1 {{the definition early reads out its qudit 0 at cycle 20, and its drive line is busy until cycle 40: a readout of a qudit follows its gates (the callee syncs the qudit's drive line and readout line before its first readout)}}
func.func private @early(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %a = arith.constant 0.1 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %w = pulse.square %n, %a, %a : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq <{duration_cycles = 40 : i64, start_cycles = 20 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  return
}

// -----

// A drive the definition places before the readout's line is free, after
// the readout in the block: the sync would hold it back.
// expected-error @+1 {{the definition overlap has a 'pulse.drive' on the drive line of its qudit 0 at cycle 10, which the sync before the qudit's first readout holds until cycle 100}}
func.func private @overlap(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %c100 = arith.constant 100 : i64
  %a = arith.constant 0.1 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %w = pulse.square %n, %a, %a : i64, f64, f64 -> !pulse.waveform
  %l = pulse.duration_from_int %c100 : (i64) -> !pulse.duration
  %r0 = pulse.wait %r, %l <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
  %r1, %rt1, %m = pulse.readout %r0, %w, %rt, iq <{duration_cycles = 40 : i64, start_cycles = 100 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 10 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}
