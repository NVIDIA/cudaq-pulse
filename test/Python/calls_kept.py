# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s > %t
# RUN: FileCheck %s < %t
# RUN: FileCheck %s --check-prefix=PLACED < %t
# RUN: FileCheck %s --check-prefix=CALLS < %t
# RUN: FileCheck %s --check-prefix=STARTS < %t

# The schedule passes place a pulse.call and keep it (the native module's
# schedule, and cudaq-pulse-opt on a module of many callers): what a kept
# call costs, the tree of sites, calls of a function that only changes a
# tone, loops kept rolled with calls in them, the lanes a call takes under
# resource limits, and the numbering of a called function's operations.
# Replaces, from tests/test_calls_kept.py:
#   test_a_kept_call_costs_the_same_whatever_its_definition_holds
#   test_a_module_without_calls_is_scheduled_whatever_was_parsed_before
#   test_calls_are_placed_while_other_passes_run_on_the_functions
#   test_the_tree_of_sites_refuses_a_module_with_calls
#   test_a_call_that_only_changes_a_tone_waits_for_the_tone_and_the_loop_stays_rolled
#   test_a_loop_stays_rolled_with_a_call_its_rounds_do_not_move
#   test_a_loop_whose_lines_repeat_apart_stays_rolled_with_a_call_in_it
#   test_a_call_takes_its_lanes_at_one_start
#   test_the_pulses_of_a_call_take_lanes_by_their_start
#   test_a_lane_a_call_holds_itself_is_not_one_it_waits_for
#   test_the_operations_of_a_called_function_are_numbered_by_its_line_arguments

import re
import subprocess

from cudaq_pulse._native import _cudaq_pulse_native as native

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Lanes for the policies with resource limits: few enough that gates wait.
LIMITS = {"max_drives": 2, "max_readouts": 1}

# The first generated program of tests/_calls_kept_programs.py
# (generate(150)[0].text("kept")), written out.
PROGRAM = """
module {
  func.func private @cx(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone, %l1: !pulse.drive_line, %t1: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 96 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1:2 = pulse.sync %l0, %l1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %v2 = arith.constant 96 : i64
    %v3 = arith.constant 0.0 : f64
    %v4 = pulse.square %v2, %amplitude, %v3 : i64, f64, f64 -> !pulse.waveform
    %v5, %v6 = pulse.drive %v1#1, %v4, %t1 <{duration_cycles = 96 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v7:2 = pulse.sync %v1#0, %v5 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    return %v7#0, %t0, %v7#1, %v6 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  func.func private @cx_tuned(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone, %l1: !pulse.drive_line, %t1: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 120 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1:2 = pulse.sync %l0, %l1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %v2 = arith.constant 120 : i64
    %v3 = arith.constant 0.0 : f64
    %v4 = pulse.square %v2, %amplitude, %v3 : i64, f64, f64 -> !pulse.waveform
    %v5, %v6 = pulse.drive %v1#1, %v4, %t1 <{duration_cycles = 120 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v7:2 = pulse.sync %v1#0, %v5 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    return %v7#0, %t0, %v7#1, %v6 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  func.func private @late(%amplitude: f64, %l0: !pulse.drive_line, %t0: !pulse.tone, %l1: !pulse.drive_line, %t1: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1 = arith.constant 40 : i64
    %v2 = arith.constant 0.0 : f64
    %v3 = pulse.square %v1, %amplitude, %v2 : i64, f64, f64 -> !pulse.waveform
    %v4, %v5 = pulse.drive %l1, %v3, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %v6:2 = pulse.sync %l0, %v4 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    %v7 = arith.constant 24 : i64
    %v8 = arith.constant 0.0 : f64
    %v9 = pulse.square %v7, %amplitude, %v8 : i64, f64, f64 -> !pulse.waveform
    %v10, %v11 = pulse.drive %v6#0, %v9, %t0 <{duration_cycles = 24 : i64, start_cycles = 40 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %v10, %v11, %v6#1, %v5 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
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
  func.func private @mz(%amplitude: f64, %l0: !pulse.readout_line, %t0: !pulse.tone) -> (!pulse.readout_line, !pulse.tone) attributes {pulse.length_cycles = 200 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %v1 = arith.constant 200 : i64
    %v2 = arith.constant 0.0 : f64
    %v3 = pulse.square %v1, %amplitude, %v2 : i64, f64, f64 -> !pulse.waveform
    %v4, %v5, %v6 = pulse.readout %l0, %v3, %t0, iq <{duration_cycles = 200 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return %v4, %v5 : !pulse.readout_line, !pulse.tone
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
  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {
    %v1, %v2 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v3, %v4 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %v5 = arith.constant 0.2 : f64
    %v6:2 = pulse.call @twice(%v5, %v1, %v2) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %v7 = arith.constant 0.21 : f64
    %v8:4 = pulse.call @cx_tuned(%v7, %v3, %v4, %v6#0, %v6#1) : (f64, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
    %v9 = arith.constant 0.125 : f64
    %v10:2 = pulse.call @h(%v9, %v8#0, %v8#1) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %v11 = arith.constant 0.15 : f64
    %v12:4 = pulse.call @late(%v11, %v10#0, %v10#1, %v8#2, %v8#3) : (f64, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
    %v13 = arith.constant 0.2 : f64
    %v14:4 = pulse.call @cx(%v13, %v12#2, %v12#3, %v12#0, %v12#1) : (f64, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
    %v15 = arith.constant 0 : index
    %v16 = arith.constant 1 : index
    %v17 = arith.constant 3 : index
    %v18:4 = scf.for %v23 = %v15 to %v17 step %v16 iter_args(%v19 = %v14#0, %v20 = %v14#1, %v21 = %v14#2, %v22 = %v14#3) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %v24 = arith.constant 0.125 : f64
      %v25:2 = pulse.call @h(%v24, %v21, %v22) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v26 = arith.constant 0.125 : f64
      %v27:2 = pulse.call @h(%v26, %v19, %v20) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      %v28 = arith.constant 0.3 : f64
      %v29 = pulse.shift_phase %v27#1, %v28 : !pulse.tone, f64 -> !pulse.tone
      scf.yield %v27#0, %v29, %v25#0, %v25#1 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %v30, %v31 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %v32 = arith.constant 0.1 : f64
    %v33:2 = pulse.call @mz(%v32, %v30, %v31) : (f64, !pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone)
    return
  }
}
"""

# calls_in_rounds_of_rounds(3) of tests/_calls_kept_programs.py, written out:
# rounds of rounds with a call of @three in each.
ROUNDS_OF_ROUNDS = """
module {
  func.func private @three(%a: !pulse.drive_line, %at: !pulse.tone, %b: !pulse.drive_line, %bt: !pulse.tone, %c: !pulse.drive_line, %ct: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %ns = arith.constant 16 : i64
    %zs = arith.constant 0.0 : f64
    %as = arith.constant 0.1 : f64
    %ws = pulse.square %ns, %as, %zs : i64, f64, f64 -> !pulse.waveform
    %b1, %bt1 = pulse.drive %b, %ws, %bt <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %b2, %bt2 = pulse.drive %b1, %ws, %bt1 <{duration_cycles = 16 : i64, start_cycles = 16 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %n = arith.constant 32 : i64
    %d = pulse.duration_from_int %n : (i64) -> !pulse.duration
    %c1 = pulse.wait %c, %d <{duration_cycles = 32 : i64, start_cycles = 0 : i64}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %nl = arith.constant 64 : i64
    %zl = arith.constant 0.0 : f64
    %al = arith.constant 0.1 : f64
    %wl = pulse.square %nl, %al, %zl : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %a, %wl, %at <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %a1, %at1, %b2, %bt2, %c1, %ct : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
  }
  func.func private @one(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit, %q3: !pulse.qudit) {
    %l0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %l1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %l2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %l3, %t3 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %outer = arith.constant 3 : index
    %inner = arith.constant 5 : index
    %amp = arith.constant 0.2 : f64
    %r:8 = scf.for %i = %c0 to %outer step %c1 iter_args(%o0 = %l0, %ot0 = %t0, %o1 = %l1, %ot1 = %t1, %o2 = %l2, %ot2 = %t2, %o3 = %l3, %ot3 = %t3) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %s:8 = scf.for %j = %c0 to %inner step %c1 iter_args(%i0 = %o0, %it0 = %ot0, %i1 = %o1, %it1 = %ot1, %i2 = %o2, %it2 = %ot2, %i3 = %o3, %it3 = %ot3) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
        %g:6 = pulse.call @three(%i1, %it1, %i2, %it2, %i0, %it0) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
        %nk = arith.constant 24 : i64
        %zk = arith.constant 0.0 : f64
        %ak = arith.constant 0.35 : f64
        %wk = pulse.square %nk, %ak, %zk : i64, f64, f64 -> !pulse.waveform
        %k, %kt = pulse.drive %g#2, %wk, %g#3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %g#4, %g#5, %g#0, %g#1, %k, %kt, %i3, %it3 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
      }
      scf.yield %s#0, %s#1, %s#2, %s#3, %s#4, %s#5, %s#6, %s#7 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    %u:2 = pulse.call @one(%amp, %r#4, %r#5) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %v:6 = pulse.call @three(%r#6, %r#7, %r#2, %r#3, %r#0, %r#1) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
    %w:2 = pulse.call @one(%amp, %v#0, %v#1) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    %x:6 = pulse.call @three(%v#4, %v#5, %u#0, %u#1, %w#0, %w#1) : (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
    %y:2 = pulse.call @one(%amp, %x#4, %x#5) : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}
"""


def scheduled(text: str, policy: str) -> str:
    """The module *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module.print()


def most_at_once(module, kind: str) -> int:
    """The most operations of *kind* a scheduled module without calls has
    at one instant."""
    edges = []
    for name, _, _, start, cycles in module.events():
        if name == kind and cycles > 0:
            edges += [(start, 1), (start + cycles, -1)]
    most = now = 0
    for _, step in sorted(edges):
        now += step
        most = max(most, now)
    return most


# A kept call costs the call alone: the scheduled module has each function
# it had, once, and no drive more.
print("// CASE: a kept call costs the call alone")
print(scheduled(PROGRAM, "asap"))

# CHECK-LABEL: // CASE: a kept call costs the call alone
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       func.func private @cx(
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       func.func private @cx_tuned(
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       func.func private @late(
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       func.func private @h(
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       func.func private @twice(
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   {{func.func private @(x|twice|cx|cx_tuned|late|h)\(|pulse.drive }}

LENGTH_ALONE = """
module {
  func.func @states_a_length(%q: !pulse.qudit) attributes {pulse.length_cycles = 40 : i64} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    return
  }
}
"""

# What the passes do with a module depends on that module alone: a function
# that states a length and that no call runs is scheduled like any other,
# also after a module with calls was scheduled in the process.
for policy in POLICIES:
    print(f"// CASE: without calls after calls policy={policy}")
    scheduled(PROGRAM, policy)
    module = native.MLIRPipeline().parse_to_module(LENGTH_ALONE)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    print(module.print())
    for pipeline in ("pulse-schedule-asap", "pulse-schedule-alap", "pulse-schedule-rcp"):
        print(f"// pass {pipeline}")
        again = native.MLIRPipeline().parse_to_module(LENGTH_ALONE)
        again.run_passes([pipeline])
        print(again.print())


def many_callers(definitions: int = 12, callers: int = 96) -> str:
    """Definitions with constants nothing reads, and functions that call
    them: what a clean-up pass rewrites while the callers are scheduled."""
    d, t = "!pulse.drive_line", "!pulse.tone"
    lines = ["module {"]
    for k in range(definitions):
        lines += [
            f"  func.func private @g{k}(%d: {d}, %t: {t}) -> ({d}, {t}) attributes"
            " {pulse.length_cycles = 40 : i64, pulse.schedule_state ="
            " #pulse.schedule_state<timed>} {",
            "    %n = arith.constant 40 : i64",
            *(f"    %dead{j} = arith.constant {j} : i64" for j in range(40)),
            "    %amp = arith.constant 0.25 : f64",
            "    %zero = arith.constant 0.0 : f64",
            "    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform",
            "    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles ="
            f" 0 : i64}}> : {d}, !pulse.waveform, {t} -> {d}, {t}",
            f"    return %d1, %t1 : {d}, {t}",
            "  }",
        ]
    for c in range(callers):
        lines += [
            f"  func.func @caller{c}(%q: !pulse.qudit) {{",
            f"    %a0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> ({d}, {t})",
        ]
        for step in range(6):
            lines.append(
                f"    %a{step + 1}, %t{step + 1} = pulse.call @g{(c + step) % definitions}"
                f"(%a{step}, %t{step}) : ({d}, {t}) -> ({d}, {t})"
            )
        lines += ["    return", "  }"]
    return "\n".join([*lines, "}", ""])


def run(pipeline: str):
    return subprocess.run(
        ["cudaq-pulse-opt", f"--pass-pipeline=builtin.module({pipeline})"],
        input=many_callers(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


# A pass on each function may run on the module's threads before the
# schedule pass: the schedule pass places calls on the module, when no other
# pass runs, and every run (30 of them) gives the same module. Nested with a
# function pass it refuses the calls, on every run.
print("// CASE: calls placed while other passes run")
results = [run("func.func(canonicalize),pulse-schedule-asap") for _ in range(30)]
print(f"exit codes: {sorted({result.returncode for result in results})}")
print(f"distinct modules: {len({result.stdout for result in results})}")
print("// PLACED")
print(results[0].stdout)
print("// NESTED")
results = [run("func.func(canonicalize,pulse-schedule-asap)") for _ in range(30)]
print(f"exit codes: {sorted({result.returncode for result in results})}")
refusal = "was run on this function alone and places no pulse.call"
print(f"every run refuses the calls: {all(refusal in result.stderr for result in results)}")
print(results[0].stderr.splitlines()[0])

# The tree the idle windows and the attribute readers take has no node for
# a call: it refuses a module that holds calls, and reads it once the calls
# are written out.
print("// CASE: the tree of sites")
module = native.MLIRPipeline().parse_to_module(PROGRAM)
module.schedule("asap")
try:
    module.site_tree()
    print("site_tree read the module with calls")
except RuntimeError as error:
    print(f"refused: {error}")
module.run_passes(["pulse-expand-calls"])
print(f"site tree once written out: {bool(module.site_tree())}")
print(module.print())

_D, _T, _R = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVES = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
_SQUARE = "i64, f64, f64 -> !pulse.waveform"
_LINES = f"{_D}, {_T}, {_D}, {_T}"


def _square(name: str, cycles: int) -> str:
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant 0.25 : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name} : {_SQUARE}\n"
    )


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


X40 = (
    f"  func.func private @x(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("", 40)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
)
# A function that only changes a tone: it lasts no time.
RZ = (
    f"  func.func private @rz(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %d, %t1 : {_D}, {_T}\n  }}\n"
)


def rounds_of_x_and_rz(rounds: int, by_hand: bool = False) -> str:
    """Each round an x and an rz on one qudit, and an rz on a tone whose line
    the loop leaves alone; *by_hand*: the two changes written in place."""
    if by_hand:
        z = (
            "      %p = arith.constant 0.5 : f64\n"
            f"      %zt = pulse.shift_phase %x#1, %p : {_T}, f64 -> {_T}\n"
            f"      %yt = pulse.shift_phase %mt, %p : {_T}, f64 -> {_T}\n"
            f"      scf.yield %x#0, %zt, %m, %yt : {_D}, {_T}, {_D}, {_T}\n"
        )
    else:
        z = (
            f"      %z:2 = pulse.call @rz(%x#0, %x#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
            # A change on a tone whose line the loop leaves alone.
            f"      %y:2 = pulse.call @rz(%m, %mt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
            f"      scf.yield %z#0, %z#1, %y#0, %y#1 : {_D}, {_T}, {_D}, {_T}\n"
        )
    return (
        "module {\n" + X40 + RZ + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_D}, {_T}, {_D}, {_T}) {{\n"
        f"      %x:2 = pulse.call @x(%l, %lt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        + z
        + "    }\n    return\n  }\n}\n"
    )


def changes(text: str) -> list[tuple[str, str]]:
    """Each tone change of the kernel of *text*, scheduled, and where it is
    placed."""
    kernel = text[text.index("func.func @kernel(") :]
    return re.findall(r"pulse\.(shift_phase|set_phase) [^<]*<\{(.*?)\}>", kernel)


# A function that only changes a tone lasts no time. Its call is written in
# place before the schedule, and its change placed as the same change
# written there is: after the pulse before it on that tone, in every round.
# The loop is kept rolled whatever its number of rounds (the module of 4000
# rounds is less than 16 characters longer than that of 5), also with a
# change whose tone the rounds do not move.
for policy in POLICIES:
    texts = {rounds: scheduled(rounds_of_x_and_rz(rounds), policy) for rounds in (5, 4000)}
    print(f"// CASE: a call that only changes a tone policy={policy}")
    print(f"kept rolled at 4000 rounds: {len(texts[4000]) < len(texts[5]) + 16}")
    for rounds, text in texts.items():
        hand = scheduled(rounds_of_x_and_rz(rounds, by_hand=True), policy)
        print(f"// rounds={rounds} policy={policy}")
        print(f"changes placed as written by hand: {changes(text) == changes(hand)}")
        print(f"first change: {changes(text)[0][1]}")
        print(text)

# A function that changes its second tone and hands both lines on untouched.
PHASE_OF_THE_SECOND = (
    f"  func.func private @pz(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T}) -> ({_LINES}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %bt1 = pulse.set_phase %bt, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %a, %at, %b, %bt1 : {_LINES}\n  }}\n"
)


def rounds_that_do_not_move_a_call(rounds: int, by_hand: bool = False) -> str:
    """Each round changes, through a call, a tone that nothing drives on,
    drives the other line, and syncs the two lines: every line moves by the
    round. *by_hand*: the change written in place."""
    if by_hand:
        z = (
            "      %p = arith.constant 0.5 : f64\n"
            f"      %bt1 = pulse.set_phase %mt, %p : {_T}, f64 -> {_T}\n"
            f"      %x:2 = pulse.call @x(%l, %lt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
            f"      %s:2 = pulse.sync %x#0, %m : {_D}, {_D} -> {_D}, {_D}\n"
            f"      scf.yield %s#0, %x#1, %s#1, %bt1 : {_LINES}\n"
        )
    else:
        z = (
            f"      %z:4 = pulse.call @pz(%l, %lt, %m, %mt) : ({_LINES}) -> ({_LINES})\n"
            f"      %x:2 = pulse.call @x(%z#0, %z#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
            f"      %s:2 = pulse.sync %x#0, %z#2 : {_D}, {_D} -> {_D}, {_D}\n"
            f"      scf.yield %s#0, %x#1, %s#1, %z#3 : {_LINES}\n"
        )
    return (
        "module {\n"
        + X40
        + PHASE_OF_THE_SECOND
        + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_LINES}) {{\n" + z + "    }\n    return\n  }\n}\n"
    )


# A call that changes only a tone is written in place, and its change placed
# where the tone's line is in the program, as the change written there is:
# it moves with the line, synced by the round. The loop is kept rolled, with
# the other call written once, whatever its number of rounds.
for policy in POLICIES:
    texts = {
        rounds: scheduled(rounds_that_do_not_move_a_call(rounds), policy) for rounds in (7, 4000)
    }
    print(f"// CASE: a call the rounds do not move policy={policy}")
    print(f"kept rolled at 4000 rounds: {len(texts[4000]) < len(texts[7]) + 16}")
    for rounds, text in texts.items():
        hand = scheduled(rounds_that_do_not_move_a_call(rounds, by_hand=True), policy)
        print(f"// rounds={rounds} policy={policy}")
        print(f"changes placed as written by hand: {changes(text) == changes(hand)}")
        print(text)


def readout_beside_a_drive(rounds: int) -> str:
    """Each round reads one line out through a call that hands two drive
    lines on untouched, and drives one of them: the two repeat apart."""
    types = f"{_R}, {_T}, {_D}, {_T}, {_D}, {_T}"
    return (
        "module {\n"
        f"  func.func private @ro(%r: {_R}, %rt: {_T}, %d: {_D}, %dt: {_T}, %e: {_D}, %et: {_T})"
        f" -> ({types}) attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
        + _square("", 40)
        + f"    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq {_at(0, 40)} : {_R}, !pulse.waveform,"
        f" {_T} -> {_R}, {_T}, !pulse.measurement\n"
        f"    return %r1, %rt1, %d, %dt, %e, %et : {types}\n  }}\n"
        "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({_R}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt, %s = %r, %st = %rt) -> ({_D}, {_T}, {_D}, {_T}, {_R}, {_T}) {{\n"
        f"      %c:6 = pulse.call @ro(%s, %st, %m, %mt, %l, %lt) : ({types}) -> ({types})\n"
        + _square("k", 24).replace("    ", "      ")
        + f"      %m1, %mt1 = pulse.drive %c#2, %wk, %c#3 : {_DRIVES}\n"
        f"      scf.yield %c#4, %c#5, %m1, %mt1, %c#0, %c#1 : {_D}, {_T}, {_D}, {_T}, {_R}, {_T}\n"
        "    }\n    return\n  }\n}\n"
    )


# A call hands on the lines its function does not wait for; they repeat at
# their own period, and the loop is not written out round by round (the
# module stays under 4000 characters).
for policy in POLICIES:
    for rounds in (5, 4000):
        text = scheduled(readout_beside_a_drive(rounds), policy)
        print(f"// CASE: lines that repeat apart rounds={rounds} policy={policy}")
        print(f"under 4000 characters: {len(text) < 4000}")
        print(text)

PAIR = (
    f"  func.func private @pair(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T})"
    f" attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("p", 40)
    + f"    %a1, %at1 = pulse.drive %a, %wp, %at {_at(0, 40)} : {_DRIVES}\n"
    f"    %b1, %bt1 = pulse.drive %b, %wp, %bt {_at(0, 40)} : {_DRIVES}\n"
    f"    return %a1, %at1, %b1, %bt1 : {_D}, {_T}, {_D}, {_T}\n  }}\n"
)
LONG_THEN_PAIR = (
    "module {\n"
    + PAIR
    + f"  func.func private @long(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 64 : i64, {_TIMED}}} {{\n"
    + _square("", 64)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 64)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
    "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
    f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %c, %ct = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %x:2 = pulse.call @long(%a, %at) : ({_D}, {_T}) -> ({_D}, {_T})\n"
    f"    %y:4 = pulse.call @pair(%b, %bt, %c, %ct) : ({_D}, {_T}, {_D}, {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T})\n"
    "    return\n  }\n}\n"
)

# With two drives at once, a call of a function that drives two lines
# together waits until two lanes are free: it does not start one drive
# beside the drive that holds a lane. With one drive at once the call runs
# the function's copy under that limit, its drives one after the other.
for policy in ("rcp", "alap_rcp"):
    print(f"// CASE: a call takes its lanes at one start policy={policy}")
    module = native.MLIRPipeline().parse_to_module(LONG_THEN_PAIR)
    module.schedule(policy, max_drives=2, max_readouts=1)
    print(module.print())
    module.run_passes(["pulse-verify", "pulse-expand-calls"])
    print(f"most drives at once: {most_at_once(module, 'drive')}")
    print(f"// one drive at once policy={policy}")
    copied = native.MLIRPipeline().parse_to_module(LONG_THEN_PAIR)
    copied.schedule(policy, max_drives=1, max_readouts=1)
    print(copied.print())
    copied.run_passes(["pulse-verify", "pulse-expand-calls"])
    print(f"most drives at once: {most_at_once(copied, 'drive')}")


def two_drives(name: str, first: tuple, second: tuple, length: int) -> str:
    """A function of two lines with one drive on each, written in the order
    given: each is (line, start, cycles)."""
    drives = ""
    for line, start, cycles in (first, second):
        drives += _square(line, cycles)
        drives += (
            f"    %{line}1, %{line}t1 = pulse.drive %{line}, %w{line}, %{line}t"
            f" {_at(start, cycles)} : {_DRIVES}\n"
        )
    return (
        f"  func.func private @{name}(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T}) -> ({_LINES})"
        f" attributes {{pulse.length_cycles = {length} : i64, {_TIMED}}} {{\n"
        + drives
        + f"    return %a1, %at1, %b1, %bt1 : {_LINES}\n  }}\n"
    )


def a_drive_then_a_call(cycles: int, called: str) -> str:
    """A drive of *cycles* on one line through a call, then a call of the
    function *called* on two other lines."""
    return (
        "module {\n"
        + called
        + f"  func.func private @held(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
        f" {{pulse.length_cycles = {cycles} : i64, {_TIMED}}} {{\n"
        + _square("", cycles)
        + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, cycles)} : {_DRIVES}\n"
        f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
        "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %c, %ct = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %x:2 = pulse.call @held(%c, %ct) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"    %y:4 = pulse.call @two(%a, %at, %b, %bt) : ({_LINES}) -> ({_LINES})\n"
        "    return\n  }\n}\n"
    )


def under_two_lanes(text: str, policy: str = "rcp") -> None:
    """Prints *text* scheduled under two drives at once, and the most drives
    at once with its calls written out."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, max_drives=2, max_readouts=1)
    print(module.print())
    module.run_passes(["pulse-verify", "pulse-expand-calls"])
    print(f"most drives at once: {most_at_once(module, 'drive')}")


# A function may write its later drive first. Its call takes a lane for the
# drive that starts first, then one for the later drive: here the later
# drive starts after the lane held from before comes free, and the call
# starts at 0. Taken in the order written, the early drive would find that
# lane held and the call would wait for it. The same function with its
# drives written by start is placed alike.
print("// CASE: the later drive written first")
under_two_lanes(a_drive_then_a_call(30, two_drives("two", ("b", 40, 10), ("a", 0, 50), 50)))
print("// CASE: the drives written by start")
under_two_lanes(a_drive_then_a_call(30, two_drives("two", ("a", 0, 50), ("b", 40, 10), 50)))

# A function whose second drive starts before its first ends needs two lanes
# at once. With one lane held from before, the lane that comes free first
# for the second drive is the one the call's own first drive took, and it
# moves with the call: the call waits for the lane held from before, and
# starts where its second drive starts as that lane comes free.
for policy in ("rcp", "alap_rcp"):
    print(f"// CASE: a lane the call holds itself policy={policy}")
    overlapping = two_drives("two", ("a", 0, 50), ("b", 40, 20), 60)
    under_two_lanes(a_drive_then_a_call(1000, overlapping), policy)

# In the tree of a module with calls an operation of a called function
# carries the place of its line among the function's line arguments, however
# many operations the line has before it: here the second line has two
# drives, the third a wait, the first the last drive.
print("// CASE: the operations of a called function")
module = native.MLIRPipeline().parse_to_module(ROUNDS_OF_ROUNDS)
module.schedule("asap")
_, definitions, qudits = module.event_tree(0)
print(f"qudits: {len(qudits)}")
print(f"three: {[(node[0], node[1], node[3]) for node in definitions['three']]}")
print(f"one: {[(node[0], node[1]) for node in definitions['one']]}")
print("// END")

# CHECK-LABEL: // CASE: without calls after calls policy=asap
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-asap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-alap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-rcp
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: without calls after calls policy=alap
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-asap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-alap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-rcp
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: without calls after calls policy=rcp
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-asap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-alap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-rcp
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK-LABEL: // CASE: without calls after calls policy=alap_rcp
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-asap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-alap
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       // pass pulse-schedule-rcp
# CHECK-NEXT:  module {
# CHECK:       <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>

# CHECK-LABEL: // CASE: calls placed while other passes run
# CHECK-NEXT:  exit codes: [0]
# CHECK-NEXT:  distinct modules: 1
# CHECK-LABEL: // NESTED
# CHECK-NEXT:  exit codes: [1]
# CHECK-NEXT:  every run refuses the calls: True
# CHECK-NEXT:  error: the schedule pass was run on this function alone and places no pulse.call

# The module placed: every call kept (96 callers of 6 calls), the last
# call of each at 200, and the function pass ran too: the constants
# nothing reads are gone (3 left in each of the 12 definitions).
# PLACED-LABEL:   // PLACED
# PLACED-COUNT-36: arith.constant
# PLACED-NOT:     arith.constant
# PLACED:         func.func @caller0(
# PLACED-LABEL:   // NESTED
# CALLS-LABEL:    // PLACED
# CALLS-COUNT-576: pulse.call @
# CALLS-NOT:      pulse.call @
# CALLS-LABEL:    // NESTED
# STARTS-LABEL:   // PLACED
# STARTS-COUNT-96: start_cycles = 200 : i64
# STARTS-NOT:     start_cycles = 200 : i64
# STARTS-LABEL:   // NESTED

# CHECK-LABEL: // CASE: the tree of sites
# CHECK-NEXT:  refused: site_tree: the module holds pulse.call operations
# CHECK-NEXT:  site tree once written out: True
# CHECK-NOT:   pulse.call

# CHECK-LABEL: // CASE: a call that only changes a tone policy=asap
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=5 policy=asap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=asap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call that only changes a tone policy=alap
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=5 policy=alap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=alap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call that only changes a tone policy=rcp
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=5 policy=rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call that only changes a tone policy=alap_rcp
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=5 policy=alap_rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=alap_rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-NEXT:  first change: {{.*}}period_cycles = array<i64: 40>, start_cycles = 40 : i64
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}

# CHECK-LABEL: // CASE: a call the rounds do not move policy=asap
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=7 policy=asap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=asap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call the rounds do not move policy=alap
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=7 policy=alap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=alap
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call the rounds do not move policy=rcp
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=7 policy=rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // CASE: a call the rounds do not move policy=alap_rcp
# CHECK-NEXT:  kept rolled at 4000 rounds: True
# CHECK-LABEL: // rounds=7 policy=alap_rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK-LABEL: // rounds=4000 policy=alap_rcp
# CHECK-NEXT:  changes placed as written by hand: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for}}
# CHECK:       pulse.call @x({{[^)]*}}) <{duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64}>
# CHECK-NOT:   {{pulse.call @|scf.for}}

# CHECK-LABEL: // CASE: lines that repeat apart rounds=5 policy=asap
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=4000 policy=asap
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=5 policy=alap
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=4000 policy=alap
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=5 policy=rcp
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=4000 policy=rcp
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=5 policy=alap_rcp
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK-LABEL: // CASE: lines that repeat apart rounds=4000 policy=alap_rcp
# CHECK-NEXT:  under 4000 characters: True
# CHECK-LABEL: func.func @kernel(
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       pulse.call @ro({{.*}}period_cycles = array<i64: 40>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}
# CHECK:       = pulse.drive {{.*}}period_cycles = array<i64: 24>
# CHECK-NOT:   {{pulse.call @|scf.for|= pulse.drive }}

# CHECK-LABEL: // CASE: a call takes its lanes at one start policy=rcp
# CHECK:       pulse.call @long({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @pair({{.*}}start_cycles = 64 : i64
# CHECK:       most drives at once: 2
# CHECK-LABEL: // one drive at once policy=rcp
# CHECK:       func.func private @pair.limit1.1(
# CHECK:       pulse.call @pair.limit1.1(
# CHECK:       most drives at once: 1
# CHECK-LABEL: // CASE: a call takes its lanes at one start policy=alap_rcp
# CHECK:       pulse.call @long({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @pair({{.*}}start_cycles = 64 : i64
# CHECK:       most drives at once: 2
# CHECK-LABEL: // one drive at once policy=alap_rcp
# CHECK:       func.func private @pair.limit1.1(
# CHECK:       pulse.call @pair.limit1.1(
# CHECK:       most drives at once: 1

# CHECK-LABEL: // CASE: the later drive written first
# CHECK:       pulse.call @held({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @two({{.*}}start_cycles = 0 : i64
# CHECK:       most drives at once: 2
# CHECK-LABEL: // CASE: the drives written by start
# CHECK:       pulse.call @held({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @two({{.*}}start_cycles = 0 : i64
# CHECK:       most drives at once: 2
# CHECK-LABEL: // CASE: a lane the call holds itself policy=rcp
# CHECK:       pulse.call @held({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @two({{.*}}start_cycles = 960 : i64
# CHECK:       most drives at once: 2
# CHECK-LABEL: // CASE: a lane the call holds itself policy=alap_rcp
# CHECK:       pulse.call @held({{.*}}start_cycles = 0 : i64
# CHECK:       pulse.call @two({{.*}}start_cycles = 960 : i64
# CHECK:       most drives at once: 2

# CHECK-LABEL: // CASE: the operations of a called function
# CHECK-NEXT:  qudits: 4
# CHECK-NEXT:  three: [('drive', 1, 0), ('drive', 1, 16), ('wait', 2, 0), ('drive', 0, 0)]
# CHECK-NEXT:  one: [('drive', 0)]
# CHECK-NEXT:  // END
