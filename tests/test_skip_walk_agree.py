# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes give the same schedule, or the same refusal, whether
they leave loop iterations out or walk every one of them.

The passes leave out the iterations of a loop once they repeat, and move what
follows by as much as the iterations left out would have. With
CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, they simulate every
iteration instead: none left out, no loop regrouped or peeled for repeating.
The walked side runs in a process of its own. Each program here is scheduled
both ways and gives the same events, or the same refusal, both ways:

- programs that differed (tests/skip_walk_cases/), under the policies and
  limits they differed under and the others;
- a loop that states its period in a loop that states one, as simple as it
  gets (it was refused under every policy);
- random programs of loops that state their period, alone and nested (on the
  inner loop, the outer one or both), over controllers whose lines have
  delays, with calls, readouts and lines held late around them, and a line
  the loop plays on used right after it, under the four policies.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

from tests import _child
from tests._work import cpu_seconds_each

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: setting it
# in this process (monkeypatch) changes nothing, and set as this process
# started, both sides would walk. Only the child of `walked` sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
CASES = Path(__file__).parent / "skip_walk_cases"

# The policy and limits under which each program differed, before the fixes.
_DIFFERED = {
    "s923": ("alap_rcp", {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}),
    "s581": ("rcp", {"max_drives": 2, "max_readouts": 2}),
    "s466": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1}),
    "s738": ("rcp", {"max_drives": 2, "max_readouts": 1, "readout_latency": 30}),
    "s615": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 4}),
    "s750": ("alap", {}),
    "s686": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1}),
    "s1312": ("rcp", {"max_drives": 2, "max_readouts": 1, "switch_penalty": 1}),
    "u3064": ("rcp", {"max_drives": 3, "max_readouts": 1}),
    "u3510": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
    "t464": ("alap_rcp", {"max_drives": 3, "max_readouts": 2}),
    "unused_tail": ("alap", {"readout_latency": 30}),
    "tail_untimed_use": ("alap", {"readout_latency": 30}),
    "tail_inner_branch_measurement": ("alap", {"readout_latency": 30}),
    "tail_carried_measurement": ("alap", {"readout_latency": 30}),
    "tail_in_inner_loop": ("alap", {"readout_latency": 30}),
    "inner_branch_drives": ("alap", {"readout_latency": 30}),
    "inner_branch_nested": ("alap", {"readout_latency": 30}),
    "inner_steady_still": ("alap", {"readout_latency": 30}),
    "inner_steady_moved": ("alap", {"readout_latency": 30}),
    "inner_carried_measurement": ("alap", {"readout_latency": 30}),
    # A request on a link after a kept loop of requests on it (the other arm
    # of a branch): the link's slots as the rounds left out leave them.
    "kept_requests_then_7": ("asap", {}),
    "kept_requests_then_16": ("asap", {}),
    "kept_requests_nested_7": ("alap", {}),
    "kept_requests_nested_16": ("alap", {}),
    "kept_requests_in_a_loop_7": ("asap", {}),
    "kept_requests_in_a_loop_16": ("alap", {}),
    # A kept loop after a run-time wait: its rounds left out start pulses of
    # the other controller before it can know the wait ended, as walked.
    "after_wait_answer": ("alap_rcp", {"readout_latency": 50}),
    "after_wait_length": ("alap_rcp", {"readout_latency": 50}),
    "after_wait_three_deep": ("alap_rcp", {"max_drives": 2, "readout_latency": 50}),
    "lane_order_in_a_round": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    # Not one that differed: a call ready off its lines' grid in a loop
    # whose groups move apart.
    "off_grid_call_apart": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    "margin_crosses_zero": ("rcp", {"max_drives": 3, "max_readouts": 1}),
    "forward_pass_that_stands": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
    "lane_taken_over_by_another_group": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    "group_shifts_change_within_a_run": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
    # A tone change made once an answer or an outcome is in, which holds its
    # line there: a settling wait after it, a link of one slot, a branch on
    # the outcome, and a loop that does not carry the line it holds.
    "answer_retune_settle": ("asap", {}),
    "answer_retune_every_round": ("asap", {}),
    "outcome_arm_retune_settle": ("asap", {"readout_latency": 30}),
    "answer_retune_line_not_carried": ("asap", {}),
    # The same with the loop that does not carry the line inside one that
    # does: each outer round's line is held after its inner loop.
    "held_line_past_inner_loop_3x3": ("asap", {"readout_latency": 100}),
    "held_line_past_inner_loop_4x12": ("asap", {"readout_latency": 100}),
    # Not one that differed: a request with outcomes of controllers on
    # timesteps of 2 and 3 cycles starts on 6, in rounds synced at their end.
    "request_on_two_grids": ("asap", {}),
    # Not one that differed: a kept loop of requests in an arm whose other
    # arm takes lanes too.
    "kept_requests_in_an_arm": (
        "alap_rcp",
        {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2},
    ),
    "kept_requests_in_an_arm_100_on_3": (
        "alap_rcp",
        {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2},
    ),
    # Not ones that differed: requests on a link of one slot take turns as
    # the lanes do (test_requests_taking_turns_on_one_slot_...).
    "requests_take_turns_on_one_slot_97": ("alap_rcp", {"max_drives": 3, "max_readouts": 2}),
    "requests_take_turns_on_one_slot_66": ("alap_rcp", {"max_drives": 4, "max_readouts": 2}),
    # Not ones that differed: a loop around a kept loop of requests that the
    # link's slots delay, its rounds left out under each policy.
    "kept_requests_nested_rounds_7": ("asap", {}),
    "kept_requests_nested_rounds_16": ("alap", {}),
}
_RCP = {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}


def case_list(name: str) -> list[tuple[str, dict]]:
    """The policy and limits `name` differed under, then the other policies."""
    policy, limits = _DIFFERED[name]
    rcp = limits or _RCP
    # A readout's latency holds under every policy.
    latency = {k: v for k, v in limits.items() if k == "readout_latency" and "rcp" not in policy}
    others = [(other, rcp if "rcp" in other else latency) for other in POLICIES if other != policy]
    return [(policy, limits), *others]


# A gate on one drive line, scheduled on its own: a phase change, a drive and a phase change.
_DEFINITIONS = """\
  func.func private @h(%amplitude: f64, %l0: !d, %t0: !t) -> (!d, !t)
      attributes {pulse.length_cycles = 40 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = arith.constant 1.5707963267948966 : f64
    %t1 = pulse.shift_phase %t0, %c <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    %n = arith.constant 40 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amplitude, %z : i64, f64, f64 -> !w
    %l1, %t2 = pulse.drive %l0, %w, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    %t3 = pulse.shift_phase %t2, %c <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !t, f64 -> !t
    return %l1, %t3 : !d, !t
  }
"""

_ALIASES = """\
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
"""

_D, _R, _T, _W = "!d", "!r", "!t", "!w"
Key = tuple[str, int]
State = dict[Key, tuple[str, str]]


def nested(inner: int | None, outer: int | None) -> str:
    """Three rounds of two rounds of a 40-cycle call on one drive line, each loop
    stating `inner` or `outer` where not None."""
    stated = {
        name: "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
        for name, period in (("inner", inner), ("outer", outer))
    }
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>]>}} {{
{_DEFINITIONS}  func.func @kernel() {{
    %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %l, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %a = arith.constant 0.25 : f64
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l0 = %l, %t0 = %t) -> ({_D}, {_T}) {{
      %p:2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%l1 = %l0, %t1 = %t0) -> ({_D}, {_T}) {{
        %r:2 = pulse.call @h(%a, %l1, %t1) : (f64, {_D}, {_T}) -> ({_D}, {_T})
        scf.yield %r#0, %r#1 : {_D}, {_T}
      }}{stated["inner"]}
      scf.yield %p#0, %p#1 : {_D}, {_T}
    }}{stated["outer"]}
    return
  }}
}}
"""


def grouped_in_a_round(trips: int) -> str:
    """Three rounds, a period apart, of a loop of `trips` iterations that drives one
    line for 40 cycles and reads another out for 100: the two move apart, each
    by its own step (groups)."""
    period = 200 * trips + 1000
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>,
               #pulse.line<readout, qudits = [1], controller = 0>]>}} {{
  func.func @kernel() {{
    %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
    %d, %td = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})
    %r, %tr = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({_R}, {_T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %cn = arith.constant {trips} : index
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> {_W}
    %w100 = pulse.square %n100, %a, %z : i64, f64, f64 -> {_W}
    %o:4 = scf.for %i = %c0 to %c3 step %c1
        iter_args(%d0 = %d, %t0 = %td, %r0 = %r, %s0 = %tr) -> ({_D}, {_T}, {_R}, {_T}) {{
      %p:4 = scf.for %j = %c0 to %cn step %c1
          iter_args(%d1 = %d0, %t1 = %t0, %r1 = %r0, %s1 = %s0) -> ({_D}, {_T}, {_R}, {_T}) {{
        %d2, %t2 = pulse.drive %d1, %w40, %t1 : {_D}, {_W}, {_T} -> {_D}, {_T}
        %r2, %s2, %m = pulse.readout %r1, %w100, %s1, iq
            : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement
        scf.yield %d2, %t2, %r2, %s2 : {_D}, {_T}, {_R}, {_T}
      }}
      scf.yield %p#0, %p#1, %p#2, %p#3 : {_D}, {_T}, {_R}, {_T}
    }} {{pulse.period_cycles = {period} : i64}}
    return
  }}
}}
"""


def _after_wait_head(trips: int, lengths: tuple[int, int], beside: bool) -> str:
    """The module of apart_after_wait and beside_wait up to the first
    answer `%x`: a drive and a readout on the first controller, whose
    request is taken when it comes (blocking). For beside_wait, 64 slots
    rather than 4, a call answered within 10 ns (@ask_brief__1) and the
    readout line of qudit 3 (second controller) as `%r3`, `%s3`."""
    a, b = lengths
    slots = 64 if beside else 4
    link = "feedback_ns = 0.0 : f64, fixed_ns = 10.0 : f64, slot_bytes = 1024 : i64, "
    link += f"slots = {slots} : i64"
    brief = readout3 = ""
    if beside:
        brief = """  classical.callable @ask_brief__1 {args = ["bits:1"], device = 0 : i64,
    dispatch_key = 931416938 : i64, latency_max_ns = 10.0 : f64, latency_min_ns = 0.0 : f64,
    latency_nominal_ns = 10.0 : f64, mode = "bounded", results = ["bits:1"], submit = "eager"}
"""
        readout3 = f"    %r3, %s3 = pulse.get_readout_line %q3 : (!pulse.qudit) -> ({_R}, {_T})\n"
    return f"""{_ALIASES}!m = !pulse.measurement
!k = !classical.link
!f = !classical.future
module attributes {{classical.links = {{"0" = {{bytes_per_ns = 0.0 : f64,
      {link}}}}},
    pulse.control_system = #pulse.control_system<clock_period_fs = 500000,
      lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1]>,
               #pulse.line<drive, qudits = [2], controller = 1>,
               #pulse.line<drive, qudits = [3], controller = 1>,
               #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1]>,
               #pulse.line<readout, qudits = [2], controller = 1>,
               #pulse.line<readout, qudits = [3], controller = 1>],
      controllers = [#pulse.controller<peer_latency_cycles = 50>,
                     #pulse.controller<peer_latency_cycles = 8>]>,
    pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz =
      [5.0e+09, 5.1e+09, 5.2e+09, 5.3e+09]>, pulse.qudit_count = 4 : i64}} {{
  classical.callable @when_it_comes {{args = ["bits:1"], device = 0 : i64,
    dispatch_key = 445387633 : i64, latency_max_ns = 200.0 : f64, latency_min_ns = 0.0 : f64,
    latency_nominal_ns = 200.0 : f64, mode = "blocking", results = ["bits:1"], submit = "eager"}}
{brief}  func.func @main() {{
    %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
    %q2 = pulse.qudit_alloc {{qudit = 2 : i64}} : !pulse.qudit
    %q3 = pulse.qudit_alloc {{qudit = 3 : i64}} : !pulse.qudit
    %r0, %s0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({_R}, {_T})
{readout3}    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})
    %d3, %t3 = pulse.get_drive_line %q3 : (!pulse.qudit) -> ({_D}, {_T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {trips} : index
    %n16 = arith.constant 16 : i64
    %na = arith.constant {a} : i64
    %nb = arith.constant {b} : i64
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w16 = pulse.square %n16, %amp, %z : i64, f64, f64 -> {_W}
    %wa = pulse.square %na, %amp, %z : i64, f64, f64 -> {_W}
    %wb = pulse.square %nb, %amp, %z : i64, f64, f64 -> {_W}
    %e0, %u0 = pulse.drive %d0, %w16, %t0 : {_D}, {_W}, {_T} -> {_D}, {_T}
    %r1, %s1, %m = pulse.readout %r0, %w16, %s0, iq : {_R}, {_W}, {_T} -> {_R}, {_T}, !m
    %k0 = classical.get_link {{device = 0 : i64}} : !k
    %k1, %f = classical.submit %k0, @when_it_comes(%m) : (!m) -> (!k, !f)
    %x = classical.wait %f, @when_it_comes : i1
"""


def apart_after_wait(trips: int, lengths: tuple[int, int] = (20, 12)) -> str:
    """A loop of `trips` rounds in the arm of a branch on an answer taken
    when it comes, on two controllers: each round drives a line of each,
    for `lengths` cycles, so the two lines move apart, each on its own
    timeline (groups). After the branch each line drives once more, and a
    second answer, taken once every line of its timeline is done, holds a
    drive on the second controller: where the rounds left out end matters.
    A drive on a line no wait holds back puts that line on a timeline of
    its own, apart from the others."""
    return (
        _after_wait_head(trips, lengths, False)
        + f"""    %o:4 = scf.if %x -> ({_D}, {_T}, {_D}, {_T}) {{
      %p:4 = scf.for %j = %c0 to %cn step %c1
          iter_args(%a1 = %d1, %b1 = %t1, %a2 = %d2, %b2 = %t2) -> ({_D}, {_T}, {_D}, {_T}) {{
        %e1, %u1 = pulse.drive %a1, %wa, %b1 : {_D}, {_W}, {_T} -> {_D}, {_T}
        %e2, %u2 = pulse.drive %a2, %wb, %b2 : {_D}, {_W}, {_T} -> {_D}, {_T}
        scf.yield %e1, %u1, %e2, %u2 : {_D}, {_T}, {_D}, {_T}
      }}
      scf.yield %p#0, %p#1, %p#2, %p#3 : {_D}, {_T}, {_D}, {_T}
    }} else {{
      scf.yield %d1, %t1, %d2, %t2 : {_D}, {_T}, {_D}, {_T}
    }}
    %g1, %h1 = pulse.drive %o#0, %w16, %o#1 : {_D}, {_W}, {_T} -> {_D}, {_T}
    %g2, %h2 = pulse.drive %o#2, %w16, %o#3 : {_D}, {_W}, {_T} -> {_D}, {_T}
    %r2, %s2, %m2 = pulse.readout %r1, %w16, %s1, iq : {_R}, {_W}, {_T} -> {_R}, {_T}, !m
    %k2, %f2 = classical.submit %k1, @when_it_comes(%m2) : (!m) -> (!k, !f)
    %y = classical.wait %f2, @when_it_comes : i1
    %v:2 = scf.if %y -> ({_D}, {_T}) {{
      %g3, %h3 = pulse.drive %d3, %w16, %t3 : {_D}, {_W}, {_T} -> {_D}, {_T}
      scf.yield %g3, %h3 : {_D}, {_T}
    }} else {{
      scf.yield %d3, %t3 : {_D}, {_T}
    }}
    return
  }}
}}
"""
    )


def beside_wait(trips: int, lengths: tuple[int, int] = (20, 12), body: str = "") -> str:
    """apart_after_wait with the loop after the branch on the first answer
    rather than in its arm: no wait holds its lines back, so drive lines 1
    and 2 are each on a timeline of their own, apart from timeline 0, and
    each drives once more after the loop. The answer's arm drives line 0
    (timeline 0). `body`, in each round on the second controller: "" none;
    "measured", a readout of qudit 3 and a branch on its measurement that
    drives line 3 (a tail on timeline 1, where the rounds left out end);
    "request", that readout sent on a link the loop carries, its answer
    awaited (a run-time wait in each round, which moves timeline 1's floor:
    walked), and a branch on the answer that drives line 3; "in-branch",
    the "measured" branch, whose arm sends the measurement on the link
    too and yields the link: no submission yields it to the loop."""
    if body in ("measured", "in-branch"):
        round_ops = f"""        %ra1, %rt1, %mm = pulse.readout %ra, %w16, %rt, iq
            : {_R}, {_W}, {_T} -> {_R}, {_T}, !m
        %bb = pulse.is_set %mm : !m -> i1
"""
    elif body == "request":
        round_ops = f"""        %ra1, %rt1, %mm = pulse.readout %ra, %w16, %rt, iq
            : {_R}, {_W}, {_T} -> {_R}, {_T}, !m
        %lk1, %ff = classical.submit %lk, @ask_brief__1(%mm) : (!m) -> (!k, !f)
        %bb = classical.wait %ff, @ask_brief__1 : i1
"""
    else:
        assert body == "", body
        round_ops = ""
    if body == "in-branch":
        branch = f"""        %g:3 = scf.if %bb -> ({_D}, {_T}, !k) {{
          %c1d, %c1t = pulse.drive %a3, %w16, %b3 : {_D}, {_W}, {_T} -> {_D}, {_T}
          %lk2, %ff = classical.submit %lk, @ask_brief__1(%mm) : (!m) -> (!k, !f)
          scf.yield %c1d, %c1t, %lk2 : {_D}, {_T}, !k
        }} else {{
          scf.yield %a3, %b3, %lk : {_D}, {_T}, !k
        }}
"""
    else:
        branch = (
            f"""        %g:2 = scf.if %bb -> ({_D}, {_T}) {{
          %c1d, %c1t = pulse.drive %a3, %w16, %b3 : {_D}, {_W}, {_T} -> {_D}, {_T}
          scf.yield %c1d, %c1t : {_D}, {_T}
        }} else {{
          scf.yield %a3, %b3 : {_D}, {_T}
        }}
"""
            if body
            else ""
        )
    third = "%g#0, %g#1, %ra1, %rt1" if body else "%a3, %b3, %ra, %rt"
    link = {"request": "%lk1", "in-branch": "%g#2"}.get(body, "%lk")
    return (
        _after_wait_head(trips, lengths, True)
        + f"""    %x0:2 = scf.if %x -> ({_D}, {_T}) {{
      %h01, %h02 = pulse.drive %e0, %w16, %u0 : {_D}, {_W}, {_T} -> {_D}, {_T}
      scf.yield %h01, %h02 : {_D}, {_T}
    }} else {{
      scf.yield %e0, %u0 : {_D}, {_T}
    }}
    %kw = classical.get_link {{device = 0 : i64}} : !k
    %p:9 = scf.for %j = %c0 to %cn step %c1
        iter_args(%a1 = %d1, %b1 = %t1, %a2 = %d2, %b2 = %t2, %a3 = %d3, %b3 = %t3,
                  %ra = %r3, %rt = %s3, %lk = %kw)
        -> ({_D}, {_T}, {_D}, {_T}, {_D}, {_T}, {_R}, {_T}, !k) {{
        %e1, %u1 = pulse.drive %a1, %wa, %b1 : {_D}, {_W}, {_T} -> {_D}, {_T}
        %e2, %u2 = pulse.drive %a2, %wb, %b2 : {_D}, {_W}, {_T} -> {_D}, {_T}
{round_ops}{branch}        scf.yield %e1, %u1, %e2, %u2, {third}, {link}
            : {_D}, {_T}, {_D}, {_T}, {_D}, {_T}, {_R}, {_T}, !k
    }}
    %g1, %h1 = pulse.drive %p#0, %w16, %p#1 : {_D}, {_W}, {_T} -> {_D}, {_T}
    %g2, %h2 = pulse.drive %p#2, %w16, %p#3 : {_D}, {_W}, {_T} -> {_D}, {_T}
    return
  }}
}}
"""
    )


def many_lanes(lines: int, lanes: int, trips: int) -> str:
    """A loop of `trips` rounds on `lines` drive lines, each its own group:
    line i drives 16 cycles and waits i % 3 more, so the lines move apart
    by 16, 17 and 18 cycles a round, on `lanes` drive lanes (the limits of
    the case); four drives on each of the first two lines follow it."""
    head = "".join(
        f"    %q{i} = pulse.qudit_alloc {{qudit = {i} : i64}} : !pulse.qudit\n"
        f"    %l{i}, %t{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})\n"
        for i in range(lines)
    )
    carried = ", ".join(f"%a{i} = %l{i}, %b{i} = %t{i}" for i in range(lines))
    types = ", ".join(f"{_D}, {_T}" for _ in range(lines))
    body = "".join(
        f"      %d{i}, %u{i} = pulse.drive %a{i}, %w16, %b{i} : {_D}, {_W}, {_T} -> {_D}, {_T}\n"
        f"      %e{i} = pulse.wait %d{i}, %p{i % 3} : ({_D}, !pulse.duration) -> {_D}\n"
        for i in range(lines)
    )
    yielded = ", ".join(f"%e{i}, %u{i}" for i in range(lines))
    after = ""
    for i in range(2):
        line, tone = f"%o#{2 * i}", f"%o#{2 * i + 1}"
        for n in range(4):
            after += (
                f"    %f{i}_{n}, %g{i}_{n} = pulse.drive {line}, %w16, {tone}"
                f" : {_D}, {_W}, {_T} -> {_D}, {_T}\n"
            )
            line, tone = f"%f{i}_{n}", f"%g{i}_{n}"
    lines_attr = ", ".join(
        f"#pulse.line<drive, qudits = [{i}], controller = 0>" for i in range(lines)
    )
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [{lines_attr}]>}} {{
  func.func @kernel() {{
{head}    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {trips} : index
    %n16 = arith.constant 16 : i64
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w16 = pulse.square %n16, %amp, %z : i64, f64, f64 -> {_W}
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %p0 = pulse.duration_from_int %i0 : (i64) -> !pulse.duration
    %p1 = pulse.duration_from_int %i1 : (i64) -> !pulse.duration
    %p2 = pulse.duration_from_int %i2 : (i64) -> !pulse.duration
    %o:{2 * lines} = scf.for %i = %c0 to %cn step %c1 iter_args({carried}) -> ({types}) {{
{body}      scf.yield {yielded} : {types}
    }}
{after}    return
  }}
}}
"""


def held_long(trips: int) -> str:
    """A loop of `trips` rounds, each a drive and a wait of 10**10 cycles on
    one drive line and a readout on another."""
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>,
               #pulse.line<readout, qudits = [0], controller = 0>]>}} {{
  func.func @kernel() {{
    %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({_R}, {_T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {trips} : index
    %n = arith.constant 40 : i64
    %n2 = arith.constant 100 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> {_W}
    %w2 = pulse.square %n2, %a, %z : i64, f64, f64 -> {_W}
    %len = arith.constant 10000000000 : i64
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%d0 = %d, %t0 = %t, %r0 = %r, %rt0 = %rt) -> ({_D}, {_T}, {_R}, {_T}) {{
      %d1, %t1 = pulse.drive %d0, %w, %t0 : {_D}, {_W}, {_T} -> {_D}, {_T}
      %dur = pulse.duration_from_int %len : (i64) -> !pulse.duration
      %d2 = pulse.wait %d1, %dur : ({_D}, !pulse.duration) -> {_D}
      %r1, %rt1, %m = pulse.readout %r0, %w2, %rt0, iq
          : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement
      scf.yield %d2, %t1, %r1, %rt1 : {_D}, {_T}, {_R}, {_T}
    }}
    return
  }}
}}
"""


class _Writer:
    """The kernel of one random program, line by line."""

    def __init__(self, rng: random.Random, top_trips: int | None = None) -> None:
        self.rng = rng
        # The trips of every loop not in a loop, where not None.
        self.top_trips = top_trips
        self.lines: list[str] = []
        self.count = 0
        self.indent = "    "

    def name(self) -> str:
        self.count += 1
        return f"%v{self.count}"

    def op(self, text: str) -> None:
        self.lines.append(self.indent + text)

    def constant(self, value: float, kind: str) -> str:
        out = self.name()
        self.op(f"{out} = arith.constant {value} : {kind}")
        return out

    def square(self, cycles: int, amplitude: float) -> str:
        n, amp = self.constant(cycles, "i64"), self.constant(amplitude, "f64")
        zero, wave = self.constant(0.0, "f64"), self.name()
        self.op(f"{wave} = pulse.square {n}, {amp}, {zero} : i64, f64, f64 -> {_W}")
        return wave

    def drive(self, state: State, key: Key, cycles: int) -> None:
        (line, tone), wave = state[key], self.square(cycles, 0.25)
        out, out_tone = self.name(), self.name()
        self.op(
            f"{out}, {out_tone} = pulse.drive {line}, {wave}, {tone}"
            f" : {_D}, {_W}, {_T} -> {_D}, {_T}"
        )
        state[key] = (out, out_tone)

    def call(self, state: State, key: Key) -> None:
        (line, tone), amp, out = state[key], self.constant(0.125, "f64"), self.name()
        self.op(
            f"{out}:2 = pulse.call @h({amp}, {line}, {tone}) : (f64, {_D}, {_T}) -> ({_D}, {_T})"
        )
        state[key] = (f"{out}#0", f"{out}#1")

    def readout(self, state: State, key: Key, cycles: int) -> str:
        """A readout; its measurement."""
        (line, tone), wave = state[key], self.square(cycles, 0.2)
        out, out_tone, bit = self.name(), self.name(), self.name()
        self.op(
            f"{out}, {out_tone}, {bit} = pulse.readout {line}, {wave}, {tone}, iq"
            f" : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement"
        )
        state[key] = (out, out_tone)
        return bit

    def measured_if(self, state: State, bit: str, key: Key | None) -> None:
        """A branch on `bit`: where `key` is a drive line, a drive on it in one arm;
        else a value of each arm that nothing takes."""
        test = self.name()
        self.op(f"{test} = pulse.is_set {bit} : !pulse.measurement -> i1")
        out = self.name()
        if key is None:
            self.op(f"{out} = scf.if {test} -> (f64) {{")
            self.indent += "  "
            self.op(f"scf.yield {self.constant(0.5, 'f64')} : f64")
            self.indent = self.indent[:-2]
            self.op("} else {")
            self.indent += "  "
            self.op(f"scf.yield {self.constant(0.25, 'f64')} : f64")
            self.indent = self.indent[:-2]
            self.op("}")
            return
        before = state[key]
        self.op(f"{out}:2 = scf.if {test} -> ({_D}, {_T}) {{")
        self.indent += "  "
        self.drive(state, key, self.rng.choice([12, 40]))
        self.op(f"scf.yield {state[key][0]}, {state[key][1]} : {_D}, {_T}")
        self.indent = self.indent[:-2]
        self.op("} else {")
        self.indent += "  "
        self.op(f"scf.yield {before[0]}, {before[1]} : {_D}, {_T}")
        self.indent = self.indent[:-2]
        self.op("}")
        state[key] = (f"{out}#0", f"{out}#1")

    def wait(self, state: State, key: Key, cycles: int) -> None:
        (line, tone), n = state[key], self.constant(cycles, "i64")
        length, out, kind = self.name(), self.name(), _D if key[0] == "d" else _R
        self.op(f"{length} = pulse.duration_from_int {n} : (i64) -> !pulse.duration")
        self.op(f"{out} = pulse.wait {line}, {length} : ({kind}, !pulse.duration) -> {kind}")
        state[key] = (out, tone)

    def shift(self, state: State, key: Key, phase: str) -> None:
        (line, tone), out = state[key], self.name()
        self.op(f"{out} = pulse.shift_phase {tone}, {phase} : {_T}, f64 -> {_T}")
        state[key] = (line, out)

    def loop(
        self,
        state: State,
        keys: list[Key],
        phase: str,
        trips: int,
        period: int | None,
        body: Callable[[State, str], None],
    ) -> str:
        """An scf.for of `trips` rounds over the lines `keys` and the phase `phase`,
        stating `period` where it is not None; `body` writes a round. The phase after."""
        if self.top_trips is not None and self.indent == "    ":
            trips = self.top_trips
        zero, one = self.constant(0, "index"), self.constant(1, "index")
        count = self.constant(trips, "index")
        inner = {key: (self.name(), self.name()) for key in keys}
        carried, out, index = self.name(), self.name(), self.name()
        kinds = ", ".join(f"{_D if key[0] == 'd' else _R}, {_T}" for key in keys) + ", f64"
        args = ", ".join(f"{inner[key][i]} = {state[key][i]}" for key in keys for i in (0, 1))
        self.op(
            f"{out}:{2 * len(keys) + 1} = scf.for {index} = {zero} to {count} step {one}"
            f" iter_args({args}, {carried} = {phase}) -> ({kinds}) {{"
        )
        self.indent += "  "
        step = self.constant(round(self.rng.uniform(0.01, 0.5), 3), "f64")
        after = self.name()
        self.op(f"{after} = arith.addf {carried}, {step} : f64")
        round_state = dict(inner)
        body(round_state, carried)
        yields = ", ".join(f"{round_state[key][0]}, {round_state[key][1]}" for key in keys)
        self.op(f"scf.yield {yields}, {after} : {kinds}")
        self.indent = self.indent[:-2]
        self.op("}" + (f" {{pulse.period_cycles = {period} : i64}}" if period else ""))
        for i, key in enumerate(keys):
            state[key] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
        return f"{out}#{2 * len(keys)}"


def program(
    seed: int, top_trips: int | None = None, at_scale: bool = False
) -> tuple[str, list[tuple[str, dict]]]:
    """A random program of loops that state their period, nested or alone, and the
    cases it is scheduled under; each loop not in a loop of `top_trips` rounds
    where not None."""
    rng = random.Random(seed)
    controllers = rng.choice([1, 2, 2])
    grids = [rng.choice([1, 2, 3, 4]) for _ in range(controllers)]
    uncertain = rng.random() < 0.5
    qudits = rng.choice([3, 4])
    lines = []
    for q in range(qudits):
        for kind in ("drive", "readout"):
            delay = f", delay_cycles = {rng.choice([1, 3, 7])}" if rng.random() < 0.35 else ""
            lines.append(
                f"#pulse.line<{kind}, qudits = [{q}], controller = {q % controllers}{delay}>"
            )
    ctrls = []
    for grid in grids:
        facts = [f"grid_cycles = {grid}"] if grid > 1 else []
        if uncertain:
            facts.append(f"start_uncertainty_cycles = {rng.choice([1, 2, 3])}")
        ctrls.append("#pulse.controller<" + ", ".join(facts) + ">")
    system = (
        "#pulse.control_system<clock_period_fs = 1000000, "
        f"lines = [{', '.join(lines)}], controllers = [{', '.join(ctrls)}]>"
    )
    w = _Writer(rng, top_trips)

    def branches_here() -> bool:
        """Whether a measured branch is written here: anywhere, but at scale
        (`at_scale`) only in a loop not in a loop. One in a loop in a loop
        has the loop around walked, so as to end where walking it ends."""
        return not at_scale or w.indent == "      "

    state: State = {}
    for q in range(qudits):
        w.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
    for q in range(qudits):
        for kind, fetch, line_type in (("d", "get_drive_line", _D), ("r", "get_readout_line", _R)):
            line, tone = w.name(), w.name()
            w.op(f"{line}, {tone} = pulse.{fetch} %q{q} : (!pulse.qudit) -> ({line_type}, {_T})")
            state[(kind, q)] = (line, tone)
    drives = [("d", q) for q in range(qudits)]
    readouts = [("r", q) for q in range(qudits)]

    def hold(at: State, among: list[Key] | None = None) -> None:
        """A line held late: a wait, then a drive or a readout."""
        key = rng.choice(among or sorted(at))
        w.wait(at, key, rng.choice([300, 700, 2000]) + rng.choice([0, 1, 2]))
        if key[0] == "d":
            w.drive(at, key, rng.choice([24, 40]))
        else:
            w.readout(at, key, 40)

    def round_body(keys: list[Key]) -> Callable[[State, str], None]:
        def body(at: State, phase: str) -> None:
            w.shift(at, keys[0], phase)
            if rng.random() < 0.3:
                w.call(at, keys[0])
            else:
                w.drive(at, keys[0], 40)
            w.drive(at, keys[1], rng.choice([16, 24, 40]))
            for key in keys[2:]:
                bit = w.readout(at, key, rng.choice([40, 100]))
                # A branch on it: a drive in one arm, or a value nothing takes.
                if rng.random() < 0.4 and branches_here():
                    w.measured_if(at, bit, rng.choice([keys[1], None]))

        return body

    def outer_body(keys: list[Key], inner: int | None) -> Callable[[State, str], None]:
        def body(at: State, phase: str) -> None:
            if rng.random() < 0.5:
                w.drive(at, keys[0], 40)
            w.loop(at, keys, phase, rng.choice([12, 20, 40, 120]), inner, round_body(keys))
            read = [key for key in readouts if key in at]
            if read and rng.random() < 0.5:
                bit = w.readout(at, rng.choice(read), 100)
                if rng.random() < 0.5 and branches_here():
                    w.measured_if(at, bit, rng.choice([keys[0], None]))

        return body

    def middle_body(
        keys: list[Key], trips: int, period: int | None, body: Callable[[State, str], None]
    ) -> Callable[[State, str], None]:
        def middle(at: State, phase: str) -> None:
            w.loop(at, keys, phase, trips, period, body)

        return middle

    phase = w.constant(0.0, "f64")
    if rng.random() < 0.5:
        hold(state)
    for _ in range(rng.choice([1, 2, 3])):
        keys = rng.sample(drives, 2)
        if rng.random() < 0.4:
            keys.append(rng.choice(readouts))
        # A drive line held while the first rounds run: they share the drives that may
        # play at once with it, and the rounds after it do not.
        if rng.random() < 0.5:
            hold(state, [key for key in drives if key not in keys])
        if rng.random() < 0.6:
            # A nest: a loop in an outer loop of a few rounds or many, a period
            # stated on either or both; or three deep, the middle loop stating one.
            stated = rng.choice(["inner"] * 9 + ["outer"] * 8 + ["both"] * 3 + ["deep"] * 4)
            inner = rng.choice([120, 240, 600]) if stated in ("inner", "both") else None
            outer = rng.choice([120000, 360000]) if stated != "inner" else None
            around = sorted(set(keys) | {rng.choice(drives + readouts)})
            outer_trips = rng.choice([2, 3, 4, 40])
            if stated == "deep":
                middle = middle_body(around, outer_trips, outer, outer_body(keys, None))
                phase = w.loop(state, around, phase, rng.choice([2, 3]), None, middle)
            else:
                phase = w.loop(state, around, phase, outer_trips, outer, outer_body(keys, inner))
        else:
            trips, period = rng.choice([20, 60, 300]), rng.choice([120, 240, 600])
            phase = w.loop(state, keys, phase, trips, period, round_body(keys))
        # A line the loop played on, used right after it; a line held late.
        if rng.random() < 0.6:
            if rng.random() < 0.3:
                w.call(state, keys[0])
            else:
                w.drive(state, keys[0], 40)
        if rng.random() < 0.5:
            hold(state)
    body = "\n".join(w.lines)
    definitions = _DEFINITIONS if "pulse.call @h" in body else ""
    kernel = f"  func.func @kernel() {{\n{body}\n    return\n  }}\n"
    text = f"{_ALIASES}module attributes {{pulse.control_system = {system}}} {{\n"
    text += f"{definitions}{kernel}}}\n"
    limits = {"max_drives": rng.choice([2, 3]), "max_readouts": rng.choice([1, 2])}
    if rng.random() < 0.5:
        limits["switch_penalty"] = rng.choice([1, 2, 4])
    # A readout's latency, which a branch on it waits for, under every policy.
    latency = {"readout_latency": 30} if rng.random() < 0.3 else {}
    limits |= latency
    return text, [(policy, limits if "rcp" in policy else latency) for policy in POLICIES]


def outcome(text: str, policy: str, limits: dict) -> list:
    """The sorted events of `text` scheduled under `policy`, which pulse-verify
    accepts, or the refusal."""
    try:
        module = native.MLIRPipeline().parse_to_module(text)
        module.schedule(policy, **limits)
        module.run_passes(["pulse-verify"])
        written = native.MLIRPipeline().parse_to_module(module.print())
        written.run_passes(["pulse-expand-calls"])
        return sorted(list(event) for event in written.events())
    except RuntimeError as error:
        lines = str(error).splitlines()
        return ["refused", next((line.strip() for line in lines if "loc(" in line), str(error))]


def verdict(text: str, policy: str, limits: dict) -> str:
    """Whether `text` scheduled under `policy` is accepted by pulse-verify, or
    the refusal: at any trip count, with no events listed."""
    try:
        module = native.MLIRPipeline().parse_to_module(text)
        module.schedule(policy, **limits)
        module.run_passes(["pulse-verify"])
        return "accepted"
    except RuntimeError as error:
        lines = str(error).splitlines()
        return next((line.strip() for line in lines if "loc(" in line), str(error))


# Loops whose lines 0 and 1 are rebound to each other every round, or joined
# every round, over lines given by the drive's and the wait's cycles and the
# cycles held before the loop, driven in `order`, under `policy` with one
# drive lane fewer than lines (or `lanes`). `via`: "yield" (the loop carries
# in place 0 the line and tone of place 1 after their drive, and in place 1
# those of place 0), "if" (a branch swaps them, in either arm) or
# "sync" (a sync joins lines 0 and 1, kept in their places).
_REBOUND = {
    "five": {"lines": [(20, 2, 100), (40, 3, 0), (24, 5, 0), (8, 2, 100), (16, 2, 400)]},
    "four": {"lines": [(20, 3, 0), (20, 0, 250), (8, 2, 0), (4, 1, 400)]},
    "if": {
        "lines": [(40, 3, 100), (12, 5, 0), (4, 5, 20), (4, 5, 20), (8, 3, 20)],
        "order": [4, 1, 0, 3, 2],
        "via": "if",
        "after": True,
    },
    "sync": {
        "lines": [(16, 0, 100), (8, 3, 0), (4, 3, 20), (4, 1, 400), (8, 1, 100)],
        "order": [0, 4, 3, 1, 2],
        "via": "sync",
        "after": True,
        "policy": "rcp",
        "lanes": 3,
    },
}


def rebound_lines(name: str, trips: int) -> str:
    """The loop of _REBOUND[name], of `trips` rounds."""
    spec = _REBOUND[name]
    lines = spec["lines"]
    k = len(lines)
    via = spec.get("via", "yield")
    head, start, body = [], [], []
    for i, (cycles, wait, held) in enumerate(lines):
        head += [
            f"%q{i} = pulse.qudit_alloc {{qudit = {i} : i64}} : !pulse.qudit",
            f"%l{i}, %t{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})",
            f"%n{i} = arith.constant {cycles} : i64",
            f"%w{i} = pulse.square %n{i}, %amp, %z : i64, f64, f64 -> {_W}",
            f"%i{i} = arith.constant {wait} : i64",
            f"%p{i} = pulse.duration_from_int %i{i} : (i64) -> !pulse.duration",
        ]
        if held:
            head += [
                f"%hn{i} = arith.constant {held} : i64",
                f"%hp{i} = pulse.duration_from_int %hn{i} : (i64) -> !pulse.duration",
                f"%h{i} = pulse.wait %l{i}, %hp{i} : ({_D}, !pulse.duration) -> {_D}",
            ]
        start.append(f"%a{i} = {f'%h{i}' if held else f'%l{i}'}, %b{i} = %t{i}")
    for i in spec.get("order", range(k)):
        body += [
            f"  %d{i}, %u{i} = pulse.drive %a{i}, %w{i}, %b{i} : {_D}, {_W}, {_T} -> {_D}, {_T}",
            f"  %e{i} = pulse.wait %d{i}, %p{i} : ({_D}, !pulse.duration) -> {_D}",
        ]
    places = {i: f"%e{i}, %u{i}" for i in range(k)}
    pair = f"{_D}, {_T}, {_D}, {_T}"
    if via == "yield":
        places[0], places[1] = places[1], places[0]
    elif via == "if":
        body += [
            "  %cc = arith.cmpi sge, %j, %c0 : index",
            f"  %s:4 = scf.if %cc -> ({pair}) {{",
            f"    scf.yield %e1, %u1, %e0, %u0 : {pair}",
            "  } else {",
            f"    scf.yield %e1, %u1, %e0, %u0 : {pair}",
            "  }",
        ]
        places[0], places[1] = "%s#0, %s#1", "%s#2, %s#3"
    else:
        body += [f"  %s:2 = pulse.sync %e0, %e1 : {_D}, {_D} -> {_D}, {_D}"]
        places[0], places[1] = "%s#0, %u0", "%s#1, %u1"
    types = ", ".join(f"{_D}, {_T}" for _ in range(k))
    yielded = ", ".join(places[i] for i in range(k))
    after = (
        [f"%f0, %g0 = pulse.drive %o#0, %w0, %o#1 : {_D}, {_W}, {_T} -> {_D}, {_T}"]
        if spec.get("after")
        else []
    )
    lines_attr = ", ".join(f"#pulse.line<drive, qudits = [{i}], controller = 0>" for i in range(k))
    text = "\n    ".join(
        [
            "%amp = arith.constant 0.1 : f64",
            "%z = arith.constant 0.0 : f64",
            "%c0 = arith.constant 0 : index",
            "%c1 = arith.constant 1 : index",
            f"%cn = arith.constant {trips} : index",
            *head,
            f"%o:{2 * k} = scf.for %j = %c0 to %cn step %c1 iter_args({', '.join(start)})"
            f" -> ({types}) {{",
            *body,
            f"  scf.yield {yielded} : {types}",
            "}",
            *after,
            "return",
        ]
    )
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [{lines_attr}]>}} {{
  func.func @kernel() {{
    {text}
  }}
}}
"""


def programs(spec: list) -> list[tuple[str, str, dict]]:
    """The cases of `spec`: ["file", name], ["nested", inner, outer], ["seed", n],
    ["file-huge", name] (the file with its loops of 1000 rounds at 10**9),
    ["huge", n] (seed n, each loop not in a loop of 10**9 rounds, asap and
    alap), ["huge-few", n] (those cases at their own rounds), ["long", n]
    (held_long(n)) or
    ["grouped", n] (grouped_in_a_round(n)), ["after-wait", n, a, b]
    (apart_after_wait(n, (a, b))), ["beside-wait", n, a, b, body]
    (beside_wait(n, (a, b), body)) or ["lanes", lines, lanes, n]
    (many_lanes(lines, lanes, n), under the rcp policies)."""
    out = []
    for kind, *args in spec:
        if kind in ("file", "file-huge"):
            text = (CASES / f"{args[0]}.mlir").read_text()
            if kind == "file-huge":
                text = text.replace(
                    "arith.constant 1000 : index", "arith.constant 1000000000 : index"
                )
            out += [(text, policy, limits) for policy, limits in case_list(args[0])]
        elif kind == "nested":
            text = nested(*args)
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        elif kind == "long":
            text = held_long(args[0])
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        elif kind == "grouped":
            text = grouped_in_a_round(args[0])
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        elif kind == "after-wait":
            trips, *lengths = args
            text = apart_after_wait(trips, tuple(lengths))
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        elif kind == "beside-wait":
            trips, a, b, body = args
            text = beside_wait(trips, (a, b), body)
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        elif kind == "rebound":
            name, trips = args
            spec = _REBOUND[name]
            lanes = spec.get("lanes", len(spec["lines"]) - 1)
            limits = {"max_drives": lanes, "max_readouts": 1}
            out.append((rebound_lines(name, trips), spec.get("policy", "alap_rcp"), limits))
        elif kind == "lanes":
            lines, lanes, trips = args
            text = many_lanes(lines, lanes, trips)
            limits = {"max_drives": lanes, "max_readouts": 1}
            out += [(text, policy, limits) for policy in ("rcp", "alap_rcp")]
        else:
            huge = kind in ("huge", "huge-few")
            text, cases = program(args[0], 10**9 if kind == "huge" else None, huge)
            out += [
                (text, policy, limits)
                for policy, limits in cases
                if not huge or policy in ("asap", "alap")
            ]
    return out


def outcomes(spec: list) -> list[list]:
    return [outcome(text, policy, limits) for text, policy, limits in programs(spec)]


def walked(spec: list) -> list[list]:
    """outcomes(spec) in a process whose passes walk every iteration."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, json.dumps(spec)],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=1800,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


def compare(spec: list) -> None:
    skipped, walk = outcomes(spec), walked(spec)
    names = [(tuple(entry), policy) for entry in spec for _, policy, _ in programs([entry])]
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ[:10]}"


# Walked, these unroll or peel a loop, and the tone-change pass then places a
# tone change of the copies before the tone's previous operation: the walked
# side is the wrong one, and the fix is that pass's.
_TONE_CHANGE_PLACEMENT = {"s1312"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                reason="a walked copy's tone change is placed before the tone is free",
                strict=True,
            ),
        )
        if name in _TONE_CHANGE_PLACEMENT
        else name
        for name in sorted(_DIFFERED)
    ],
)
def test_programs_that_differed_schedule_alike_skipped_and_walked(name):
    compare([["file", name]])


# Cases built to need a skip that went wrong: each must still skip, or it
# shows nothing. margin_crosses_zero is not among them: its skip is the one
# now refused, and no counted skip is left at 120 or 10**4 rounds.
_MUST_SKIP = {
    "lane_order_in_a_round": None,
    "off_grid_call_apart": None,
    "forward_pass_that_stands": None,
    "lane_taken_over_by_another_group": None,
    "group_shifts_change_within_a_run": None,
}


def skips(names: dict[str, int | None]) -> dict[str, int]:
    """How many times the passes left rounds out scheduling each case under
    the policy it differed under (CUDAQ_PULSE_TEST_COUNT_SKIPS)."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, "--skips", json.dumps(names)],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_COUNT_SKIPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


def _skips_of(name: str, rounds: int | None) -> int:
    policy, limits = _DIFFERED[name]
    text = (CASES / f"{name}.mlir").read_text()
    if rounds is not None:
        text = re.sub(
            r"%cn = arith.constant \d+ : index", f"%cn = arith.constant {rounds} : index", text
        )
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **limits)
    return sum(int(n) for n in re.findall(r"pulse\.test_skips = (\d+)", module.print()))


def jump_checks(spec: list) -> list[list[int]]:
    """For each program of `spec`, how many checks of a jump over its rounds
    failed and how many times the pass was gone through again for one
    (CUDAQ_PULSE_TEST_JUMP_CHECKS), in a process of its own."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, "--checks", json.dumps(spec)],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_JUMP_CHECKS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


def _checks_of(text: str, policy: str, limits: dict) -> list[int]:
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **limits)
    found = re.findall(r"pulse\.test_jump_checks = array<i64: (\d+), (\d+)>", module.print())
    return [sum(int(failed) for failed, _ in found), sum(int(redone) for _, redone in found)]


def test_lines_rebound_to_each_other_schedule_alike_without_a_pass_again():
    """Lines rebound to each other every round, by the loop's yield or by a
    branch, or joined every round by a sync: the loop's paces repeat every
    two rounds, but its rounds do not move what it carries alike, and no
    lane picks those turns. A jump over runs of two rounds there did not
    hold, and the pass was gone through again, at up to 1.27 times the
    cost. Such a loop is not jumped over by runs: no jump check fails, as
    none does where runs are not looked for."""
    spec = [
        ["rebound", "five", 66],
        ["rebound", "four", 1003],
        ["rebound", "if", 97],
        ["rebound", "sync", 101],
    ]
    compare(spec)
    assert jump_checks(spec) == [[0, 0]] * len(spec)


def test_requests_taking_turns_on_one_slot_schedule_alike_without_a_pass_again():
    """Requests on a link of one slot, in a loop whose lanes take turns: its
    rounds move the lines alike, but the requests hold each other back
    through the one slot, and a jump over runs of rounds there did not
    hold, at up to 1.18 times the cost. Runs are not looked for in a loop
    whose requests use a link of one slot: no jump check fails."""
    spec = [
        ["file", "requests_take_turns_on_one_slot_97"],
        ["file", "requests_take_turns_on_one_slot_66"],
    ]
    compare(spec)
    assert jump_checks(spec) == [[0, 0]] * len(programs(spec))


def test_cases_built_to_skip_do_skip():
    counts = skips(_MUST_SKIP)
    none = [name for name in _MUST_SKIP if counts[name] == 0]
    assert not none, f"no skip in {none}: {counts}"


def test_stated_loop_in_a_stated_loop_keeps_both_periods():
    # Each round of the outer loop starts 300 cycles after the one before, and
    # each round of the inner loop 100 cycles after the one before in it.
    events = outcome(nested(100, 300), "asap", {})
    assert [event[3] for event in events if event[0] == "drive"] == [0, 100, 300, 400, 600, 700]
    compare([["nested", inner, outer] for inner, outer in ((100, 300), (100, 200), (40, 80))])


def test_groups_in_a_round_schedule_alike_skipped_and_walked():
    compare([["grouped", trips] for trips in (7, 40, 300)])


# Lines on two controllers that move apart after a run-time wait, the longer
# drive on either: the rounds left out end where walked, which a later
# answer, taken once every line of its timeline is done, shows. In the arm
# of the answer's branch the lines are on timeline 0; beside it, each on a
# timeline of its own.
_AFTER_WAIT = [
    entry
    for trips in (7, 40, 300)
    for lengths in ((20, 12), (12, 20))
    for entry in (["after-wait", trips, *lengths], ["beside-wait", trips, *lengths, ""])
]


def test_groups_after_a_run_time_wait_schedule_alike_skipped_and_walked():
    compare(_AFTER_WAIT)


def test_a_measured_branch_beside_a_run_time_wait_schedules_alike_skipped_and_walked():
    """beside_wait(.., "measured"): each round's branch on a measurement of
    the second controller drives a line of timeline 1. Where the rounds are
    left out, the branch's tail ends on that timeline, as walked: on
    timeline 0 it held the drive of the first answer's arm back under alap,
    to 640 cycles at 40 rounds where walked it is at 436. "in-branch": the
    arm sends a request on the link the loop carries, which no submission
    of the body yields."""
    compare(
        [
            ["beside-wait", trips, *lengths, body]
            for trips in (40, 300, 10**4)
            for lengths in ((20, 12), (12, 20))
            for body in ("measured", "in-branch")
        ]
    )


def test_a_run_time_wait_in_each_round_beside_a_wait_costs_alap_what_asap_does():
    """beside_wait(.., "request"): a run-time wait in each round moves its
    timeline's floor and ceiling, so no round is left out and both passes
    walk the 10**4 rounds. Testing the groups of each round anyway made alap
    cost 9 times what asap does (0.20 s against 0.023 s), where it costs
    twice as much (0.039 s against 0.020 s) testing none: the tests pause
    longer after each round that leaves no group out, and the backward
    pass walks the loop rather than peel its head, every round but the last
    3, and regroup it."""
    text = beside_wait(10**4, (20, 12), "request")

    def schedule(policy: str) -> Callable[[], object]:
        def run() -> object:
            module = native.MLIRPipeline().parse_to_module(text)
            return module.schedule(policy)

        return run

    seconds = cpu_seconds_each({policy: schedule(policy) for policy in ("asap", "alap")})
    assert seconds["alap"] < 4 * seconds["asap"], seconds


def test_groups_after_a_run_time_wait_of_10_9_rounds_schedule_in_bounded_time():
    found, _ = bounded([["after-wait", 10**9, 20, 12], ["after-wait", 10**9, 12, 20]], cpu_s=60)
    assert found == ["accepted"] * 2 * len(POLICIES), found


def test_loops_on_more_lanes_than_a_heap_keeps_schedule_alike_skipped_and_walked():
    """Loops on more than 64 drive lanes, which the passes keep in order by
    time apart from a heap: 70 lines whose groups move apart on 68 lanes,
    which bind, and on 80; and 3 such lines on 70 lanes, whose lanes meet
    within the rounds left, so the loop skips the rounds before they do and
    goes on from there (as the cases t464 and u3510 do on few lanes)."""
    compare([["lanes", 70, 68, 300], ["lanes", 70, 80, 40], ["lanes", 3, 70, 40]])


def bounded(spec: list, cpu_s: int = 60, rss_mb: int = 600) -> tuple[list[str], float]:
    """The verdicts of programs(spec), skipped, in a child stopped past `cpu_s` seconds or
    `rss_mb` MB, and the seconds they took there: the passes leave iterations
    out, or they could not finish."""
    code = _child.limits(cpu_s, rss_mb)
    code += "import json, time\nfrom tests.test_skip_walk_agree import programs, verdict\n"
    code += f"cases = programs({spec!r})\nstart = time.process_time()\n"
    code += "found = [verdict(*case) for case in cases]\n"
    code += "print(json.dumps([found, time.process_time() - start]))\n"
    root = Path(__file__).parent.parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=4 * cpu_s,
    )
    assert run.returncode == 0, f"the child exited {run.returncode}: {run.stderr[-2000:]}"
    found, seconds = json.loads(run.stdout.splitlines()[-1])
    return found, seconds


def test_groups_in_a_round_of_10_9_iterations_schedule_in_bounded_time():
    # Walked, 10**9 iterations would take hours: a few seconds is room for a
    # slow runner, not a budget.
    found, seconds = bounded([["grouped", 10**9]], cpu_s=60)
    assert found == ["accepted"] * len(POLICIES), found
    assert seconds < 10, f"{seconds:.2f} s of CPU for the four policies"


def test_loops_of_10_9_rounds_schedule_in_bounded_time_and_memory():
    # The nests below, each loop not in a loop taking 10**9 rounds: a pass
    # that walked them would not finish. Each is accepted where it is at its
    # own few rounds, and refused where it is. Under rcp and alap_rcp a few
    # of them are still walked: tests/test_scheduler_1e9.py runs those
    # policies, leaving those nests out.
    seeds = range(320, 360)
    found, _ = bounded([["huge", seed] for seed in seeds])
    few = [verdict(*case) for seed in seeds for case in programs([["huge-few", seed]])]
    assert [v == "accepted" for v in found] == [v == "accepted" for v in few], (found, few)


# The programs of a measured branch whose tails the skipped loop has to place: each loop of
# 1000 rounds in them. Not tail_carried_measurement: a loop that reads a measurement it
# carries is not grouped (loopGroups), and is walked, on main as here.
_TAILS = (
    "unused_tail",
    "tail_untimed_use",
    "tail_inner_branch_measurement",
    "tail_in_inner_loop",
    "inner_branch_drives",
    "inner_branch_nested",
    "inner_steady_still",
    "inner_steady_moved",
    "inner_carried_measurement",
)


def test_branch_tails_of_10_9_rounds_schedule_in_bounded_time_and_memory():
    # Each tail is placed where walking ends it (the agreement cases above), at 10**9
    # rounds as at 1000, so the loop is never walked to place it.
    found, _ = bounded([["file-huge", name] for name in _TAILS])
    assert found == ["accepted"] * len(found), found


# Only the outcome-chosen change: the answer_retune_* cases are kept loops
# that wait on a request in each round, and their schedule takes time in
# proportion to the rounds, held line or not (the same loops on a tone of
# their own take as long): answer_retune_every_round under every policy,
# answer_retune_settle under alap_rcp, and answer_retune_line_not_carried,
# walked, under alap and alap_rcp. 10**9 rounds of them do not finish.
_HELD_LINES = ("outcome_arm_retune_settle",)


def test_lines_held_at_value_chosen_tone_changes_over_10_9_rounds_schedule_in_bounded_time():
    # A line held until an answer or an outcome is in, in each of 10**9
    # rounds: the rounds repeat, so they are left out as at 1000.
    found, _ = bounded([["file-huge", name] for name in _HELD_LINES])
    assert found == ["accepted"] * len(found), found


def test_tone_changes_each_played_at_once_on_their_line_hold_nothing():
    # In an arm on an outcome, s923 shifts a phase and at once drives with
    # the tone on the same line, twice: that drive waits for the tone anyway,
    # so no line is held there, and the program ends where it did before
    # tone changes held lines (an earlier version ended 15 cycles later).
    text = (CASES / "s923.mlir").read_text()
    ends = {
        policy: max(event[3] + event[4] for event in outcome(text, policy, limits))
        for policy, limits in case_list("s923")
    }
    assert ends == {"asap": 7783747, "alap": 7783747, "rcp": 7784125, "alap_rcp": 7784125}


def test_a_loop_past_2_61_cycles_is_refused():
    # 10**9 rounds that each hold a drive line 10**10 cycles: 10**19 cycles,
    # past any time of a schedule. Each policy refuses it rather than wrap.
    found, _ = bounded([["long", 10**9]])
    assert all("runs past" in v for v in found), found


def test_stated_period_nests_schedule_alike_skipped_and_walked():
    compare([["seed", seed] for seed in range(320, 360)])


# Seeds whose refused stated loop named one round's need differently with
# its rounds left out and walked: walked, the rounds were not noted
# repeating more than a period apart and were pinned again and again, and
# left out, the excess of the rounds between two read was put on one.
_ROUND_NEED_SEEDS = [489, 512, 1518, 1669, 2071, 2263, 2278, 2498, 2585]


def test_a_refused_stated_loop_names_one_need_skipped_and_walked():
    compare([["seed", seed] for seed in _ROUND_NEED_SEEDS])


def _scaled_case(seed: int, scale: float, policy: str) -> tuple[str, dict]:
    """Seed *seed*'s program with each stated period times *scale*, rounded,
    and its limits under *policy*."""
    text, cases = program(seed)
    text = re.sub(
        r"pulse\.period_cycles = (\d+) : i64",
        lambda m: f"pulse.period_cycles = {max(1, round(int(m[1]) * scale))} : i64",
        text,
    )
    return text, dict(cases)[policy]


def _with_period(text: str, line: int, cycles: int) -> str:
    """*text* with the loop at *line* (1-based) stating *cycles*."""
    lines = text.split("\n")
    indent = len(lines[line - 1]) - len(lines[line - 1].lstrip())
    for at in range(line, len(lines)):
        if lines[at].startswith(" " * indent + "}"):
            lines[at] = re.sub(
                r"pulse\.period_cycles = \d+", f"pulse.period_cycles = {cycles}", lines[at]
            )
            return "\n".join(lines)
    raise AssertionError(f"no loop ends after line {line}")


def _named_need(refusal: str) -> tuple[int, int]:
    """The line of the refused loop and the need its refusal names."""
    found = re.search(r'loc\("-":(\d+):\d+\): this loop states .* needs (\d+) ', refusal)
    assert found, refusal
    return int(found[1]), int(found[2])


def test_a_refused_stated_loop_names_a_need_on_its_grid():
    # Counted per round, one round of this loop needs 100 cycles, between
    # steps of its lines' grid of 3: the refusal names 102, which compiles.
    text, limits = _scaled_case(168, 0.8, "rcp")
    line, need = _named_need(verdict(text, "rcp", limits))
    assert need == 102
    assert verdict(_with_period(text, line, need), "rcp", limits) == "accepted"


def test_a_refused_stated_loop_searches_no_longer_than_its_program_compiles():
    # The first period the search tries is refused for another loop, not
    # around this one, and so is the longest: no period between is tried,
    # and the refusal takes less than compiling the program once more with
    # the need it names stated (which that other loop refuses in turn).
    text, limits = _scaled_case(566, 0.3, "rcp")
    line, need = _named_need(verdict(text, "rcp", limits))
    assert need == 102
    restated = _with_period(text, line, need)
    times = cpu_seconds_each(
        {
            "refused": lambda: verdict(text, "rcp", limits),
            "restated": lambda: verdict(restated, "rcp", limits),
        }
    )
    assert times["refused"] < 1.5 * times["restated"], times


@pytest.mark.parametrize("seed, scale, need", [(1416, 0.3, 40), (2513, 0.5, 100)])
def test_a_refused_inner_stated_loop_names_the_least_period_found_before(seed, scale, need):
    # An inner loop whose longest periods make its outer loop's rounds too
    # long: the search from the period it started at before finds the same
    # least period that keeps it.
    text, limits = _scaled_case(seed, scale, "rcp")
    line, named = _named_need(verdict(text, "rcp", limits))
    assert named == need
    assert verdict(_with_period(text, line, need), "rcp", limits) == "accepted"


@pytest.mark.level2
@pytest.mark.parametrize(
    "first_seed",
    [pytest.param(seed, id=f"{seed}-{seed + 39}") for seed in range(0, 400, 40) if seed != 320],
)
def test_more_stated_period_nests_schedule_alike_skipped_and_walked(first_seed):
    # The level-one test above covers 320–359. Each remaining batch can run
    # in a separate CI shard and has its own walked subprocess timeout.
    compare([["seed", seed] for seed in range(first_seed, first_seed + 40)])


if __name__ == "__main__":
    if sys.argv[1] == "--skips":
        names = json.loads(sys.argv[2])
        print(json.dumps({name: _skips_of(name, rounds) for name, rounds in names.items()}))
    elif sys.argv[1] == "--checks":
        print(json.dumps([_checks_of(*case) for case in programs(json.loads(sys.argv[2]))]))
    else:
        print(json.dumps(outcomes(json.loads(sys.argv[1]))))
