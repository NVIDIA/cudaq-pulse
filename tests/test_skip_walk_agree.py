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
    "lane_order_in_a_round": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    # Not one that differed: a call ready off its lines' grid in a loop
    # whose groups move apart.
    "off_grid_call_apart": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    "margin_crosses_zero": ("rcp", {"max_drives": 3, "max_readouts": 1}),
    "forward_pass_that_stands": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
    "lane_taken_over_by_another_group": ("rcp", {"max_drives": 2, "max_readouts": 1}),
    "group_shifts_change_within_a_run": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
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


def programs(spec: list) -> list[tuple[str, str, dict]]:
    """The cases of `spec`: ["file", name], ["nested", inner, outer], ["seed", n],
    ["file-huge", name] (the file with its loops of 1000 rounds at 10**9),
    ["huge", n] (seed n, each loop not in a loop of 10**9 rounds, asap and
    alap), ["huge-few", n] (those cases at their own rounds), ["long", n]
    (held_long(n)) or
    ["grouped", n] (grouped_in_a_round(n)) or ["lanes", lines, lanes, n]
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
_TONE_CHANGE_PLACEMENT = {"s686", "s1312"}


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


def test_a_loop_past_2_61_cycles_is_refused():
    # 10**9 rounds that each hold a drive line 10**10 cycles: 10**19 cycles,
    # past any time of a schedule. Each policy refuses it rather than wrap.
    found, _ = bounded([["long", 10**9]])
    assert all("runs past" in v for v in found), found


def test_stated_period_nests_schedule_alike_skipped_and_walked():
    compare([["seed", seed] for seed in range(320, 360)])


@pytest.mark.level2
def test_more_stated_period_nests_schedule_alike_skipped_and_walked():
    compare([["seed", seed] for seed in [*range(320), *range(360, 400)]])


if __name__ == "__main__":
    if sys.argv[1] == "--skips":
        names = json.loads(sys.argv[2])
        print(json.dumps({name: _skips_of(name, rounds) for name, rounds in names.items()}))
    else:
        print(json.dumps(outcomes(json.loads(sys.argv[1]))))
