# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A branch on a readout whose arms hold no pulse still yields the lines it
holds once the outcome reaches their controller, which can be after the
program's last operation. The schedule passes take that instant as they take
a sync's: the makespan reaches it, and under alap and alap_rcp no operation
ends after the forward schedule's last one.

A loop kept rolled is scheduled the same whether the passes skip its rounds
or walk them: each program here is scheduled with its loops kept and with
every round written out (which the passes can only walk), under every
policy, and the two give the same events. Before, a walked round left the
outcome's instant out of the makespan, the backward pass could not fit
under it, and alap gave the forward schedule, while the same loop with its
rounds skipped gave an alap schedule that ended a drive after the last
operation.
"""

from __future__ import annotations

import itertools

import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
LIMITS = {"max_drives": 2, "max_readouts": 1}


def machine(grids: tuple[int, int], delays: tuple[int, int]) -> str:
    """Two controllers: qudit 0's drive line and qudit 1's drive and readout
    lines on the first, qudit 2's drive line on the second."""
    (g0, g1), (dd, dr) = grids, delays
    return (
        "#pulse.control_system<clock_period_fs = 1000000, lines = ["
        "#pulse.line<drive, qudits = [0], controller = 0>, "
        f"#pulse.line<drive, qudits = [1], controller = 0, delay_cycles = {dd}>, "
        f"#pulse.line<readout, qudits = [1], controller = 0, delay_cycles = {dr}>, "
        "#pulse.line<drive, qudits = [2], controller = 1>], controllers = ["
        f"#pulse.controller<grid_cycles = {g0}, start_uncertainty_cycles = 1>, "
        f"#pulse.controller<grid_cycles = {g1}, start_uncertainty_cycles = 1>]>"
    )


class Writer:
    """The kernel of one program, its loops kept or every round written out."""

    def __init__(self):
        self.lines: list[str] = []
        self.names = itertools.count()

    def new(self) -> str:
        return f"%v{next(self.names)}"

    def drive(self, line: str, tone: str, wave: str) -> tuple[str, str]:
        out, tone_out = self.new(), self.new()
        self.lines.append(
            f"{out}, {tone_out} = pulse.drive {line}, {wave}, {tone} : !d, !w, !t -> !d, !t"
        )
        return out, tone_out

    def readout_branch(self, line, tone, wave, held, held_tone):
        """A readout, and a branch on it whose arms yield the held line as it is."""
        out, tone_out, m, bit = self.new(), self.new(), self.new(), self.new()
        self.lines.append(
            f"{out}, {tone_out}, {m} = pulse.readout {line}, {wave}, {tone}, iq"
            " : !r, !w, !t -> !r, !t, !m"
        )
        self.lines.append(f"{bit} = pulse.is_set {m} : !m -> i1")
        result = self.new()
        self.lines += [
            f"{result}:2 = scf.if {bit} -> (!d, !t) {{",
            f"  scf.yield {held}, {held_tone} : !d, !t",
            "} else {",
            f"  scf.yield {held}, {held_tone} : !d, !t",
            "}",
        ]
        return out, tone_out, f"{result}#0", f"{result}#1"


def program(rounds: tuple[int, int], grids, delays, kept: bool) -> str:
    """Qudit 0 and 1 drive for rounds[0] rounds; qudit 1 drives and is read
    rounds[1] times, each time branching on the outcome with qudit 2's line,
    which is on the other controller; qudit 0 drives once more."""
    w = Writer()
    head = [
        "%q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
        "%q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit",
        "%q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit",
        "%d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)",
        "%d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)",
        "%r1, %u1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)",
        "%d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)",
        "%a = arith.constant 0.25 : f64",
        "%z = arith.constant 0.0 : f64",
        "%n24 = arith.constant 24 : i64",
        "%n40 = arith.constant 40 : i64",
        "%n100 = arith.constant 100 : i64",
        "%w24 = pulse.square %n24, %a, %z : i64, f64, f64 -> !w",
        "%w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !w",
        "%w100 = pulse.square %n100, %a, %z : i64, f64, f64 -> !w",
        "%lo = arith.constant 0 : index",
        "%one = arith.constant 1 : index",
    ]
    w.lines += head
    state = {"d0": "%d0", "t0": "%t0", "d1": "%d1", "t1": "%t1", "r1": "%r1", "u1": "%u1"}
    state |= {"d2": "%d2", "t2": "%t2"}

    def first(s):
        s["d0"], s["t0"] = w.drive(s["d0"], s["t0"], "%w40")
        s["d1"], s["t1"] = w.drive(s["d1"], s["t1"], "%w40")

    def second(s):
        s["d1"], s["t1"] = w.drive(s["d1"], s["t1"], "%w40")
        s["r1"], s["u1"], s["d2"], s["t2"] = w.readout_branch(
            s["r1"], s["u1"], "%w100", s["d2"], s["t2"]
        )

    for count, body, keys in (
        (rounds[0], first, ("d0", "t0", "d1", "t1")),
        (rounds[1], second, ("d1", "t1", "r1", "u1", "d2", "t2")),
    ):
        if not kept:
            for _ in range(count):
                body(state)
            continue
        types = {"d": "!d", "t": "!t", "r": "!r", "u": "!t"}
        ub, result = w.new(), w.new()
        args = {k: w.new() for k in keys}
        w.lines.append(f"{ub} = arith.constant {count} : index")
        inits = ", ".join(f"{args[k]} = {state[k]}" for k in keys)
        sig = ", ".join(types[k[0]] for k in keys)
        w.lines.append(
            f"{result}:{len(keys)} = scf.for %i{next(w.names)} = %lo to {ub} step %one "
            f"iter_args({inits}) -> ({sig}) {{"
        )
        inner = dict(state) | args
        body(inner)
        w.lines.append(f"scf.yield {', '.join(inner[k] for k in keys)} : {sig}")
        w.lines.append("}")
        for index, k in enumerate(keys):
            state[k] = f"{result}#{index}"
    state["d0"], state["t0"] = w.drive(state["d0"], state["t0"], "%w24")
    body_text = "\n    ".join(w.lines)
    return (
        "!d = !pulse.drive_line\n!r = !pulse.readout_line\n!t = !pulse.tone\n"
        "!w = !pulse.waveform\n!m = !pulse.measurement\n"
        f"module attributes {{pulse.control_system = {machine(grids, delays)}}} {{\n"
        f"  func.func @kernel() {{\n    {body_text}\n    return\n  }}\n}}\n"
    )


def events(text: str, policy: str) -> list[tuple]:
    """The events of *text* scheduled under *policy*, which pulse-verify accepts."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return sorted(tuple(event) for event in module.events())


SHAPES = [
    pytest.param((20, 50), (3, 2), (1, 3), id="grids-delays"),
    pytest.param((20, 50), (1, 1), (0, 0), id="every-cycle"),
    pytest.param((7, 30), (3, 2), (0, 0), id="grids"),
    pytest.param((3, 40), (2, 3), (1, 0), id="short-first"),
]


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("rounds", "grids", "delays"), SHAPES)
def test_kept_loops_schedule_as_their_rounds_written_out(rounds, grids, delays, policy):
    kept = events(program(rounds, grids, delays, kept=True), policy)
    walked = events(program(rounds, grids, delays, kept=False), policy)
    assert kept == walked


@pytest.mark.parametrize(("rounds", "grids", "delays"), SHAPES)
def test_alap_moves_the_drives_and_ends_by_the_last_operation(rounds, grids, delays):
    for kept in (True, False):
        text = program(rounds, grids, delays, kept)
        asap, alap = events(text, "asap"), events(text, "alap")
        assert alap != asap
        # (kind, line, qudit, start, duration), the start with the line's
        # delay: no operation ends later than asap's last one.
        delay = {0: 0, 1: delays[0], 2: delays[1], 3: 0}
        last = [max(e[3] + e[4] - delay[e[1]] for e in each) for each in (asap, alap)]
        assert last[1] <= last[0]
        # Qudit 0's first drive moves later, to the readouts' end.
        drives = sorted(e[-2] for e in alap if e[0] == "drive" and e[1] == 0)
        assert drives[0] > 0


BARRIER_MACHINE = (
    "#pulse.control_system<clock_period_fs = 1000000, lines = ["
    "#pulse.line<drive, qudits = [0], controller = 0>, "
    "#pulse.line<readout, qudits = [0], controller = 0>, "
    "#pulse.line<drive, qudits = [1], controller = 1>], controllers = ["
    "#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>, "
    "#pulse.controller<feedback_latency_cycles = 20, peer_latency_cycles = 30>]>"
)


def barrier_program(rounds: int, kept: bool) -> str:
    """*rounds* rounds of a drive of qudit 0 and a readout of it, each
    branching on the outcome with qudit 1's line, then a blocking call's
    wait and a drive of each qudit."""
    w = Writer()
    w.lines += [
        "%q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
        "%q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit",
        "%d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)",
        "%r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)",
        "%d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)",
        "%a = arith.constant 0.25 : f64",
        "%z = arith.constant 0.0 : f64",
        "%n40 = arith.constant 40 : i64",
        "%n100 = arith.constant 100 : i64",
        "%w40 = pulse.square %n40, %a, %z : i64, f64, f64 -> !w",
        "%w100 = pulse.square %n100, %a, %z : i64, f64, f64 -> !w",
        "%lo = arith.constant 0 : index",
        "%one = arith.constant 1 : index",
    ]
    keys = ("d0", "t0", "r0", "u0", "d1", "t1")
    state = {k: f"%{k}" for k in keys}

    def body(s):
        s["d0"], s["t0"] = w.drive(s["d0"], s["t0"], "%w40")
        s["r0"], s["u0"], s["d1"], s["t1"] = w.readout_branch(
            s["r0"], s["u0"], "%w100", s["d1"], s["t1"]
        )

    if kept:
        types = {"d": "!d", "t": "!t", "r": "!r", "u": "!t"}
        ub, result = w.new(), w.new()
        args = {k: w.new() for k in keys}
        sig = ", ".join(types[k[0]] for k in keys)
        w.lines.append(f"{ub} = arith.constant {rounds} : index")
        inits = ", ".join(f"{args[k]} = {state[k]}" for k in keys)
        w.lines.append(
            f"{result}:{len(keys)} = scf.for %i{next(w.names)} = %lo to {ub} step %one "
            f"iter_args({inits}) -> ({sig}) {{"
        )
        inner = dict(args)
        body(inner)
        w.lines.append(f"scf.yield {', '.join(inner[k] for k in keys)} : {sig}")
        w.lines.append("}")
        state = {k: f"{result}#{index}" for index, k in enumerate(keys)}
    else:
        for _ in range(rounds):
            body(state)
    w.lines += [
        "%l = classical.get_link {device = 0 : i64} : !classical.link",
        "%l1, %h = classical.submit %l, @f() : () -> (!classical.link, !classical.future)",
        "%n = classical.wait %h, @f : i64",
    ]
    w.drive(state["d0"], state["t0"], "%w40")
    w.drive(state["d1"], state["t1"], "%w40")
    body_text = "\n    ".join(w.lines)
    return (
        "!d = !pulse.drive_line\n!r = !pulse.readout_line\n!t = !pulse.tone\n"
        "!w = !pulse.waveform\n!m = !pulse.measurement\n"
        f"module attributes {{pulse.control_system = {BARRIER_MACHINE}}} {{\n"
        "  classical.callable @f {dispatch_key = 1 : i64, device = 0 : i64,"
        ' args = [], results = ["i64"], latency_min_ns = 0.0,'
        ' latency_nominal_ns = 10.0, latency_max_ns = 10.0, mode = "blocking",'
        ' submit = "eager", dispatch_key_override}\n'
        f"  func.func @kernel() {{\n    {body_text}\n    return\n  }}\n}}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_blocking_wait_after_kept_rounds_waits_as_after_them_written_out(policy):
    """The wait after the loop waits for the last outcome's instant, whether
    the rounds are skipped or walked: under asap, 1050 (the last readout ends
    at 1000, and the outcome reaches qudit 1's controller 50 later)."""
    kept = events(barrier_program(10, kept=True), policy)
    walked = events(barrier_program(10, kept=False), policy)
    assert kept == walked
    if policy == "asap":
        assert [e[3] for e in kept if e[0] == "answer"] == [1050]
