# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A readout gate that returns its records and has more readouts at once
than may run at once is run as its copy under the limits, and a record of
the copy is usable where the copy's readout of it ends, then the feedback
latency: a branch on it starts there, as after the same readouts written in
place.

The gate reads two qudits at once. Under one readout at once its copy reads
the first and then the second; the branch is on the second's record.
"""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

D, R, T, W, M = (
    "!pulse.drive_line",
    "!pulse.readout_line",
    "!pulse.tone",
    "!pulse.waveform",
    "!pulse.measurement",
)
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
POLICIES = ("rcp", "alap_rcp")
LATENCY = 37
READ = 100

# A gate, and a readout of two qudits at once that returns both records; it
# takes both lines of each qudit and syncs them before the qudit's readout,
# and with *hold* after it too, so the drive line is held to the readout's end.
X = f"""
  func.func private @x(%d: {D}, %t: {T}) -> ({D}, {T})
      attributes {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {D}, {W}, {T} -> {D}, {T}
    return %d1, %t1 : {D}, {T}
  }}
"""
LINES = ", ".join([D, T, R, T] * 2)


def read2(hold: bool) -> str:
    body = ""
    returned = []
    for k in range(2):
        body += (
            f"    %s{k}:2 = pulse.sync %d{k}, %r{k} : {D}, {R} -> {D}, {R}\n"
            f"    %a{k}, %at{k}, %m{k} = pulse.readout %s{k}#1, %w, %rt{k}, iq"
            f" <{{duration_cycles = {READ} : i64, start_cycles = 0 : i64}}>"
            f" : {R}, {W}, {T} -> {R}, {T}, {M}\n"
        )
        if hold:
            body += f"    %e{k}:2 = pulse.sync %s{k}#0, %a{k} : {D}, {R} -> {D}, {R}\n"
            returned += [f"%e{k}#0", f"%dt{k}", f"%e{k}#1", f"%at{k}"]
        else:
            returned += [f"%s{k}#0", f"%dt{k}", f"%a{k}", f"%at{k}"]
    params = ", ".join(f"%d{k}: {D}, %dt{k}: {T}, %r{k}: {R}, %rt{k}: {T}" for k in range(2))
    return (
        f"  func.func private @read2({params}) -> ({LINES}, {M}, {M})\n"
        f"      attributes {{pulse.length_cycles = {READ} : i64, {TIMED}}} {{\n"
        f"    %n = arith.constant {READ} : i64\n"
        "    %amp = arith.constant 0.05 : f64\n"
        "    %zero = arith.constant 0.0 : f64\n"
        f"    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}\n"
        + body
        + f"    return {', '.join(returned)}, %m0, %m1 : {LINES}, {M}, {M}\n  }}\n"
    )


class Shot:
    """A shot on two qudits, its gates as calls (``kept``) or as their
    operations where they are applied. A qudit is (drive line, its tone,
    readout line, its tone), each the name of its value now."""

    def __init__(self, kept: bool, hold: bool) -> None:
        self.kept = kept
        self.hold = hold
        self.lines: list[str] = []
        self.count = 0
        self.q = []
        for k in range(2):
            qudit = f"%q{k} : (!pulse.qudit)"
            self.emit(f"%d{k}, %dt{k} = pulse.get_drive_line {qudit} -> ({D}, {T})")
            self.emit(f"%r{k}, %rt{k} = pulse.get_readout_line {qudit} -> ({R}, {T})")
            self.q.append([f"%d{k}", f"%dt{k}", f"%r{k}", f"%rt{k}"])

    def emit(self, line: str) -> None:
        self.lines.append("    " + line)

    def name(self, base: str) -> str:
        self.count += 1
        return f"%{base}{self.count}"

    def waveform(self, cycles: int, amp: float) -> str:
        n, a, z, w = self.name("n"), self.name("a"), self.name("z"), self.name("w")
        self.emit(f"{n} = arith.constant {cycles} : i64")
        self.emit(f"{a} = arith.constant {amp} : f64")
        self.emit(f"{z} = arith.constant 0.0 : f64")
        self.emit(f"{w} = pulse.square {n}, {a}, {z} : i64, f64, f64 -> {W}")
        return w

    def x(self, k: int) -> None:
        d, t = self.q[k][:2]
        out = self.name("x")
        if self.kept:
            self.emit(f"{out}:2 = pulse.call @x({d}, {t}) : ({D}, {T}) -> ({D}, {T})")
        else:
            w = self.waveform(16, 0.5)
            self.emit(f"{out}:2 = pulse.drive {d}, {w}, {t} : {D}, {W}, {T} -> {D}, {T}")
        self.q[k][:2] = [f"{out}#0", f"{out}#1"]

    def read2(self) -> str:
        """Reads both qudits out; the name of the second's record."""
        types = ", ".join([D, T, R, T] * 2)
        if self.kept:
            out = self.name("read")
            self.emit(
                f"{out}:10 = pulse.call @read2({', '.join(self.q[0] + self.q[1])})"
                f" : ({types}) -> ({types}, {M}, {M})"
            )
            self.q = [[f"{out}#{4 * k + i}" for i in range(4)] for k in range(2)]
            return f"{out}#9"
        w = self.waveform(READ, 0.05)
        record = ""
        for k in range(2):
            d, dt, r, rt = self.q[k]
            s, o = self.name("s"), self.name("o")
            self.emit(f"{s}:2 = pulse.sync {d}, {r} : {D}, {R} -> {D}, {R}")
            self.emit(
                f"{o}:3 = pulse.readout {s}#1, {w}, {rt}, iq : {R}, {W}, {T} -> {R}, {T}, {M}"
            )
            self.q[k] = [f"{s}#0", dt, f"{o}#0", f"{o}#1"]
            if self.hold:
                e = self.name("e")
                self.emit(f"{e}:2 = pulse.sync {s}#0, {o}#0 : {D}, {R} -> {D}, {R}")
                self.q[k] = [f"{e}#0", dt, f"{e}#1", f"{o}#1"]
            record = f"{o}#2"
        return record

    def correct(self, record: str) -> None:
        """A gate on the first qudit where *record* is set."""
        bit, out = self.name("bit"), self.name("if")
        before = list(self.q[0][:2])
        self.emit(f"{bit} = pulse.is_set {record} : {M} -> i1")
        self.emit(f"{out}:2 = scf.if {bit} -> ({D}, {T}) {{")
        self.x(0)
        self.emit(f"scf.yield {self.q[0][0]}, {self.q[0][1]} : {D}, {T}")
        self.emit("} else {")
        self.emit(f"scf.yield {before[0]}, {before[1]} : {D}, {T}")
        self.emit("}")
        self.q[0][:2] = [f"{out}#0", f"{out}#1"]

    def round(self) -> None:
        self.x(0)
        self.x(1)
        self.correct(self.read2())

    def loop(self, trips: int) -> None:
        c0, c1, cn, out = self.name("c"), self.name("c"), self.name("c"), self.name("loop")
        self.emit(f"{c0} = arith.constant 0 : index")
        self.emit(f"{c1} = arith.constant 1 : index")
        self.emit(f"{cn} = arith.constant {trips} : index")
        inits = self.q[0] + self.q[1]
        args = [self.name("it") for _ in inits]
        types = ", ".join([D, T, R, T] * 2)
        pairs = ", ".join(f"{a} = {i}" for a, i in zip(args, inits, strict=True))
        self.emit(
            f"{out}:8 = scf.for {self.name('i')} = {c0} to {cn} step {c1}"
            f" iter_args({pairs}) -> ({types}) {{"
        )
        self.q = [args[0:4], args[4:8]]
        self.round()
        self.emit(f"scf.yield {', '.join(self.q[0] + self.q[1])} : {types}")
        self.emit("}")
        self.q = [[f"{out}#{4 * k + i}" for i in range(4)] for k in range(2)]

    def text(self) -> str:
        return (
            "module {\n"
            + (X + read2(self.hold) if self.kept else "")
            + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
            + "\n".join(self.lines)
            + "\n    return\n  }\n}\n"
        )


def shot(kept: bool, rounds: int | None, hold: bool = True) -> str:
    """One round, or a kept loop of *rounds* rounds: a gate on each qudit,
    the readout of both, and a gate on the first where the second's record
    is set."""
    written = Shot(kept, hold)
    if rounds is None:
        written.round()
    else:
        written.loop(rounds)
    return written.text()


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def machine(system):
    """One controller on the system's clock, a feedback latency of 37 cycles,
    four drives and one readout at once."""
    from cudaq_pulse import Controller, ControlSystem

    return ControlSystem(
        controllers=[
            Controller(
                clock_ghz=system.clock_ghz,
                feedback_latency_cycles=LATENCY,
                max_fine_delay_ns=2.0,
                drive_lines=list(range(17)),
                readout_lines=list(range(17)),
            )
        ],
        max_concurrent_drives=4,
        max_concurrent_readouts=1,
    )


def loaded(text: str, system, policy: str):
    return pulse.load(
        text,
        entry="shot",
        qudits=system.qudits[:2],
        control_system=machine(system),
        schedule=policy,
    )


def corrections(program) -> list[tuple[int, int]]:
    """Per round, (the end of the second qudit's readout, the start of the
    gate the branch on its record holds): the readouts in order, and the
    drives of the first qudit that start after a readout of the round ends."""
    events = sorted(program.schedule, key=lambda e: e.start_cycles)
    reads = [e for e in events if e.kind == "readout" and e.qudit == 1]
    gates = [e for e in events if e.kind == "drive" and e.qudit == 0]
    found = []
    for read in reads:
        end = read.start_cycles + read.duration_cycles
        found.append((end, min(g.start_cycles for g in gates if g.start_cycles >= end)))
    return found


COPY = "read2.limit4.1.lat37"


def agrees(with_calls, written) -> None:
    """The two load, export and simulate alike."""
    assert list(with_calls.schedule) == list(written.schedule)
    assert with_calls.export_to_controller()["events"] == written.export_to_controller()["events"]
    results = [
        pulse.simulate(program, levels=2, dt_ns=0.5, seed=7) for program in (with_calls, written)
    ]
    np.testing.assert_allclose(
        results[0].density_matrix, results[1].density_matrix, rtol=0, atol=1e-12
    )
    assert [b.probability for b in results[0].branches] == pytest.approx(
        [b.probability for b in results[1].branches], abs=1e-12
    )


def check_records(program, rounds: int | None) -> None:
    """In every round the gate the branch holds starts the feedback latency
    after the second qudit's readout ends, and the two readouts of a round
    run one after the other, the first qudit's first."""
    found = corrections(program)
    assert len(found) == (rounds or 1)
    for end, start in found:
        assert start == end + LATENCY
    reads = sorted((e.start_cycles, e.qudit) for e in program.schedule if e.kind == "readout")
    for (first, q0), (second, q1) in zip(reads[::2], reads[1::2], strict=True):
        assert (q0, q1, second - first) == (0, 1, READ)


@pytest.mark.parametrize("rounds", (None, 3), ids=("one_round", "kept_loop"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_record_of_a_copy_is_usable_after_the_copys_readout(policy, rounds, system):
    """The readout gate holds each qudit's drive line to its readout's end
    and runs as its copy, its second readout 100 cycles after its first. The
    branch on the second record starts its gate the feedback latency after
    that readout ends, in every round, and the program loads, exports and
    simulates as the same readouts written in place."""
    with_calls = loaded(shot(True, rounds), system, policy)
    written = loaded(shot(False, rounds), system, policy)
    check_records(with_calls, rounds)
    agrees(with_calls, written)


@pytest.mark.parametrize("rounds", (None, 3), ids=("one_round", "kept_loop"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_record_of_a_copy_that_syncs_only_before_its_readouts(policy, rounds, system):
    """The readout gate syncs each qudit's two lines before its readout
    only. The record is usable as above. Placed as a unit, the copy hands
    the second qudit's drive line on where its readout of that qudit starts
    (100 cycles in); written in place, the sync hands it on where the lines
    meet and the readout waits for the readout unit after. So under rcp the
    next round's gate on that qudit starts at that readout's start with the
    copy, and at the sync in place; otherwise the two are one program."""
    with_calls = loaded(shot(True, rounds, hold=False), system, policy)
    written = loaded(shot(False, rounds, hold=False), system, policy)
    check_records(with_calls, rounds)
    if policy == "alap_rcp" or rounds is None:
        agrees(with_calls, written)
        return
    kept, placed = list(with_calls.schedule), list(written.schedule)
    assert len(kept) == len(placed)
    reads = [e.start_cycles for e in kept if e.kind == "readout" and e.qudit == 1]
    moved = [(a, b) for a, b in zip(kept, placed, strict=True) if a != b]
    assert len(moved) == rounds - 1
    for (a, b), read in zip(moved, reads, strict=False):
        assert (a.kind, a.qudit, b.kind, b.qudit) == ("drive", 1, "drive", 1)
        assert a.start_cycles == read > b.start_cycles


def _calls(text: str) -> list[tuple[str, int, int]]:
    return [
        (name, int(start), int(cycles))
        for name, cycles, start in re.findall(
            r"pulse\.call @([\w.]+)\(.*?duration_cycles = (\d+) : i64.*?start_cycles = (\d+)",
            text,
        )
    ]


@pytest.mark.parametrize("rounds", (None, 3, 1000), ids=("one_round", "loop_3", "loop_1000"))
@pytest.mark.parametrize("policy", POLICIES)
def test_the_kept_module_runs_the_copy_and_places_the_branch_after_its_record(
    policy, rounds, system
):
    """Scheduled on the module, the readout call runs the copy and keeps
    its records; the gate in the branch starts the copy's second readout's
    end, then the latency, after the copy's start; a kept loop stays one
    loop whatever its rounds, with each call written once."""
    module = native.MLIRPipeline().parse_to_module(shot(True, rounds))
    module.schedule(policy, max_drives=4, max_readouts=1, readout_latency=LATENCY)
    module.run_passes(["pulse-verify"])
    text = module.print()
    copy = re.search(rf"func\.func private @{re.escape(COPY)}\(.*?\n  \}}\n", text, re.S)
    assert copy is not None
    assert f"{M}, {M}) attributes {{pulse.lane_limits = array<i64: 4, 1, 0, {LATENCY}>" in (
        copy.group(0)
    )
    assert re.findall(r"pulse\.readout .*?start_cycles = (\d+)", copy.group(0)) == ["0", str(READ)]
    body = text[text.index("func.func @shot(") :]
    calls = _calls(body)
    names = [name for name, _, _ in calls]
    if rounds is None:
        assert "scf.for" not in body
        assert names == ["x", "x", COPY, "x"]
    else:
        # The loop's first round may be scheduled apart, with calls of its own.
        assert body.count("scf.for") == 1
        assert names in (["x", "x", COPY, "x"], ["x", "x", COPY, "x"] * 2)
    for k in range(0, len(calls), 4):
        (_, read_start, read_cycles), (_, gate_start, _) = calls[k + 2], calls[k + 3]
        assert read_cycles == 2 * READ
        assert gate_start == read_start + 2 * READ + LATENCY
    assert module.call_operands()[2][:2] == (COPY, "read2")
