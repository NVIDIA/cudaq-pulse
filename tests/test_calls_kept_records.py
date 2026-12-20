# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A function a ``pulse.call`` runs may return the measurements its readouts
make: a readout is a gate of a calibration database, as a drive is. The
schedule passes place such a call and keep it, and whatever reads the
measurement (a branch, a classical function's argument, a value a loop
carries) waits for it as for a readout written in place: the readout's end,
then the feedback latency.

Each shot here is written twice: its gates as calls of their definitions,
and each gate's operations written where it is applied. Loaded with
``pulse.load(..., schedule=...)`` under each policy, the two are one
program: the same schedule, the same controller export and the same
simulation. Scheduled on the module, the calls stay calls and the schedule
read through them is the schedule written out.
"""

from __future__ import annotations

import dataclasses

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
D, R, T, W, M = (
    "!pulse.drive_line",
    "!pulse.readout_line",
    "!pulse.tone",
    "!pulse.waveform",
    "!pulse.measurement",
)
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"

# The database: a gate on one qudit, a gate on two, and a readout of a qudit,
# which takes both its lines and syncs them before it reads out, so that it
# follows the qudit's gates.
DEFINITIONS = f"""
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
  func.func private @cz(%a: {D}, %at: {T}, %b: {D}, %bt: {T}) -> ({D}, {T}, {D}, {T})
      attributes {{pulse.length_cycles = 24 : i64, {TIMED}}} {{
    %n = arith.constant 24 : i64
    %amp = arith.constant 0.3 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}
    %s:2 = pulse.sync %a, %b : {D}, {D} -> {D}, {D}
    %b1, %bt1 = pulse.drive %s#1, %w, %bt <{{duration_cycles = 24 : i64, start_cycles = 0 : i64}}>
        : {D}, {W}, {T} -> {D}, {T}
    %e:2 = pulse.sync %s#0, %b1 : {D}, {D} -> {D}, {D}
    return %e#0, %at, %e#1, %bt1 : {D}, {T}, {D}, {T}
  }}
  func.func private @read(%d: {D}, %dt: {T}, %r: {R}, %rt: {T})
      -> ({D}, {T}, {R}, {T}, {M}) attributes {{pulse.length_cycles = 100 : i64, {TIMED}}} {{
    %n = arith.constant 100 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}
    %s:2 = pulse.sync %d, %r : {D}, {R} -> {D}, {R}
    %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq
        <{{duration_cycles = 100 : i64, start_cycles = 0 : i64}}> : {R}, {W}, {T} -> {R}, {T}, {M}
    return %s#0, %dt, %r1, %rt1, %m : {D}, {T}, {R}, {T}, {M}
  }}
"""

# The readout as the passes placed it before a call could return a
# measurement: the same operations, its measurement kept inside.
UNRECORDED = (
    DEFINITIONS.split("  func.func private @read(")[1]
    .replace(f", {T}, {M}) attributes", f", {T}) attributes")
    .replace(f"%rt1, %m : {D}, {T}, {R}, {T}, {M}", f"%rt1 : {D}, {T}, {R}, {T}")
)


class Shot:
    """The text of a shot, its gates as calls (``kept``) or as their
    operations where they are applied (``in place``). A qudit is (drive
    line, its tone, readout line, its tone), each the name of its current
    value."""

    def __init__(self, kept: bool, qudits: int, records: bool = True) -> None:
        self.kept = kept
        self.qudits = qudits
        # Whether a readout call returns its measurement.
        self.records = records
        self.lines: list[str] = []
        self.count = 0
        # The link classical calls travel on, once one is taken.
        self.link: str | None = None
        self.q = []
        for k in range(qudits):
            qudit = f"%q{k} : (!pulse.qudit)"
            self.emit(f"%d{k}, %dt{k} = pulse.get_drive_line {qudit} -> ({D}, {T})")
            self.emit(f"%r{k}, %rt{k} = pulse.get_readout_line {qudit} -> ({R}, {T})")
            self.q.append([f"%d{k}", f"%dt{k}", f"%r{k}", f"%rt{k}"])

    def emit(self, line: str) -> None:
        self.lines.append("    " + line)

    def name(self, base: str = "v") -> str:
        self.count += 1
        return f"%{base}{self.count}"

    def _waveform(self, cycles: int, amp: float) -> str:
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
            w = self._waveform(16, 0.5)
            self.emit(f"{out}:2 = pulse.drive {d}, {w}, {t} : {D}, {W}, {T} -> {D}, {T}")
        self.q[k][:2] = [f"{out}#0", f"{out}#1"]

    def cz(self, a: int, b: int) -> None:
        da, ta = self.q[a][:2]
        db, tb = self.q[b][:2]
        if self.kept:
            out = self.name("cz")
            self.emit(
                f"{out}:4 = pulse.call @cz({da}, {ta}, {db}, {tb}) : ({D}, {T}, {D}, {T})"
                f" -> ({D}, {T}, {D}, {T})"
            )
            self.q[a][:2] = [f"{out}#0", f"{out}#1"]
            self.q[b][:2] = [f"{out}#2", f"{out}#3"]
            return
        w = self._waveform(24, 0.3)
        s, p, e = self.name("s"), self.name("p"), self.name("e")
        self.emit(f"{s}:2 = pulse.sync {da}, {db} : {D}, {D} -> {D}, {D}")
        self.emit(f"{p}:2 = pulse.drive {s}#1, {w}, {tb} : {D}, {W}, {T} -> {D}, {T}")
        self.emit(f"{e}:2 = pulse.sync {s}#0, {p}#0 : {D}, {D} -> {D}, {D}")
        self.q[a][0] = f"{e}#0"
        self.q[b][:2] = [f"{e}#1", f"{p}#1"]

    def read(self, k: int) -> str:
        """Reads qudit *k* out; the name of its measurement."""
        d, dt, r, rt = self.q[k]
        if self.kept:
            out = self.name("read")
            results = 5 if self.records else 4
            self.emit(
                f"{out}:{results} = pulse.call @read({d}, {dt}, {r}, {rt}) : ({D}, {T}, {R}, {T})"
                f" -> ({D}, {T}, {R}, {T}{f', {M}' if self.records else ''})"
            )
            self.q[k] = [f"{out}#0", f"{out}#1", f"{out}#2", f"{out}#3"]
            return f"{out}#4"
        w = self._waveform(100, 0.05)
        s, o = self.name("s"), self.name("o")
        self.emit(f"{s}:2 = pulse.sync {d}, {r} : {D}, {R} -> {D}, {R}")
        self.emit(f"{o}:3 = pulse.readout {s}#1, {w}, {rt}, iq : {R}, {W}, {T} -> {R}, {T}, {M}")
        self.q[k] = [f"{s}#0", dt, f"{o}#0", f"{o}#1"]
        return f"{o}#2"

    def values(self, ks) -> list[str]:
        return [v for k in ks for v in self.q[k]]

    def types(self, ks) -> list[str]:
        return [t for _ in ks for t in (D, T, R, T)]

    def loop(self, trips: int, ks, round_, carried: str | None = None) -> str | None:
        """An ``scf.for`` of *trips* rounds over the lines of qudits *ks*;
        *round_* writes a round and, with *carried* (a measurement before the
        loop), takes the round before's measurement and returns this round's.
        The loop's carried measurement after it, or None."""
        c0, c1, cn, out = self.name("c"), self.name("c"), self.name("c"), self.name("loop")
        self.emit(f"{c0} = arith.constant 0 : index")
        self.emit(f"{c1} = arith.constant 1 : index")
        self.emit(f"{cn} = arith.constant {trips} : index")
        link = [self.link] if self.link else []
        inits = self.values(ks) + link + ([carried] if carried else [])
        types = self.types(ks) + ["!classical.link"] * len(link) + ([M] if carried else [])
        args = [self.name("it") for _ in inits]
        pairs = ", ".join(f"{a} = {i}" for a, i in zip(args, inits, strict=True))
        self.emit(
            f"{out}:{len(inits)} = scf.for {self.name('i')} = {c0} to {cn} step {c1}"
            f" iter_args({pairs}) -> ({', '.join(types)}) {{"
        )
        for j, k in enumerate(ks):
            self.q[k] = args[4 * j : 4 * j + 4]
        if link:
            self.link = args[4 * len(ks)]
        made = round_(self, args[-1] if carried else None)
        yielded = self.values(ks) + ([self.link] if link else []) + ([made] if carried else [])
        self.emit(f"scf.yield {', '.join(yielded)} : {', '.join(types)}")
        self.emit("}")
        for j, k in enumerate(ks):
            self.q[k] = [f"{out}#{4 * j + n}" for n in range(4)]
        if link:
            self.link = f"{out}#{4 * len(ks)}"
        return f"{out}#{len(inits) - 1}" if carried else None

    def take_link(self) -> None:
        self.link = self.name("link")
        self.emit(f"{self.link} = classical.get_link {{device = 0 : i64}} : !classical.link")

    def word(self, value: int) -> str:
        out = self.name("word")
        self.emit(f"{out} = arith.constant {value} : i64")
        return out

    def submit(self, function: str, values: list[str], types: list[str]) -> str:
        """Sends *values* to the classical function *function*; its future."""
        if self.link is None:
            self.take_link()
        out = self.name("sent")
        self.emit(
            f"{out}:2 = classical.submit {self.link}, @{function}({', '.join(values)})"
            f" : ({', '.join(types)}) -> (!classical.link, !classical.future)"
        )
        self.link = f"{out}#0"
        return f"{out}#1"

    def answer(self, future: str, function: str) -> str:
        out = self.name("answer")
        self.emit(f"{out} = classical.wait {future}, @{function} : i1")
        return out

    def if_true(self, bit: str, k: int, then) -> None:
        """A branch on the i1 *bit*: *then* writes its arm, on qudit *k*'s
        drive line and tone."""
        out = self.name("if")
        before = list(self.q[k][:2])
        self.emit(f"{out}:2 = scf.if {bit} -> ({D}, {T}) {{")
        then(self)
        self.emit(f"scf.yield {self.q[k][0]}, {self.q[k][1]} : {D}, {T}")
        self.emit("} else {")
        self.emit(f"scf.yield {before[0]}, {before[1]} : {D}, {T}")
        self.emit("}")
        self.q[k][:2] = [f"{out}#0", f"{out}#1"]

    def if_set(self, measurement: str, k: int, then) -> None:
        """A branch on *measurement*: *then* writes its arm, on qudit *k*'s
        drive line and tone."""
        bit = self.name("bit")
        self.emit(f"{bit} = pulse.is_set {measurement} : {M} -> i1")
        self.if_true(bit, k, then)

    def shift_phase(self, k: int, phase: float) -> None:
        t, v, out = self.q[k][1], self.name("ph"), self.name("sp")
        self.emit(f"{v} = arith.constant {phase} : f64")
        self.emit(f"{out} = pulse.shift_phase {t}, {v} : {T}, f64 -> {T}")
        self.q[k][1] = out

    def text(self, head: str = "", attributes: str = "") -> str:
        arguments = ", ".join(f"%q{k}: !pulse.qudit" for k in range(self.qudits))
        module = f"module{attributes} {{\n{head}"
        if self.kept:
            # Only the definitions the shot calls: a function no call runs
            # is a program of its own, and the passes schedule it.
            body = "\n".join(self.lines)
            for definition in DEFINITIONS.split("  func.func private ")[1:]:
                if definition.startswith("@read(") and not self.records:
                    definition = "@read(" + UNRECORDED
                if f"pulse.call {definition.split('(')[0]}(" in body:
                    module += "  func.func private " + definition
        return (
            module
            + f"  func.func @shot({arguments}) {{\n"
            + "\n".join(self.lines)
            + "\n    return\n  }\n}\n"
        )


def write(build, qudits: int, records: bool = True, **text) -> tuple[str, str]:
    """The shot *build* writes, as calls and in place."""
    forms = []
    for kept in (True, False):
        shot = Shot(kept, qudits, records)
        build(shot)
        forms.append(shot.text(**text))
    return forms[0], forms[1]


# ---- the shots -------------------------------------------------------------


def rounds_of_gates_and_a_readout(shot: Shot) -> None:
    """Three rounds of a gate, a gate on both qudits and a readout of the
    second, whose measurement nothing reads."""

    def round_(s: Shot, _):
        s.x(0)
        s.cz(0, 1)
        s.read(1)

    shot.loop(3, (0, 1), round_)


def a_correction_in_each_round(shot: Shot) -> None:
    """Each round branches on its own readout: a change of the first
    qudit's tone and a gate on it."""

    def round_(s: Shot, _):
        s.x(0)
        s.cz(0, 1)
        m = s.read(1)

        def arm(a: Shot):
            a.shift_phase(0, 0.25)
            a.x(0)

        s.if_set(m, 0, arm)

    shot.loop(3, (0, 1), round_)


def the_round_before_decides(shot: Shot) -> None:
    """Each round branches on the measurement of the round before, which
    the loop carries."""
    first = shot.read(1)

    def round_(s: Shot, before):
        s.if_set(before, 0, lambda a: a.x(0))
        s.cz(0, 1)
        return s.read(1)

    shot.loop(3, (0, 1), round_, carried=first)


def the_last_round_read_after(shot: Shot) -> None:
    """The measurement of the loop's last round decides a gate after it."""
    first = shot.read(1)

    def round_(s: Shot, _):
        s.x(1)
        return s.read(1)

    last = shot.loop(3, (1,), round_, carried=first)
    assert last is not None
    shot.if_set(last, 0, lambda a: a.x(0))


SHOTS = (
    rounds_of_gates_and_a_readout,
    a_correction_in_each_round,
    the_round_before_decides,
    the_last_round_read_after,
)


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def loaded(text: str, system, policy: str, qudits: int, **options):
    return pulse.load(text, entry="shot", qudits=system.qudits[:qudits], schedule=policy, **options)


# What names a loop's round in the export: a kept loop may schedule its
# first rounds apart where the same loop with its gates written out does
# not, calls that return no measurement as well (bounded: a round or two,
# whatever the trips). The events are the same; their rounds are numbered
# from where the loop starts.
ROUND_KEYS = ("iteration", "segment")


def export_or_refusal(program):
    """Every event and classical call of the controller export, without the
    numbers of loop rounds, or the refusal's type and message where the
    program is not exported."""
    try:
        exported = program.export_to_controller()
    except pulse.PulseError as error:
        return (type(error).__name__, str(error))
    return [
        [{k: v for k, v in item.items() if k not in ROUND_KEYS} for item in exported[part]]
        for part in ("events", "calls")
    ]


# One case of each shot at level 0, under a policy each.
LEVEL0 = dict(zip(SHOTS, ("alap_rcp", "asap", "alap", "rcp"), strict=True))
CASES = [
    pytest.param(
        build,
        policy,
        id=f"{build.__name__}-{policy}",
        marks=pytest.mark.level0 if LEVEL0[build] == policy else (),
    )
    for build in SHOTS
    for policy in POLICIES
]


@pytest.mark.parametrize(("build", "policy"), CASES)
def test_a_shot_of_readout_calls_loads_as_its_gates_written_out(build, policy, system):
    kept, in_place = write(build, 2)
    with_calls = loaded(kept, system, policy, 2)
    written = loaded(in_place, system, policy, 2)
    assert list(with_calls.schedule) == list(written.schedule)
    assert export_or_refusal(with_calls) == export_or_refusal(written)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("build", SHOTS, ids=lambda build: build.__name__)
def test_a_shot_of_readout_calls_simulates_as_its_gates_written_out(build, policy, system):
    kept, in_place = write(build, 2)
    results = [
        pulse.simulate(loaded(text, system, policy, 2), levels=2, dt_ns=0.5, seed=7)
        for text in (kept, in_place)
    ]
    np.testing.assert_allclose(
        results[0].density_matrix, results[1].density_matrix, rtol=0, atol=1e-12
    )
    assert [b.probability for b in results[0].branches] == pytest.approx(
        [b.probability for b in results[1].branches], abs=1e-12
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("build", SHOTS, ids=lambda build: build.__name__)
def test_the_schedule_read_through_readout_calls_is_the_schedule_written_out(build, policy, system):
    """Scheduled on the module, the calls stay calls and the loops stay
    rolled; the schedule read through the calls is the loaded program's."""
    kept, in_place = write(build, 2)
    module = native.MLIRPipeline().parse_to_module(kept)
    module.schedule(policy)
    module.run_passes(["pulse-verify"])
    read = schedule_of(module.event_tree(10_000), ScheduledEvent)
    written = loaded(in_place, system, policy, 2)
    assert list(read) == [dataclasses.replace(event, qudit=-1) for event in written.schedule]


# ---- rounds of a code's size, and classical messages -----------------------

# A round of a distance-3 surface code's size: nine data qudits (0 to 8) and
# eight ancillas (9 to 16), each ancilla with the data qudits it checks, one
# per layer of two-qudit gates.
CHECKS = {
    9: (0, 1, 3, 4),
    10: (1, 2, 4, 5),
    11: (3, 4, 6, 7),
    12: (4, 5, 7, 8),
    13: (0, 1),
    14: (2, 5),
    15: (3, 6),
    16: (7, 8),
}
LINKED = ' attributes {classical.links = {"0" = {name = "host"}}}'


def _callable(name: str, args: str, results: str) -> str:
    key = 0x811C9DC5
    for byte in name.encode():
        key = ((key ^ byte) * 0x01000193) & 0xFFFFFFFF
    return (
        f"  classical.callable @{name} {{args = [{args}], device = 0 : i64, dispatch_key ="
        f" {key} : i64, latency_max_ns = 1.0e+01 : f64, latency_min_ns = 0.0 : f64,"
        ' latency_nominal_ns = 1.0e+01 : f64, mode = "bounded",'
        f' results = [{results}], submit = "eager"}}\n'
    )


SYNDROMES = _callable("syndromes", '"bits:8"', "")
DECIDE = _callable("decide", '"i64"', '"bits:1"')
DECIDE_ON = _callable("decide_on", '"bits:1"', '"bits:1"')


def rounds_of_checks(shot: Shot) -> None:
    """Three rounds: each ancilla prepared, checked against its data qudits
    and read out, and the eight measurements sent to a decoder."""
    shot.take_link()

    def round_(s: Shot, _):
        for ancilla in CHECKS:
            s.x(ancilla)
        for layer in range(4):
            for ancilla, data in CHECKS.items():
                if layer < len(data):
                    s.cz(data[layer], ancilla)
        for ancilla in CHECKS:
            s.x(ancilla)
        s.submit("syndromes", [s.read(ancilla) for ancilla in CHECKS], [M] * len(CHECKS))

    shot.loop(3, range(17), round_)


def a_request_beside_the_calls(shot: Shot) -> None:
    """Rounds of gates, each with a request that takes no measurement and a
    gate its answer decides."""
    shot.take_link()

    def round_(s: Shot, _):
        s.x(0)
        s.cz(0, 1)
        answer = s.answer(s.submit("decide", [s.word(3)], ["i64"]), "decide")
        s.if_true(answer, 0, lambda a: a.x(0))

    shot.loop(3, (0, 1), round_)


def a_request_of_the_rounds_measurement(shot: Shot) -> None:
    """The same, the request taking the round's measurement."""
    shot.take_link()

    def round_(s: Shot, _):
        s.x(0)
        s.cz(0, 1)
        record = s.read(1)
        answer = s.answer(s.submit("decide_on", [record], [M]), "decide_on")
        s.if_true(answer, 0, lambda a: a.x(0))

    shot.loop(3, (0, 1), round_)


def _links():
    from cudaq_pulse.classical import Link

    return pulse.ControlSystem(links={"host": Link(fixed_ns=50, feedback_ns=100)})


@pytest.mark.parametrize("policy", POLICIES)
def test_rounds_of_a_codes_size_load_as_their_gates_written_out(policy, system):
    kept, in_place = write(rounds_of_checks, 17, head=SYNDROMES, attributes=LINKED)
    machine = _links()
    with_calls = loaded(kept, system, policy, 17, control_system=machine)
    written = loaded(in_place, system, policy, 17, control_system=machine)
    # Under the policies with resource limits a readout call of these rounds
    # is placed apart from its operations in place, whether it returns its
    # measurement or not; that it returns it moves nothing (readout_rounds).
    if "rcp" not in policy:
        assert list(with_calls.schedule) == list(written.schedule)
        assert export_or_refusal(with_calls) == export_or_refusal(written)
    exported = with_calls.export_to_controller()
    readouts = [e for e in exported["events"] if e["kind"] == "readout"]
    calls = exported["calls"]
    assert len(readouts) == 3 * len(CHECKS) and len(calls) == 3
    # Each round's message leaves once its last measurement is known.
    for k, call in enumerate(calls):
        last = max(e["end_cycles"] for e in readouts[8 * k : 8 * k + 8])
        assert call["submit_cycles"] >= last


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("build", "head"),
    ((a_request_beside_the_calls, DECIDE), (a_request_of_the_rounds_measurement, DECIDE_ON)),
    ids=("no_measurement", "the_rounds_measurement"),
)
def test_a_request_beside_unplaced_calls_is_placed_and_due_after_the_link(
    build, head, policy, system
):
    kept, in_place = write(build, 2, head=head, attributes=LINKED)
    machine = _links()
    with_calls = loaded(kept, system, policy, 2, control_system=machine)
    written = loaded(in_place, system, policy, 2, control_system=machine)
    assert list(with_calls.schedule) == list(written.schedule)
    assert export_or_refusal(with_calls) == export_or_refusal(written)
    exported = with_calls.export_to_controller()
    calls = exported["calls"]
    assert len(calls) == 3
    # Due once the link has carried the request and the function has
    # answered: 50 ns there, 100 ns back and its 10 ns, in cycles.
    for call in calls:
        assert call["due_cycles"] - call["submit_cycles"] == round(160 * system.clock_ghz)
    readouts = [e for e in exported["events"] if e["kind"] == "readout"]
    if readouts:
        # Sent once the round's measurement is known.
        assert [call["submit_cycles"] for call in calls] == [e["end_cycles"] for e in readouts]
    else:
        assert [call["submit_cycles"] for call in calls] == [0, 100, 200]


def readout_rounds(shot: Shot) -> None:
    """The rounds of a code's size, their measurements sent nowhere."""

    def round_(s: Shot, _):
        for ancilla in CHECKS:
            s.x(ancilla)
        for layer in range(4):
            for ancilla, data in CHECKS.items():
                if layer < len(data):
                    s.cz(data[layer], ancilla)
        for ancilla in CHECKS:
            s.x(ancilla)
            s.read(ancilla)

    shot.loop(3, range(17), round_)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_readout_call_is_placed_as_before_when_it_returns_its_measurement(policy, system):
    """A readout call that returns its measurement is placed where the same
    call that keeps it inside was placed, under every policy."""
    kept, _ = write(readout_rounds, 17)
    unrecorded, _ = write(readout_rounds, 17, records=False)
    assert kept.count(f", {M})\n") > unrecorded.count(f", {M})\n")
    assert list(loaded(kept, system, policy, 17).schedule) == list(
        loaded(unrecorded, system, policy, 17).schedule
    )


def _latency(system):
    """One controller with a feedback latency of 37 cycles (a fine delay of
    a readout line: the lit test schedule_calls_return_a_measurement.mlir,
    since load() refuses line delays)."""
    from cudaq_pulse import Controller, ControlSystem

    return ControlSystem(
        controllers=[
            Controller(
                clock_ghz=system.clock_ghz,
                feedback_latency_cycles=37,
                max_fine_delay_ns=2.0,
                drive_lines=list(range(17)),
                readout_lines=list(range(17)),
            )
        ]
    )


RESOURCE_CASES = [
    pytest.param(
        build,
        policy,
        records,
        id=f"{build.__name__}-{policy}-{'returned' if records else 'kept'}",
        marks=pytest.mark.level0 if (build, policy, records) == (SHOTS[0], "rcp", True) else (),
    )
    for build in SHOTS
    for policy in ("rcp", "alap_rcp")
    # Only the first shot reads no measurement, so only it is written with
    # the measurement kept inside the call as well.
    for records in ((True, False) if build is SHOTS[0] else (True,))
]


@pytest.mark.parametrize(("build", "policy", "records"), RESOURCE_CASES)
def test_a_readout_call_holds_its_readout_line_for_the_latency_as_in_place(
    build, policy, records, system
):
    """Under the policies with resource limits, a readout line is free again
    the feedback latency after its readout ends, a readout call's as one
    written in place, whether the call returns its measurement or not."""
    machine = _latency(system)
    kept, in_place = write(build, 2, records=records)
    with_calls = loaded(kept, system, policy, 2, control_system=machine)
    written = loaded(in_place, system, policy, 2, control_system=machine)
    assert list(with_calls.schedule) == list(written.schedule)
    assert export_or_refusal(with_calls) == export_or_refusal(written)
    readouts = sorted(
        (event.line, event.start_cycles, event.start_cycles + event.duration_cycles)
        for event in with_calls.schedule
        if event.kind == "readout"
    )
    assert len(readouts) >= 3
    for (line, _, end), (next_line, start, _) in zip(readouts, readouts[1:], strict=False):
        assert line != next_line or start >= end + 37
