# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random programs that call calibration definitions holding coupling lines,
for tests/test_load_coupling_definitions.py.

A case is made of a seed:

- a control system of three qudits: coupling lines (0, 1), (1, 2), 0, 1
  and 2, on one controller or two, with random delays of the coupling and
  drive lines, coupling lines on timesteps of their own, fine delays, and a
  limit on the drives played at once (None, 1 or 2);
- definitions: ``x``, one to three two-qudit gates that fetch one to three
  coupling lines in a random order, drive each at baseband once or twice,
  and turn and hold or drive their qudits' drive lines (a qudit is
  sometimes reached by coupling lines alone), and ``f``, one qudit's flux;
- a program of two to seven calls on random qudits, either way round, every
  amplitude a named value.

With ``offsets``, a definition's coupling lines first play past cycle 0.
"""

from __future__ import annotations

import random
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DT = "!pulse.drive_line, !pulse.tone"
CL = "!pulse.coupling_line"
NQ = 3
PAIRS = [(0, 1), (1, 2)]


def machine(r: random.Random) -> tuple[ControlSystem, dict[str, Any]]:
    """A random control system, and what it was drawn as."""
    two = r.random() < 0.35
    fine = r.random() < 0.4

    def line(q: Any) -> CouplingLine:
        own = {}
        step = 1
        if r.random() < 0.3:
            step = r.choice([2, 4, 8])
            own["cycles_per_timestep"] = step
        choices = [0.0, 0.0, 0.5 * step, 1.0 * step, 2.0 * step]
        if fine and step == 1:
            choices += [0.25, 1.25]
        return CouplingLine(q, delay_ns=r.choice(choices), **own)

    delays = [r.choice([0.0, 0.0, 0.5, 1.0] + ([0.25] if fine else [])) for _ in range(NQ)]
    limit = r.choice([None, None, 1, 2])
    desc: dict[str, Any] = dict(two=two, ddel=delays, limit=limit, fine=fine)
    extra = {"max_fine_delay_ns": 0.5} if fine else {}
    if not two:
        lines = [line((0, 1)), line((1, 2)), line(0), line(1), line(2)]
        controllers = [
            Controller(
                drive_lines=[DriveLine(q, delay_ns=delays[q]) for q in range(NQ)],
                readout_lines=list(range(NQ)),
                feedback_latency_cycles=30,
                **extra,
            ).with_coupling_lines(lines)
        ]
    else:
        first = [line((0, 1)), line(0), line(1)]
        second = [line((1, 2)), line(2)]
        controllers = [
            Controller(
                drive_lines=[DriveLine(q, delay_ns=delays[q]) for q in (0, 1)],
                readout_lines=[0, 1],
                feedback_latency_cycles=30,
                alignment_tolerance_cycles=2,
                **extra,
            ).with_coupling_lines(first),
            Controller(
                drive_lines=[DriveLine(2, delay_ns=delays[2])],
                readout_lines=[2],
                feedback_latency_cycles=30,
                alignment_tolerance_cycles=2,
                **extra,
            ).with_coupling_lines(second),
        ]
        lines = first + second
    desc["coupling"] = [
        (each.qudits, each.delay_ns, getattr(each, "cycles_per_timestep", None)) for each in lines
    ]
    kw = {"max_concurrent_drives": limit} if limit else {}
    return ControlSystem(controllers=controllers, **kw), desc


def control_system_of(desc: dict[str, Any]) -> ControlSystem:
    """The control system ``machine`` drew as *desc*."""
    extra = {"max_fine_delay_ns": 0.5} if desc.get("fine") else {}

    def line(qudits: Any, delay: float, step: int | None) -> CouplingLine:
        own = {"cycles_per_timestep": step} if step else {}
        return CouplingLine(tuple(qudits), delay_ns=delay, **own)

    lines = [line(*each) for each in desc["coupling"]]
    delays = desc["ddel"]
    if not desc["two"]:
        controllers = [
            Controller(
                drive_lines=[DriveLine(q, delay_ns=delays[q]) for q in range(NQ)],
                readout_lines=list(range(NQ)),
                feedback_latency_cycles=30,
                **extra,
            ).with_coupling_lines(lines)
        ]
    else:
        controllers = [
            Controller(
                drive_lines=[DriveLine(q, delay_ns=delays[q]) for q in (0, 1)],
                readout_lines=[0, 1],
                feedback_latency_cycles=30,
                alignment_tolerance_cycles=2,
                **extra,
            ).with_coupling_lines(lines[:3]),
            Controller(
                drive_lines=[DriveLine(2, delay_ns=delays[2])],
                readout_lines=[2],
                feedback_latency_cycles=30,
                alignment_tolerance_cycles=2,
                **extra,
            ).with_coupling_lines(lines[3:]),
        ]
    kw = {"max_concurrent_drives": desc["limit"]} if desc["limit"] else {}
    return ControlSystem(controllers=controllers, **kw)


def system_of(control: ControlSystem, definitions: dict[str, str]) -> pulse.QuantumSystem:
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    system = pulse.quantum_system(
        name="flux3",
        qudits={
            i: PhysicalQudit(i, 4.6e9 - 0.1e9 * i, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i in range(NQ)
        },
        couplings=[Coupling(p, 4.0e6, control=exchange) for p in PAIRS],
        control_system=control,
    )
    return system.replace(mlir_definitions=definitions)


class Definition:
    """A definition: its name, qudits, which of them it drives, the qudits of
    each coupling line it fetches (in fetch order), and its operations as
    (line, kind, start, length, amplitude place)."""

    def __init__(
        self,
        name: str,
        qudits: int,
        drives: list[bool],
        fetches: list[tuple[int, ...]],
        ops: list[Any],
        amplitudes: int,
    ) -> None:
        self.name, self.qudits, self.drives, self.fetches = name, qudits, drives, fetches
        self.ops, self.amplitudes = ops, amplitudes

    def text(self) -> str:
        values = ", ".join(f"%p{i}: f64" for i in range(self.amplitudes))
        qudits = ", ".join(f"%a{i}: !pulse.qudit" for i in range(self.qudits))
        signature = ", ".join(x for x in (values, qudits) if x)
        body = ["    %z = arith.constant 0.0 : f64"]
        now: dict[Any, str] = {}
        for i in range(self.qudits):
            if self.drives[i]:
                body.append(
                    f"    %d{i}_0, %t{i}_0 = pulse.get_drive_line %a{i} : (!pulse.qudit) -> ({DT})"
                )
                now[("d", i)] = f"%d{i}_0"
                now[("t", i)] = f"%t{i}_0"
        for k, qs in enumerate(self.fetches):
            names = ", ".join(f"%a{q}" for q in qs)
            types = ", ".join("!pulse.qudit" for _ in qs)
            body.append(f"    %c{k}_0 = pulse.get_coupling_line {names} : ({types}) -> {CL}")
            now[("c", k)] = f"%c{k}_0"
        for n, (line, kind, start, length, place) in enumerate(self.ops, start=1):
            old, new = now[line], f"%v{n}"
            at = f"<{{duration_cycles = {length} : i64, start_cycles = {start} : i64}}>"
            if kind == "wait":
                body.append(f"    %n{n} = arith.constant {length} : i64")
                body.append(f"    %u{n} = pulse.duration_from_int %n{n} : (i64) -> !pulse.duration")
                ty = CL if line[0] == "c" else "!pulse.drive_line"
                body.append(
                    f"    {new} = pulse.wait {old}, %u{n} {at} : ({ty}, !pulse.duration) -> {ty}"
                )
                now[line] = new
            elif kind == "bb":
                body.append(f"    %n{n} = arith.constant {length} : i64")
                body.append(
                    f"    %w{n} = pulse.square %n{n}, %p{place}, %z"
                    " : i64, f64, f64 -> !pulse.waveform"
                )
                body.append(
                    f"    {new} = pulse.drive_baseband {old}, %w{n} {at}"
                    f" : {CL}, !pulse.waveform -> {CL}"
                )
                now[line] = new
            elif kind == "drive":
                tone = now[("t", line[1])]
                body.append(f"    %n{n} = arith.constant {length} : i64")
                body.append(
                    f"    %w{n} = pulse.square %n{n}, %p{place}, %z"
                    " : i64, f64, f64 -> !pulse.waveform"
                )
                body.append(
                    f"    {new}, {new}t = pulse.drive {old}, %w{n}, {tone} {at}"
                    " : !pulse.drive_line, "
                    f"!pulse.waveform, !pulse.tone -> {DT}"
                )
                now[line] = new
                now[("t", line[1])] = f"{new}t"
            elif kind == "phase":
                tone = now[("t", line[1])]
                body.append(
                    f"    {new} = pulse.shift_phase {tone}, %p{place}"
                    " <{duration_cycles = 0 : i64, "
                    f"start_cycles = {start} : i64}}> : !pulse.tone, f64 -> !pulse.tone"
                )
                now[("t", line[1])] = new
        attrs = " attributes {pulse.coupling_lines}" if any(self.fetches) else ""
        return (
            f"module{attrs} {{\n  func.func @{self.name}({signature}) {TIMED} {{\n"
            + "\n".join(body)
            + "\n    return\n  }\n}"
        )


def line_ops(
    r: random.Random, line: Any, total: int, kind: str, places: list[Any], offsets: bool
) -> list[Any]:
    """The operations of one line, from cycle 0 to at most *total*: waits and
    pulses."""
    ops: list[Any] = []
    t = 0
    for _ in range(r.randint(1, 2)):
        gap = r.choice([0, 0, 8])
        length = r.choice([8, 16, 24])
        if t + gap + length > total:
            break
        if gap:
            if not (offsets and not ops):
                ops.append((line, "wait", t, gap, None))
            t += gap
        ops.append((line, kind, t, length, len(places)))
        places.append(None)
        t += length
    if not ops:
        ops.append((line, kind, 0, min(8, total), len(places)))
        places.append(None)
    return ops


def definitions(r: random.Random, offsets: bool) -> list[Definition]:
    made = [Definition("x", 1, [True], [], [(("d", 0), "drive", 0, 16, 0)], 1)]
    for g in range(r.randint(1, 3)):
        places: list[Any] = []
        total = r.choice([24, 32, 40])
        drives = [True, r.random() < 0.8]
        candidates: list[tuple[int, ...]] = [(0, 1), (0,), (1,)]
        r.shuffle(candidates)
        fetches = candidates[: r.randint(1, 3)]
        if not drives[1] and not any(1 in f for f in fetches):
            drives[1] = True
        ops: list[Any] = []
        for k, _ in enumerate(fetches):
            ops += line_ops(r, ("c", k), total, "bb", places, offsets)
        for i in range(2):
            if drives[i]:
                if r.random() < 0.4:
                    ops.append((("d", i), "drive", 0, 8, len(places)))
                    places.append(None)
                    ops.append((("t", i), "phase", 8, 0, len(places)))
                    places.append(None)
                    ops.append((("d", i), "wait", 8, total - 8, None))
                else:
                    ops.append((("t", i), "phase", 0, 0, len(places)))
                    places.append(None)
                    ops.append((("d", i), "wait", 0, total, None))
        made.append(Definition(f"g{g}", 2, drives, fetches, ops, len(places)))
    places = []
    ops = line_ops(r, ("c", 0), 24, "bb", places, offsets)
    made.append(Definition("f", 1, [False], [(0,)], ops, len(places)))
    return made


def program(r: random.Random, made: list[Definition], count: int) -> list[Any]:
    """*count* calls: (definition, qudits, amplitudes)."""
    calls = []
    for _ in range(count):
        d = r.choice(made)
        if d.qudits == 1:
            qs: tuple[int, ...] = (r.randrange(NQ),)
        else:
            pair = r.choice(PAIRS)
            qs = pair if r.random() < 0.5 else (pair[1], pair[0])
        amplitudes = [round(r.uniform(-0.5, 0.5), 3) for _ in range(d.amplitudes)]
        calls.append((d, qs, amplitudes))
    return calls


def coupling_set(d: Definition, k: int, qs: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(qs[i] for i in d.fetches[k]))


def program_text(calls: list[Any]) -> tuple[str, dict[str, float]]:
    """The program of *calls*, not scheduled, and its values."""
    names: list[str] = []
    values: dict[str, float] = {}
    for c, (_, _, amplitudes) in enumerate(calls):
        for i, a in enumerate(amplitudes):
            names.append(f"c{c}p{i}")
            values[f"c{c}p{i}"] = a
    quoted = ", ".join(f'"{n}"' for n in names)
    args = ", ".join(f"%{n}: f64" for n in names)
    sets: list[tuple[int, ...]] = []
    for d, qs, _ in calls:
        for k in range(len(d.fetches)):
            s = coupling_set(d, k, qs)
            if s not in sets:
                sets.append(s)
    used = sorted({q for d, qs, _ in calls for i, q in enumerate(qs) if d.drives[i]})
    body = []
    now: dict[Any, str] = {}
    for q in used:
        body.append(f"    %D{q}_0, %T{q}_0 = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({DT})")
        now[("d", q)], now[("t", q)] = f"%D{q}_0", f"%T{q}_0"
    for s in sets:
        name = "C" + "_".join(map(str, s))
        qudits = ", ".join(f"%q{q}" for q in s)
        types = ", ".join("!pulse.qudit" for _ in s)
        body.append(f"    %{name}_0 = pulse.get_coupling_line {qudits} : ({types}) -> {CL}")
        now[s] = f"%{name}_0"
    for n, (c, (d, qs, amplitudes)) in enumerate(enumerate(calls), start=1):
        ins = [f"%c{c}p{i}" for i in range(len(amplitudes))]
        types = ["f64"] * len(amplitudes)
        keys: list[Any] = []
        for i, q in enumerate(qs):
            if d.drives[i]:
                ins += [now[("d", q)], now[("t", q)]]
                types += ["!pulse.drive_line", "!pulse.tone"]
                keys += [("d", q), ("t", q)]
        for k in range(len(d.fetches)):
            s = coupling_set(d, k, qs)
            ins.append(now[s])
            types.append(CL)
            keys.append(s)
        results = [f"%r{n}_{j}" for j in range(len(keys))]
        result_types = [
            CL
            if isinstance(key[0], int)
            else ("!pulse.tone" if key[0] == "t" else "!pulse.drive_line")
            for key in keys
        ]
        for key, result in zip(keys, results, strict=True):
            now[key] = result
        body.append(
            f"    {', '.join(results)} = pulse.call @{d.name}({', '.join(ins)}) : "
            f"({', '.join(types)}) -> ({', '.join(result_types)})"
        )
    qudits = ", ".join(f"%q{q}: !pulse.qudit" for q in range(NQ))
    head = f"module attributes {{pulse.coupling_lines, pulse.param_names = [{quoted}]}} {{"
    text = (
        head
        + f"\n  func.func @main({args}{', ' if args else ''}{qudits}) {{\n"
        + "\n".join(body)
        + "\n    return\n  }\n}"
    )
    return text, values


def case(seed: int, offsets: bool) -> dict[str, Any]:
    """The case of *seed*: its control system, definitions' texts, program
    and values, and per coupling line the (length, amplitude) of each pulse
    on it in program order."""
    r = random.Random(seed)
    control, desc = machine(r)
    made = definitions(r, offsets)
    calls = program(r, made, r.randint(2, 7))
    text, values = program_text(calls)
    flux: dict[tuple[int, ...], list[Any]] = {}
    for d, qs, amplitudes in calls:
        for line, kind, _, length, place in sorted(d.ops, key=lambda o: (str(o[0]), o[2])):
            if kind == "bb":
                flux.setdefault(coupling_set(d, line[1], qs), []).append(
                    (length, amplitudes[place])
                )
    return {
        "control": control,
        "desc": desc,
        "definitions": {d.name: d.text() for d in made},
        "program": text,
        "values": values,
        "flux": flux,
    }


def overlaps(program: Any) -> list[Any]:
    """Each two events of *program* on one line that overlap."""
    by: dict[int, list[Any]] = {}
    for e in program.schedule:
        if e.start_cycles is None or not e.duration_cycles:
            continue
        by.setdefault(e.line, []).append((e.start_cycles, e.start_cycles + e.duration_cycles))
    bad = []
    for line, spans in by.items():
        spans.sort()
        for a, b in zip(spans, spans[1:], strict=False):
            if b[0] < a[1]:
                bad.append((line, a, b))
    return bad
