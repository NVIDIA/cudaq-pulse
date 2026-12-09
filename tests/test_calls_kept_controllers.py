# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes place a ``pulse.call`` on a control system of several
controllers and keep it: where a definition's own schedule does not fit the
grids of the lines it is called on, the call runs a copy of the definition
scheduled again for them, and the program's schedule is the schedule of the
same program with each gate written where it is applied.

Each generated program (``_calls_kept_programs``) gets a machine of two or
three controllers whose lines start operations on different grids. Its
gates' own schedules are written for a line that starts operations on every
cycle, so they fit some lines and not others. The program is scheduled with
its gates as calls and with their operations in place, under each policy,
and the drives, readouts and waits of the two (by line, at every round of
every loop) and the places of their tone changes are compared, where every
gate's own timing is forced (``Program.rigid``). In every program each
operation starts on its line's grid.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import shutil
import subprocess
from pathlib import Path

import cudaq_pulse
import pytest
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent

from tests._calls_kept_programs import Machine, Program, generate, machines

PROGRAMS = generate(150)
MACHINES = machines(len(PROGRAMS))
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
LIMITS = {"max_drives": 2, "max_readouts": 1}

# As in test_calls_kept: a phase change of a tone that follows a loop kept
# rolled, on a tone whose line the loop does not drive, is placed too early
# in the written-out form. These programs' drives, readouts and waits are compared,
# and their tone changes must differ: when the written-out form is placed
# right, this list goes.
ROLLED_TONE_CHANGE = {25, 53}

_BUILD_DRIVER = Path(cudaq_pulse.__file__).parent.parent.parent / "bin" / "cudaq-pulse-opt"


def scheduled(text: str, policy: str):
    """The module of *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module


def written_out(module):
    """*module*, scheduled, with its calls written where they are."""
    written = native.MLIRPipeline().parse_to_module(module.print())
    written.run_passes(["pulse-expand-calls"])
    return written


def tone_changes(text: str) -> list[int]:
    """The start of each phase change of a tone in the kernel of *text*, a
    module without calls, at every round of the loops around it."""
    constants: dict[str, int] = {}
    trips: list[int] = []
    starts: list[int] = []
    for line in text[text.index("func.func @kernel(") :].splitlines():
        if constant := re.match(r"\s*(%\S+) = arith\.constant (\d+) : index", line):
            constants[constant[1]] = int(constant[2])
        elif loop := re.search(r"scf\.for \S+ = (%\S+) to (%\S+) step (%\S+) ", line):
            low, high, step = (constants[name] for name in loop.groups())
            trips.append(max(0, -(-(high - low) // step)))
        elif line.strip() == "}" and trips:
            trips.pop()
        elif "= pulse.shift_phase " in line:
            start = re.search(r"start_cycles = (-?\d+)", line)
            assert start, line
            stated = re.search(r"period_cycles = array<i64: ([^>]*)>", line)
            periods = [int(p) for p in stated[1].split(",")] if stated else []
            assert len(periods) in (0, len(trips)), line
            for rounds in itertools.product(*(range(count) for count in trips)):
                starts.append(
                    int(start[1]) + sum(k * p for k, p in zip(rounds, periods, strict=False))
                )
    return sorted(starts)


def seen(module) -> tuple[list, list[int]]:
    """What is compared of a scheduled module without calls: its drives,
    readouts and waits (kind, line, qudit, start, cycles) and the starts of
    its tone changes."""
    return sorted(module.events()), tone_changes(module.print())


_PULSES = ("pulse.drive", "pulse.readout")
_CHANGES = ("pulse.shift_phase", "pulse.set_phase", "pulse.shift_frequency", "pulse.set_frequency")


def tone_gaps(text: str) -> list[tuple]:
    """Where each tone change of the kernel of *text*, a module without
    calls, falls among the drives and readouts of its tone, at every round
    of the loops around it: (the tone, by its qudit and line, how many of
    its pulses start before the change, whether the change is inside one of
    them). A change takes effect at the pulse that plays with it, so two
    changes with the same entry are in the same gap of their tone."""
    kernel = text[text.index("func.func @kernel(") :]
    constants: dict[str, int] = {}
    qudits: dict[str, int] = {}
    root: dict[str, object] = {}
    frames: list[dict] = []  # open loops and branches
    pulses: dict[object, list[tuple[int, int]]] = {}
    changes: list[tuple[object, int]] = []

    def of(value: str) -> object:
        return root.get(value, value)

    def results(names: str) -> list[str]:
        if counted := re.fullmatch(r"(%[\w]+):(\d+)", names.strip()):
            return [f"{counted[1]}#{k}" for k in range(int(counted[2]))]
        return [n.strip() for n in names.split(",")]

    def rounds(line: str) -> list[int]:
        """The start of *line*'s op at every round of the loops around it."""
        start = int(re.search(r"start_cycles = (-?\d+)", line)[1])
        stated = re.search(r"period_cycles = array<i64: ([^>]*)>", line)
        periods = [int(p) for p in stated[1].split(",")] if stated else []
        trips = [f["trips"] for f in frames if f["kind"] == "for"]
        periods += [0] * (len(trips) - len(periods))
        return [
            start + sum(k * p for k, p in zip(at, periods, strict=False))
            for at in itertools.product(*(range(t) for t in trips))
        ]

    for line in kernel.splitlines():
        text_ = line.strip()
        if constant := re.match(r"(%\S+) = arith\.constant (\d+) : index", text_):
            constants[constant[1]] = int(constant[2])
        elif alloc := re.match(r"(%\S+) = pulse\.qudit_alloc \{qudit = (\d+)", text_):
            qudits[alloc[1]] = int(alloc[2])
        elif fetch := re.match(r"(%\S+), (%\S+) = pulse\.get_(drive|readout)_line (%\S+)", text_):
            root[fetch[2]] = (fetch[3], qudits.get(fetch[4], fetch[4]))
        elif loop := re.match(
            r"(?:(\S+) = )?scf\.for \S+ = (%\S+) to (%\S+) step (%\S+)(?: iter_args\((.*?)\))?",
            text_,
        ):
            low, high, step = (constants[name] for name in loop.group(2, 3, 4))
            inits = [pair.split(" = ") for pair in loop[5].split(", ")] if loop[5] else []
            for inner, outer in inits:
                root[inner] = of(outer)
            frames.append(
                {
                    "kind": "for",
                    "trips": max(0, -(-(high - low) // step)),
                    "results": results(loop[1]) if loop[1] else [],
                    "inits": [of(outer) for _, outer in inits],
                }
            )
        elif branch := re.match(r"(\S+) = scf\.if ", text_):
            frames.append({"kind": "if", "results": results(branch[1]), "yields": None})
        elif text_.startswith("scf.yield") and frames and frames[-1]["kind"] == "if":
            if frames[-1]["yields"] is None:
                operands = text_[len("scf.yield") :].split(" : ")[0]
                frames[-1]["yields"] = [of(v.strip()) for v in operands.split(",")]
        elif text_.startswith("}") and not text_.startswith("} else") and frames:
            frame = frames.pop()
            known = frame["inits"] if frame["kind"] == "for" else frame.get("yields") or []
            for name, value in zip(frame["results"], known, strict=False):
                root[name] = value
        elif text_.endswith("{") and not text_.startswith("}"):
            frames.append({"kind": "other", "results": [], "yields": None})
        elif op := re.match(r"(.*?) = (pulse\.\w+) (.*)", text_):
            names, kind, rest = results(op[1]), op[2], op[3]
            operands = re.findall(r"%[\w#]+", rest.split("<{")[0].split(" : ")[0])
            if kind in _PULSES and "start_cycles" in rest:
                tone = of(operands[2])
                root[names[1]] = tone
                cycles = int(re.search(r"duration_cycles = (\d+)", rest)[1])
                pulses.setdefault(tone, []).extend((at, at + cycles) for at in rounds(rest))
            elif kind in _CHANGES and "start_cycles" in rest:
                tone = of(operands[0])
                root[names[0]] = tone
                changes.extend((tone, at) for at in rounds(rest))
    return sorted(
        (
            str(tone),
            sum(start < at for start, _ in pulses.get(tone, [])),
            any(start < at < end for start, end in pulses.get(tone, [])),
        )
        for tone, at in changes
    )


def test_a_tone_change_outside_its_gap_is_told_apart():
    """tone_gaps tells a change in another gap of its tone, or inside one of
    its pulses, from one in the same gap, also at a later round of a loop."""

    def kernel(at: int, period: int = 0) -> str:
        p = f", period_cycles = array<i64: {period}>" if period else ""
        return (
            "func.func @kernel() {\n"
            "%c0 = arith.constant 0 : index\n%c1 = arith.constant 1 : index\n"
            "%c3 = arith.constant 3 : index\n"
            "%0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n"
            "%line, %tone = pulse.get_drive_line %0 : (!pulse.qudit) -> (!d, !t)\n"
            "%1:2 = scf.for %i = %c0 to %c3 step %c1"
            " iter_args(%a = %line, %b = %tone) -> (!d, !t) {\n"
            "%l, %u = pulse.drive %a, %w, %b <{duration_cycles = 20 : i64,"
            " period_cycles = array<i64: 50>,"
            " start_cycles = 10 : i64}> : !d, !w, !t -> !d, !t\n"
            f"%v = pulse.shift_phase %u, %x <{{duration_cycles = 0 : i64{p},"
            f" start_cycles = {at} : i64}}>"
            " : !t, f64 -> !t\n"
            "scf.yield %l, %v : !d, !t\n"
            "}\n"
            "return\n}\n"
        )

    same = tone_gaps(kernel(30, 50))
    assert tone_gaps(kernel(45, 50)) == same  # later in the gap before the next round's drive
    assert tone_gaps(kernel(65, 50)) != same  # past the next round's drive
    assert tone_gaps(kernel(20, 50)) != same  # inside the drive
    assert tone_gaps(kernel(30)) != same  # every round at 30: from the second on, too early


def one_grid_per_gate(program: Program, machine: Machine) -> bool:
    """Whether the lines of each gate of *program* on two qudits share one
    grid on *machine*: then no sync of a gate leaves room for one of its
    operations to move apart from the others."""
    return all(
        len({machine.grid(q) for q in on}) == 1
        for _, steps in program.runs
        for key, on, _ in steps
        if len(on) > 1
    )


def by_line(events: list) -> dict:
    """The operations of each line, in their order: kind and cycles."""
    lines: dict = {}
    for kind, line, _, _, cycles in sorted(events, key=lambda e: e[3]):
        lines.setdefault(line, []).append((kind, cycles))
    return lines


def compare(index: int, policy: str, machine: Machine | None = None) -> str:
    """Compares program *index* under *policy*, on its machine or on
    *machine*; how closely it matched."""
    program, machine = PROGRAMS[index], machine or MACHINES[index]
    text = program.text("kept", machine)
    kept = scheduled(text, policy)
    printed = kept.print()
    # The calls stay calls, and no operation is written where a gate is
    # applied.
    assert printed.count("pulse.call @") >= text.count("pulse.call @")
    kernel = printed[printed.index("func.func @kernel(") :]
    for op in ("pulse.drive ", "pulse.readout ", "pulse.wait ", "pulse.schedule_block"):
        assert op not in kernel
    written = written_out(kept)
    events, changes = seen(written)
    assert events
    # Every operation starts on its line's grid, then its line's delay later.
    for kind, _, qudit, start, _ in events:
        assert (start - machine.delay(qudit)) % machine.grid(qudit) == 0, (
            index,
            policy,
            kind,
            qudit,
            start,
        )
    if not program.rigid:
        return "not rigid"
    in_place_module = scheduled(program.text("in_place", machine), policy)
    in_place, changes_in_place = seen(in_place_module)
    # Each line plays the same operations in the same order.
    assert by_line(events) == by_line(in_place), (index, policy)
    exact = policy == "asap" or one_grid_per_gate(program, machine)
    if not exact:
        return "same order" if events != in_place else "equal"
    assert events == in_place, (index, policy)
    assert len(changes) == len(changes_in_place), (index, policy)
    if index in ROLLED_TONE_CHANGE:
        return "equal"
    # Each tone change is in the same gap of its tone as written in place:
    # after the same pulses of the tone, before the same next one. Where a
    # call starts later than its tone and its line are free (a coarse grid,
    # a line delay, a lane gap of controllers whose starts are not known
    # exactly), a change it makes before its first pulse on the tone, or one
    # written beside it, may be made at another time in that gap; it takes
    # effect at the pulse that plays with it.
    assert tone_gaps(written.print()) == tone_gaps(in_place_module.print()), (index, policy)
    if policy != "asap" or machine.delays or machine.uncertainty:
        return "equal"
    # A change of a tone after a call waits for the call's lines to meet on
    # their common grid; written in place it is placed where the tone's
    # last pulse ended. Both are in the same gap of the tone.
    step = math.lcm(*machine.grids)
    for one, other in zip(changes, changes_in_place, strict=True):
        assert 0 <= one - other < step, (index, policy, changes, changes_in_place)
    return "equal"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("part", range(6))
def test_a_program_on_several_controllers_schedules_as_its_gates_written_out(policy, part):
    for index in range(part, len(PROGRAMS), 6):
        compare(index, policy)


def test_the_comparisons_cover_what_they_are_for():
    """Exact comparisons under every policy, and programs whose calls keep a
    gate's own schedule where its operations written in place move apart."""
    outcomes = {
        (policy, compare(index, policy)) for index in range(0, 150, 2) for policy in POLICIES
    }
    for policy in POLICIES:
        assert (policy, "equal") in outcomes
    assert ("alap", "same order") in outcomes


def uncertain(index: int) -> Machine:
    """Program *index*'s machine with starts each known to 1 to 3 cycles: no
    shared reference clock."""
    machine = MACHINES[index]
    return dataclasses.replace(
        machine, uncertainty=tuple(1 + (index + c) % 3 for c in range(len(machine.grids)))
    )


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_under_limits_a_call_keeps_each_controllers_lane_gap(policy):
    """On controllers whose starts are not known exactly, a drive or readout
    of a call takes a lane another controller held last only as long after
    as the two starts may be apart, as one written in place does: the
    programs schedule as their gates written out, exactly where each gate's
    lines share a grid. The gaps move calls in many of them."""
    moved = 0
    for index in range(len(PROGRAMS)):
        outcome = compare(index, policy, uncertain(index))
        if PROGRAMS[index].rigid and one_grid_per_gate(PROGRAMS[index], MACHINES[index]):
            assert outcome == "equal", (index, policy)
        text = PROGRAMS[index].text("kept", uncertain(index))
        known = PROGRAMS[index].text("kept", MACHINES[index])
        moved += seen(written_out(scheduled(text, policy))) != seen(
            written_out(scheduled(known, policy))
        )
    assert moved > 40, moved


def _two_readouts(form: str, grids: tuple[int, int], uncertainty: tuple[int, int]) -> str:
    """Two readouts at once, of qudit 0 (controller 0) and qudit 1
    (controller 1): a call of a definition that reads both out at its start,
    or the same readouts written in place."""
    lines = ", ".join(
        f"#pulse.line<{kind}, qudits = [{q}], controller = {q}>"
        for q in range(2)
        for kind in ("drive", "readout")
    )
    controllers = ", ".join(
        "#pulse.controller<"
        + ", ".join(
            ([f"grid_cycles = {grid}"] if grid > 1 else [])
            + ([f"start_uncertainty_cycles = {off}"] if off else [])
        )
        + ">"
        for grid, off in zip(grids, uncertainty, strict=True)
    )
    r, t, m = "!pulse.readout_line", "!pulse.tone", "!pulse.measurement"
    wave = (
        "    %n = arith.constant 100 : i64\n"
        "    %a = arith.constant 0.05 : f64\n"
        "    %z = arith.constant 0.0 : f64\n"
        "    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform\n"
    )

    def read(line, tone, name, at=""):
        return (
            f"    {name}, {name}t, {name}m = pulse.readout {line}, %w, {tone}, iq{at}"
            f" : {r}, !pulse.waveform, {t} -> {r}, {t}, {m}\n"
        )

    definition = (
        f"  func.func private @two(%l0: {r}, %t0: {t}, %l1: {r}, %t1: {t}) -> ({r}, {t}, {r}, {t})"
        " attributes {pulse.length_cycles = 100 : i64, pulse.schedule_state ="
        " #pulse.schedule_state<timed>} {\n"
        + wave
        + read("%l0", "%t0", "%x", " <{duration_cycles = 100 : i64, start_cycles = 0 : i64}>")
        + read("%l1", "%t1", "%y", " <{duration_cycles = 100 : i64, start_cycles = 0 : i64}>")
        + f"    return %x, %xt, %y, %yt : {r}, {t}, {r}, {t}\n  }}\n"
    )
    body = "".join(
        f"    %q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit\n"
        f"    %r{q}, %t{q} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> ({r}, {t})\n"
        for q in range(2)
    )
    if form == "kept":
        body += (
            f"    %c:4 = pulse.call @two(%r0, %t0, %r1, %t1) : ({r}, {t}, {r}, {t})"
            f" -> ({r}, {t}, {r}, {t})\n"
            f"    %d:4 = pulse.call @two(%c#2, %c#3, %c#0, %c#1) : ({r}, {t}, {r}, {t})"
            f" -> ({r}, {t}, {r}, {t})\n"
        )
    else:
        body += (
            wave
            + read("%r0", "%t0", "%x")
            + read("%r1", "%t1", "%y")
            + read("%y", "%yt", "%u")
            + read("%x", "%xt", "%v")
        )
    return (
        "module attributes {pulse.control_system = #pulse.control_system<"
        f"clock_period_fs = 1000000, lines = [{lines}], controllers = [{controllers}]>}} {{\n"
        + (definition if form == "kept" else "")
        + "  func.func @kernel() {\n"
        + body
        + "    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize("grids", ((1, 1), (1, 2)))
@pytest.mark.parametrize("uncertainty", ((0, 1), (3, 0), (5, 5)))
def test_a_copy_under_limits_keeps_each_controllers_lane_gap(policy, grids, uncertainty):
    """One readout at a time on two controllers whose starts are not known
    exactly: a call of a definition that reads both out at once runs a copy
    under the limits scheduled on the controllers of its lines, so the
    second readout takes the lane the first held only as long after it as
    their starts may be apart, as written in place. The copy is named after
    that spread; on one grid the call with its lines the other way round
    runs the same copy (the spreads are the same both ways)."""
    if policy == "alap_rcp" and grids != (1, 1):
        # A call is one unit: under alap the operations written in place
        # move apart inside it on lines of different grids.
        pytest.skip("alap on lines of different grids")
    limits = {"max_drives": 2, "max_readouts": 1}

    def schedule(text):
        module = native.MLIRPipeline().parse_to_module(text)
        module.schedule(policy, **limits)
        module.run_passes(["pulse-verify"])
        return module

    kept = schedule(_two_readouts("kept", grids, uncertainty))
    in_place = schedule(_two_readouts("in_place", grids, uncertainty))
    assert sorted(written_out(kept).events()) == sorted(in_place.events())
    spread = sum(uncertainty)
    copies = kept.scheduled_definitions()
    assert len(copies) == (1 if grids[0] == grids[1] else 2), copies
    for name, (source, stated) in copies.items():
        assert source == "two"
        assert stated["line_spreads"] == (0, spread, 0)
        assert name.endswith(f".spread0.{spread}.0")
    starts = sorted(e[3] for e in in_place.events())
    assert starts[1] - starts[0] >= 100 + spread


def delayed(index: int) -> Machine:
    """Program *index*'s machine with a delay of 0 to 3 cycles on each
    qudit's lines."""
    machine = MACHINES[index]
    return dataclasses.replace(
        machine, delays=tuple((index + q) % 4 for q in range(len(machine.owners)))
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_on_lines_with_a_delay_runs_its_function_moved_by_them(policy):
    """On lines with a delay each call runs a copy of its function whose
    operations on each line start that line's delay later, as those written
    in place do: the programs schedule as their gates written out, exactly
    under the policies and gates the comparison says, and one copy serves
    every call with the same delays."""
    outcomes = {"equal": 0, "same order": 0, "not rigid": 0}
    copies = shared = 0
    for index in range(len(PROGRAMS)):
        outcomes[compare(index, policy, delayed(index))] += 1
        program = PROGRAMS[index]
        if program.rigid:
            # Where the program schedules as its gates written out on
            # undelayed lines, it does on delayed lines too: its drives,
            # readouts and waits, and each tone change in the same gap of
            # its tone.
            plain = [
                seen(written_out(scheduled(program.text("kept", MACHINES[index]), policy))),
                seen(scheduled(program.text("in_place", MACHINES[index]), policy)),
            ]
            if plain[0] == plain[1] and index not in ROLLED_TONE_CHANGE:
                kept = written_out(scheduled(program.text("kept", delayed(index)), policy))
                in_place = scheduled(program.text("in_place", delayed(index)), policy)
                assert sorted(kept.events()) == sorted(in_place.events()), (index, policy)
                assert tone_gaps(kept.print()) == tone_gaps(in_place.print()), (index, policy)
        made = scheduled(PROGRAMS[index].text("kept", delayed(index)), policy)
        printed = made.print()
        for name, (_, stated) in made.scheduled_definitions().items():
            if ".delay" not in name:
                continue
            copies += 1
            assert name.endswith(".delay" + ".".join(map(str, stated["line_delays"])))
            assert any(stated["line_delays"])
            shared += printed.count(f"pulse.call @{name}(") > 1
    assert outcomes["equal"] > {"asap": 65, "rcp": 60}.get(policy, 50), outcomes
    assert copies > 400, copies
    assert shared > 60, shared


def _starts(function: str) -> list[tuple[str, str]]:
    return re.findall(r"duration_cycles = (\d+) : i64, start_cycles = (\d+)", function)


def _copies(text: str) -> set[str]:
    return set(re.findall(r"func\.func private @([\w.]+\.grid[\w.]+)\(", text))


def test_the_programs_cover_what_they_are_for():
    assert {len(machine.grids) for machine in MACHINES} == {2, 3}
    assert any(None in machine.owners for machine in MACHINES)
    made, as_written, across = 0, 0, 0
    for program, machine in zip(PROGRAMS, MACHINES, strict=True):
        text = program.text("kept", machine)
        printed = scheduled(text, "asap").print()
        copies = _copies(printed)
        made += bool(copies)
        # A definition some call still runs as it was written.
        names = set(re.findall(r"pulse\.call @([\w.]+)\(", printed))
        as_written += bool(names - copies)
        # A definition whose two lines are on different grids.
        across += any(len(set(name.split(".grid")[1].split("."))) > 1 for name in copies)
        # The definitions as written are all still there, with their own
        # schedule.
        for definition in re.findall(r"  func\.func private @\w+\(.*?\n  \}\n", text, flags=re.S):
            name = re.match(r"  func\.func private @(\w+)\(", definition)[1]
            again = printed[printed.index(f"func.func private @{name}(") :]
            again = again[: again.index("\n  }\n")]
            assert _starts(again) == _starts(definition)
    assert made > 30
    assert as_written > 100
    assert across > 15


def test_a_definition_is_scheduled_once_for_each_set_of_grids():
    """Calls on lines with the same grids run one copy, named after the
    definition and the grid of each of its lines, directly after it."""
    for index in range(0, len(PROGRAMS), 3):
        program, machine = PROGRAMS[index], MACHINES[index]
        printed = scheduled(program.text("kept", machine), "asap").print()
        functions = re.findall(r"func\.func private @([\w.]+)\(", printed)
        assert len(functions) == len(set(functions))
        for place, name in enumerate(functions):
            if ".grid" not in name:
                continue
            definition, grids = name.split(".grid")
            # After its definition, its copies in name order.
            before = functions[:place]
            assert definition in before
            between = before[before.index(definition) + 1 :]
            assert all(other.startswith(definition + ".grid") for other in between)
            assert between == sorted(between)
            # Some call runs it, and it names grids of the machine.
            assert f"pulse.call @{name}(" in printed
            allowed = (*machine.grids, math.lcm(*machine.grids))
            assert all(int(grid) in allowed for grid in grids.split("."))


def _nodes(nodes) -> int:
    return sum(_nodes(node[1]) if len(node) == 2 else 1 for node in nodes)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_schedule_read_through_calls_holds_each_function_once(policy):
    """The event tree of a module whose calls run copies holds each function
    a call runs once, and the definitions the copies were made of as
    definitions, not programs; its reader gives the events, in the order, of
    the program with every call written out."""
    for index in range(0, len(PROGRAMS), 5):
        program, machine = PROGRAMS[index], MACHINES[index]
        module = scheduled(program.text("kept", machine), policy)
        text = module.print()
        nodes, definitions, qudits = tree = module.event_tree(10_000)
        called = set(re.findall(r"pulse\.call @([\w.]+)\(", text))
        copied = set(re.findall(r"pulse\.scheduled_from = @(\w+)", text))
        assert set(definitions) == called | copied
        timed = 0
        for name in called:
            body = text[text.index(f"func.func private @{name}(") :]
            body = body[: body.index("\n  }\n")]
            timed += sum(body.count(f"= pulse.{op} ") for op in ("drive", "readout", "wait"))
        assert _nodes(nodes) + sum(_nodes(definitions[name]) for name in called) == (
            timed + text.count("pulse.call @")
        )
        assert sorted(qudits) == sorted(
            program.used + ([program.measured] if program.measured is not None else [])
        )
        kept = schedule_of(tree, ScheduledEvent)
        assert type(kept) is CallSchedule
        written = written_out(module).events()
        assert sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in kept) == sorted(
            (kind, qudit, start, cycles) for kind, _, qudit, start, cycles in written
        )
        assert kept.latest_end() == max(start + cycles for *_, start, cycles in written)


def _two_kernels(one: Program, other: Program, machine: Machine) -> str:
    """A module of two functions that call: the kernels of two programs
    with the definitions of both."""
    both = Program(max(one.qudits, other.qudits), one.runs + other.runs, one.measured)
    first = one.text("kept", machine)
    second = other.text("kept", machine)
    kernel = second[second.index("  func.func @kernel(") : second.rindex("}")]
    head = first[: first.index("\n") + 1]
    return (
        head
        + both.definitions()
        + "\n"
        + first[first.index("  func.func @kernel(") : first.rindex("}")]
        + kernel.replace("@kernel(", "@other(")
        + "}\n"
    )


def test_the_scheduled_module_reads_the_same_on_every_run():
    """Two functions of a module may need the same definition scheduled for
    the same lines: the module's text does not depend on which is reached
    first, nor on the run."""
    driver = str(_BUILD_DRIVER) if _BUILD_DRIVER.exists() else shutil.which("cudaq-pulse-opt")
    if driver is None:
        pytest.skip("cudaq-pulse-opt is neither in the build tree nor on PATH")
    machine = Machine((4, 3, 5), (0, 1, 2, 0))
    # Programs that apply @twice (a drive at its cycle 40) to qudits on the
    # grids 3 and 5, which it does not fit.
    rigid = [p for p in PROGRAMS if p.rigid and p.qudits == 4 and p.measured is None]
    twice = [
        p
        for p in rigid
        if any(key == "y" and on[0] in (1, 2) for _, steps in p.runs for key, on, _ in steps)
    ]
    others = [p for p in rigid if p not in twice]
    assert len(twice) >= 3
    for one, other in zip(twice, others, strict=False):
        text = _two_kernels(one, other, machine)
        outputs = set()
        for _ in range(10):
            result = subprocess.run(
                [driver, "--pulse-schedule-asap", "--pulse-frame-changes", "--pulse-verify"],
                input=text,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert result.returncode == 0, result.stderr
            outputs.add(result.stdout)
        assert len(outputs) == 1
        assert _copies(outputs.pop())


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_of_calls_on_several_grids_stays_rolled(policy):
    """A loop whose round calls a definition that needs a copy, on lines of
    three grids, is kept rolled: for 3 rounds and for 10**8 the scheduled
    module holds the same functions and calls, with the same periods (as
    soon as possible, the same text but for the count). (alap_rcp places
    each round of a loop on several controllers apart, with its operations
    in place too: there the loop has 1000 rounds.)"""
    machine = Machine((4, 8, 16), (0, 1, 2, 0))

    def kept(trips: int) -> str:
        program = Program(3, [(trips, [("y", (1,), 0), ("cx", (0, 2), 0), ("y", (2,), 0)])])
        return scheduled(program.text("kept", machine), policy).print()

    count = 1000 if policy == "alap_rcp" else 10**8
    few, many = kept(3), kept(count)
    assert "scf.for" in many
    assert {name.split(".limit")[0] for name in _copies(many)} == {"twice.grid16"}
    shape = lambda text: (  # noqa: E731
        re.findall(r"func\.func (?:private )?@([\w.]+)\(", text),
        re.findall(r"pulse\.call @([\w.]+)\(", text),
        re.findall(r"period_cycles = array<i64: [^>]*>", text),
    )
    assert shape(many) == shape(few)
    if policy in ("asap", "rcp"):
        assert many.replace(str(count), "3") == few
    """A copy made for a set of grids is not made for a controller: two
    calls of it may put the same line argument on two controllers with the
    same grid. Each call says which lines it is on."""
    machine = Machine((5, 3, 5), (0, 1, 2, 0))
    program = Program(3, [(None, [("y", (0,), 0), ("y", (2,), 0), ("y", (1,), 0)])])
    module = scheduled(program.text("kept", machine), "asap")
    printed = module.print()
    assert _copies(printed) == {"twice.grid5", "twice.grid3"}
    assert printed.count("pulse.call @twice.grid5(") == 2
    # What a copy states of itself.
    assert "pulse.scheduled_from = @twice" in printed
    assert "pulse.line_grids = array<i64: 5>" in printed
    assert "pulse.line_grids = array<i64: 3>" in printed
    nodes, _, qudits = module.event_tree(10_000)
    calls = [node for node in nodes if node[0] == "call"]
    assert [node[1] for node in calls] == ["twice.grid5", "twice.grid5", "twice.grid3"]
    # The two calls of one copy are on qudits 0 and 2: controllers 0 and 2.
    on = [qudits[node[4][0]] for node in calls]
    assert on == [0, 2, 1]
    assert [machine.owners[q] for q in on[:2]] == [0, 2]
    # The call node keeps its shape; each line's controller is its qudit's
    # (event_tree's qudits) on the control system.
    assert all(len(node) == 5 for node in calls)
    assert [machine.owners[q] for q in qudits] == [0, 1, 2]
