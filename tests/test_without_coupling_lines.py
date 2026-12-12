# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``backends._without_coupling_lines``: a program that holds coupling lines,
with every operation on one erased, which the controller exports read as a
program without them.

Each case checks the program without its coupling lines against the
program's own walk of everything but its coupling lines
(``coupled_controller_program``, which the check of its limits reads): the
same events in the same order, each with its start, length, phase,
frequency, waveform, amplitude, rounds and conditions, its lines numbered
among the program's other lines; a sync listed with its other lines, where
they meet. The cases are the flux CZ on each control system and policy,
coupling lines with delays and fine delays, syncs, a kept call, rolled
loops, measured ifs, the tone of a coupling line, controller limits, a
program without coupling lines, and a few hundred random programs.
"""

from __future__ import annotations

import random
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, backends
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.controller import _AMPLITUDES, _PARAMETERS, CouplingLine, DriveLine, unroll
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl

from tests import test_coupling_lines_fuzz as fuzz
from tests import test_coupling_pulses_view as view
from tests import test_load_coupling_definitions as cz
from tests.test_load_schedule import POLICIES


class FluxBackend:
    name = "flux"
    coupling_lines = True


def _conditions(conditions: list, at: dict[int, int]) -> list:
    """*conditions* with each readout's event renumbered by *at*."""
    return [{**c, "readouts": [at[r] for r in c["readouts"]]} for c in conditions]


def own_events(program) -> list[dict]:
    """The program's own walk of everything but its coupling lines: each
    event not on a coupling line, its line numbered among the other lines,
    each sync with its other lines (none where fewer than two are left),
    and each condition naming its readout's event among these."""
    with program._lock:
        lines, events, *_ = program._concrete().coupled_controller_program(_PARAMETERS, _AMPLITUDES)
    coupling = {line["line"] for line in lines if line["role"] == "coupling"}
    others = [line["line"] for line in lines if line["role"] != "coupling"]
    renumbered = {old: new for new, old in enumerate(others)}
    out: list[dict] = []
    at: dict[int, int] = {}
    for event in events:
        event = dict(event)
        index = event.pop("index")
        if event["kind"] == "sync":
            kept = [renumbered[line] for line in event["lines"] if line not in coupling]
            if len(kept) < 2:
                continue
            event["lines"] = kept
        elif event["line"] is None or event["line"] in coupling:
            # On a coupling line, or a change of a coupling line's tone made
            # before its first pulse, which the walk lists on no line.
            continue
        else:
            event["line"] = renumbered[event["line"]]
        at[index] = len(out)
        out.append(event)
    for event in out:
        event["conditions"] = _conditions(event["conditions"], at)
        if "frame_updates" in event:
            event["frame_updates"] = [
                {**u, "conditions": _conditions(u["conditions"], at)}
                for u in event["frame_updates"]
            ]
    return out


def twin_events(twin) -> list[dict]:
    """The plain controller walk of the program without its coupling lines,
    the walk its exports read."""
    with twin._lock:
        _, events, *_ = twin._concrete().controller_program(_PARAMETERS, _AMPLITUDES, False)
    return [{k: v for k, v in event.items() if k != "index"} for event in events]


def _unsynced(event: dict) -> dict:
    return {k: v for k, v in event.items() if k not in ("start_cycles", "end_cycles")}


def _own_ids(events: list[dict]) -> list[dict]:
    """*events* with their tones (``tone``) and tone updates
    (``frame_updates[].id``) numbered in the order they first appear: the
    twin numbers them among its own, as it numbers its lines."""
    tones: dict[int, int] = {}
    ids: dict[int, int] = {}
    out = []
    for event in events:
        event = dict(event)
        if event.get("tone") is not None:
            event["tone"] = tones.setdefault(event["tone"], len(tones))
        if "frame_updates" in event:
            event["frame_updates"] = [
                {**u, "id": ids.setdefault(u["id"], len(ids))} for u in event["frame_updates"]
            ]
        out.append(event)
    return out


def same_events(program, twin) -> list[dict]:
    """The twin's events, checked against the program's own: equal, but for
    a sync, which is listed where its other lines meet, no later than where
    the program's coupling lines met them, and for the numbers of tones and
    tone updates, which are the twin's own."""
    found = twin_events(twin)
    expected, got_all = _own_ids(own_events(program)), _own_ids(found)
    assert len(got_all) == len(expected), (len(got_all), len(expected))
    for want, got in zip(expected, got_all, strict=True):
        if want["kind"] == "sync":
            assert got["start_cycles"] <= want["start_cycles"]
            assert _unsynced(got) == _unsynced(want)
        else:
            assert got == want
    return found


def checked(program):
    """The program without its coupling lines, checked against the program:
    its events, its lines, its qudits and its exports."""
    twin = backends._without_coupling_lines(program)
    assert twin is not program
    found = same_events(program, twin)
    kept = [line for line in program.lines if line.role != "coupling"]
    assert [(line.role, line.qudits, line.controller, line.delay_ns) for line in twin.lines] == [
        (line.role, line.qudits, line.controller, line.delay_ns) for line in kept
    ]
    assert [line.index for line in twin.lines] == list(range(len(kept)))
    reached = {q for line in kept for q in (*line.qudits, *(line.output_qudits or ()))}
    assert twin.qudits == tuple(q for q in program.qudits if q in reached)
    text = twin.mlir()
    assert "coupling" not in text and "pulse.followed" not in text
    assert text.count("scf.for") == program.mlir().count("scf.for")
    assert text.count("scf.if") == program.mlir().count("scf.if")
    # Format /1 lists the walk's events, each line's fine delay the program's.
    exported = twin.export_to_controller()
    assert [{k: v for k, v in e.items() if k != "index"} for e in exported["events"]] == found
    assert [(line["role"], line["qudit"]) for line in exported["lines"]] == [
        (line.role, line.qudits[0]) for line in kept
    ]
    try:
        structured = twin.export_to_controller(version=2)
    except pulse.UnsupportedError as refused:
        # Format /2 is written for a controller without line delays.
        assert "format /2 is written for a controller on the program clock" in str(refused)
    else:
        # Its rolled loops give back format /1's events.
        assert [
            (e["kind"], e["line"], e["start_cycles"], e["duration_cycles"], e["iteration"])
            for e in unroll(structured)["events"]
        ] == [
            (e["kind"], e["line"], e["start_cycles"], e["duration_cycles"], e["iteration"])
            for e in exported["events"]
        ]
    return twin


def plain(event: dict) -> tuple:
    return (
        event["kind"],
        event["line"],
        event["start_cycles"],
        event.get("phase_rad"),
        (event.get("amplitude") or {}).get("re"),
    )


# ── The flux CZ ─────────────────────────────────────────────────────────────


def test_the_flux_cz_without_its_coupling_lines_is_its_other_events():
    program = cz.loaded(cz.control_system(), "asap")
    twin = checked(program)
    # The CZ's phase corrections and the drive of the second qudit after it.
    assert [plain(e) for e in twin_events(twin)] == [
        ("drive", 0, 0, 0.0, 0.1),
        ("frame_update", 0, 16, -0.1, None),
        ("wait", 0, 16, None, None),
        ("wait", 1, 16, None, None),
        ("drive", 1, 40, -0.2, 0.1),
    ]
    assert [(line.role, line.qudits) for line in twin.lines] == [("drive", (0,)), ("drive", (1,))]
    # The program keeps its coupling lines, and its exports keep refusing it.
    assert [line.role for line in program.lines].count("coupling") == 2
    with pytest.raises(pulse.UnsupportedError, match="holds a coupling line"):
        program.export_to_controller()
    # The program's values are in its module: it has none of its own.
    assert twin.parameters == () and twin.arguments == ()
    assert "parameters" not in twin.export_to_controller(version=2)


@pytest.mark.parametrize("machine", cz.MACHINES)
@pytest.mark.parametrize("policy", POLICIES)
def test_the_flux_cz_on_each_control_system_and_policy(policy, machine):
    checked(cz.loaded(cz.control_system(**cz.MACHINES[machine]), policy))
    checked(cz.compiled(cz.control_system(**cz.MACHINES[machine]), policy))


def test_a_rebound_flux_cz_keeps_its_new_values():
    rebound = cz.loaded(cz.control_system(), "asap").rebind({"rz_a": 0.3, "amp": 0.25})
    twin = checked(rebound)
    assert [plain(e) for e in twin_events(twin)][:2] == [
        ("drive", 0, 0, 0.0, 0.25),
        ("frame_update", 0, 16, -0.3, None),
    ]


# ── A program of its own ────────────────────────────────────────────────────


@pulse.kernel
def flux_amplitude(a, b, amplitude: float, length: float):
    da, db = get_drive_line(a), get_drive_line(b)
    cab = get_coupling_line(a, b)
    drive(da, square(16, amplitude))
    sync(da, db, cab)
    drive(cab, square(24, 0.3))
    wait(db, length)
    drive(db, square(16, amplitude))


def _flux_call():
    control = cz.control_system(coupler_ns=1.5)
    system = cz.quantum_system(control)
    compiled = pulse.compile(flux_amplitude, quantum_system=system, control_system=control)
    return compiled, system


def _without(program) -> list:
    return [line.role for line in program.lines]


@pytest.mark.parametrize("made", ["loaded", "compiled_call"])
def test_it_is_a_program_of_its_own_through_pickle_generic_and_rebind(made):
    """No generic module, values or load record of the program with its
    coupling lines: a pickle gives the same program back, its generic is
    itself, and a rebind finds no value of it to change."""
    import pickle

    if made == "loaded":
        program = cz.loaded(cz.control_system(), "asap")
        name = "amp"
    else:
        compiled, system = _flux_call()
        program = compiled.lower(*system.qudits, 0.2, 40.0)
        name = "amplitude"
    twin = checked(program)
    assert twin.generic is twin and twin.parameters == () and twin.arguments == ()
    again = pickle.loads(pickle.dumps(twin))
    assert _without(again) == _without(twin) == ["drive", "drive"]
    assert again.mlir() == twin.mlir()
    assert again.export_to_controller() == twin.export_to_controller()
    assert twin_events(again) == twin_events(twin)
    with pytest.raises(pulse.InvalidValueError):
        twin.rebind({name: 0.25})
    assert _without(twin.bind(())) == ["drive", "drive"]
    # The program keeps its own values, and rebinding it gives a new twin.
    rebound = program.rebind({name: 0.25})
    assert _without(rebound).count("coupling") == 1 + (made == "loaded")
    assert [plain(e) for e in twin_events(checked(rebound))][0][-1] == 0.25


def test_a_program_without_its_values_is_refused():
    compiled, system = _flux_call()
    generic = compiled.lower(*system.qudits, 0.2, 40.0).generic
    assert generic.parameters
    with pytest.raises(pulse.UnsupportedError, match="bind them first"):
        backends._without_coupling_lines(generic)


# ── Line delays ─────────────────────────────────────────────────────────────


def _fine_control(coupler_ns: float, tuning_ns: float, drive_ns: float) -> ControlSystem:
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), 1],
                readout_lines=[0, 1],
                max_fine_delay_ns=0.5,
            ).with_coupling_lines(
                [
                    CouplingLine((0, 1), delay_ns=coupler_ns),
                    CouplingLine(0, delay_ns=tuning_ns),
                    CouplingLine(1),
                ]
            )
        ]
    )


@pytest.mark.parametrize(
    "delays",
    [(1.5, 0.0, 0.0), (2.0, 1.0, 0.5), (0.2, 0.0, 0.0), (2.25, 0.3, 0.2)],
    ids=["coupler", "all", "coupler_fine", "all_fine"],
)
@pytest.mark.parametrize("policy", ("asap", "alap"))
def test_a_coupling_lines_delay_moves_no_other_line(delays, policy):
    """A coupling line's delay, in whole cycles and below one, moves its own
    pulses: the other lines keep their starts, and the export's fine delays
    are those of the program's other lines."""
    control = _fine_control(*delays)
    for program in (cz.compiled(control, policy), cz.loaded(control, policy)):
        twin = checked(program)
        fine = (program._generic or program).fine_delays or {}
        exported = twin.export_to_controller()
        assert [line.get("fine_delay_ns", 0.0) for line in exported["lines"]] == [
            fine.get((line["role"], line["qudit"]), 0.0) for line in exported["lines"]
        ]
        moved = [d for d in program.schedule if program.lines[d.line].role == "coupling"]
        assert moved and all(d.start_cycles is not None for d in moved)


# ── Syncs ───────────────────────────────────────────────────────────────────


@pulse.kernel
def synced(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    cab, ca = get_coupling_line(a, b), get_coupling_line(a)
    drive(cab, square(30, 0.3))
    sync(da, db, cab)
    drive(da, square(16, 0.1))
    drive(ca, square(20, -0.2))
    sync(da, ca)
    drive(db, square(16, 0.1))
    sync(db, ca)
    drive(da, square(16, 0.2))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_sync_keeps_its_other_lines(policy):
    program = view.compiled(synced, policy)
    twin = checked(program)
    text = twin.mlir()
    # The sync of three lines keeps the two drive lines; the syncs of one
    # drive line with a coupling line go.
    assert program.mlir().count("pulse.sync") == 3
    assert text.count("pulse.sync") == 1
    assert re.search(r"pulse\.sync %\w+, %\w+ : !pulse\.drive_line, !pulse\.drive_line", text)
    # Listed where its drive lines meet: at 0, where the coupler's pulse
    # held them until 30. The drives after it keep their starts.
    syncs = [e for e in twin_events(twin) if e["kind"] == "sync"]
    assert [e["lines"] for e in syncs] == [[0, 1]]
    assert syncs[0]["start_cycles"] == 0
    starts = [e["start_cycles"] for e in twin_events(twin) if e["kind"] == "drive"]
    assert min(starts) >= 30


# ── A kept call ─────────────────────────────────────────────────────────────

_DT = "!pulse.drive_line, !pulse.tone"
_CL = "!pulse.coupling_line"
KEPT = f"""module attributes {{pulse.coupling_lines}} {{
  func.func private @g(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone, %c: {_CL})
      -> ({_DT}, {_CL}) attributes {{pulse.schedule_state = #pulse.schedule_state<timed>,
      pulse.length_cycles = 32 : i64}} {{
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %w <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {_CL}, !pulse.waveform -> {_CL}
    %c2, %d0 = pulse.sync %c1, %d : {_CL}, !pulse.drive_line -> {_CL}, !pulse.drive_line
    %d1, %t1 = pulse.drive %d0, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 16 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {_DT}
    return %d1, %t1, %c2 : {_DT}, {_CL}
  }}
  func.func @kernel(%amp: f64, %q0: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_DT})
    %c = pulse.get_coupling_line %q0 : (!pulse.qudit) -> {_CL}
    %a:3 = pulse.call @g(%amp, %d, %t, %c) : (f64, {_DT}, {_CL}) -> ({_DT}, {_CL})
    %n = arith.constant 8 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %c3 = pulse.drive_baseband %a#2, %w : {_CL}, !pulse.waveform -> {_CL}
    %b:3 = pulse.call @g(%amp, %a#0, %a#1, %c3) : (f64, {_DT}, {_CL}) -> ({_DT}, {_CL})
    return
  }}
}}"""


def _walked(module, coupled: bool) -> list[tuple]:
    if coupled:
        lines, events, *_ = module.coupled_controller_program(_PARAMETERS, _AMPLITUDES)
    else:
        lines, events, *_ = module.controller_program(_PARAMETERS, _AMPLITUDES, False)
    roles = {line["line"]: line["role"] for line in lines}
    return [
        (e["kind"], e["start_cycles"], e["duration_cycles"])
        for e in events
        if e["kind"] != "sync" and roles.get(e["line"]) != "coupling"
    ]


def test_a_kept_call_loses_the_coupling_lines_it_takes_and_gives_back():
    """The function a kept call runs loses its coupling-line argument and
    result, and each call the operand and the result; with the calls written
    out, the program without its coupling lines is the program's other
    events."""
    scheduled = native.MLIRPipeline().parse_to_module(KEPT)
    scheduled.schedule("asap")
    twin = scheduled.without_coupling_lines()
    text = twin.print()
    assert "coupling" not in text
    assert (
        "func.func private @g(%arg0: f64, %arg1: !pulse.drive_line, %arg2: !pulse.tone) "
        "-> (!pulse.drive_line, !pulse.tone)" in text
    )
    assert text.count("pulse.call @g") == 2
    assert re.findall(
        r"pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = (\d+)", text
    ) == [
        "0",
        "24",
    ]
    assert "pulse.sync" not in text
    scheduled.run_passes(["pulse-expand-calls"])
    twin.run_passes(["pulse-expand-calls"])
    assert (
        _walked(twin, False) == _walked(scheduled, True) == [("drive", 16, 16), ("drive", 40, 16)]
    )


def test_an_op_it_does_not_cut_is_refused_by_name():
    text = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @kernel(%q0: !pulse.qudit) {{
    %c = pulse.get_coupling_line %q0 : (!pulse.qudit) -> {_CL}
    %at = pulse.get_current_time %c : {_CL} -> !pulse.timepoint
    %n = pulse.timepoint_to_int %at : !pulse.timepoint -> i64
    return
  }}
}}"""
    module = native.MLIRPipeline().parse_to_module(text)
    with pytest.raises(pulse.UnsupportedError) as refused:
        module.without_coupling_lines()
    assert str(refused.value) == (
        "a coupling line or its tone has its time read by pulse.timepoint_to_int, which the "
        "program without its coupling lines does not cut yet"
    )


# ── Rolled loops, measured ifs, the tone of a coupling line ─────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_a_rolled_loop_keeps_the_rounds_coupling_pulses_give(policy):
    for program in (
        view.compiled(view.looped, policy),
        cz.loaded(cz.control_system(coupler_ns=1.5), policy, text=view.LOOPED_MAIN),
    ):
        twin = checked(program)
        _, pulses = backends._coupling_pulses(FluxBackend(), program)
        loops = [e for e in twin.export_to_controller(version=2)["events"] if e["kind"] == "loop"]
        # One loop, kept rolled, whose rounds are those of the coupling
        # pulses in it, at the round period of the program's loop.
        periods = {int(p) for p in re.findall(r"period_cycles = array<i64: (\d+)>", program.mlir())}
        rolled = [p for p in pulses if p[3]]
        assert rolled and {p[3] for p in rolled} == {(loops[-1]["trips"],)}
        assert loops[-1]["period_cycles"] in periods


@pytest.mark.parametrize("policy", POLICIES)
def test_nested_loops_of_coupling_lines_alone_leave_nothing(policy):
    program = view.compiled(view.nested, policy, coupler_ns=1.5)
    twin = checked(program)
    assert twin.lines == () and twin.qudits == () and twin_events(twin) == []
    assert twin.export_to_controller(version=2)["events"] == []


@pulse.kernel
def measured(a, b):
    c, r, d = get_coupling_line(a), get_readout_line(a), get_drive_line(b)
    if readout(r, square(40, 0.05)):
        drive(c, square(20, 0.2))
        drive(d, square(20, 0.1))
    sync(c, d)
    drive(c, square(20, -0.2))
    if readout(r, square(40, 0.05)):
        drive(c, square(12, 0.2))
    drive(d, square(20, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_measured_if_keeps_both_arms(policy):
    program = view.compiled(measured, policy)
    twin = checked(program)
    events = twin_events(twin)
    conditioned = [e for e in events if e["conditions"]]
    assert [(e["kind"], e["conditions"][0]["arm"]) for e in conditioned] == [("drive", True)]
    # The second if held a pulse on the coupling line only: it stays, empty.
    assert twin.mlir().count("scf.if") == 2


def test_the_tone_of_a_coupling_line_goes_with_it():
    from tests.runtime import test_pump_tone as pump

    system = pump._system()
    program = pulse.compile(pump.gauged, quantum_system=system).lower(
        system.qudits[0], system.qudits[1], 0.3, 1.0e6, 0.2
    )
    assert "pulse.coupling_tone" in program.mlir() and "pulse.followed" in program.mlir()
    twin = checked(program)
    text = twin.mlir()
    assert "= pulse.tone " not in text and "shift_frequency" not in text
    # The drive tone's change the pump followed stays, in the phase of the
    # drives after it.
    assert [plain(e) for e in twin_events(twin)] == [
        ("drive", 0, 388, 0.3, 1.0),
        ("drive", 0, 394, 0.3, 0.0),
    ]


# ── Controller limits ───────────────────────────────────────────────────────


def test_a_program_at_its_limits_exports_without_its_coupling_lines():
    """The limits are the program's, checked where it compiles, its coupling
    lines' pulses counted; the export checks its other lines again."""
    import dataclasses

    # Four pulses: two drives and two on coupling lines.
    control = cz.control_system()
    controller = dataclasses.replace(control.controllers[0], max_pulses=4)
    at_limit = ControlSystem(controllers=[controller])
    system = cz.quantum_system(at_limit)
    program = pulse.compile(cz.in_place, quantum_system=system, control_system=at_limit).lower(
        *system.qudits
    )
    exported = checked(program).export_to_controller()
    assert exported["limits"]["max_pulses"] == 4
    # Three: the program is refused where it compiles, though its other
    # lines play two.
    over = ControlSystem(controllers=[dataclasses.replace(controller, max_pulses=3)])
    system = cz.quantum_system(over)
    with pytest.raises(
        pulse.controller.ControllerLimitError, match="the controller holds at most 3"
    ):
        pulse.compile(cz.in_place, quantum_system=system, control_system=over).lower(*system.qudits)
    # One drive at a time: the call runs its definition's copy under the limit.
    one_drive = dataclasses.replace(cz.control_system(), max_concurrent_drives=1)
    system = cz.quantum_system(one_drive, {"czd": cz.CZD})
    program = pulse.load(
        cz.CZD_MAIN,
        entry="main",
        qudits=list(system.qudits),
        control_system=one_drive,
        schedule="rcp",
        values={"amp": 0.1},
    )
    assert [plain(e) for e in twin_events(checked(program))] == [
        ("drive", 0, 0, 0.0, 0.1),
        ("drive", 1, 16, 0.0, 0.1),
    ]


# ── A program without coupling lines ────────────────────────────────────────


def test_a_program_without_coupling_lines_is_returned_as_it_is():
    @pulse.kernel
    def plain_kernel(a):
        drive(get_drive_line(a), square(16, 0.1))

    control = cz.control_system()
    system = cz.quantum_system(control)
    program = pulse.compile(plain_kernel, quantum_system=system, control_system=control).lower(
        system.qudits[0]
    )
    assert backends._without_coupling_lines(program) is program
    assert program._concrete().without_coupling_lines() is None


# ── Random programs ─────────────────────────────────────────────────────────

SWEEP = 600
PARTS = 4


def _op(rng: random.Random) -> tuple:
    kind = rng.choice(
        ["drive", "drive", "couple", "couple", "couple", "wait", "sync", "readout", "phase"]
    )
    if kind == "drive":
        return ("drive", rng.choice(fuzz.DRIVES), rng.choice([8, 16, 24]), rng.choice([0.1, 0.2]))
    if kind == "couple":
        return (
            "couple",
            rng.choice(fuzz.COUPLINGS),
            rng.choice([4, 10, 30]),
            rng.choice([-0.2, 0.3]),
        )
    if kind == "wait":
        return ("wait", rng.randrange(10), rng.choice([2, 6, 12]))
    if kind == "readout":
        return ("readout", rng.choice(fuzz.READOUTS), rng.choice([20, 40]))
    if kind == "phase":
        return ("phase", rng.choice(fuzz.DRIVES), rng.choice([0.25, -0.5]))
    return ("sync", tuple(sorted(rng.sample(range(10), rng.choice([2, 2, 3])))))


def _program(rng: random.Random) -> tuple:
    program: list[tuple] = []
    for _ in range(rng.randrange(3, 7)):
        pick = rng.random()
        if pick < 0.45:
            body = tuple(_op(rng) for _ in range(rng.randrange(1, 5)))
            program.append(("loop", rng.choice([2, 3, 7]), body))
        elif pick < 0.6:
            body = tuple(_op(rng) for _ in range(rng.randrange(1, 4)))
            program.append(("if", rng.choice(fuzz.READOUTS), body))
        else:
            program.append(_op(rng))
    return tuple(program)


def _play(lines: list, items: tuple) -> None:
    for item in items:
        kind = item[0]
        if kind == "drive":
            drive(lines[item[1]], gaussian(item[2], item[3], item[2] / 4))
        elif kind == "couple":
            drive(lines[item[1]], square(item[2], item[3]))
        elif kind == "wait":
            wait(lines[item[1]], item[2])
        elif kind == "readout":
            readout(lines[item[1]], square(item[2], 0.05))
        elif kind == "phase":
            shift_phase(lines[item[1]].tone, item[2])
        else:
            sync(*(lines[k] for k in item[1]))


def _kernel(program: tuple):
    @pulse.kernel
    def fuzzed(a, b, c):
        lines = [
            get_drive_line(a),
            get_drive_line(b),
            get_drive_line(c),
            get_readout_line(a),
            get_readout_line(b),
            get_readout_line(c),
            get_coupling_line(a),
            get_coupling_line(b),
            get_coupling_line(c),
            get_coupling_line(a, b),
        ]
        for item in program:
            if item[0] == "loop":
                for _ in range(item[1]):
                    _play(lines, item[2])
            elif item[0] == "if":
                if readout(lines[item[1]], square(40, 0.05)):
                    _play(lines, item[2])
            else:
                _play(lines, (item,))

    return fuzzed


def _control(rng: random.Random) -> ControlSystem | None:
    """No control system, or one whose lines have delays: in whole cycles,
    and below one where the controller adds fine delays."""
    if rng.random() < 0.4:
        return None
    fine = rng.choice([0.0, 0.5])
    choices = [0.0, 0.0, 1.5, 2.0] + ([0.2, 2.25] if fine else [])
    own = {"cycles_per_timestep": 4} if rng.random() < 0.25 else {}
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[DriveLine(0, delay_ns=rng.choice(choices)), 1, 2],
                readout_lines=[0, 1, 2],
                max_fine_delay_ns=fine,
            ).with_coupling_lines(
                [
                    CouplingLine(0, delay_ns=rng.choice(choices)),
                    CouplingLine(1, delay_ns=rng.choice(choices)),
                    CouplingLine(2),
                    CouplingLine((0, 1), delay_ns=rng.choice(choices), **own),
                ]
            )
        ]
    )


def _system(control: ControlSystem | None):
    if control is None:
        return fuzz.QS
    return pulse.quantum_system(
        name="fuzzed",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=fuzz._TUNING
            )
            for i in range(3)
        },
        couplings=[
            Coupling(
                (0, 1),
                4.0e6,
                control=ExchangeControl(
                    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9e6, 4e6, 9e6)
                ),
            )
        ],
        control_system=control,
    )


@pytest.mark.parametrize("part", range(PARTS))
def test_random_programs_without_their_coupling_lines_are_their_other_events(part):
    """Random kernels of drives, readouts, waits, syncs of two and three
    lines, tone changes and pulses on coupling lines, in rolled and
    unrolled loops and measured ifs, under each policy, with no control
    system or one whose lines have delays and fine delays."""
    seen: dict[str, int] = dict.fromkeys(("checked", "loops", "ifs", "syncs", "delayed"), 0)
    for seed in range(part, SWEEP, PARTS):
        rng = random.Random(seed)
        program = _program(rng)
        control = _control(rng)
        policy = rng.choice(POLICIES)
        threshold = rng.choice([0, 0, 10**6])
        system = _system(control)
        try:
            lowered = pulse.compile(
                _kernel(program),
                quantum_system=system,
                control_system=control,
                schedule=policy,
                unroll_threshold=threshold,
            ).lower(*system.qudits[:3])
        except pulse.controller.ControllerLimitError:
            # A coupling line past its own timestep or limits.
            continue
        except pulse.InvalidValueError as refused:
            assert "cycles_per_timestep" in str(refused) or "timesteps" in str(refused)
            continue
        twin = checked(lowered)
        text = lowered.mlir()
        seen["checked"] += 1
        seen["loops"] += "scf.for" in text
        seen["ifs"] += "scf.if" in text
        seen["syncs"] += "pulse.sync" in twin.mlir()
        seen["delayed"] += any(line.delay_ns for line in lowered.lines)
    assert seen["checked"] >= 0.8 * SWEEP // PARTS, seen
    assert min(seen.values()) >= 5, seen


# ── Random programs with the tone of a coupling line ────────────────────────

PUMP_SWEEP = 300
_TONE_CHANGES = {
    "shift_phase": shift_phase,
    "set_phase": set_phase,
    "shift_frequency": shift_frequency,
    "set_frequency": set_frequency,
}


def _pump_op(rng: random.Random, depth: int) -> tuple:
    weights = [3, 3, 4, 3, 2, 2, 2 if depth < 2 else 0, 2 if depth < 2 else 0]
    kinds = ["drive", "pump", "pump_tone", "tone", "wait", "sync", "loop", "if"]
    kind = rng.choices(kinds, weights)[0]
    if kind == "drive":
        return ("drive", rng.choice(["ds", "db"]), rng.choice([6, 12]))
    if kind == "pump":
        return ("pump", rng.choice([8, 20]), rng.random() < 0.7)
    if kind in ("pump_tone", "tone"):
        line = "p" if kind == "pump_tone" else rng.choice(["ds", "db"])
        return ("tone", rng.choice(sorted(_TONE_CHANGES)), line, rng.choice([0.2, -0.7, "phi"]))
    if kind == "wait":
        return ("wait", rng.choice(["ds", "db", "p", "rs"]), rng.choice([3, 10]))
    if kind == "sync":
        return ("sync", tuple(rng.sample(["ds", "db", "p", "rs"], rng.choice([2, 3]))))
    body = tuple(
        _pump_op(rng, depth + 1) for _ in range(rng.randrange(1, 4 if kind == "loop" else 3))
    )
    return ("loop", rng.choice([2, 3]), body) if kind == "loop" else ("if", body)


def _pump_play(lines: dict, items: tuple, phi: float) -> None:
    for item in items:
        kind = item[0]
        if kind == "drive":
            drive(lines[item[1]], square(item[2], 0.3))
        elif kind == "pump":
            if item[2]:
                drive(lines["p"], square(item[1], 0.5), tone=lines["p"].tone)
            else:
                drive(lines["p"], square(item[1], 0.5))
        elif kind == "tone":
            value = phi if item[3] == "phi" else item[3]
            if item[1] == "shift_frequency":
                value = value * 1e6
            elif item[1] == "set_frequency":
                value = 5.0e9 + value * 1e6
            _TONE_CHANGES[item[1]](lines[item[2]].tone, value)
        elif kind == "wait":
            wait(lines[item[1]], item[2])
        elif kind == "sync":
            sync(*(lines[name] for name in item[1]))
        elif kind == "loop":
            for _ in range(item[1]):
                _pump_play(lines, item[2], phi)
        elif readout(lines["rs"], square(16, 0.05)):
            _pump_play(lines, item[1], phi)


def _pump_kernel(program: tuple, pump_first: bool):
    @pulse.kernel
    def pumped(s, b, phi: float):
        lines = {}
        if pump_first:
            lines["p"] = get_coupling_line(s, b)
        lines["ds"] = get_drive_line(s)
        lines["db"] = get_drive_line(b)
        lines["rs"] = get_readout_line(s)
        if not pump_first:
            lines["p"] = get_coupling_line(s, b)
        _pump_play(lines, program, phi)

    return pumped


def test_random_programs_with_the_tone_of_a_coupling_line():
    """Random kernels on a pumped pair: pulses on the coupling line at its
    tone and at baseband, phase and frequency changes of its tone (before
    its first pulse too) and of the drive tones it follows, waits, syncs,
    loops and measured ifs, the coupling line fetched first or last."""
    from tests.runtime import test_pump_tone as pump

    system = pump._system()
    seen = dict.fromkeys(("checked", "pump_tone", "followed", "loops", "ifs"), 0)
    for seed in range(PUMP_SWEEP):
        rng = random.Random(77_000 + seed)
        program = tuple(_pump_op(rng, 0) for _ in range(rng.randrange(2, 7)))
        policy = rng.choice(POLICIES)
        threshold = rng.choice([0, 10**6])
        kernel = _pump_kernel(program, rng.random() < 0.5)
        try:
            lowered = pulse.compile(
                kernel, quantum_system=system, schedule=policy, unroll_threshold=threshold
            ).lower(system.qudits[0], system.qudits[1], rng.choice([0.0, 0.4]))
        except (pulse.CompilationError, pulse.UnsupportedError):
            # What a coupling line's tone does not take yet (a set_phase or
            # set_frequency of a drive tone it follows, ...), refused by name.
            continue
        checked(lowered)
        text = lowered.mlir()
        seen["checked"] += 1
        seen["pump_tone"] += "pulse.coupling_tone" in text
        seen["followed"] += "pulse.followed" in text
        seen["loops"] += "scf.for" in text
        seen["ifs"] += "scf.if" in text
    assert seen["checked"] >= PUMP_SWEEP // 2, seen
    assert min(seen.values()) >= 10, seen
