# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A control system's own limits on the drives and readouts at once
(``max_concurrent_drives``, ``max_concurrent_readouts``) hold with
controllers or without. Under ``asap`` and ``alap``, ``compile`` and
``load`` place a program past them as ``rcp`` and ``alap_rcp`` place it, and
a schedule that is kept as it is fails, as on a system with a controller."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.controller import ControllerLimitError

_PLACED = {"asap": "rcp", "alap": "alap_rcp"}
_D, _T = "!pulse.drive_line", "!pulse.tone"
_QS = pulse.quantum_system("transmon_surface17")


@pulse.kernel
def drives_at_once(qs: list):
    for q in qs:
        drive(get_drive_line(q), square(40, 0.25))


@pulse.kernel
def readouts_at_once(qs: list):
    for q in qs:
        readout(get_readout_line(q), square(400, 0.1))


@pulse.kernel
def after_a_wait(q, r, gap: float):
    a = get_drive_line(q)
    b = get_drive_line(r)
    wait(a, gap)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


def _systems(**limits):
    """The control system with *limits* and no controllers, and with one."""
    return (
        pulse.ControlSystem(**limits),
        pulse.ControlSystem(controllers=[pulse.Controller()], **limits),
    )


def _events(program):
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in program.schedule]


def _most_at_once(program, kind):
    edges = sorted(
        edge
        for e in program.schedule
        if e.kind == kind
        for edge in ((e.start_cycles, 1), (e.start_cycles + e.duration_cycles, -1))
    )
    most = now = 0
    for _, step in edges:
        now += step
        most = max(most, now)
    return most


def _two_drives(starts=None):
    """@shot: a drive of 40 cycles on the line of each of two qudits, at
    *starts*, or not scheduled."""
    timed = ""
    at = ["", ""]
    if starts is not None:
        timed = " attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
        at = [f" <{{duration_cycles = 40 : i64, start_cycles = {s} : i64}}>" for s in starts]
    types = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
    return (
        "module {\n"
        f"  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit){timed} {{\n"
        f"    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %n = arith.constant 40 : i64\n"
        "    %amp = arith.constant 0.25 : f64\n"
        "    %zero = arith.constant 0.0 : f64\n"
        "    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
        f"    %a1, %at1 = pulse.drive %a, %w, %at{at[0]} : {types}\n"
        f"    %b1, %bt1 = pulse.drive %b, %w, %bt{at[1]} : {types}\n"
        "    return\n"
        "  }\n"
        "}\n"
    )


def _load(control_system, schedule=None, starts=None):
    return pulse.load(
        _two_drives(starts),
        entry="shot",
        qudits=_QS.qudits[:2],
        control_system=control_system,
        schedule=schedule,
    )


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_load_places_drives_past_the_lanes_as_rcp_with_or_without_a_controller(schedule):
    bare, held = _systems(max_concurrent_drives=1, max_concurrent_readouts=1)
    without, with_one = _load(bare, schedule), _load(held, schedule)
    assert without.options.schedule == with_one.options.schedule == _PLACED[schedule]
    assert _events(without) == _events(with_one) == _events(_load(bare, _PLACED[schedule]))
    assert _most_at_once(without, "drive") == 1
    assert controller.check(without) == []


def test_load_refuses_drives_written_past_the_lanes_with_or_without_a_controller():
    refused = []
    headers = []
    for system in _systems(max_concurrent_drives=1):
        with pytest.raises(ControllerLimitError) as error:
            _load(system, starts=(0, 0))
        refused.append(
            [(e["limit"], e["value"], e["bound"], e["cycle"]) for e in error.value.exceeded]
        )
        headers.append(str(error.value).partition("\n")[0])
    assert refused == [[("max_concurrent_drives", 2, 1, 0)]] * 2
    # Without a controller there is none to name: the program does not fit
    # the control system.
    assert headers == [
        "the program does not fit the control system:",
        "the program exceeds the controller's limits:",
    ]
    # Written within them, the schedule loads as written.
    for system in _systems(max_concurrent_drives=1):
        assert [e[2] for e in _events(_load(system, starts=(0, 40)))] == [0, 40]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize(
    ("kernel", "kind", "limits"),
    [
        (drives_at_once, "drive", {"max_concurrent_drives": 2}),
        (readouts_at_once, "readout", {"max_concurrent_readouts": 1}),
    ],
    ids=["drives", "readouts"],
)
def test_compile_places_a_kernel_past_the_lanes_as_rcp_with_or_without_a_controller(
    kernel, kind, limits, schedule
):
    qudits = _QS.qudits[:3]

    def lowered(control_system, policy):
        return pulse.compile(
            kernel, quantum_system=_QS, control_system=control_system, schedule=policy
        ).lower(qudits)

    bare, held = _systems(**limits)
    without, with_one = lowered(bare, schedule), lowered(held, schedule)
    assert without.options.schedule == with_one.options.schedule == _PLACED[schedule]
    assert _events(without) == _events(with_one) == _events(lowered(bare, _PLACED[schedule]))
    assert _most_at_once(without, kind) == next(iter(limits.values()))
    assert controller.check(without) == []


def test_a_call_whose_values_place_drives_past_the_lanes_is_placed_as_rcp_without_a_controller():
    q, r = _QS.qudits[:2]
    placed = []
    for system in _systems(max_concurrent_drives=1):
        compiled = pulse.compile(
            after_a_wait, quantum_system=_QS, control_system=system, schedule="asap"
        )
        assert compiled.lower(q, r, 40.0).options.schedule == "asap"
        call = compiled.lower(q, r, 20.0)
        assert call.options.schedule == "rcp"
        assert _most_at_once(call, "drive") == 1
        placed.append(_events(call))
    fresh = pulse.compile(
        after_a_wait,
        quantum_system=_QS,
        control_system=_systems(max_concurrent_drives=1)[0],
        schedule="rcp",
    ).lower(q, r, 20.0)
    assert placed[0] == placed[1] == _events(fresh)
