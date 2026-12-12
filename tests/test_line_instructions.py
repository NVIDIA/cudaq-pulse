# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one line of a controller holds of a program and what its branches
read: ``Controller.max_line_instructions``, a line's ``max_instructions``,
a backend's ``count_instructions``, ``DriveLine(feedback_from=...)`` and
``Controller.max_condition_readouts``.

The refused numbers of a real instrument are a case here: a station that
holds 32,760 instructions per drive channel and 8,184 per readout channel,
and counts a drive channel as its own instructions plus 7 and a readout
channel as twice its own plus 4 (a trigger and its acquisition), refused a
program of 3,000 rounds with 51011/32760 on a drive channel and 12010/8184
on its readout channel. A backend that counts so gives the same refusal.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Capability, Controller, ControlSystem, backends
from cudaq_pulse._errors import InvalidTypeError, InvalidValueError, QuantumSystemDefinitionError
from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine, Shot, check
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
)

from tests._handles import LADDER, Q

# A controller that plays every round of a loop: its lines hold them all.
NO_LOOPS = [c for c in Capability if c is not Capability.LOOP]


@pulse.kernel(unroll_threshold=0)
def rounds_of(q, a, rounds: int):
    """4 drives, 3 readouts, then per round 17 drives and a readout."""
    d = get_drive_line(q)
    r = get_readout_line(a)
    x = square(8, 0.1)
    for _ in range(4):
        drive(d, x)
    for _ in range(3):
        readout(r, square(40, 0.05))
    for _ in range(rounds):
        for _ in range(17):
            drive(d, x)
        sync(d, r)
        readout(r, square(40, 0.05))
        sync(d, r)


class Station:
    """A backend that counts as the station does: a drive line's own
    instructions plus 7; a readout line's triggers and the waits between
    them (a trigger and a wait each round), twice, plus 4."""

    name = "station_rule"
    formats = ("cudaq-pulse.controller/1",)

    def control_system(self):
        return station()

    def emit(self, program):
        return program

    def run(self, artifact, *, shots_count=1):
        return None

    def count_instructions(self, program):
        on = collections.defaultdict(list)
        for event in program["events"]:
            if event.get("line") is not None and event["kind"] != "sync":
                on[event["line"]].append((event["start_cycles"], event["end_cycles"]))
        counts = {}
        for line in program["lines"]:
            spans = sorted(on[line["line"]])
            if line["role"] == "readout":
                gaps, end = 0, 0
                for start, stop in spans:
                    gaps += start > end
                    end = max(end, stop)
                counts[line["line"]] = 2 * (len(spans) + gaps) + 4
            else:
                counts[line["line"]] = len(spans) + 7
        return counts


@pytest.fixture
def station_backend():
    backends.register("station_rule", Station)
    yield
    backends.unregister("station_rule")


def station(**extra) -> Controller:
    return Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        backend="station_rule",
        max_line_instructions={"drive": 32760, "readout": 8184},
        **extra,
    )


def refusal(make) -> str:
    with pytest.raises(ControllerLimitError) as info:
        make()
    assert info.value.code == "controller_limit"
    return str(info.value)


def test_the_station_refuses_3000_rounds_with_its_own_numbers(station_backend):
    text = refusal(
        lambda: pulse.compile(rounds_of, quantum_system=LADDER, control_system=station()).lower(
            Q[0], Q[1], 3000
        )
    )
    assert (
        "drive line of qudit 0: 51011 instructions, as backend 'station_rule' counts them; "
        "the line holds at most 32760" in text
    )
    assert (
        "readout line of qudits 1, 3: 12010 instructions, as backend 'station_rule' counts "
        "them; the line holds at most 8184" in text
    )


def test_the_station_holds_what_fits_and_refuses_one_round_more(station_backend):
    # The drive line: 4 + 17 per round, plus 7, within 32760: 1926 rounds.
    # The readout line: 2 x (3 + 2 per round) + 4 within 8184 holds more.
    compiled = pulse.compile(rounds_of, quantum_system=LADDER, control_system=station())
    compiled.lower(Q[0], Q[1], 1926)
    text = refusal(lambda: compiled.lower(Q[0], Q[1], 1927))
    assert "drive line of qudit 0: 32770 instructions" in text
    assert "readout line" not in text


def test_a_line_past_its_role_s_limit_names_the_rounds_that_fit():
    controller = Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 9000},
    )
    text = refusal(
        lambda: pulse.compile(rounds_of, quantum_system=LADDER, control_system=controller).lower(
            Q[0], Q[1], 600
        )
    )
    # 4 drives, then 17 drives and 2 syncs (a sync counts on each line it
    # names) a round: 4 + 19 x 600; 9000 holds (9000 - 4) // 19 rounds.
    assert (
        "drive line of qudit 0: 11404 instructions; the line holds at most 9000. It does not "
        "support 'loop', so the loop of 600 rounds is unrolled for it: 19 per round on this "
        "line; at most 473 rounds fit" in text
    )
    assert "readout line" not in text


def test_a_line_states_its_own_limit_in_place_of_its_role_s():
    def controller(line):
        return Controller(
            drive_lines=[line, 1],
            readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
            supports=NO_LOOPS,
            max_line_instructions={"drive": 100000},
        )

    compiled = pulse.compile(rounds_of, quantum_system=LADDER, control_system=controller(0))
    compiled.lower(Q[0], Q[1], 1000)
    own = pulse.compile(
        rounds_of,
        quantum_system=LADDER,
        control_system=controller(DriveLine(0, max_instructions=16380)),
    )
    text = refusal(lambda: own.lower(Q[0], Q[1], 1000))
    assert "drive line of qudit 0:" in text
    assert "the line holds at most 16380" in text


def test_a_controller_that_runs_loops_holds_a_round_once():
    controller = Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        max_line_instructions={"drive": 30},
    )
    pulse.compile(rounds_of, quantum_system=LADDER, control_system=controller).lower(
        Q[0], Q[1], 10000
    )


def test_check_and_load_agree_with_compile():
    from tests.test_load_program_length import as_written

    free = Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
    )
    held = dataclasses.replace(free, max_line_instructions={"drive": 9000})
    lowered = pulse.compile(rounds_of, quantum_system=LADDER, control_system=free).lower(
        Q[0], Q[1], 600
    )
    compiled = refusal(
        lambda: pulse.compile(rounds_of, quantum_system=LADDER, control_system=held).lower(
            Q[0], Q[1], 600
        )
    )
    checked = check(lowered, held)
    # Compiling adds why the program is not split into programs that fit.
    assert compiled.splitlines()[1:-1] == ["  " + v for v in checked]
    assert compiled.splitlines()[-1].startswith("  the program is not split")
    text, order = as_written(lowered, "rounds_of")
    loaded = refusal(lambda: pulse.load(text, entry="rounds_of", qudits=order, control_system=held))
    assert loaded.splitlines()[1:] == compiled.splitlines()[1:]


# ── Feedback ────────────────────────────────────────────────────────────────


@pulse.kernel
def reset_from(a, b):
    m = readout(get_readout_line(b), square(400, 0.05))
    sync(get_drive_line(a), get_readout_line(b))
    if m:
        drive(get_drive_line(a), square(40, 0.2))


@pulse.kernel
def nested(a, b, c):
    m0 = readout(get_readout_line(a), square(400, 0.05))
    m1 = readout(get_readout_line(b), square(400, 0.05))
    sync(get_drive_line(c), get_readout_line(a), get_readout_line(b))
    if m0:
        if m1:
            drive(get_drive_line(c), square(40, 0.2))


def routed(**extra) -> Controller:
    """Two probe lines; qudit 0's drive takes feedback from PL-1 only."""
    return Controller(
        drive_lines=[DriveLine(0, feedback_from=["PL-1"]), 1, 2],
        readout_lines=[
            ReadoutLine([0, 2], max_concurrent_tones=2, name="PL-1"),
            ReadoutLine([1, 3], max_concurrent_tones=2, name="PL-3"),
        ],
        supports=NO_LOOPS,
        **extra,
    )


def test_a_drive_takes_feedback_only_from_the_readout_lines_it_names():
    pulse.compile(reset_from, quantum_system=LADDER, control_system=routed()).lower(Q[0], Q[2])
    text = refusal(
        lambda: pulse.compile(reset_from, quantum_system=LADDER, control_system=routed()).lower(
            Q[0], Q[1]
        )
    )
    assert (
        "the drive on the drive line of qudit 0 at cycle 400 branches on the readout of qudit "
        "1 on the readout line 'PL-3'; the drive line takes feedback only from 'PL-1' "
        "(DriveLine.feedback_from)" in text
    )


def test_feedback_from_names_a_readout_line_by_a_qudit_it_reads_out():
    controller = dataclasses.replace(routed(), drive_lines=[DriveLine(0, feedback_from=[2]), 1, 2])
    pulse.compile(reset_from, quantum_system=LADDER, control_system=controller).lower(Q[0], Q[2])
    refusal(
        lambda: pulse.compile(reset_from, quantum_system=LADDER, control_system=controller).lower(
            Q[0], Q[1]
        )
    )


def test_a_feedback_source_no_readout_line_has_is_a_problem_of_the_control_system():
    with pytest.raises(QuantumSystemDefinitionError) as info:
        ControlSystem(
            controllers=[
                Controller(drive_lines=[DriveLine(0, feedback_from=["PL-9"])], readout_lines=[0])
            ]
        )
    assert "takes feedback from a readout line named 'PL-9', and no controller has one" in str(
        info.value
    )


def test_a_controller_decides_on_one_readout():
    pulse.compile(
        reset_from, quantum_system=LADDER, control_system=routed(max_condition_readouts=1)
    ).lower(Q[2], Q[0])
    text = refusal(
        lambda: pulse.compile(
            nested, quantum_system=LADDER, control_system=routed(max_condition_readouts=1)
        ).lower(Q[0], Q[1], Q[2])
    )
    assert (
        "the drive on the drive line of qudit 2 at cycle 400 depends on 2 readouts (qudits 0, "
        "1, in nested measured branches); the controller decides on at most 1 "
        "(max_condition_readouts)" in text
    )
    pulse.compile(
        nested, quantum_system=LADDER, control_system=routed(max_condition_readouts=2)
    ).lower(Q[0], Q[1], Q[2])


# ── The model ───────────────────────────────────────────────────────────────


def test_the_limits_round_trip_a_system_file_and_stay_out_of_the_export():
    controller = Controller(
        drive_lines=[DriveLine(0, feedback_from=["PL-1"]), DriveLine(1, max_instructions=16380), 2],
        readout_lines=[ReadoutLine([0, 2], max_concurrent_tones=2, name="PL-1"), 1],
        max_condition_readouts=1,
        max_line_instructions={"drive": 32760, "readout": 8184},
        shot=Shot(
            programs_per_shot=8,
            program_gap=2000.0,
            tones_across_programs="continue",
            cut_at="idle",
        ),
    )
    system = ControlSystem(controllers=[controller])
    qs = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=system)
    data = qs.as_dict()
    (written,) = data["control_system"]["controllers"]
    assert written["max_line_instructions"] == {"drive": 32760, "readout": 8184}
    assert written["max_condition_readouts"] == 1
    assert written["drive_lines"][:2] == [
        {"qudit": 0, "feedback_from": ["PL-1"]},
        {"qudit": 1, "max_instructions": 16380},
    ]
    assert written["shot"] == {
        "programs_per_shot": 8,
        "program_gap": 2000.0,
        "tones_across_programs": "continue",
        "cut_at": "idle",
    }
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back.control_system.controllers[0] == controller
    assert pickle.loads(pickle.dumps(system)) == system
    limits = (
        pulse.compile(reset_from, quantum_system=LADDER, control_system=controller)
        .lower(Q[0], Q[2])
        .export_to_controller()["limits"]
    )
    assert "max_line_instructions" not in limits
    assert "max_condition_readouts" not in limits
    assert not any(
        isinstance(line, dict) and ("feedback_from" in line or "max_instructions" in line)
        for line in limits["drive_lines"]
    )


def test_lines_compare_pickle_and_print_with_their_limits():
    line = DriveLine(0, max_instructions=5, feedback_from=["PL-1", 2])
    assert line == DriveLine(0, max_instructions=5, feedback_from=["PL-1", 2])
    assert line != DriveLine(0, max_instructions=6, feedback_from=["PL-1", 2])
    assert line != DriveLine(0)
    assert hash(line) == hash(DriveLine(0, max_instructions=5, feedback_from=["PL-1", 2]))
    assert pickle.loads(pickle.dumps(line)) == line
    assert repr(line) == "DriveLine(0, max_instructions=5, feedback_from=['PL-1', 2])"
    assert line.max_instructions == 5
    assert line.feedback_from == ("PL-1", 2)
    assert DriveLine(0).max_instructions is None
    assert DriveLine(0).feedback_from is None
    assert (
        ReadoutLine([1, 3], max_concurrent_tones=2, max_instructions=8184).max_instructions == 8184
    )


@pytest.mark.parametrize(
    "make, error",
    [
        (lambda: Controller(max_line_instructions={"flux": 1}), InvalidValueError),
        (lambda: Controller(max_line_instructions={"drive": 0}), InvalidValueError),
        (lambda: Controller(max_line_instructions=[1]), InvalidTypeError),
        (lambda: Controller(max_condition_readouts=0), InvalidValueError),
        (lambda: DriveLine(0, max_instructions=-1), InvalidValueError),
        (lambda: ReadoutLine(0, feedback_from=["PL-1"]), InvalidValueError),
        (lambda: DriveLine(0, feedback_from="PL-1"), InvalidTypeError),
        (lambda: DriveLine(0, feedback_from=[1.5]), InvalidTypeError),
    ],
)
def test_wrong_limits_are_refused(make, error):
    with pytest.raises(error):
        make()
