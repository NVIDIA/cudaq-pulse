# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``summary(program)`` and ``summary(compiled, *args)``: what a schedule
takes of each resource as plain data, the limits it is past as entries
(``ControllerLimitError.exceeded``), and a refused schedule's summary.

The figures of a rolled loop are checked against a count over every
execution the schedule lists; the entries against the texts of the
violations, and those of a rolled loop against its rounds written out.
"""

import ast
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.summary import summary

_ROOT = str(Path(pulse.__file__).parent.parent)
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
ENTRY = ("where", "limit", "line", "count", "value", "bound", "unit", "cycle")

QS = pulse.quantum_system("transmon_surface17")
Q = [QS.qudit(n) for n in ("D1", "D2", "D3")]
LANES = pulse.ControlSystem(max_concurrent_drives=2)
SMALL = pulse.ControlSystem(controllers=[pulse.Controller(max_pulses=3)], max_concurrent_drives=2)


@pulse.kernel
def three_lines(a, b, c):
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    drive(da, da.get_calibration(pulse.gates.X))
    drive(db, db.get_calibration(pulse.gates.X))
    drive(dc, dc.get_calibration(pulse.gates.X))
    drive(dc, dc.get_calibration(pulse.gates.X))
    sync(da, db, dc)


@pulse.kernel
def three_lines_fetched_backwards(a, b, c):
    dc, db, da = get_drive_line(c), get_drive_line(b), get_drive_line(a)
    drive(da, da.get_calibration(pulse.gates.X))
    drive(db, db.get_calibration(pulse.gates.X))
    drive(dc, dc.get_calibration(pulse.gates.X))
    drive(dc, dc.get_calibration(pulse.gates.X))
    sync(da, db, dc)


@pulse.classical(max_latency_ns=200, reaction_deadline_ns=600, link="decoder", name="decide")
def decide(m: pulse.Length[pulse.Bits, 1]) -> float:
    return 0.1 if m[0] else 0.0


@pulse.kernel(unroll_threshold=0)
def rounds(a, b, n: int):
    ra, da = get_readout_line(a), get_drive_line(a)
    rb, db = get_readout_line(b), get_drive_line(b)
    for _ in range(n):
        ma = readout(ra, square(100, 0.05))
        mb = readout(rb, square(100, 0.05))
        drive(da, square(16, decide.submit([ma]).result()))
        drive(db, square(16, decide.submit([mb]).result()))
        if mb:
            drive(db, square(16, 0.1))
        sync(ra, da, rb, db)


def ladder(per_controller=False, slots=1, **controller):
    controllers = [
        pulse.Controller(
            drive_lines=[0, 1], readout_lines=[0, 1], feedback_latency_cycles=60, **controller
        ),
        pulse.Controller(
            drive_lines=[2, 3], readout_lines=[2, 3], feedback_latency_cycles=60, **controller
        ),
    ]
    link = Link(fixed_ns=10, feedback_ns=20, slots=slots, per_controller=per_controller)
    system = pulse.ControlSystem(
        controllers=controllers, links={"decoder": link}, reference_clock_ghz=0.25
    )
    return pulse.quantum_system(
        name="ladder:4",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(4)
        },
        control_system=system,
    )


def compiled_lines(kernel, policy, system=LANES):
    return pulse.compile(kernel, quantum_system=QS, control_system=system, schedule=policy)


def compiled_rounds(policy="asap", **system):
    qs = ladder(**system)
    return pulse.compile(rounds, quantum_system=qs, schedule=policy), (qs.qudits[0], qs.qudits[2])


def _peak(events, kind):
    edges = sorted(
        [(e.start, 1) for e in events if e.kind == kind]
        + [(e.end, -1) for e in events if e.kind == kind]
    )
    now = most = 0
    for _, step in edges:
        now += step
        most = max(most, now)
    return most


def counted(program):
    """The figures of *program* from every execution its schedule lists."""
    played = [e for e in program.schedule if e.kind in ("drive", "readout")]
    lines = max(e.line for e in played) + 1
    pulses, busy = [0] * lines, [0] * lines
    for e in played:
        pulses[e.line] += 1
        busy[e.line] += e.duration_cycles
    length = round(float(program.duration) * program.quantum_system.clock_ghz)
    return pulses, busy, _peak(played, "drive"), _peak(played, "readout"), length


def summarized(row):
    by_line = sorted(row["lines"], key=lambda entry: entry["line"])
    return (
        [entry["pulses"] for entry in by_line],
        [entry["busy_cycles"] for entry in by_line],
        row["lanes"]["drive"]["peak"],
        row["lanes"]["readout"]["peak"],
        row["duration_cycles"],
    )


# -- The shape ---------------------------------------------------------------


def test_a_summary_is_plain_data_by_resource():
    row = summary(compiled_lines(three_lines, "rcp").lower(*Q))
    assert list(row) == [
        "duration_cycles",
        "clock_ghz",
        "exact",
        "pulses",
        "min_feedback_cycles",
        "lanes",
        "lines",
        "detectors",
        "links",
        "loops",
        "exceeded",
        "violation_count",
    ]
    for resource in ("lines", "detectors", "links", "loops", "exceeded"):
        assert type(row[resource]) is tuple
        assert all(type(entry) is dict for entry in row[resource])
    assert row["lanes"] == {"drive": {"peak": 2, "most": 2}, "readout": {"peak": 0, "most": None}}
    assert row["duration_cycles"] == 240
    assert row["pulses"] == 4
    assert row["exact"] is True
    assert row["exceeded"] == ()
    assert row["violation_count"] == 0
    # Lists come back from JSON where tuples went in; nothing else changes.
    assert json.loads(json.dumps(row)) == json.loads(json.dumps(json.loads(json.dumps(row))))
    assert pickle.loads(pickle.dumps(row)) == row


def test_lines_are_listed_by_qudit_and_role_with_their_line_number():
    compiled, qudits = compiled_rounds()
    row = summary(compiled.lower(*qudits, 3))
    assert [(entry["qudit"], entry["role"]) for entry in row["lines"]] == [
        (0, "drive"),
        (0, "readout"),
        (2, "drive"),
        (2, "readout"),
    ]
    assert sorted(entry["line"] for entry in row["lines"]) == [0, 1, 2, 3]
    one = summary(compiled_lines(three_lines, "rcp").lower(*Q))
    other = summary(compiled_lines(three_lines_fetched_backwards, "rcp").lower(*Q))
    # The two spellings number their lines in another order, and nothing else.
    assert [entry["line"] for entry in one["lines"]] == [0, 1, 2]
    assert [entry["line"] for entry in other["lines"]] == [2, 1, 0]
    without = [
        [{k: v for k, v in e.items() if k != "line"} for e in r["lines"]] for r in (one, other)
    ]
    assert without[0] == without[1]
    assert {k for k in one if one[k] != other[k]} == {"lines"}


def test_two_schedules_compare_with_plain_python():
    # asap and alap with no lanes to keep to, as the scheduling guide has them.
    no_lanes = pulse.ControlSystem()
    rows = {
        s: summary(compiled_lines(three_lines, s, LANES if "rcp" in s else no_lanes).lower(*Q))
        for s in POLICIES
    }
    assert {s: row["duration_cycles"] for s, row in rows.items()} == {
        "asap": 160,
        "alap": 160,
        "rcp": 240,
        "alap_rcp": 240,
    }
    assert rows["rcp"] == rows["alap_rcp"]
    assert rows["asap"] != rows["rcp"]
    assert rows["asap"] == rows["alap"]
    assert rows["asap"]["lanes"]["drive"] == {"peak": 3, "most": None}
    differ = [
        {k: (x[k], y[k]) for k in x if x[k] != y[k]}
        for x, y in zip(rows["asap"]["lines"], rows["rcp"]["lines"], strict=True)
    ]
    assert differ == [
        {"idle_cycles": (80, 160)},
        {"idle_cycles": (80, 160)},
        {"idle_cycles": (0, 80)},
    ]


# -- The figures against a count over every execution -------------------------


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kernel", [three_lines, three_lines_fetched_backwards])
def test_the_figures_of_a_flat_program_equal_a_count_of_its_schedule(kernel, policy):
    program = compiled_lines(kernel, policy).lower(*Q)
    assert summarized(summary(program)) == counted(program)


@pytest.mark.pairwise
@pytest.mark.parametrize("trips", [1, 2, 7, 300])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("per_controller", [False, True])
def test_the_figures_of_a_rolled_loop_equal_a_count_of_every_round(per_controller, policy, trips):
    compiled, qudits = compiled_rounds(policy, per_controller=per_controller)
    program = compiled.lower(*qudits, trips)
    row = summary(program)
    assert summarized(row) == counted(program)
    # The links, against the calls the classical report lists one by one.
    calls = program.classical_report()
    by_link: dict = {}
    for call in calls:
        entry = by_link.setdefault((call.link_name, call.controller), [0, 0, None, []])
        entry[0] += 1
        entry[1] += call.submit_duration_cycles
        if call.slack_cycles is not None:
            entry[2] = call.slack_cycles if entry[2] is None else min(entry[2], call.slack_cycles)
        # A call holds its slot until its answer is due, taken then or later.
        entry[3].append((call.submit_cycles, max(call.due_cycles, call.submit_cycles + 1)))
    assert len(row["links"]) == len(by_link) == (2 if per_controller else 1)
    for link in row["links"]:
        count, sending, slack, spans = by_link[(link["link"], link["controller"])]
        edges = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans])
        now = most = 0
        for _, step in edges:
            now += step
            most = max(most, now)
        assert (link["calls"], link["busy_cycles"], link["min_slack_cycles"]) == (
            count,
            sending,
            slack,
        )
        assert (link["peak_slots"], link["slots"]) == (most, 1)
    if trips > 1:
        (loop,) = row["loops"]
        # A trip is one round, or the few rounds the schedule repeats as one.
        assert trips % loop["trips"] == 0
        assert loop["period_cycles"] * loop["trips"] == row["duration_cycles"]
        assert [busy * loop["trips"] for busy in loop["line_busy_cycles"]] == [
            entry["busy_cycles"] for entry in row["lines"]
        ]
    else:
        assert row["loops"] == ()


def test_a_summary_reads_what_the_other_reports_hold():
    compiled, qudits = compiled_rounds()
    program = compiled.lower(*qudits, 40)
    row = summary(program)
    assert row["duration_cycles"] == round(float(program.duration) * row["clock_ghz"])
    assert row["exact"] is program.timing.exact
    usage = program.controller_usage.links
    assert [
        (e["link"], e["controller"], e["calls"], e["peak_slots"], e["slots"]) for e in row["links"]
    ] == [(u.link, u.controller, u.calls_per_shot, u.peak_slots_used, u.slots) for u in usage]


@pulse.kernel(unroll_threshold=0)
def nested(a, b, outer: int, inner: int):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(outer):
        drive(da, square(16, 0.1))
        for _ in range(inner):
            drive(db, square(8, 0.1))
        sync(da, db)


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_loop_in_a_loop_is_an_entry_each_with_its_parent(policy):
    program = pulse.compile(nested, quantum_system=QS, schedule=policy).lower(Q[0], Q[1], 100, 10)
    row = summary(program)
    assert summarized(row) == counted(program)
    assert row["pulses"] == 1100
    outer, inner = row["loops"]
    assert (outer["trips"], outer["parent"], outer["period_cycles"]) == (100, None, 80)
    assert (inner["trips"], inner["parent"], inner["period_cycles"]) == (10, 0, 8)
    assert outer["line_busy_cycles"] == (16, 80)
    assert inner["line_busy_cycles"] == (0, 8)
    assert inner["line_period_cycles"] == (None, 8)
    # The inner loop's line fills its round and the outer one's; the other
    # line ends the outer round only where its pulse is placed late.
    assert inner["line_ends_round"] == (False, True)
    assert outer["line_ends_round"] == (policy == "alap", True)


@pulse.kernel(loop_exit="run_out")
def until_heralded(a, tries: int):
    d, r = get_drive_line(a), get_readout_line(a)
    for _ in range(tries):
        drive(d, square(16, 0.1))
        sync(d, r)
        herald = readout(r, square(100, 0.05))
        sync(d, r)
        if not herald:
            break


def test_a_loop_that_can_be_left_is_summarized_at_its_whole_budget():
    program = pulse.compile(until_heralded, quantum_system=QS).lower(Q[0], 5)
    row = summary(program)
    assert summarized(row) == counted(program)
    assert row["pulses"] == 10
    assert [loop["trips"] for loop in row["loops"]] == [5]
    assert row["exact"] is program.timing.exact


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


@pulse.kernel
def answer_wait(a, b):
    da, db, rb = get_drive_line(a), get_drive_line(b), get_readout_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    drive(db, square(40 * pulse.ns, 0.2))
    sync(da, db)
    drive(da, square(20 * pulse.ns, 0.2))


def test_timing_that_can_move_is_not_exact():
    system = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
    program = pulse.compile(answer_wait, quantum_system=QS, control_system=system).lower(Q[0], Q[1])
    row = summary(program)
    assert program.timing.exact is False
    assert row["exact"] is False
    # The figures are those of the schedule as placed, at the wait's lowest length.
    assert summarized(row) == counted(program)
    assert [(e["calls"], e["peak_slots"]) for e in row["links"]] == [(1, 1)]


@pulse.kernel
def two_pulses(a, amplitude: float, gap: float):
    d = get_drive_line(a)
    drive(d, square(16, amplitude))
    wait(d, gap)
    drive(d, square(16, amplitude))


def test_a_module_that_waits_for_its_float_values_is_not_exact():
    call = pulse.compile(two_pulses, quantum_system=QS).lower(Q[0], 0.1, 40.0)
    row = summary(call)
    assert (row["duration_cycles"], row["exact"]) == (72, True)
    without = summary(call.generic)
    assert without["exact"] is False
    assert without["pulses"] == 2


# -- A refused schedule -------------------------------------------------------


def test_a_schedule_within_its_limits_is_the_lowered_programs_summary():
    for policy in POLICIES:
        compiled = compiled_lines(three_lines, policy)
        assert summary(compiled, *Q) == summary(compiled.lower(*Q))
    compiled, qudits = compiled_rounds()
    assert summary(compiled, *qudits, 5) == summary(compiled.lower(*qudits, 5))
    assert summary(compiled, *qudits, n=5) == summary(compiled.lower(*qudits, 5))


def test_a_refused_schedule_is_summarized_and_lower_keeps_raising():
    compiled = compiled_lines(three_lines, "rcp", SMALL)
    with pytest.raises(ControllerLimitError) as refused:
        compiled.lower(*Q)
    row = summary(compiled, *Q)
    assert row["duration_cycles"] == 240
    assert row["exceeded"] == (
        {
            "where": "controllers[0]",
            "limit": "max_pulses",
            "line": None,
            "count": 1,
            "value": 4,
            "bound": 3,
            "unit": "pulses",
            "cycle": None,
        },
    )
    assert row["exceeded"] == refused.value.exceeded
    assert row["violation_count"] == len(refused.value.violations) == 1
    # The figures are those of the schedule the control system refused.
    fits = summary(compiled_lines(three_lines, "rcp").lower(*Q))
    assert {k for k in row if row[k] != fits[k]} == {
        "lines",
        "exceeded",
        "violation_count",
    }
    assert [e["controller"] for e in row["lines"]] == [0, 0, 0]
    # And lower() raises as before, after a summary too.
    with pytest.raises(ControllerLimitError):
        compiled.lower(*Q)


def test_a_schedule_refused_for_several_limits_lists_each():
    row = summary(compiled_lines(three_lines, "asap", SMALL), *Q)
    assert [(e["where"], e["limit"], e["value"], e["bound"]) for e in row["exceeded"]] == [
        ("controllers[0]", "max_pulses", 4, 3),
        ("control system", "max_concurrent_drives", 3, 2),
    ]
    assert row["exceeded"][1]["cycle"] == 0
    assert row["violation_count"] == 2
    by_policy = {s: summary(compiled_lines(three_lines, s, SMALL), *Q) for s in POLICIES}
    assert {s: r["violation_count"] for s, r in by_policy.items()} == {
        "asap": 2,
        "alap": 2,
        "rcp": 1,
        "alap_rcp": 1,
    }


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_program_placed_past_the_lanes_without_a_controller_is_summarized_as_placed_by_them(
    policy,
):
    program = compiled_lines(three_lines, policy).lower(*Q)
    assert program.options.schedule == {"asap": "rcp", "alap": "alap_rcp"}[policy]
    row = summary(program)
    assert row["lanes"]["drive"] == {"peak": 2, "most": 2}
    assert row["exceeded"] == () and row["violation_count"] == 0
    assert row == summary(compiled_lines(three_lines, program.options.schedule).lower(*Q))


def test_lanes_past_which_a_schedule_is_refused_without_a_controller_are_in_its_summary(
    monkeypatch,
):
    from cudaq_pulse import compiler

    monkeypatch.setattr(compiler, "_PLACED_BY_LIMITS", {})
    # Lanes of LANES, with a cache key of their own: no program placed by them is reused.
    lanes = pulse.ControlSystem(max_concurrent_drives=2, max_concurrent_readouts=4)
    compiled = compiled_lines(three_lines, "asap", lanes)
    error = _refused(compiled, *Q)
    row = summary(compiled, *Q)
    assert row["lanes"]["drive"] == {"peak": 3, "most": 2}
    assert [(e["limit"], e["value"], e["bound"], e["unit"]) for e in row["exceeded"]] == [
        ("max_concurrent_drives", 3, 2, "drives")
    ]
    assert row["exceeded"] == error.exceeded
    assert row["violation_count"] == 1
    assert summary(compiled_lines(three_lines, "rcp", lanes).lower(*Q))["violation_count"] == 0


def test_the_violations_of_a_rolled_loop_are_entries_however_many_rounds():
    compiled, qudits = compiled_rounds(min_pulse_cycles=32, max_amplitude=0.04)
    row = summary(compiled, *qudits, 1000)
    # violation_count counts violations; an entry stands for those of one
    # limit, place and line, as many as its count.
    assert row["violation_count"] == 6000
    assert sum(entry["count"] for entry in row["exceeded"]) == 6000
    # The readouts of both qudits are past the amplitude, and so is the
    # conditional drive: five lines and limits.
    assert [(e["where"], e["limit"], e["line"], e["count"]) for e in row["exceeded"]] == [
        ("controllers[0]", "max_amplitude", 0, 1000),
        ("controllers[0]", "min_pulse_cycles", 1, 1000),
        ("controllers[1]", "max_amplitude", 2, 1000),
        ("controllers[1]", "max_amplitude", 3, 1000),
        ("controllers[1]", "min_pulse_cycles", 3, 2000),
    ]
    for entry in row["exceeded"]:
        assert tuple(entry) == ENTRY
    counts: dict = {}
    for e in row["exceeded"]:
        counts[(e["where"], e["limit"])] = counts.get((e["where"], e["limit"]), 0) + e["count"]
    assert counts == {
        ("controllers[0]", "max_amplitude"): 1000,
        ("controllers[0]", "min_pulse_cycles"): 1000,
        ("controllers[1]", "max_amplitude"): 2000,
        ("controllers[1]", "min_pulse_cycles"): 2000,
    }
    short = [e for e in row["exceeded"] if e["limit"] == "min_pulse_cycles"]
    assert {(e["value"], e["bound"], e["unit"]) for e in short} == {(16, 32, "cycles")}
    # The same entries for fewer rounds, but for their counts.
    few = summary(compiled, *qudits, 3)
    assert [{**e, "count": None} for e in few["exceeded"]] == [
        {**e, "count": None} for e in row["exceeded"]
    ]
    assert [e["count"] * 1000 for e in few["exceeded"]] == [e["count"] * 3 for e in row["exceeded"]]


def _every(error):
    """The entries of *error* made from each of its violations, built one by one."""
    from cudaq_pulse._limits import exceeded
    from cudaq_pulse._loops import Violations, _each

    violations = error.violations
    assert isinstance(violations, Violations)
    return exceeded(list(_each(violations._parts, 0)))


@pytest.mark.parametrize("trips", [1700, 20_000])
def test_the_entries_of_violations_built_when_read_are_those_of_each(trips):
    # Past 10,000 violations a rolled loop's are built when read; its entries
    # come from its body, and equal those of every violation built.
    compiled, qudits = compiled_rounds(min_pulse_cycles=32, max_amplitude=0.04)
    error = _refused(compiled, *qudits, trips)
    assert len(error.violations) == 6 * trips
    assert error.exceeded == _every(error)
    assert sum(e["count"] for e in error.exceeded) == len(error.violations)
    assert all(type(text) is str for text in error.violations[:20])
    assert type(next(iter(error.violations))) is str


# -- Violations are plain texts, and entries beside them ---------------------


def _refused(compiled, *args):
    with pytest.raises(ControllerLimitError) as refused:
        compiled.lower(*args)
    return refused.value


@pulse.kernel
def one_line(a, amplitude: float, length: int, gap: int):
    d = get_drive_line(a)
    drive(d, square(length, amplitude))
    wait(d, gap)
    drive(d, square(length, amplitude))


@pulse.kernel
def fed_back(a):
    r, d = get_readout_line(a), get_drive_line(a)
    m = readout(r, square(100, 0.05))
    if m:
        drive(d, square(16, 0.1))


def _one_line(controller, amplitude=0.1, length=16, gap=0):
    system = pulse.ControlSystem(controllers=[controller])
    compiled = pulse.compile(one_line, quantum_system=QS, control_system=system)
    return _refused(compiled, Q[0], amplitude, length, gap)


@pytest.mark.parametrize(
    ("controller", "expected"),
    [
        (dict(max_pulses=1), ("max_pulses", None, 1, 2, 1, "pulses", None)),
        (dict(max_amplitude=0.05), ("max_amplitude", 0, 2, 0.1, 0.05, "amplitude", 0)),
        (dict(min_pulse_cycles=32), ("min_pulse_cycles", 0, 2, 16, 32, "cycles", 0)),
        (dict(max_pulse_cycles=8), ("max_pulse_cycles", 0, 2, 16, 8, "cycles", 0)),
        (
            dict(instruction_cycles=4, min_idle_cycles=40),
            ("min_idle_cycles", 0, 1, 16, 44, "cycles", 16),
        ),
        (
            dict(waveform_memory_samples=10),
            ("waveform_memory_samples", 0, 1, 16, 10, "samples", None),
        ),
        (
            dict(waveform_memory_samples=10, waveform_memory="shared"),
            ("waveform_memory_samples", None, 1, 16, 10, "samples", None),
        ),
    ],
)
def test_a_violated_limit_of_a_controller_is_an_entry(controller, expected):
    error = _one_line(pulse.Controller(**controller))
    assert all(type(text) is str for text in error.violations)
    (entry,) = error.exceeded
    assert type(entry) is dict
    assert entry["where"] == "controllers[0]"
    assert tuple(entry[k] for k in ENTRY[1:]) == expected
    assert entry["count"] == len(error.violations)
    # The numbers of an entry are the numbers of its texts.
    for key in ("value", "bound"):
        assert all(f"{entry[key]:g}" in text for text in error.violations), (key, entry)
    again = pickle.loads(pickle.dumps(error))
    assert again.violations == error.violations
    assert again.exceeded == error.exceeded


def test_a_call_refused_for_its_values_is_summarized(monkeypatch):
    # The amplitude is a value of the call: checked when lower() binds it.
    # full: lower() would leave bind's lines, which this test reads, out.
    monkeypatch.setenv("CUDAQ_PULSE_TRACEBACK", "full")
    system = pulse.ControlSystem(controllers=[pulse.Controller(max_amplitude=0.05)])
    compiled = pulse.compile(one_line, quantum_system=QS, control_system=system)
    error = _refused(compiled, Q[0], 0.1, 16, 0)
    trace = error.__traceback__
    while trace.tb_next is not None:
        trace = trace.tb_next
    assert "view" in trace.tb_frame.f_locals
    row = summary(compiled, Q[0], 0.1, 16, 0)
    assert row["exceeded"] == error.exceeded
    assert [e["limit"] for e in row["exceeded"]] == ["max_amplitude"]
    assert row["violation_count"] == len(error.violations) == 2


def test_a_feedback_latency_violation_is_an_entry():
    from cudaq_pulse._limits import exceeded
    from cudaq_pulse.controller import _compile_check

    program = pulse.compile(fed_back, quantum_system=QS, schedule="asap").lower(Q[0])
    limits = pulse.Controller(feedback_latency_cycles=60)
    (text,) = check(program, limits)
    assert type(text) is str
    (entry,) = exceeded(_compile_check(program, limits)[0])
    assert (entry["limit"], entry["value"], entry["bound"], entry["unit"], entry["cycle"]) == (
        "feedback_latency_cycles",
        0,
        60,
        "cycles",
        100,
    )


def test_check_gives_plain_texts():
    program = compiled_lines(three_lines, "asap").lower(*Q)
    found = check(program, pulse.Controller(max_pulses=2, min_pulse_cycles=100))
    assert len(found) == 5
    assert all(type(text) is str for text in found)
    # The lanes of a control system whose controller is checked.
    error = _refused(compiled_lines(three_lines, "asap", SMALL), *Q)
    assert all(type(text) is str for text in error.violations)
    assert [e["limit"] for e in error.exceeded] == ["max_pulses", "max_concurrent_drives"]


def test_an_error_made_by_hand_counts_its_texts_in_one_entry():
    error = ControllerLimitError(["a limit"])
    assert error.exceeded == (
        {
            "where": None,
            "limit": None,
            "line": None,
            "count": 1,
            "value": None,
            "bound": None,
            "unit": None,
            "cycle": None,
        },
    )
    assert error.violations == ("a limit",)


def test_an_error_is_made_and_pickled_as_before_and_reads_its_entries_when_asked():
    import inspect

    assert list(inspect.signature(ControllerLimitError).parameters) == [
        "violations",
        "system",
        "usage",
    ]
    for error in (
        _refused(compiled_lines(three_lines, "asap", SMALL), *Q),
        _refused(_long_rolled(), Q[0], Q[1], 12_000),
    ):
        # Nothing is kept for the entries until they are first read.
        assert "_exceeded" not in vars(error)
        again = pickle.loads(pickle.dumps(error))
        assert "_exceeded" not in vars(again)
        assert again.exceeded == error.exceeded
        assert error.exceeded is error.exceeded
        # Pickled after a read, an error keeps them.
        assert pickle.loads(pickle.dumps(error)).exceeded == error.exceeded
        assert len(again.violations) == len(error.violations)


def _long_rolled():
    system = pulse.ControlSystem(controllers=[pulse.Controller(min_pulse_cycles=32)])
    return pulse.compile(ROLLED, quantum_system=QS, control_system=system, schedule="asap")


def test_a_refused_lower_runs_no_code_for_entries():
    compiled = compiled_lines(three_lines, "asap", SMALL)
    _refused(compiled, *Q)
    mon = sys.monitoring
    tool = next(t for t in range(6) if mon.get_tool(t) is None)
    mon.use_tool_id(tool, "entries")
    started: set = set()
    mon.register_callback(
        tool,
        mon.events.PY_START,
        lambda code, offset: started.add((code.co_filename, code.co_name)),
    )
    mon.set_events(tool, mon.events.PY_START)
    try:
        error = _refused(compiled, *Q)
    finally:
        mon.set_events(tool, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)
    assert started
    ran = {Path(file).name for file, _ in started}
    assert not ran & {"_limits.py", "summary.py"}, ran
    assert ("exceeded", "exceeded") not in {(name, name) for _, name in started}
    assert "_exceeded" not in vars(error)


# Texts as the checks word them, and the entry each makes.
FORMS = [
    (
        "line 0: drive at 5 starts 5 cycles after the drive at 0; the controller needs "
        "exactly 4 or at least 8",
        ("controllers[0]", "min_idle_cycles", 0, 5, 8, "cycles", 5),
    ),
    (
        "controllers[0] (toy.sequencer): line 0: 3 tone frequencies; the controller holds 2 "
        "per line",
        ("controllers[0] (toy.sequencer)", "max_frequencies_per_line", 0, 3, 2, "tones", None),
    ),
    (
        "the readout line of qudits 0..2 (controllers[1].readout_lines[0]): 3 tone frequencies; "
        "the controller holds 2 per line",
        ("controllers[1]", "max_frequencies_per_line", None, 3, 2, "tones", None),
    ),
    (
        "controllers[0]: line 0 (drive of qudit 0): the drive at 0 lasts 8 cycles; the controller "
        "plays none shorter than 16 (Controller.min_pulse_cycles)",
        ("controllers[0]", "min_pulse_cycles", 0, 8, 16, "cycles", 0),
    ),
    (
        "line 1 (readout of qudit 0): the readout at 24 lasts 100 cycles; the controller plays "
        "none longer than 64 (Controller.max_pulse_cycles)",
        ("controllers[0]", "max_pulse_cycles", 1, 100, 64, "cycles", 24),
    ),
    (
        "line 0: its waveforms take 80 samples; the controller's waveform memory holds 60",
        ("controllers[0]", "waveform_memory_samples", 0, 80, 60, "samples", None),
    ),
    (
        "its waveforms take 36 samples; the controller's shared waveform memory holds 10",
        ("controllers[0]", "waveform_memory_samples", None, 36, 10, "samples", None),
    ),
    (
        "controllers[1]: detector 0: the readout of qudit 3 at 36 starts before the detector is "
        "free at 80 (the readout of qudit 2 at 22)",
        ("controllers[1]", "detector_recovery_cycles", None, 36, 80, "cycles", 36),
    ),
    (
        "line 2: the drive at 100 depends on the readout ending at 100; the controller needs 60 "
        "cycles of feedback latency (start at 160 or later; schedule with rcp and "
        "readout_latency_cycles >= feedback_latency_cycles)",
        ("controllers[0]", "feedback_latency_cycles", 2, 0, 60, "cycles", 100),
    ),
    (
        "the wait for check_bit__1 at 701 has a timeout; the controller cannot stop waiting for "
        "an answer, so take it with result() (no timeout)",
        ("controllers[0]", "supports_timeouts", None, None, None, "", 701),
    ),
    (
        "controllers[0]: update bus 0 (drive line of qudit 0 and readout line of qudit 0): the "
        "readout on line 1 at 16 updates its tone 0 cycles after the drive on line 0 at 16; the "
        "bus carries one update per 8 cycles (Controller.update_buses)",
        ("controllers[0]", "update_buses", 1, 0, 8, "cycles", 16),
    ),
    (
        "controllers[1] (box.b): line 2: the drive at 300 plays while the call to decode sent at "
        "100 is out, until its answer is due at 400; the controller blocks on calls "
        "(Controller.blocks_on_calls)",
        ("controllers[1] (box.b)", "blocks_on_calls", 2, 300, 400, "cycles", 300),
    ),
    (
        "line 0 (drive of qudit 0): the drive at 0 peaks at amplitude 0.9; the controller plays "
        "at most 0.5 (Controller.max_amplitude)",
        ("controllers[0]", "max_amplitude", 0, 0.9, 0.5, "amplitude", 0),
    ),
    (
        "line 0 (drive of qudit -1): the drive at 0 peaks at amplitude 2; the controller plays "
        "at most 1 (Controller.max_amplitude)",
        ("controllers[0]", "max_amplitude", 0, 2.0, 1.0, "amplitude", 0),
    ),
    (
        "controllers[0] (box.a): 60 drives and readouts; the controller plays at most 4. It does "
        "not support 'loop', so rolled loops are unrolled for it: the loop of 30 iterations from "
        "cycle 0 plays 58 more",
        ("controllers[0] (box.a)", "max_pulses", None, 60, 4, "pulses", None),
    ),
    (
        "2 drives and readouts, a rolled loop's body counted once; the controller holds at most 1",
        ("controllers[0]", "max_pulses", None, 2, 1, "pulses", None),
    ),
    (
        "line 0: the drive at 16 plays samples made for 2 GHz, and the controller's lines play "
        "1 GHz",
        ("controllers[0]", "sample_rate_ghz", 0, 2, 1, "GHz", 16),
    ),
    (
        "controllers[1]: the drive on line 3 at 200 waits for the readout of controllers[0] "
        "ending at 150, whose outcome reaches it 60 cycles later, at 210 (40 of feedback and peer "
        "latency, and 20 of the two controllers' start uncertainty); start it at 210 or later: "
        "schedule with rcp, which waits for it, or wait 10 cycles before it on its line",
        ("controllers[1]", "feedback_latency_cycles", 3, 50, 60, "cycles", 200),
    ),
    (
        "controllers[1]: the sync at 0 lines up the drive on line 1 with the pulses of "
        "controllers[0], but they land within 2 of its cycles of where they are meant to (2 of "
        "clock_skew_cycles), more than its alignment_tolerance_cycles of 1; raise its "
        "alignment_tolerance_cycles to 2",
        ("controllers[1]", "alignment_tolerance_cycles", None, 2, 1, "cycles", 0),
    ),
    (
        "line 2 (the drive line of qudit 4) is on no controller; add 4 to the drive_lines of one "
        "of the control system's controllers",
        ("control system", "drive_lines", 2, None, None, "", None),
    ),
    (
        "controllers[0]: the drive on line 2 (qudit 1) at cycle 116 needs 'branch', which the "
        "controller does not support; run that part of the program on a controller that supports "
        "it, or write it without 'branch'",
        ("controllers[0]", "supports", 2, None, None, "", 116),
    ),
    (
        "controllers[0]: the submit of flip at cycle 100 needs 'call', which the controller does "
        "not support; run that part of the program on a controller that supports it, or write it "
        "without 'call'",
        ("controllers[0]", "supports", None, None, None, "", 100),
    ),
    (
        "the submit of decode over link 'gpu', which has one instance per controller, is on "
        "controllers[0], controllers[1] (box.b); a call over it runs on one controller's "
        "instance: send its measurements and use its answer on one controller, or make the link "
        "shared (drop per_controller)",
        ("link 'gpu'", "per_controller", None, 2, 1, "controllers", None),
    ),
    (
        "the answer of flip__1 over link 'feedback' answers controllers[1] (box.b), which the link "
        "does not reach; add it to the link's controllers, or play those lines on one of [0]",
        ("link 'feedback'", "controllers", None, None, None, "", None),
    ),
    (
        "line 0 is the drive line of run-time qudit 0, bound to qudit 0, which the broadcast "
        "drive line of qudits 0..2 reaches: a run-time qudit's line is that qudit's alone",
        ("control system", "broadcast", 0, None, None, "", None),
    ),
    (
        "line d0, on controllers[1] at 2 GHz: the drive that is event 3 has a length, computed "
        "at run time, of 2.5, 3.5 cycles for some outcomes, which isn't a whole number of the "
        "line's timesteps of 2 cycles",
        ("controllers[1]", "clock_ghz", None, 2.5, 2, "cycles", None),
    ),
    (
        "line d0, on the awg at 2 GHz: the drive that is event 3 plays a 'gaussian' waveform "
        "whose operand sigma is computed at run time, and the export can't tell whether that "
        "operand is a time",
        ("controllers[0]", "clock_ghz", None, None, None, "", None),
    ),
    (
        "line d-1 moves in timesteps of 8 cycles; 100 cycles isn't a whole number of timesteps "
        "(the wait at cycle 16; pulse.round_duration(line, 100) gives 104, or 96 rounding down)",
        (None, "clock_ghz", None, 100, 8, "cycles", 16),
    ),
    (
        "line d0 moves in timesteps of 4 cycles; the drive starts at cycle 6, which isn't a whole "
        "number of timesteps (the nearest starts are 4 and 8)",
        (None, "clock_ghz", None, 6, 4, "cycles", 6),
    ),
    (
        "3 drives play at once from cycle 0, and up to 4; the control system plays at most 2 "
        '(max_concurrent_drives): compile with schedule="rcp" or "alap_rcp", which keep to it',
        ("control system", "max_concurrent_drives", None, 4, 2, "drives", 0),
    ),
    (
        "2 drives play at once at cycle 9800 (rolled loops of different periods, too many copies "
        "to count one by one for the first such cycle); the control system plays at most 1 "
        '(max_concurrent_drives): compile with schedule="rcp" or "alap_rcp", which keep to it',
        ("control system", "max_concurrent_drives", None, 2, 1, "drives", 9800),
    ),
    (
        "2 readouts can play at once from cycle 600: what follows the wait on d0 that ends at "
        "cycle 117 (up to 3984 cycles later) starts later in a run than it is placed; the control "
        "system plays at most 1 (max_concurrent_readouts): sync the lines after the wait",
        ("control system", "max_concurrent_readouts", None, 2, 1, "readouts", 600),
    ),
    (
        "the readout line of qudits 9..12 (controllers[0].readout_lines[0]) plays 3 tones at once "
        "from cycle 0 (the readouts of qudits 9, 10, 11), and does so 1 more time; it plays at "
        "most 2 (max_concurrent_tones): play some after the others end",
        ("controllers[0]", "max_concurrent_tones", None, 3, 2, "tones", 0),
    ),
    (
        "_remote__1 is not fixed-cost, which processors[0] of controllers[0] runs only: _remote "
        "line 364: a while loop (its trip count is not fixed)",
        ("_remote__1", "fixed_cost_only", None, None, None, "", None),
    ),
    (
        "flip uses float (2), which processors[0] of controllers[0] does not support",
        ("flip", "unsupported", None, None, None, "", None),
    ),
]


@pytest.mark.parametrize(("text", "expected"), FORMS)
def test_each_form_of_violation_reads_as_its_entry(text, expected):
    from cudaq_pulse._limits import exceeded

    (entry,) = exceeded([text])
    keys = ("where", "limit", "line", "value", "bound", "unit", "cycle")
    assert tuple(entry[k] for k in keys) == expected
    assert entry["count"] == 1
    assert type(entry["value"]) is type(expected[3])


def test_texts_no_check_words_are_one_entry_that_counts_them():
    from cudaq_pulse._limits import exceeded

    unread = dict.fromkeys(ENTRY)
    unread.update(count=3)
    assert exceeded(["a limit", "controllers[0]: too much", ""]) == (unread,)
    texts = [text for text, _ in FORMS] + ["a limit", "controllers[1] (A (B)): too much"]
    entries = exceeded(texts)
    assert sum(entry["count"] for entry in entries) == len(texts)
    assert entries[-1] == {**unread, "count": 2}


# Models a controller can have; each can hold what a label is read by.
MODELS = [
    "A (B)",
    "a): b",
    "x): line 0: y",
    "rack:7",
    "[2]",
    "1e5",
    "controllers[3]",
    "controllers[3].x",
    "controllers[1]: line 0",
    "'q\"",
    "\u03a9box",
    "\u7bb1",
    ")",
    "(",
    "): ",
    "a\nb",
]


def _unlabeled(text):
    """*text* without the label of a controller it starts with, if any."""
    for start in ("controllers[0]: ", "controllers[1]: "):
        if text.startswith(start):
            return text[len(start) :]
    for model in ("toy.sequencer", "box.a", "box.b"):
        for index in (0, 1):
            start = f"controllers[{index}] ({model}): "
            if text.startswith(start):
                return text[len(start) :]
    return text


@pytest.mark.parametrize("model", MODELS)
def test_a_controllers_label_reads_whatever_its_model_holds(model):
    from cudaq_pulse._limits import exceeded

    label = f"controllers[1] ({model})"
    for text, expected in FORMS:
        bare = _unlabeled(text)
        (entry,) = exceeded([f"{label}: {bare}"])
        (alone,) = exceeded([bare])
        # The label is the controller the text is of: of a controller's own
        # limit, a clock's off its grid, a shared line's when it names none.
        owned = alone["where"] is None or (
            alone["where"] == "controllers[0]" and "(controllers[0]." not in bare
        )
        want = label if owned else alone["where"]
        got = tuple(entry[k] for k in ENTRY)
        assert got == (want, *(alone[k] for k in ENTRY[1:])), (text, got)
        assert entry["limit"] == expected[1]


@pytest.mark.parametrize("model", MODELS)
def test_a_clock_named_on_a_controller_with_a_model_is_that_controllers(model):
    from cudaq_pulse._limits import exceeded

    text = (
        f"line d3, on controllers[1] ({model}) at 0.5 GHz: the drive that is event 5 has a "
        "length, computed at run time, of 2, 3 cycles for some outcomes, which isn't a whole "
        "number of the line's timesteps of 4 cycles"
    )
    (entry,) = exceeded([text])
    assert (entry["where"], entry["limit"], entry["value"], entry["bound"]) == (
        f"controllers[1] ({model})",
        "clock_ghz",
        2,
        4,
    )


@pytest.mark.parametrize("model", MODELS)
def test_a_shared_line_names_its_controller_with_its_model(model):
    from cudaq_pulse._limits import exceeded

    line = f"the readout line of qudits 0..2 (controllers[1] ({model}).readout_lines[0])"
    texts = [
        f"{line}: 3 tone frequencies; the controller holds 2 per line",
        f"{line}: its waveforms take 80 samples; the controller's waveform memory holds 60 per "
        "line",
        f"{line} plays 3 tones at once from cycle 0 (the readouts of qudits 0, 1, 2); it plays at "
        "most 2 (max_concurrent_tones): play some after the others end",
    ]
    for text in texts:
        (entry,) = exceeded([text])
        assert entry["where"] == f"controllers[1] ({model})", text
        assert entry["value"] == (80 if "waveforms" in text else 3)


@pulse.kernel
def shared_and_own(a, b, c, d):
    rc, rd, dc = get_readout_line(c), get_readout_line(d), get_drive_line(c)
    sync(rc, rd, dc)
    readout(rc, square(200, 0.05))
    readout(rd, square(200, 0.05))
    drive(dc, square(16, 0.1))


@pytest.mark.parametrize(
    "models", [(None, None), ("A", "B"), ("A", "B (c)"), ("A", "a): b\nc"), ("A", "")]
)
def test_a_shared_lines_entry_names_its_controller_as_its_own_lines_do(models):
    from cudaq_pulse.controller import ReadoutLine

    shared = ReadoutLine([2, 3], max_concurrent_tones=2)
    controllers = [
        pulse.Controller(model=models[0], drive_lines=[0, 1], readout_lines=[0, 1]),
        pulse.Controller(
            model=models[1],
            drive_lines=[2, 3],
            readout_lines=[shared],
            max_frequencies_per_line=1,
            max_amplitude=0.05,
        ),
    ]
    qs = pulse.quantum_system(
        name="ladder:4",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(4)
        },
        control_system=pulse.ControlSystem(controllers=controllers),
    )
    compiled = pulse.compile(shared_and_own, quantum_system=qs)
    with pytest.raises(ControllerLimitError) as caught:
        compiled.lower(*qs.qudits)
    # A model of "" is no model, as in the controller's own label.
    label = f"controllers[1] ({models[1]})" if models[1] else "controllers[1]"
    start = f"the readout line of qudits 2..3 ({label}.readout_lines[0]): 2 tone frequencies"
    assert any(text.startswith(start) for text in caught.value.violations)
    entries = caught.value.exceeded
    assert {(e["where"], e["limit"]) for e in entries} == {
        (label, "max_frequencies_per_line"),
        (label, "max_amplitude"),
    }
    assert sum(e["count"] for e in entries) == len(caught.value.violations)


def test_a_shared_line_of_the_one_controller_is_named_by_its_place_only():
    from cudaq_pulse.controller import ReadoutLine

    shared = ReadoutLine([2, 3], max_concurrent_tones=2)
    controller = pulse.Controller(
        model="B",
        drive_lines=[0, 1, 2, 3],
        readout_lines=[0, 1, shared],
        max_frequencies_per_line=1,
        max_amplitude=0.05,
    )
    qs = pulse.quantum_system(
        name="ladder:4",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(4)
        },
        control_system=pulse.ControlSystem(controllers=[controller]),
    )
    compiled = pulse.compile(shared_and_own, quantum_system=qs)
    with pytest.raises(ControllerLimitError) as caught:
        compiled.lower(*qs.qudits)
    # Its own lines' violations name no controller either.
    start = "the readout line of qudits 2..3 (controllers[0].readout_lines[2]): 2 tone frequencies"
    assert any(text.startswith(start) for text in caught.value.violations)
    assert {e["where"] for e in caught.value.exceeded} == {"controllers[0]"}


def test_every_entry_of_the_one_controller_with_a_model_has_one_where():
    from cudaq_pulse.controller import ReadoutLine

    controller = pulse.Controller(
        model="M",
        drive_lines=[0, 1, 2, 3],
        readout_lines=[0, 1, ReadoutLine([2, 3], max_concurrent_tones=2)],
        max_frequencies_per_line=1,
        min_pulse_cycles=50,
        supports=[c for c in pulse.Capability if c != "sync"],
    )
    qs = pulse.quantum_system(
        name="ladder:4",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(4)
        },
        control_system=pulse.ControlSystem(controllers=[controller]),
    )
    compiled = pulse.compile(shared_and_own, quantum_system=qs)
    with pytest.raises(ControllerLimitError) as caught:
        compiled.lower(*qs.qudits)
    texts = caught.value.violations
    # Named as the shared line's and the own lines' texts name it: without the model.
    assert any(t.startswith("controllers[0]: ") and "needs 'sync'" in t for t in texts), texts
    wheres = {(e["limit"], e["where"]) for e in caught.value.exceeded}
    assert wheres == {
        ("supports", "controllers[0]"),
        ("max_frequencies_per_line", "controllers[0]"),
        ("min_pulse_cycles", "controllers[0]"),
    }


@pulse.kernel
def four_drives(a, b, c, d):
    for line in [get_drive_line(q) for q in (a, b, c, d)]:
        drive(line, square(16, 0.1))


def two_controllers(models, qudits=4, clock_ghz=None, **limits):
    """Two controllers of the given *models*, lines 0, 1 and 2, 3."""
    controllers = [
        pulse.Controller(model=model, drive_lines=lines, readout_lines=lines, **limits, **clocks)
        for model, lines, clocks in zip(
            models,
            ([0, 1], [2, 3]),
            [{}, {}] if clock_ghz is None else [{"clock_ghz": c} for c in clock_ghz],
            strict=True,
        )
    ]
    system = pulse.ControlSystem(controllers=controllers)
    return pulse.quantum_system(
        name=f"ladder:{qudits}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(qudits)
        },
        control_system=system,
        **({} if clock_ghz is None else {"clock_ghz": 2.0}),
    )


@pytest.mark.parametrize(
    "models",
    [(None, None), ("A (B)", "X (Y)"), ("rack:7", "a): b"), *((m, m) for m in MODELS[4:])],
)
def test_every_violation_of_a_controller_with_any_model_is_in_its_entries(models):
    qs = two_controllers(models, min_pulse_cycles=32, max_amplitude=0.05)
    compiled = pulse.compile(four_drives, quantum_system=qs, schedule="asap")
    with pytest.raises(ControllerLimitError) as caught:
        compiled.lower(*qs.qudits)
    labels = [
        f"controllers[{i}]" if model is None else f"controllers[{i}] ({model})"
        for i, model in enumerate(models)
    ]
    entries = caught.value.exceeded
    assert len(caught.value.violations) == 8
    assert sum(entry["count"] for entry in entries) == 8
    assert sorted((e["where"], e["limit"], e["line"]) for e in entries) == sorted(
        (labels[line // 2], limit, line)
        for line in range(4)
        for limit in ("max_amplitude", "min_pulse_cycles")
    )
    row = summary(compiled, *qs.qudits)
    assert row["violation_count"] == sum(entry["count"] for entry in row["exceeded"]) == 8


@pulse.kernel
def off_grid(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(5, 0.1))
    drive(db, square(6, 0.1))
    wait(db, 3)
    drive(db, square(6, 0.1))


@pytest.mark.parametrize("models", [(None, None), ("A", "B (c)")])
def test_a_clock_entry_whose_text_names_no_controller_has_no_where_and_keeps_its_line(models):
    # Clocks of 1 and 0.5 GHz in a program at 2 GHz: steps of 2 and 4 cycles.
    qs = two_controllers(models, clock_ghz=(1.0, 0.5), alignment_tolerance_cycles=1)
    compiled = pulse.compile(off_grid, quantum_system=qs, schedule="asap", passes=[])
    for pair in ((2, 3), (0, 2)):
        with pytest.raises(ControllerLimitError) as caught:
            compiled.lower(*(qs.qudits[i] for i in pair))
        error = caught.value
        texts = [t for t in error.violations if " moves in timesteps of " in t]
        names = {t.split()[1] for t in texts}
        clocks = [e for e in error.exceeded if e["limit"] == "clock_ghz"]
        assert {e["where"] for e in clocks} == {None}
        # One entry per line the texts name: lines of two controllers never merge.
        assert len(clocks) == len(names) == 2, error.violations
        assert sum(e["count"] for e in clocks) == len(texts)
        assert sum(e["count"] for e in error.exceeded) == len(error.violations)


@pulse.kernel
def three_then_four(a, b, c, d):
    lines = [get_drive_line(q) for q in (a, b, c, d)]
    for line in lines[:3]:
        drive(line, line.get_calibration(pulse.gates.X))
    sync(*lines)
    for line in lines:
        drive(line, line.get_calibration(pulse.gates.X))


def test_a_lane_entry_has_the_most_at_once_not_the_first_count(monkeypatch):
    from cudaq_pulse import compiler

    monkeypatch.setattr(compiler, "_PLACED_BY_LIMITS", {})
    compiled = compiled_lines(three_then_four, "asap")
    row = summary(compiled, *Q, QS.qudit("D4"))
    (entry,) = row["exceeded"]
    assert (entry["value"], entry["bound"], entry["cycle"], entry["count"]) == (4, 2, 0, 1)
    assert row["lanes"]["drive"] == {"peak": 4, "most": 2}


@pulse.kernel
def early_and_late_use(a, b):
    ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
    m = readout(ra, square(100, 0.05))
    soon = decide.submit([m])
    late = decide.submit([m])
    drive(da, square(16, soon.result()))
    sync(da, db)
    drive(db, square(400, 0.1))
    drive(db, square(16, late.result()))


def test_a_links_least_slack_is_the_least_of_its_calls():
    system = pulse.ControlSystem(links={"decoder": Link(fixed_ns=10, feedback_ns=20, slots=2)})
    compiled = pulse.compile(
        early_and_late_use, quantum_system=QS, control_system=system, schedule="asap"
    )
    program = compiled.lower(Q[0], Q[1])
    slacks = [call.slack_cycles for call in program.classical_report()]
    # The first call's answer is used as it comes; the second's after a long pulse.
    assert len(slacks) == 2
    assert slacks[0] < slacks[1]
    (link,) = summary(program)["links"]
    assert link["min_slack_cycles"] == min(slacks)
    assert (link["calls"], link["slots"]) == (2, 2)


def _round(a, b, n: int):
    ra, da = get_readout_line(a), get_drive_line(a)
    rb, db = get_readout_line(b), get_drive_line(b)
    for _ in range(n):
        readout(ra, square(100, 0.05))
        mb = readout(rb, square(100, 0.05))
        drive(da, square(16, 0.1))
        if mb:
            drive(db, square(16, 0.2))
        sync(ra, da, rb, db)


ROLLED = pulse.kernel(unroll_threshold=0)(_round)
WRITTEN_OUT = pulse.kernel(unroll_threshold=100_000)(_round)
_SHARED_DETECTOR = dict(detectors={Q[0].index: 0, Q[1].index: 0}, detector_recovery_cycles=30)


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(
    keep=[
        "limits3-min_idle_cycles-1000",
        "limits0-min_pulse_cycles-1000",
        "limits4-detector_recovery_cycles-1000",
    ]
)
@pytest.mark.parametrize("trips", [2, 40, 1000])
@pytest.mark.parametrize(
    ("limits", "limit"),
    [
        (dict(min_pulse_cycles=32), "min_pulse_cycles"),
        (dict(max_pulse_cycles=50), "max_pulse_cycles"),
        (dict(max_amplitude=0.07), "max_amplitude"),
        (dict(instruction_cycles=4, min_idle_cycles=200), "min_idle_cycles"),
        (_SHARED_DETECTOR, "detector_recovery_cycles"),
    ],
)
def test_the_entries_of_a_rolled_loop_are_those_of_its_rounds_written_out(limits, limit, trips):
    system = pulse.ControlSystem(controllers=[pulse.Controller(**limits)])
    rows, errors = [], []
    for kernel in (ROLLED, WRITTEN_OUT):
        compiled = pulse.compile(kernel, quantum_system=QS, control_system=system, schedule="asap")
        errors.append(_refused(compiled, Q[0], Q[1], trips))
        rows.append(summary(compiled, Q[0], Q[1], trips))
    rolled, written = rows
    assert rolled["loops"] and not written["loops"]
    assert {e["limit"] for e in rolled["exceeded"]} == {limit}
    assert rolled["exceeded"] == written["exceeded"] == errors[0].exceeded == errors[1].exceeded
    assert rolled["violation_count"] == written["violation_count"] == len(errors[1].violations)
    assert sum(e["count"] for e in rolled["exceeded"]) == rolled["violation_count"]
    if limit == "detector_recovery_cycles":
        # The two readouts of a round start together: the second starts its
        # readout's length and the recovery (130 cycles) before the detector
        # is free, in every round; the next round's first, 14 cycles before.
        (entry,) = rolled["exceeded"]
        assert entry["bound"] - entry["value"] == 130
        assert entry["count"] == 2 * trips - 1


@pytest.mark.parametrize(
    ("limits", "limit"),
    [
        (dict(instruction_cycles=4, min_idle_cycles=200), "min_idle_cycles"),
        (_SHARED_DETECTOR, "detector_recovery_cycles"),
    ],
)
def test_the_entries_of_a_long_rolled_loop_are_those_of_each_violation(limits, limit):
    # Pairs of pulses and readouts across rounds: copies from the second
    # round on, with times that move with their own rounds.
    system = pulse.ControlSystem(controllers=[pulse.Controller(**limits)])
    compiled = pulse.compile(ROLLED, quantum_system=QS, control_system=system, schedule="asap")
    error = _refused(compiled, Q[0], Q[1], 12_000)
    assert len(error.violations) > 10_000
    assert {e["limit"] for e in error.exceeded} == {limit}
    assert error.exceeded == _every(error)
    assert sum(e["count"] for e in error.exceeded) == len(error.violations)


def _idle(line, cycle, value, bound):
    """The text of a spacing violation, as the controller's check words it."""
    return (
        f"line {line}: drive at {cycle} starts {value} cycles after the drive at "
        f"{cycle - value}; the controller needs exactly 4 or at least {bound}"
    )


def test_an_entry_has_the_first_cycle_and_the_value_furthest_past_its_bound():
    from cudaq_pulse._limits import exceeded

    found = [
        _idle(0, 50, 30, 44),
        _idle(0, 20, 30, 44),
        _idle(0, 90, 10, 44),
        _idle(0, 95, 10, 60),
        _idle(0, 99, 40, 44),
        "a text made elsewhere",
        "controllers[1] (box): " + _idle(1, 5, 30, 44),
    ]
    assert exceeded(found) == (
        {
            "where": "controllers[0]",
            "limit": "min_idle_cycles",
            "line": 0,
            "count": 5,
            "value": 10,
            "bound": 60,
            "unit": "cycles",
            "cycle": 20,
        },
        {
            "where": None,
            "limit": None,
            "line": None,
            "count": 1,
            "value": None,
            "bound": None,
            "unit": None,
            "cycle": None,
        },
        {
            "where": "controllers[1] (box)",
            "limit": "min_idle_cycles",
            "line": 1,
            "count": 1,
            "value": 30,
            "bound": 44,
            "unit": "cycles",
            "cycle": 5,
        },
    )


# -- What it costs a program that asks for no summary ---------------------------
_WITHIN = """
import sys
import cudaq_pulse as p

@p.kernel(unroll_threshold=0)
def k(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        drive(d, drag(40, 0.2, 10.0, 0.5))
        sync(d, r)
        m = readout(r, square(500, 0.05))
        if m:
            drive(d, square(20, 0.1))
        sync(d, r)

limits = p.Controller(
    max_pulses=100, max_amplitude=0.5, min_pulse_cycles=4, max_pulse_cycles=1000,
    instruction_cycles=4, min_idle_cycles=4, max_frequencies_per_line=2,
    waveform_memory_samples=4000, feedback_latency_cycles=10, detectors={0: 0},
    detector_recovery_cycles=10,
)
system = p.ControlSystem(controllers=[limits], max_concurrent_drives=1, max_concurrent_readouts=1)
dev = p.quantum_system("transmon_surface17")
compiled = p.compile(k, quantum_system=dev, control_system=system, schedule="rcp")
low = compiled.lower(dev.qudits[0], 2000)
low.export_to_controller()
import cudaq_pulse.controller as c
assert c.check(low) == []
"""
_SUMMARY = ("cudaq_pulse._limits", "cudaq_pulse.summary")


def _loaded(code, tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(f"{code}\nprint(sorted(m for m in {_SUMMARY!r} if m in sys.modules))\n")
    env = dict(os.environ, PYTHONPATH=_ROOT)
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return ast.literal_eval(result.stdout.strip().splitlines()[-1])


def test_a_program_within_its_limits_loads_neither_the_records_nor_the_summary(tmp_path):
    assert _loaded(_WITHIN, tmp_path) == []


def test_a_summary_within_limits_loads_no_records(tmp_path):
    code = (
        _WITHIN
        + "from cudaq_pulse.summary import summary\n"
        + "row = summary(compiled, dev.qudits[0], 2000)\nassert row['violation_count'] == 0\n"
    )
    assert _loaded(code, tmp_path) == ["cudaq_pulse.summary"]


def test_importing_the_package_loads_no_summary(tmp_path):
    assert _loaded("import sys\nimport cudaq_pulse\n", tmp_path) == []


def test_a_summary_takes_a_scheduled_or_a_compiled_kernel():
    program = compiled_lines(three_lines, "rcp").lower(*Q)
    with pytest.raises(pulse.InvalidTypeError, match="takes no arguments"):
        summary(program, 1)  # type: ignore[call-overload]
    with pytest.raises(pulse.InvalidTypeError, match="got Kernel"):
        summary(three_lines)  # type: ignore[call-overload]
    # A compiled kernel whose idle windows are replaced is one too.
    idled = compiled_lines(three_lines, "rcp").replace_idle(
        pulse.IdleReplacement(None, threshold=0)
    )
    assert summary(idled, *Q) == summary(idled.lower(*Q))


_REFUSED = """
import cudaq_pulse.controller as c
try:
    compiled.lower(dev.qudits[0], 2000)
except c.ControllerLimitError:
    pass
else:
    raise SystemExit("not refused")
"""


def test_a_refused_program_loads_neither_until_its_entries_are_read(tmp_path):
    code = _WITHIN.replace("max_pulses=100", "max_pulses=1").split("low = compiled.lower")[0]
    assert _loaded(code + _REFUSED, tmp_path) == []
    read = _REFUSED.replace("    pass\n", "    entries = _.exceeded\n").replace(
        "except c.ControllerLimitError:", "except c.ControllerLimitError as _:"
    )
    assert _loaded(code + read, tmp_path) == ["cudaq_pulse._limits"]


# -- Figures by hand ---------------------------------------------------------


@pulse.kernel(unroll_threshold=0)
def fed_rounds(a, b, n: int):
    da, ra, db, rb = get_drive_line(a), get_readout_line(a), get_drive_line(b), get_readout_line(b)
    drive(da, square(32, 0.1))
    sync(da, ra, db, rb)
    for _ in range(n):
        drive(da, square(16, 0.1))
        drive(da, square(16, 0.2))
        drive(da, square(24, 0.1))
        set_frequency(da.tone, 5.01e9)
        drive(da, square(16, 0.1))
        sync(da, ra, db, rb)
        m = readout(ra, square(100, 0.05))
        mb = readout(rb, square(60, 0.05))
        sync(da, ra, db, rb)
        if mb:
            drive(da, square(16, 0.1))
        wait(db, 7)
        if m:
            drive(db, square(16, 0.1))
        sync(da, ra, db, rb)


def test_the_figures_of_a_round_with_detectors_feedback_and_tones_are_those_counted_by_hand():
    controller = pulse.Controller(
        detectors={Q[0].index: 0, Q[1].index: 1}, detector_recovery_cycles=30
    )
    system = pulse.ControlSystem(controllers=[controller])
    compiled = pulse.compile(fed_rounds, quantum_system=QS, control_system=system, schedule="asap")
    row = summary(compiled.lower(Q[0], Q[1], 3))
    # A round from cycle 32: drives of 16, 16, 24 and 16 on da (72), the two
    # readouts (100 and 60) from 104 to 204, then a drive on da 40 cycles after
    # the shorter readout's end and one on db 7 after the longer one's: 227.
    (loop,) = row["loops"]
    assert (loop["trips"], loop["start_cycles"], loop["period_cycles"]) == (3, 32, 195)
    assert row["duration_cycles"] == 32 + 3 * 195
    assert row["min_feedback_cycles"] == 7
    lines = {(entry["role"], entry["qudit"]): entry for entry in row["lines"]}
    da = lines[("drive", Q[0].index)]
    # Two tones; three shapes (a square's amplitude does not make another).
    assert (da["pulses"], da["busy_cycles"], da["tones"]) == (16, 32 + 3 * 88, 2)
    assert da["waveform_samples"] == 32 + 16 + 24
    assert lines[("drive", Q[1].index)]["tones"] == 1
    assert [
        {k: d[k] for k in ("detector", "readouts", "busy_cycles", "held_cycles")}
        for d in row["detectors"]
    ] == [
        {"detector": 0, "readouts": 3, "busy_cycles": 300, "held_cycles": 300 + 3 * 30},
        {"detector": 1, "readouts": 3, "busy_cycles": 180, "held_cycles": 180 + 3 * 30},
    ]
    assert row["exact"] is True


@pulse.kernel(unroll_threshold=0)
def probed_rounds(a, n: int):
    da, ra = get_drive_line(a), get_readout_line(a)
    for _ in range(n):
        drive(da, square(20, 0.1))
        sync(da, ra)
        p = probe(ra, square(100, 0.05))
        acquire(p, 10, square(60, 1.0))
        sync(da, ra)
    readout(ra, square(40, 0.05))


def test_a_probe_is_a_pulse_of_its_readout_line():
    row = summary(pulse.compile(probed_rounds, quantum_system=QS).lower(Q[0], 3))
    lines = {entry["role"]: entry for entry in row["lines"]}
    assert row["duration_cycles"] == 3 * 120 + 40
    assert row["pulses"] == 3 + 4
    assert (lines["readout"]["pulses"], lines["readout"]["busy_cycles"]) == (4, 3 * 100 + 40)
    assert lines["readout"]["idle_cycles"] == 3 * 20
    (loop,) = row["loops"]
    assert (loop["trips"], loop["start_cycles"], loop["period_cycles"]) == (3, 0, 120)
    assert loop["line_period_cycles"] == (120, 120)
    assert loop["line_busy_cycles"] == (20, 100)
    assert loop["line_ends_round"] == (False, True)


@pytest.mark.parametrize("rounds", [1, 1000])
def test_the_lanes_count_a_probe_as_a_readout(rounds):
    @pulse.kernel(unroll_threshold=0)
    def probes(a, b):
        for _ in range(rounds):
            for q in (a, b):
                p = probe(get_readout_line(q), square(100, 0.05))
                acquire(p, 0, square(100, 1.0))

    row = summary(pulse.compile(probes, quantum_system=QS, schedule="asap").lower(Q[0], Q[1]))
    assert (row["lanes"]["drive"]["peak"], row["lanes"]["readout"]["peak"]) == (0, 2)


def test_a_probe_is_no_readout_of_its_detector():
    # The detector is held by the probe's acquisition windows, not the probe.
    system = pulse.ControlSystem(
        controllers=[pulse.Controller(detectors={Q[0].index: 0}, detector_recovery_cycles=5)]
    )
    compiled = pulse.compile(probed_rounds, quantum_system=QS, control_system=system)
    (detector,) = summary(compiled.lower(Q[0], 3))["detectors"]
    assert (detector["readouts"], detector["busy_cycles"]) == (1, 40)
    assert detector["held_cycles"] == 40 + 5


def _drifting(trips):
    # Loops of periods 100 and 101 cycles, and a long pulse on a third line
    # from cycle 9800: past the copies the lanes count one by one, they count
    # the copies near where pulses start and end.
    @pulse.kernel
    def drifting(q, r, s):
        a, b, c = get_drive_line(q), get_drive_line(r), get_drive_line(s)
        wait(b, 50)
        for _ in range(trips):
            drive(a, square(4, 0.1))
            wait(a, 96)
        for _ in range(trips):
            drive(b, square(4, 0.1))
            wait(b, 97)
        wait(c, 9800)
        drive(c, square(400, 0.1))

    return drifting


@pytest.mark.parametrize(("trips", "exact"), [(100, True), (10**15, False)])
def test_lanes_counted_from_copies_near_edges_are_not_exact(trips, exact):
    compiled = compiled_lines(_drifting(trips), "asap", system=pulse.ControlSystem())
    row = summary(compiled.lower(*Q))
    assert row["lanes"]["drive"]["peak"] == 2
    assert row["exact"] is exact


def test_an_errors_entries_can_be_set_in_place_of_those_read():
    error = ControllerLimitError(["a limit"])
    error.exceeded = ()
    assert error.exceeded == ()
    assert pickle.loads(pickle.dumps(error)).exceeded == ()

    class RewordedError(ControllerLimitError):
        def __init__(self, violations):
            super().__init__(violations)
            self.exceeded = ({"limit": "mine"},)

    assert RewordedError(["a limit"]).exceeded == ({"limit": "mine"},)
    read = ControllerLimitError(["a limit"])
    assert read.exceeded[0]["count"] == 1
    read.exceeded = ()
    assert read.exceeded == ()


def test_a_scheduled_event_is_the_frozen_dataclass_it_was():
    # ScheduledEvent writes its own __init__ (no __setattr__ looked up per
    # field); it takes, keeps and refuses what the generated one did.
    import dataclasses
    import inspect

    from cudaq_pulse.compiler import ScheduledEvent

    assert list(inspect.signature(ScheduledEvent).parameters) == [
        "kind",
        "line",
        "qudit",
        "start_cycles",
        "duration_cycles",
    ]
    event = ScheduledEvent("drive", 1, 0, start_cycles=4, duration_cycles=8)
    assert event == ScheduledEvent(kind="drive", line=1, qudit=0, start_cycles=4, duration_cycles=8)
    assert vars(event) == {
        "kind": "drive",
        "line": 1,
        "qudit": 0,
        "start_cycles": 4,
        "duration_cycles": 8,
    }
    assert (event.start, event.end, event.link) == (4, 12, None)
    assert dataclasses.replace(event, start_cycles=5).end == 13
    assert pickle.loads(pickle.dumps(event)) == event
    assert hash(event) == hash(ScheduledEvent("drive", 1, 0, 4, 8))
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.line = 2  # type: ignore[misc]
    with pytest.raises(TypeError):
        ScheduledEvent("drive", 1, 0, 4)  # type: ignore[call-arg]
