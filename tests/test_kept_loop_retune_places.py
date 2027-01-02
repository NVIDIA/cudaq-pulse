# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A frequency change, or a phase set on a detuned tone, in a kept loop is
made where the loop written out makes it, so every pulse after it plays with
the same phase (issue #1319).

The time such a change is made matters: from there the tone runs at its new
frequency, and the phase it has at its next drive or readout is what it
gained since. Of a tone the loop hands from round to round, the loop written
out makes the change where the round before left the tone and its line, and
in the first round where they came into the loop. A kept loop makes it there
too, at one start and period over the rounds; a loop whose first round makes
it elsewhere has that round taken off. Here the kept loop's export is
compared with the export of the same loop written out, under ``asap`` and
``alap``: hand-written programs (a change in an inner loop while another line
is busy, one right before a measured ``if``, one in a loop that plays its
tone later in the round) and generated ones.
"""

from __future__ import annotations

import math
import random
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import _AMPLITUDES, _PARAMETERS, DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    wait,
)
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import FluxTuning

from ._exports import written_out_differs

QS = pulse.quantum_system(
    name="retuned",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8)
        for i in range(2)
    },
)
POLICIES = ("asap", "alap")
KEPT, WRITTEN_OUT = 0, 10**6
SAID = ("kind", "line", "start_cycles", "duration_cycles", "amplitude", "frequency_hz", "phase_rad")


# Two drives of different amplitudes: written out, the end of one round and
# the start of the next do not fuse.
@pulse.kernel
def _two(d):
    drive(d, square(16, 0.1))
    drive(d, square(8, 0.2))


# The same on a second tone of the line.
@pulse.kernel
def _two12(d, t):
    drive(d, square(12, 0.3), tone=t)
    drive(d, square(8, 0.35), tone=t)


@pulse.kernel
def _read(r):
    readout(r, square(24, 0.05))
    readout(r, square(16, 0.07))


NAMES: dict[str, Any] = {
    "_two": _two,
    "_two12": _two12,
    "_read": _read,
    "drive": drive,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "readout": readout,
    "set_frequency": set_frequency,
    "set_phase": set_phase,
    "shift_frequency": shift_frequency,
    "shift_phase": shift_phase,
    "square": square,
    "wait": wait,
}


def _kernel(body: str) -> Any:
    source = (
        "def k(q):\n"
        "    r = get_readout_line(q)\n"
        "    d = get_drive_line(q)\n"
        # A second tone of the drive line, where the body plays it.
        + ("    t12 = d.tones[(1, 2)]\n" if "t12" in body else "")
        + f"{body}"
        "    drive(get_drive_line(q), square(16, 0.45))\n"
        + ("    drive(d, square(16, 0.45), tone=t12)\n" if "t12" in body else "")
    )
    names = dict(NAMES)
    exec(compile(source, "<retuned>", "exec"), names)  # noqa: S102
    return names["k"]


def _lowered(body: str, threshold: int, policy: str) -> Any:
    kernel = pulse.kernel(unroll_threshold=threshold)(_kernel(body))
    return pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(QS.qudits[0])


def _events(lowered: Any) -> list[dict]:
    """The drives and readouts of the flat export, in time order: each with
    the frequency and phase it plays with."""
    pulses = [
        {key: event[key] for key in SAID}
        for event in lowered.export_to_controller()["events"]
        if event["kind"] in ("drive", "readout")
    ]
    return sorted(pulses, key=lambda e: (e["start_cycles"], e["line"], e["kind"]))


# The issue's program: the change in an inner loop, and a readout on another
# line in each round.
INNER = """\
    for _ in range(3):
        for _ in range(2):
            shift_frequency(d.tone, 1e5)
        _read(r)
        _two(d)
"""

PROGRAMS = {
    "inner_loop": INNER,
    "measured_set_before_a_late_wait": """\
    for _ in range(3):
        if readout(r, square(24, 0.05)):
            set_phase(t12, 0.7)
        set_phase(t12, -0.2)
        shift_frequency(t12, 1e5)
        if readout(r, square(24, 0.05)):
            wait(d, 12)
""",
    "phase_reset_after_an_inner_loop_in_an_arm": """\
    for _ in range(3):
        if readout(r, square(24, 0.05)):
            for _ in range(2):
                set_phase(d.tone, -0.2)
        set_phase(d.tone, 0.7)
        shift_frequency(d.tone, 1e5)
""",
    "phase_reset_after_retunes_passed_through_an_arm": """\
    for _ in range(3):
        for _ in range(2):
            shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            set_phase(d.tone, 0.7)
        for _ in range(2):
            set_phase(d.tone, -0.2)
            _read(r)
""",
    "retune_after_a_conditional_phase_and_wait": """\
    for _ in range(3):
        shift_phase(d.tone, 0.3)
        if readout(r, square(24, 0.05)):
            set_phase(d.tone, 0.7)
            wait(d, 12)
        shift_frequency(d.tone, 1e5)
        set_phase(d.tone, -0.2)
""",
    "phase_shift_before_a_wait_on_a_faster_line": """\
    for _ in range(3):
        shift_frequency(d.tone, 1e5)
        for _ in range(2):
            _read(r)
            shift_phase(d.tone, 0.3)
            wait(d, 20)
""",
    # Under asap the last conditional wait frees d at 68, then 156, while the
    # readouts keep the outer round going for 88 cycles (#1413).
    "retune_before_nested_conditional_wait": """\
    for _ in range(3):
        shift_frequency(t12, 1e5)
        for _ in range(2):
            if readout(r, square(24, 0.05)):
                wait(d, 20)
        _read(r)
""",
    # Under alap the first round's drive starts later than the tone came in.
    "before_drive": """\
    for _ in range(3):
        shift_frequency(d.tone, 1e5)
        _read(r)
        _two(d)
""",
    # Right before a measured if whose arm plays the tone.
    "before_measured_if": """\
    for _ in range(3):
        shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
""",
    # The drives in a loop inside, after a loop of readouts.
    "before_inner_drives": """\
    for _ in range(2):
        for _ in range(2):
            _read(r)
        shift_frequency(d.tone, 1e5)
        for _ in range(3):
            _two(d)
""",
    # A phase set on the detuned tone, in the inner loop.
    "set_phase_inner": """\
    shift_frequency(d.tone, 2e5)
    for _ in range(3):
        for _ in range(2):
            set_phase(d.tone, 0.3)
        _read(r)
        _two(d)
""",
    # A phase shift just before, placed at the measured if's drive.
    "after_a_phase_shift": """\
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
""",
    # The round hands its tone on through a phase shift after the if.
    "phase_shift_after_the_if": """\
    for _ in range(2):
        for _ in range(2):
            shift_frequency(d.tone, 1e5)
            if readout(r, square(24, 0.05)):
                _two(d)
            shift_phase(d.tone, 0.3)
""",
    # The outer round hands its tone on through a loop whose round ends
    # with a change after a measured if.
    "retuned_after_an_inner_if": """\
    for _ in range(2):
        shift_frequency(d.tone, 1e5)
        _two(d)
        for _ in range(2):
            if readout(r, square(24, 0.05)):
                _read(r)
            _two(d)
            shift_frequency(d.tone, 1e5)
""",
    # After a loop of phase shifts only.
    "after_a_loop_of_phase_shifts": """\
    for _ in range(2):
        for _ in range(2):
            shift_phase(d.tone, 0.3)
        shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
""",
    # In the innermost of three loops, before a measured if in the outer.
    "three_loops_deep": """\
    for _ in range(2):
        for _ in range(2):
            for _ in range(2):
                shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
""",
    # After a measured if whose arm holds a loop of longer rounds.
    "after_an_arm_with_a_loop": """\
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        if readout(r, square(24, 0.05)):
            for _ in range(2):
                _two(d)
        shift_frequency(d.tone, 1e5)
""",
    # Phase shifts placed at a later arm's drive, before the retune.
    "phase_shift_before_two_arms": """\
    _two(d)
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
            _two(d)
        else:
            _two(d)
""",
    # In a loop of readouts that does not hand on the drive line.
    "among_readouts": """\
    for _ in range(2):
        shift_frequency(d.tone, 1e5)
        for _ in range(2):
            _read(r)
            shift_frequency(d.tone, 1e5)
        _two(d)
""",
    # A phase shift, a loop of readouts, then the retune.
    "past_a_loop_of_readouts": """\
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        for _ in range(2):
            _read(r)
        shift_frequency(d.tone, 1e5)
        for _ in range(2):
            _two(d)
""",
    # After a loop of readouts and phase shifts.
    "after_readouts_and_phase_shifts": """\
    for _ in range(2):
        for _ in range(2):
            _read(r)
            shift_phase(d.tone, 0.3)
        shift_frequency(d.tone, 1e5)
        _two(d)
""",
    # A phase shift and a readout, then a loop of retunes.
    "a_loop_of_retunes": """\
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        _read(r)
        for _ in range(2):
            shift_frequency(d.tone, 1e5)
        _two(d)
""",
    # A loop of phase shifts, then one of retunes.
    "loops_of_shifts_then_retunes": """\
    for _ in range(2):
        for _ in range(2):
            shift_phase(d.tone, 0.3)
        for _ in range(2):
            shift_frequency(d.tone, 1e5)
        if readout(r, square(24, 0.05)):
            _two(d)
""",
    # A loop of retunes while the line waits, before a retune: the earlier
    # loop's retunes stay where the line reaches them.
    "retunes_while_the_line_waits": """\
    for _ in range(2):
        for _ in range(2):
            shift_frequency(d.tone, -3e5)
            wait(d, 20)
        shift_frequency(d.tone, -3e5)
        _two(d)
""",
    # The same, the two loops one after the other.
    "loops_of_retunes_one_after_the_other": """\
    for _ in range(2):
        shift_frequency(d.tone, -3e5)
        wait(d, 20)
    for _ in range(2):
        shift_frequency(d.tone, -3e5)
        _two12(d, t12)
""",
    # A loop that retunes after the second tone plays, then one that sets
    # the frequency before it plays.
    "retune_then_set_frequency": """\
    for _ in range(2):
        _two12(d, t12)
        shift_frequency(d.tone, 1e5)
    for _ in range(2):
        set_frequency(d.tone, 5000200000.0)
        _two12(d, t12)
""",
    # The second tone retuned in an inner loop while the first plays.
    "second_tone_in_an_inner_loop": """\
    wait(d, 20)
    for _ in range(2):
        set_frequency(d.tone, 5000200000.0)
        for _ in range(2):
            shift_frequency(t12, 1e5)
            _two(d)
""",
    # The second tone retuned, then set, in two loops.
    "second_tone_shifted_then_set": """\
    for _ in range(2):
        shift_frequency(t12, -3e5)
        _two(d)
    for _ in range(2):
        set_frequency(t12, 4700200000.0)
        _two(d)
""",
    # A loop's first round taken off after a measured if whose arm sets the
    # phase: the round's phase set is no earlier than the arm's.
    "first_round_after_an_arm_that_sets_the_phase": """\
    set_frequency(d.tone, 4999900000.0)
    if readout(r, square(24, 0.05)):
        for _ in range(2):
            set_phase(d.tone, 0.7)
    for _ in range(2):
        set_phase(d.tone, 0.7)
        _two(d)
""",
    # In an arm, a phase set in a loop after a frequency set: the first
    # round's set where the frequency set left the tone.
    "phase_set_in_an_arm_after_a_frequency_set": """\
    if readout(r, square(24, 0.05)):
        set_frequency(r.tone, 5000200000.0)
        for _ in range(2):
            _two(d)
            _two(d)
            set_phase(r.tone, 0.7)
            _read(r)
    else:
        wait(d, 20)
""",
    # In an arm, a phase set then a frequency set in a loop: the two keep
    # their order in every round.
    "phase_then_frequency_set_in_an_arm": """\
    if readout(r, square(24, 0.05)):
        _two(d)
    else:
        _two12(d, t12)
        for _ in range(2):
            for _ in range(2):
                set_phase(t12, 0.7)
                set_frequency(t12, 4700200000.0)
                _two(d)
            for _ in range(2):
                _two12(d, t12)
""",
    # In an arm, a retune of the second tone, then loops of phase sets on
    # both tones before they play.
    "phase_sets_on_two_tones_in_an_arm": """\
    if readout(r, square(24, 0.05)):
        for _ in range(2):
            shift_frequency(t12, 1e5)
            for _ in range(2):
                for _ in range(2):
                    set_phase(d.tone, 0.7)
                    set_phase(t12, -0.2)
                _two12(d, t12)
                _two(d)
""",
    # A phase set in an arm before a retune after the if, then a loop that
    # sets the phase before it plays.
    "arm_phase_set_before_a_retune": """\
    for _ in range(2):
        if readout(r, square(24, 0.05)):
            set_phase(t12, 0.7)
        shift_frequency(t12, 1e5)
    for _ in range(2):
        set_phase(t12, 0.7)
        _two12(d, t12)
""",
    # A phase shift before a loop whose rounds read out, retune and drive.
    "before_a_loop_that_retunes": """\
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        for _ in range(2):
            _read(r)
            shift_frequency(d.tone, 1e5)
            _two(d)
""",
    # A round that sets the phase of a detuned tone, then a measured if
    # whose one arm only shifts its frequency and whose other arm drives.
    "phase_set_before_an_arm_that_only_retunes": """\
    set_frequency(d.tone, 5000200000.0)
    for _ in range(2):
        set_phase(d.tone, 0.7)
        if readout(r, square(24, 0.05)):
            shift_frequency(d.tone, 1e5)
        else:
            _two(d)
""",
    # A retune each round, then an arm that only sets the phase while the
    # other drives a second tone in a loop; the line is busy after the if.
    "retune_before_an_arm_that_only_sets_the_phase": """\
    for _ in range(3):
        set_phase(t12, 0.7)
        set_frequency(t12, 4700200000.0)
        for _ in range(2):
            if readout(r, square(24, 0.05)):
                for _ in range(2):
                    _read(r)
                    shift_frequency(d.tone, 1e5)
                    _two12(d, t12)
            else:
                set_phase(t12, -0.2)
        for _ in range(3):
            _two(d)
""",
}

# Programs whose phases after an arm that changes a tone depend on the
# outcome (unknown written out): how many phases are known, written out.
BRANCH_PHASES = {
    "phase_set_before_an_arm_that_only_retunes": 4,
    "retune_before_an_arm_that_only_sets_the_phase": 42,
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_kept_loop_retunes_as_written_out(name: str, policy: str) -> None:
    body = PROGRAMS[name]
    kept = _events(_lowered(body, KEPT, policy))
    written = _events(_lowered(body, WRITTEN_OUT, policy))
    # Each phase is known written out (an unknown phase on both sides would
    # compare equal), but for the closing drives after a change in an arm.
    closing = 1 + ("t12" in body)
    if name in BRANCH_PHASES:
        known = sum(event["phase_rad"] is not None for event in written)
        assert known == BRANCH_PHASES[name]
    else:
        assert all(event["phase_rad"] is not None for event in written[:-closing])
    assert written_out_differs(written, kept) == []


# Generated programs: a loop kept or written out, of drives, readouts, loops
# inside and measured ifs, and frequency and phase shifts outside the arms of
# the ifs.
SEEDS = range(5000)


def _statement(rng: random.Random, indent: str, depth: int, in_if: bool) -> list[str]:
    k = rng.random()
    if k < 0.3 and not in_if:
        op = rng.choice(("shift_frequency", "shift_frequency", "shift_phase"))
        value = {"shift_frequency": "1e5", "shift_phase": "0.3"}[op]
        return [f"{indent}{op}(d.tone, {value})"]
    if k < 0.5:
        return [f"{indent}_two(d)"]
    if k < 0.6:
        return [f"{indent}_read(r)"]
    if k < 0.75 and not in_if and depth < 3:
        lines = [f"{indent}if readout(r, square(24, 0.05)):"]
        for _ in range(rng.randint(1, 2)):
            lines += _statement(rng, indent + "    ", depth, True)
        if rng.random() < 0.5:
            lines.append(f"{indent}else:")
            for _ in range(rng.randint(1, 2)):
                lines += _statement(rng, indent + "    ", depth, True)
        return lines
    if k < 0.9 and depth < 3:
        lines = [f"{indent}for _ in range({rng.choice((2, 3))}):"]
        for _ in range(rng.randint(1, 3)):
            lines += _statement(rng, indent + "    ", depth + 1, in_if)
        return lines
    return [f"{indent}_two(d)"]


def _program(seed: int) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    for _ in range(rng.randint(0, 2)):
        lines += _statement(rng, "    ", 0, False)
    lines.append(f"    for _ in range({rng.choice((2, 3))}):")
    for _ in range(rng.randint(1, 4)):
        lines += _statement(rng, "        ", 1, False)
    return "\n".join(lines) + "\n"


def _outcome(body: str, threshold: int, policy: str) -> list[dict] | str:
    try:
        return _events(_lowered(body, threshold, policy))
    except pulse.PulseError as error:
        if isinstance(error, pulse.InternalError):
            raise
        return type(error).__name__


@pytest.mark.level2
@pytest.mark.parametrize("policy", POLICIES)
def test_generated_kept_loops_retune_as_written_out(policy: str) -> None:
    wrong = []
    for seed in SEEDS:
        body = _program(seed)
        written = _outcome(body, WRITTEN_OUT, policy)
        if isinstance(written, str):
            continue
        # No change in an arm of an if here: each phase is known.
        assert all(event["phase_rad"] is not None for event in written), body
        kept = _outcome(body, KEPT, policy)
        if isinstance(kept, str) or written_out_differs(written, kept):
            wrong.append(seed)
    assert not wrong, f"seeds {wrong}, the first:\n{_program(wrong[0])}"


# The same two drives as a gate of the system, whose call the schedule
# places by the definition's own schedule.
@pulse.kernel
def _gate_two(q: pulse.Qudit):
    d = get_drive_line(q)
    drive(d, square(16, 0.1))
    drive(d, square(8, 0.2))


CALLED = QS.replace(mlir_definitions={"two": _gate_two})
# The same with the drive line of qudit 0 four nanoseconds late: a call on
# it runs a copy of the gate with its pulses that much later.
DELAYED = pulse.quantum_system(
    name="retuned_late",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8)
        for i in range(2)
    },
    control_system=pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=4.0)], readout_lines=[ReadoutLine(0)]
            )
        ]
    ),
).replace(mlir_definitions={"two": _gate_two})

# Programs in which TWO is two drives on d: kept with the drives called as a
# gate, or with their change values passed as kernel arguments, each is
# compared with the inline, literal program written out.
GIVEN = {
    "set_phase_before_nested_conditional_wait": """\
    shift_frequency(d.tone, DF)
    for _ in range(3):
        set_phase(d.tone, 0.7)
        for _ in range(2):
            if readout(r, square(24, 0.05)):
                wait(d, 20)
        _read(r)
    TWO
""",
    "retune_before_a_readout": """\
    for _ in range(3):
        shift_frequency(d.tone, DF)
        _read(r)
        TWO
""",
    "retunes_in_an_inner_loop": """\
    for _ in range(3):
        for _ in range(2):
            shift_frequency(d.tone, DF)
        _read(r)
        TWO
""",
    "retune_after_a_wait_on_another_line": """\
    for _ in range(3):
        wait(r, 37)
        shift_frequency(d.tone, DF)
        for _ in range(2):
            _read(r)
        TWO
""",
}


def _given(body: str, threshold: int, policy: str, how: str) -> list[dict]:
    """*body* with TWO and DF as *how* says: inline and literal (on the late
    line too), a call of the gate (on the late line too), or a kernel
    argument."""
    two = "gate(q)" if how.startswith("call") else "_two(d)"
    value = "df" if how == "argument" else "1e5"
    source = (
        f"def k(q{', df: float' if how == 'argument' else ''}):\n"
        "    r = get_readout_line(q)\n"
        "    d = get_drive_line(q)\n"
        + body.replace("TWO", two).replace("DF", value)
        + "    drive(get_drive_line(q), square(16, 0.45))\n"
    )
    system = {"call": CALLED, "call on a late line": DELAYED, "late": DELAYED}.get(how, QS)
    names = dict(NAMES, gate=system.gate("two") if system is not QS else None)
    exec(compile(source, "<given>", "exec"), names)  # noqa: S102
    kernel = pulse.kernel(unroll_threshold=threshold)(names["k"])
    compiled = pulse.compile(kernel, quantum_system=system, schedule=policy)
    arguments = (1e5,) if how == "argument" else ()
    return _events(compiled.lower(system.qudits[0], *arguments))


@pytest.mark.parametrize("how", ["call", "argument"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(GIVEN))
def test_kept_loop_retunes_as_written_out_with_a_gate_call_or_an_argument(
    name: str, policy: str, how: str
) -> None:
    written = _given(GIVEN[name], WRITTEN_OUT, policy, "inline")
    assert all(event["phase_rad"] is not None for event in written)
    assert written_out_differs(written, _given(GIVEN[name], KEPT, policy, how)) == []


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(GIVEN))
def test_a_kept_loop_calling_a_gate_on_a_late_line_plays_as_the_gate_inline(
    name: str, policy: str
) -> None:
    # Each pulse is late once, by the line's delay. The retune must also
    # land where the rounds written out put it, with or without a call.
    written = _given(GIVEN[name], WRITTEN_OUT, policy, "late")
    inline = _given(GIVEN[name], KEPT, policy, "late")
    called = _given(GIVEN[name], KEPT, policy, "call on a late line")
    assert written_out_differs(written, inline) == []
    assert written_out_differs(inline, called) == []


# A loop whose only tone change is a phase shift made in the arm of a
# measured if, with the two drives called as a gate.
MEASURED = {
    "phase_shift_in_an_arm": """\
    for _ in range(3):
        _read(r)
        if readout(r, square(24, 0.05)):
            shift_phase(d.tone, 0.3)
        TWO
""",
    "phase_shift_in_an_arm_before_a_wait": """\
    for _ in range(3):
        if readout(r, square(24, 0.05)):
            shift_phase(d.tone, 0.3)
        wait(r, 37)
        _read(r)
        TWO
""",
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(MEASURED))
def test_a_kept_loop_with_a_measured_phase_shift_and_a_gate_call_plays_as_written_out(
    name: str, policy: str
) -> None:
    written = _given(MEASURED[name], WRITTEN_OUT, policy, "inline")
    # The phases after the if are known only as the program runs.
    assert any(event["phase_rad"] is None for event in written)
    assert written_out_differs(written, _given(MEASURED[name], KEPT, policy, "call")) == []


_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
COUPLED = pulse.quantum_system(
    name="retuned_coupled",
    qudits={
        0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING),
    },
)


def _coupled_events(lowered: Any) -> tuple[list[dict], set[int], int]:
    """The drives and readouts from the typed walk of a coupling-line module,
    its coupling line numbers, and how many drives played on them."""
    with lowered._lock:
        lines, events, *_ = lowered._concrete().coupled_controller_program(_PARAMETERS, _AMPLITUDES)
    coupling = {line["line"] for line in lines if line["role"] == "coupling"}
    assert coupling
    coupled = sum(1 for ev in events if ev.get("line") in coupling and ev["kind"] == "drive")
    pulses = [
        {key: event[key] for key in SAID}
        for event in events
        if event["kind"] in ("drive", "readout")
    ]
    return (
        sorted(pulses, key=lambda e: (e["start_cycles"], e["line"], e["kind"])),
        coupling,
        coupled,
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_retune_before_nested_feedback_with_coupling_line(policy: str) -> None:
    # The conditional wait frees the drive line before the readouts finish.
    # A coupling line in the module must not prevent peeling the first round.
    def lower(threshold: int) -> Any:
        @pulse.kernel(unroll_threshold=threshold)
        def k(q):
            r = get_readout_line(q)
            d = get_drive_line(q)
            drive(get_coupling_line(q), square(12, 0.05))
            for _ in range(3):
                shift_frequency(d.tone, 1e5)
                for _ in range(2):
                    if readout(r, square(24, 0.05)):
                        wait(d, 20)
                _read(r)
            drive(d, square(16, 0.45))

        return pulse.compile(k, quantum_system=COUPLED, schedule=policy).lower(COUPLED.qudits[0])

    kept, _, kept_coupled = _coupled_events(lower(KEPT))
    written, coupling, written_coupled = _coupled_events(lower(WRITTEN_OUT))
    assert kept_coupled == written_coupled == 1
    assert all(event["phase_rad"] is not None for event in written if event["line"] not in coupling)
    assert written_out_differs(written, kept) == []


@pytest.mark.parametrize("where", ["outside", "inside"])
@pytest.mark.parametrize("policy", POLICIES)
def test_kept_loop_with_coupling_line_retunes_as_written_out(policy: str, where: str) -> None:
    """Issue #1341: a module with a coupling line peels a loop's first round
    when a retune differs there, matching the written-out drives and readouts."""

    def lower(threshold: int) -> Any:
        @pulse.kernel(unroll_threshold=threshold)
        def k(q):
            r = get_readout_line(q)
            d = get_drive_line(q)
            c = get_coupling_line(q)
            if where == "outside":
                drive(c, square(12, 0.05))
            for _ in range(3):
                if where == "inside":
                    drive(c, square(12, 0.05))
                for _ in range(2):
                    shift_frequency(d.tone, 1e5)
                _read(r)
                _two(d)
            drive(get_drive_line(q), square(16, 0.45))

        return pulse.compile(k, quantum_system=COUPLED, schedule=policy).lower(COUPLED.qudits[0])

    kept, _, kept_coupled = _coupled_events(lower(KEPT))
    written, coupling, written_coupled = _coupled_events(lower(WRITTEN_OUT))
    assert kept_coupled == written_coupled > 0
    assert all(event["phase_rad"] is not None for event in written if event["line"] not in coupling)
    assert written_out_differs(written, kept) == []


# A pair of drives fills exactly 24 cycles. The three readout pairs on a
# different line last 120 cycles. With the closing drive of 16 cycles the
# first drive thus starts at 32 under alap and at 0 under asap.
def _fixed_retune(policy, kept):
    @pulse.kernel(unroll_threshold=0)
    def stated(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(3):
            pulse.round_period(24)
            shift_frequency(d.tone, 1e5)
            _two(d)
        _read(r)
        _read(r)
        _read(r)
        drive(d, square(16, 0.45))

    @pulse.kernel(unroll_threshold=0)
    def spaced(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        shift_frequency(d.tone, 1e5)
        _two(d)
        shift_frequency(d.tone, 1e5)
        _two(d)
        shift_frequency(d.tone, 1e5)
        _two(d)
        _read(r)
        _read(r)
        _read(r)
        drive(d, square(16, 0.45))

    kernel = stated if kept else spaced
    return pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(QS.qudits[0])


@pytest.mark.parametrize("policy", ["alap", "alap_rcp"])
def test_stated_first_retune_refused(policy):
    ref = _fixed_retune(policy, False)
    drives = [e for e in _events(ref) if e["kind"] == "drive"]
    assert [e["start_cycles"] for e in drives] == [32, 48, 56, 72, 80, 96, 104]
    # The tone is free at entry and at the end of each preceding pair.
    # Each frequency shift contributes from that time to the drive.
    for event in drives:
        start = event["start_cycles"]
        elapsed = sum(max(0, start - at) for at in (0, 56, 80))
        phase = math.tau * 1e5 * elapsed / (QS.clock_ghz * 1e9)
        assert event["phase_rad"] == pytest.approx(phase, abs=1e-12)
    with pytest.raises(pulse.CompilationError, match="period of 24 cycles.*shift_frequency"):
        _fixed_retune(policy, True)


@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_stated_regular_retune_kept(policy):
    kept = _fixed_retune(policy, True)
    assert len(kept.timing.loops) == 1
    assert kept.timing.loops[0].period_cycles == 24
    assert not written_out_differs(_events(_fixed_retune(policy, False)), _events(kept))
