# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frame changes on the timeline: their stamps, the changes no operation
takes, which the export keeps as frame updates, and the frames the
simulator plays each drive with against the controller export."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import types
import warnings

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, _validation
from cudaq_pulse.compiler import DEFAULT_PASSES, Pass
from cudaq_pulse.controller import unroll
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests import _child
from tests._work import native_seconds_each, python_work
from tests.explain import explain

_FREQUENCY_HZ = 5.0e9
_CLOCK_GHZ = 2.0
_TARGET = pulse.quantum_system(
    name="frames",
    clock_ghz=_CLOCK_GHZ,
    qudits={
        i: PhysicalQudit(i, _FREQUENCY_HZ + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
        for i in range(2)
    },
)
_DEV = _TARGET
Q = _DEV.qudits
_PERSISTENT = ControlSystem(controllers=[Controller(persistent_frames=True)])


@pulse.kernel
def straight(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))
    shift_frequency(d.tone, 2.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    drive(d, square(16, 0.1))
    set_phase(d.tone, 1.0)
    drive(d, square(16, 0.1))
    set_frequency(d.tone, 5.001e9)
    drive(d, square(16, 0.1))


@pulse.kernel
def looped(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 1.0e6)
    for _ in range(6):
        drive(d, square(16, 0.1))
        shift_phase(d.tone, 0.25)
        wait(d, 8)


@pulse.kernel
def nested(q):
    d = get_drive_line(q)
    set_frequency(d.tone, 5.003e9)
    for _ in range(3):
        shift_phase(d.tone, 0.5)
        for _ in range(4):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.125)
        wait(d, 24)


@pulse.kernel
def branched(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    shift_phase(d.tone, 0.1)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        drive(d, square(16, 0.1))
        shift_phase(d.tone, 0.5)
    else:
        set_phase(d.tone, 0.2)
    drive(d, square(16, 0.1))
    shift_phase(d.tone, 0.7)
    drive(d, square(16, 0.1))


@pulse.kernel
def trailing(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 3.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    shift_phase(d.tone, 0.4)
    set_frequency(d.tone, 5.002e9)


@pulse.kernel
def excursion(q):
    d = get_drive_line(q)
    drive(d, square(16, 0.1))
    shift_frequency(d.tone, 1.0e6)
    wait(d, 500)
    shift_frequency(d.tone, -1.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    set_frequency(d.tone, _FREQUENCY_HZ + 2.0e6)
    drive(d, square(16, 0.1))


@pulse.kernel
def untrailed(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 3.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)


@pulse.kernel
def one_arm(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    drive(d, square(16, 0.1))
    shift_phase(d.tone, 0.5)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        drive(d, square(16, 0.1))


@pulse.kernel
def other_arm(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    shift_frequency(d.tone, 2.0e6)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        wait(d, 8)
    else:
        drive(d, square(16, 0.1))


@pulse.kernel
def branched_loop(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    for _ in range(3):
        shift_phase(d.tone, 0.3)
        m = readout(ro, square(100, 0.05))
        sync(d, ro)
        if m:
            drive(d, square(16, 0.1))


@pulse.kernel
def measured_rounds(q, r):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    e = get_drive_line(r)
    for _ in range(2):
        drive(d, gaussian(16, 0.1, 4.0))
        shift_phase(d.tone, 0.3)
        sync(d, ro, e)
        m = readout(ro, square(40, 0.05))
        sync(d, ro, e)
        if m:
            drive(e, drag(16, 0.2, 4.0, 0.1))
        else:
            drive(d, square(8, 0.1))


@pulse.kernel
def idle(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(16, 0.1))
    for _ in range(4):
        drive(e, square(16, 0.1))
        shift_phase(d.tone, 0.25)


@pulse.kernel
def idle_unchanged(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(16, 0.1))
    for _ in range(4):
        drive(e, square(16, 0.1))


def _compile(kernel, **options):
    return pulse.compile(kernel, quantum_system=_DEV, **options).lower(Q[0])


def _wrapped(phase):
    return math.remainder(phase, 2.0 * math.pi)


def _simulated(lowered, outcome=-1):
    """(start, iteration, frequency, phase) of each drive the simulator plays,
    every measurement giving *outcome*."""
    drives, _ = lowered._concrete().drive_frames([], outcome)
    return sorted((start, list(it), f, _wrapped(p)) for _, it, start, f, p in drives)


def _approx(drives):
    """*drives* as from _simulated, the frequency and phase approximately."""
    return [(start, it, pytest.approx(f), pytest.approx(p)) for start, it, f, p in drives]


def _exported(program, outcome=-1):
    """The same from a format /1 *program*, applying the frame changes of a
    tone tracked at run time as a controller does (a tone detuned before
    one of its drives is not turned: the programs here detune a tracked
    tone at its last drive at most)."""

    def taken(conditions):
        return all(c["test"] == "is_set" and c["arm"] == bool(outcome) for c in conditions)

    phases: dict[int, float] = {}
    frequencies: dict[int, float] = {}
    applied: set[int] = set()
    found = []
    for event in program["events"]:
        if event["kind"] != "drive" or not taken(event["conditions"]):
            continue
        frequency, phase = event["frequency_hz"], event["phase_rad"]
        if "tone" in event:
            phase = phases.get(event["tone"], 0.0)
            frequency = frequencies.get(event["tone"], _FREQUENCY_HZ)
            for update in event["frame_updates"]:
                if update["id"] in applied or not taken(update["conditions"]):
                    continue
                applied.add(update["id"])
                op, value = update["op"], update["value"]
                if op.endswith("phase"):
                    phase = value + (phase if op == "shift_phase" else 0.0)
                else:
                    frequency = value + (frequency if op == "shift_frequency" else 0.0)
            phases[event["tone"]] = phase
            frequencies[event["tone"]] = frequency
            phase += event.get("phase_offset_rad", 0.0)
        found.append((event["start_cycles"], event["iteration"], frequency, _wrapped(phase)))
    return sorted(found)


_EQUIVALENT = [
    pytest.param(straight, {}, id="straight"),
    pytest.param(excursion, {}, id="excursion"),
    pytest.param(looped, {"unroll_threshold": 0}, id="rolled"),
    pytest.param(looped, {}, id="unrolled"),
    pytest.param(nested, {"unroll_threshold": 0}, id="nested_rolled"),
    pytest.param(nested, {}, id="nested_unrolled"),
]


@pytest.mark.parametrize(("kernel", "options"), _EQUIVALENT)
def test_the_simulator_plays_each_drive_with_the_frame_the_export_gives(kernel, options):
    lowered = _compile(kernel, **options)
    simulated = _simulated(lowered)
    assert simulated
    for program in (
        lowered.export_to_controller(),
        unroll(lowered.export_to_controller(version=2)),
    ):
        assert _exported(program) == _approx(simulated)


def test_a_frequency_change_takes_effect_at_the_next_drive_of_its_tone():
    lowered = _compile(excursion)
    # Shifted during the 500-cycle wait and back, both before the second
    # drive: that drive takes their sum, nothing, and the tone gains no
    # phase. Set during the second wait, the new frequency starts at the
    # third drive, so the tone gains nothing between the two.
    want = [
        (0, _FREQUENCY_HZ, 0.0),
        (516, _FREQUENCY_HZ, 0.0),
        (572, _FREQUENCY_HZ + 2.0e6, 0.0),
    ]
    for program in (
        lowered.export_to_controller(),
        unroll(lowered.export_to_controller(version=2)),
    ):
        drives = [e for e in program["events"] if e["kind"] == "drive"]
        assert [(e["start_cycles"], e["frequency_hz"], e["phase_rad"]) for e in drives] == [
            (start, frequency, pytest.approx(phase)) for start, frequency, phase in want
        ]
    assert re.findall(r"pulse\.(\w+_frequency) .*start_cycles = (\d+)", lowered.mlir()) == [
        ("shift_frequency", "16"),
        ("shift_frequency", "516"),
        ("set_frequency", "572"),
    ]


@pytest.mark.parametrize("outcome", [0, 1])
def test_a_frame_changed_in_a_branch_plays_as_the_controller_tracks_it(outcome):
    lowered = _compile(branched)
    simulated = _simulated(lowered, outcome)
    assert len(simulated) == 2 + outcome
    for program in (
        lowered.export_to_controller(),
        unroll(lowered.export_to_controller(version=2)),
    ):
        assert _exported(program, outcome) == _approx(simulated)


def test_a_frame_change_carried_to_the_next_iteration_is_a_phase_step():
    structured = _compile(looped, unroll_threshold=0).export_to_controller(version=2)
    [loop] = (e for e in structured["events"] if e["kind"] == "loop")
    [play] = (e for e in loop["body"] if e["kind"] == "play")
    [tone] = play["tones"]
    detuning = 2.0 * math.pi * 1.0e6 * 1.0e-9 * loop["period_cycles"] / _CLOCK_GHZ
    assert tone["phase_step_rad"] == [pytest.approx(0.25 + detuning)]


def test_frame_changes_are_stamped_on_the_timeline_with_no_duration():
    text = _compile(looped, unroll_threshold=0).mlir()
    [before] = re.findall(r"pulse\.shift_frequency [^<]*(<\{.*?\}>)", text)
    assert before == "<{duration_cycles = 0 : i64, start_cycles = 0 : i64}>"
    # The shift after the drive in the loop's body: at its end, every period;
    # the last iteration's is left to nothing, so the loop lists it.
    [carried] = re.findall(r"pulse\.shift_phase [^<]*(<\{.*?\}> \{.*?\})", text)
    assert carried == (
        "<{duration_cycles = 0 : i64, period_cycles = array<i64: 24>, start_cycles = 16 : i64}> "
        "{pulse.carried = 0 : i64}"
    )
    assert "pulse.exit_updates = array<i64: 0>" in text
    text = _compile(straight).mlir()
    assert re.findall(r"pulse\.(\w+_\w+) .*start_cycles = (\d+)", text) == [
        ("shift_frequency", "16"),
        ("set_phase", "88"),
        ("set_frequency", "104"),
    ]


def _end_state(kernel, value, frequency_after=None):
    """The (frequency, phase) the tone of *kernel*'s qudit 0 ends the shot in
    when the changes after its last drive, which no pulse takes, sum to a
    phase shift of *value* (and set its frequency to *frequency_after*): the
    state the reference model gives the last drive, turned at its detuning
    to the end of the shot, then those changes."""
    lowered = _compile(kernel, unroll_threshold=10**7)
    end = max(e["end_cycles"] for e in lowered.export_to_controller()["events"])
    *_, (start, _, frequency, phase) = explain(lowered, "pulse")
    turned = 2.0 * math.pi * (frequency - _FREQUENCY_HZ) * 1.0e-9 * (end - start) / _CLOCK_GHZ
    return frequency_after or frequency, phase + turned + value


def test_a_tone_change_no_pulse_takes_is_no_event_and_is_in_the_end_state():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lowered = pulse.compile(trailing, quantum_system=_DEV).lower(Q[0])
    text = lowered.mlir()
    for op in ("shift_phase", "set_frequency"):
        assert re.search(rf"pulse\.{op} .*pulse\.unconsumed", text)
    # No later pulse takes the two changes: they take effect at the end of
    # the shot, and no pulse plays with them, so they make no event.
    flat = lowered.export_to_controller()
    structured = lowered.export_to_controller(version=2)
    for program in (flat, structured):
        assert "frame_update" not in json.dumps(program)
        assert "frame_state" not in program
    assert unroll(structured) == flat
    plain = _compile(untrailed)
    assert flat["events"] == plain.export_to_controller()["events"]
    assert structured["events"] == plain.export_to_controller(version=2)["events"]
    # They are in the state the tone ends the shot in: the simulator's, and
    # the export's for a controller whose tone states persist.
    frequency, phase = _end_state(trailing, 0.4, 5.002e9)
    _, [(_, _, final_frequency, final_phase, time_ns)] = lowered._concrete().drive_frames([])
    assert time_ns == 56 / _CLOCK_GHZ
    assert (final_frequency, _wrapped(final_phase)) == (frequency, pytest.approx(_wrapped(phase)))
    kept = pulse.compile(trailing, quantum_system=_DEV, control_system=_PERSISTENT).lower(Q[0])
    [state] = kept.export_to_controller()["frame_state"]
    assert (state["frequency_hz"], _wrapped(state["phase_rad"])) == (
        frequency,
        pytest.approx(_wrapped(phase)),
    )


@pytest.mark.parametrize("kernel", [straight, untrailed])
def test_a_program_whose_frame_changes_are_all_taken_has_no_frame_update(kernel):
    lowered = _compile(kernel, unroll_threshold=0)
    assert "pulse.unconsumed" not in lowered.mlir()
    assert "pulse.carried" not in lowered.mlir()
    for version in (1, 2):
        assert "frame_update" not in json.dumps(lowered.export_to_controller(version=version))


def _updates(events):
    return [e for e in events if e["kind"] == "frame_update"]


def _close(a, b):
    """Equal, floats to rounding: a rolled loop moves a phase by its step
    times the iterations, where a walk of every iteration adds the step."""
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    return a == b


@pytest.mark.parametrize("threshold", [0, None])
@pytest.mark.parametrize("kernel", [looped, nested])
def test_the_change_a_loop_makes_after_its_last_drive_is_in_the_end_state(kernel, threshold):
    options = {} if threshold is None else {"unroll_threshold": threshold}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lowered = _compile(kernel, **options)
    flat = lowered.export_to_controller()
    structured = lowered.export_to_controller(version=2)
    # The last iteration's shift, which no drive takes, takes effect at the
    # end of the shot: no event, and every drive as before.
    for program in (flat, structured):
        assert "frame_update" not in json.dumps(program)
    assert _close(unroll(structured), flat)
    if threshold == 0:
        assert "loop" in [e["kind"] for e in structured["events"]]
    assert _exported(flat) == _approx(_simulated(lowered))
    # It is in the state the tone ends the shot in.
    value = 0.125 if kernel is nested else 0.25
    frequency, phase = _end_state(kernel, value)
    kept = pulse.compile(kernel, quantum_system=_DEV, control_system=_PERSISTENT, **options)
    for version in (1, 2):
        [state] = kept.lower(Q[0]).export_to_controller(version=version)["frame_state"]
        assert state["frequency_hz"] == frequency
        assert _wrapped(state["phase_rad"]) == pytest.approx(_wrapped(phase))


@pytest.mark.parametrize(("kernel", "arm"), [(one_arm, True), (other_arm, False)])
def test_a_change_before_a_branch_only_one_arm_drives_is_taken_by_that_drive(kernel, arm):
    lowered = _compile(kernel)
    flat = lowered.export_to_controller()
    # The arm's drive takes the change; on the other path no drive does, so
    # it takes effect at the end of the shot, which is no event.
    assert not _updates(flat["events"])
    [driven] = [e for e in flat["events"] if e["kind"] == "drive" and e["conditions"]]
    assert driven["conditions"][0]["arm"] is arm
    [(_, _, frequency, phase)] = [
        r
        for r in explain(_compile(kernel, unroll_threshold=10**7), "pulse")
        if r[:2] == (driven["start_cycles"], driven["line"])
    ]
    assert (driven["frequency_hz"], driven["phase_rad"]) == (frequency, pytest.approx(phase))
    if kernel is one_arm:
        assert (frequency, phase) == (_FREQUENCY_HZ, pytest.approx(0.5))
        # A phase shift takes effect at once on every path: the tone is not
        # tracked.
        assert "tone" not in driven
        # Both paths end the shot with the half turn.
        kept = pulse.compile(kernel, quantum_system=_DEV, control_system=_PERSISTENT)
        state = kept.lower(Q[0]).export_to_controller()["frame_state"][0]
        assert state == {"line": 0, "frequency_hz": _FREQUENCY_HZ, "phase_rad": pytest.approx(0.5)}
    else:
        assert frequency == _FREQUENCY_HZ + 2e6
        # The frequency change ends the tone differently on the two paths:
        # a controller that keeps tone states tracks it, its drive takes the
        # change, and its end state lists the change under the arm that
        # leaves it, at the shot's end.
        assert "tone" not in driven
        kept = pulse.compile(kernel, quantum_system=_DEV, control_system=_PERSISTENT)
        program = kept.lower(Q[0]).export_to_controller()
        [tracked] = [e for e in program["events"] if e["kind"] == "drive"]
        assert tracked["tone"] == 0
        [(op, value, made)] = [
            (u["op"], u["value"], u["start_cycles"]) for u in tracked["frame_updates"]
        ]
        assert (op, value, made) == ("shift_frequency", 2e6, tracked["start_cycles"])
        end = max(e["start_cycles"] + e["duration_cycles"] for e in program["events"])
        [update] = program["frame_state"][0]["frame_updates"]
        assert [c["arm"] for c in update["conditions"]] == [not arm]
        assert (update["op"], update["value"], update["start_cycles"]) == (
            "shift_frequency",
            2e6,
            end,
        )
    assert unroll(lowered.export_to_controller(version=2)) == flat
    for outcome in (0, 1):
        assert _exported(flat, outcome) == _approx(_simulated(lowered, outcome))


@pytest.mark.parametrize("outcome", [0, 1])
def test_a_change_a_loop_carries_through_a_branch_takes_effect_at_the_next_drive(outcome):
    lowered = _compile(branched_loop, unroll_threshold=0)
    assert "pulse.unconsumed" in lowered.mlir()
    flat = lowered.export_to_controller()
    # Each round's drive takes the shifts of the rounds before whose drive
    # did not run. On the path whose readouts are all unset no drive takes
    # them: they take effect at the end of the shot, which is no event.
    assert "frame_update" not in json.dumps(flat)
    written = explain(_compile(branched_loop, unroll_threshold=10**7), "pulse")
    phases = [p for _, line, _, p in written if line == 0]
    assert phases == pytest.approx([0.3, 0.6, 0.9])
    assert [e["phase_rad"] for e in flat["events"] if e["kind"] == "drive"] == pytest.approx(phases)
    assert _exported(flat, outcome) == _approx(_simulated(lowered, outcome))
    assert _close(unroll(lowered.export_to_controller(version=2)), flat)
    # Every path ends the shot with the three shifts.
    kept = pulse.compile(
        branched_loop, quantum_system=_DEV, control_system=_PERSISTENT, unroll_threshold=0
    )
    state = kept.lower(Q[0]).export_to_controller()["frame_state"][0]
    assert state == {"line": 0, "frequency_hz": _FREQUENCY_HZ, "phase_rad": pytest.approx(0.9)}


@pytest.mark.parametrize("threshold", [None, 0])
def test_a_change_in_a_loop_no_later_drive_takes_is_in_the_end_state(threshold):
    # The last round's shift is taken by the drive of its unset arm only;
    # on the other path it takes effect at the end of the shot, which is
    # no event. Both paths end the shot with the two shifts.
    for control_system in (None, _PERSISTENT):
        lowered = pulse.compile(
            measured_rounds,
            quantum_system=_DEV,
            unroll_threshold=threshold,
            control_system=control_system,
        )
        flat = lowered.lower(Q[0], Q[1]).export_to_controller()
        assert "frame_update" not in json.dumps(flat)
    assert flat["frame_state"][0] == {
        "line": 0,
        "frequency_hz": _FREQUENCY_HZ,
        "phase_rad": pytest.approx(0.6),
    }


def test_a_change_in_a_loop_on_a_tone_it_does_not_drive_keeps_the_loop_rolled():
    lowered = pulse.compile(idle, quantum_system=_DEV, unroll_threshold=0).lower(Q[0], Q[1])
    plain = pulse.compile(idle_unchanged, quantum_system=_DEV, unroll_threshold=0).lower(Q[0], Q[1])
    structured = lowered.export_to_controller(version=2)
    unchanged = plain.export_to_controller(version=2)
    # No drive of the tone follows the loop: its four shifts take effect at
    # the end of the shot, which is no event. The program is the one
    # without the change.
    assert [e["kind"] for e in structured["events"]] == ["play", "loop"]
    assert structured["events"][1]["duration_cycles"] == 64
    assert json.dumps(structured) == json.dumps(unchanged)
    assert lowered.duration == plain.duration
    flat = lowered.export_to_controller()
    assert flat == plain.export_to_controller()
    assert unroll(structured) == flat
    # The tone ends the shot a turn on.
    kept = pulse.compile(
        idle, quantum_system=_DEV, unroll_threshold=0, control_system=_PERSISTENT
    ).lower(Q[0], Q[1])
    for version in (1, 2):
        assert kept.export_to_controller(version=version)["frame_state"][0] == {
            "line": 0,
            "frequency_hz": _FREQUENCY_HZ,
            "phase_rad": pytest.approx(4 * 0.25),
        }


def test_frames_that_persist_keep_the_last_changes_and_export_the_final_frame():
    lowered = pulse.compile(trailing, quantum_system=_DEV, control_system=_PERSISTENT).lower(Q[0])
    assert "pulse.shift_phase" in lowered.mlir()
    flat = lowered.export_to_controller()
    structured = lowered.export_to_controller(version=2)
    assert flat["limits"]["persistent_frames"] is True
    assert structured["controller"]["persistent_frames"] is True
    _, finals = lowered._concrete().drive_frames([])
    [(qudit, role, frequency, phase, time_ns)] = finals
    assert (qudit, role, frequency) == (0, "drive", 5.002e9)
    end_ns = max(e["end_cycles"] for e in flat["events"]) / _CLOCK_GHZ
    phase += 2.0 * math.pi * (frequency - _FREQUENCY_HZ) * 1.0e-9 * (end_ns - time_ns)
    [frame] = flat["frame_state"]
    assert frame == {"line": 0, "frequency_hz": 5.002e9, "phase_rad": pytest.approx(phase)}
    assert structured["frame_state"] == flat["frame_state"]
    assert unroll(structured)["frame_state"] == flat["frame_state"]
    # Every other event is as without the declaration.
    plain = pulse.compile(untrailed, quantum_system=_DEV).lower(Q[0]).export_to_controller()
    assert [e for e in flat["events"] if e["kind"] != "frame_update"] == plain["events"]


def test_persistent_frames_is_exported_only_when_declared():
    assert "persistent_frames" not in Controller().as_dict()
    assert Controller(persistent_frames=True).as_dict()["persistent_frames"] is True
    with pytest.raises(pulse.InvalidValueError, match="persistent_frames must be a bool"):
        Controller(persistent_frames=1)


_FRAME_CHANGES = ("shift_phase", "set_phase", "shift_frequency", "set_frequency")


def _kept(tone, value):
    return tone


def _without_frame_changes(kernel):
    """*kernel* with each of its frame changes leaving the tone as it is."""
    fn = kernel.__wrapped__
    names = {**fn.__globals__, **dict.fromkeys(_FRAME_CHANGES, _kept)}
    bare = types.FunctionType(fn.__code__, names, fn.__name__, fn.__defaults__, fn.__closure__)
    bare.__qualname__ = f"{fn.__qualname__}_without_frame_changes"
    return pulse.kernel(bare)


def _timing(events):
    """The timing of every event but the frame updates, loops' bodies
    included, in order."""
    timed = []
    for event in events:
        if event["kind"] == "frame_update":
            continue
        timed.append(
            tuple(event.get(key) for key in ("kind", "line", "start_cycles", "duration_cycles"))
            + (event.get("end_cycles"), event.get("period_cycles"), event.get("trips"))
        )
        timed.extend(_timing(event.get("body", ())))
    return timed


_TIMING_CORPUS = [
    *(
        (kind, kernel, _validation._device(ControlSystem()))
        for kind, kernel in _validation._corpus().items()
    ),
    *(
        (kernel.__wrapped__.__name__, kernel, _DEV)
        for kernel in (
            straight,
            looped,
            nested,
            branched,
            trailing,
            untrailed,
            excursion,
            one_arm,
            other_arm,
            branched_loop,
            measured_rounds,
            idle,
        )
    ),
]


_UNFUSED = [p for p in DEFAULT_PASSES if p != Pass.FUSE_PULSES]


@pytest.mark.parametrize("threshold", [None, 0], ids=["default", "rolled"])
@pytest.mark.parametrize(
    ("name", "kernel", "quantum_system"), _TIMING_CORPUS, ids=[n for n, _, _ in _TIMING_CORPUS]
)
def test_keeping_frame_changes_moves_and_lengthens_nothing(name, kernel, quantum_system, threshold):
    qudits = quantum_system.qudits[: kernel.__wrapped__.__code__.co_argcount]
    options = {} if threshold is None else {"unroll_threshold": threshold}
    bare_kernel = _without_frame_changes(kernel)

    def lower(kernel, **more):
        return pulse.compile(kernel, quantum_system=quantum_system, **options, **more).lower(
            *qudits
        )

    assert lower(kernel).duration == lower(bare_kernel).duration
    # Without fusion, which a change between two drives keeps apart, every
    # event is where it is without the changes.
    kept, bare = lower(kernel, passes=_UNFUSED), lower(bare_kernel, passes=_UNFUSED)
    assert not any(f"pulse.{op}" in bare.mlir() for op in _FRAME_CHANGES)
    assert kept.duration == bare.duration
    assert [(e.start_cycles, e.duration_cycles) for e in kept.schedule] == [
        (e.start_cycles, e.duration_cycles) for e in bare.schedule
    ]
    end = max((e.start_cycles + e.duration_cycles for e in bare.schedule), default=0)
    # /2 written out: a kept loop may differ in shape, never in timing.
    for written_out in (False, True):
        exported, plain = (
            (unroll(p.export_to_controller(version=2)) if written_out else p.export_to_controller())
            for p in (kept, bare)
        )
        assert _timing(exported["events"]) == _timing(plain["events"])
        for update in _updates(exported["events"]):
            assert update["duration_cycles"] == 0 and 0 <= update["start_cycles"] <= end


def _branches(n):
    @pulse.kernel(unroll_threshold=10**9)
    def branches(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        for _ in range(n):
            if m:
                shift_frequency(d.tone, 1.0e6)
                drive(d, square(8, 0.1))

    return branches


@pytest.mark.slow
def test_a_run_of_branches_places_its_frame_changes_in_linear_time():
    # Each branch passes its tone through the arm that does not play, so a
    # change is free where the branches before it, all of them, leave its
    # tone. The Python work is counted; the schedule, native, is timed.
    work, runs = {}, {}
    for n in (250, 2000):
        kernel = _branches(n)

        def run(kernel=kernel):
            return pulse.compile(kernel).lower(Q[0])

        work[n] = python_work(run)
        runs[n] = run
    timings = native_seconds_each(runs)
    # 8x the branches: 8x the time when linear, 64x when quadratic. The bound
    # is between them, past the caches a larger program misses.
    assert all(work[2000][count] <= 8 * work[250][count] for count in work[250]), work
    assert timings[2000] < 24 * timings[250], timings


_LONG_RUN = """
import cudaq_pulse as pulse
from tests._handles import Q

@pulse.kernel(unroll_threshold=10**9)
def chain(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    for _ in range(100_000):
        if m:
            drive(d, square(8, 0.1))
    shift_frequency(d.tone, 1.0e6)
    drive(d, square(8, 0.1))

print(pulse.compile(chain).lower(Q[0]).metrics.op_count)
"""


@pytest.mark.slow
def test_a_frame_change_after_a_run_of_branches_as_long_as_the_program_is_placed():
    # Finding where the tone is free goes back through every branch, which
    # a recursive walk did one stack frame each: it overflowed the stack.
    code = _child.limits(60, 3000) + _LONG_RUN
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=root, env=env, timeout=240
    )
    assert out.returncode == 0, f"the child exited {out.returncode}: {out.stderr[-2000:]}"
    assert int(out.stdout.split()[-1]) > 100_000


# ── A frame update in a measured arm of a rolled loop ──────────────────────


@pulse.kernel
def _update_in_an_arm_of_a_loop(q, r):
    d = get_drive_line(q)
    ro = get_readout_line(r)
    for _ in range(3):
        if readout(ro, square(200, 0.05)):
            shift_phase(d.tone, 0.25)


@pulse.kernel
def _updates_in_both_arms_of_a_loop(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    ro = get_readout_line(r)
    for _ in range(3):
        drive(e, square(300, 0.1))
        if readout(ro, square(200, 0.05)):
            shift_phase(d.tone, 0.25)
        else:
            set_frequency(d.tone, 5.0e9)


def _two_controllers(persistent):
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[1],
                readout_lines=[1],
                feedback_latency_cycles=30,
                peer_latency_cycles={1: 20},
                persistent_frames=persistent,
            ),
            Controller(
                drive_lines=[0],
                readout_lines=[0],
                feedback_latency_cycles=10,
                peer_latency_cycles={0: 20},
                persistent_frames=persistent,
            ),
        ]
    )


def _conditional_updates(kernel, two=False, **options):
    """The readout windows, the (line, start) of each change on a condition
    that the tones end the shot with, from the flat export of a controller
    whose tone states persist."""
    machine = _two_controllers(True) if two else _PERSISTENT
    lowered = pulse.compile(kernel, quantum_system=_DEV, control_system=machine, **options).lower(
        *_DEV.qudits[:2]
    )
    # Both controllers' programs, one after the other.
    programs = [
        lowered.export_to_controller(controller=index) for index in ((0, 1) if two else (0,))
    ]
    for program in programs:
        assert "frame_update" not in json.dumps(program["events"])
    events = [e for program in programs for e in program["events"]]
    # A controller whose lines no tone ends on has no frame_state.
    states = [state for program in programs for state in program.get("frame_state", [])]
    readouts = [
        (e["start_cycles"], e["start_cycles"] + e["duration_cycles"])
        for e in events
        if e["kind"] == "readout"
    ]
    updates = sorted(
        (state["line"], update["start_cycles"])
        for state in states
        for update in state.get("frame_updates", [])
        if update["conditions"]
    )
    return readouts, updates


@pytest.mark.level0
def test_a_change_in_an_arm_of_a_rolled_loop_takes_effect_at_the_shot_end():
    """No drive of the tone follows: each iteration's shift, on its own
    readout, takes effect at the end of the shot, after the last readout.
    That is no event; the tone's end state lists the three."""
    readouts, updates = _conditional_updates(_update_in_an_arm_of_a_loop, unroll_threshold=0)
    assert readouts == [(0, 200), (200, 400), (400, 600)]
    assert updates == [(0, 600), (0, 600), (0, 600)]


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("two", [False, True], ids=["one", "two"])
@pytest.mark.parametrize(
    "kernel", [_update_in_an_arm_of_a_loop, _updates_in_both_arms_of_a_loop], ids=["one", "both"]
)
def test_a_rolled_loop_ends_its_tone_with_the_conditional_changes_the_written_out_loop_does(
    kernel, two, schedule
):
    rolled = _conditional_updates(kernel, two, unroll_threshold=0, schedule=schedule)
    unrolled = _conditional_updates(kernel, two, unroll_threshold=10**6, schedule=schedule)
    assert rolled == unrolled
    # Each trip's changes, one per arm that makes one, take effect at the
    # end of the shot, after every readout.
    readouts, updates = rolled
    per_trip = 1 if kernel is _update_in_an_arm_of_a_loop else 2
    assert len(readouts) == 3
    assert len(updates) == per_trip * len(readouts)
    end = max(stop for _, stop in readouts)
    assert all(start >= end for _, start in updates)


def test_a_tone_changed_before_the_loop_that_first_plays_it_has_the_written_out_phases():
    from tests._handles import ladder_target

    # The 1-2 tone is at 4.7 GHz; the change to 5.3 GHz is made after the
    # wait, where the line reaches it, in the kept loop as in the written-out one.
    target = ladder_target(4, clock_ghz=1.0)
    plain = ControlSystem(controllers=[Controller(drive_lines=[0, 1], readout_lines=[0, 1])])

    def drives(unroll_threshold):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def k(q):
            d = get_drive_line(q)
            t = d.tones[(1, 2)]
            wait(d, 1001)
            set_frequency(t, 5.3e9)
            for _ in range(100):
                drive(d, square(5, 0.1), tone=t)
                wait(d, 3)

        compiled = pulse.compile(k, control_system=plain, quantum_system=target)
        program = compiled.lower(target.qudits[0]).export_to_controller()
        return [
            (e["start_cycles"], e["phase_rad"]) for e in program["events"] if e["kind"] == "drive"
        ]

    kept, written = drives(0), drives(10**7)
    assert [start for start, _ in kept] == [start for start, _ in written]
    assert [phase for _, phase in kept] == pytest.approx([phase for _, phase in written], abs=1e-9)
    assert kept[0] == (1001, 0.0)
