# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Update buses (``Controller.update_buses``): lines whose tone updates go
over one bus, one at a time, each holding it for ``cycles_per_update``."""

from __future__ import annotations

import math
import pickle
from typing import Any

import cudaq_pulse as pulse
import cudaq_pulse.controller as controller_module
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ControllerLimitError, DriveLine, UpdateBus, check

from tests import _seeds
from tests._handles import Q, ladder_target

BUS = Controller(update_buses=[UpdateBus(drive_lines=[0, 1], cycles_per_update=8)])


def _lowered(kernel, **options):
    return pulse.compile(kernel, schedule="asap", **options).lower(Q[0], Q[1])


def _violation(event, line, at, previous, previous_line, previous_at, gap, cycles=8):
    return (
        f"update bus 0 (drive lines of qudits 0, 1): the {event} on line {line} at {at} "
        f"updates its tone {gap} cycles after the {previous} on line {previous_line} at "
        f"{previous_at}; the bus carries one update per {cycles} cycles "
        "(Controller.update_buses)"
    )


@pulse.kernel
def same_tones(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    drive(d, square(16, 0.2))
    drive(e, gaussian(16, 0.1, 4.0))


@pulse.kernel
def retuned(q, r):
    d = get_drive_line(q)
    shift_frequency(d.tone, 2.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    drive(d, gaussian(16, 0.1, 4.0))
    drive(d, square(16, 0.1))


def _after_a_wait(excursion: bool) -> pulse.Kernel:
    @pulse.kernel
    def after(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        drive(d, square(16, 0.1))
        drive(e, square(16, 0.1))
        if excursion:
            shift_frequency(d.tone, 2.0e6)
        wait(d, 40)
        if excursion:
            shift_frequency(d.tone, -2.0e6)
        shift_phase(e.tone, 0.5)
        sync(d, e)
        drive(d, gaussian(16, 0.1, 4.0))
        drive(e, gaussian(16, 0.1, 4.0))

    return after


def test_a_tone_back_at_its_frequency_after_an_excursion_is_an_update():
    # The frame ran 2 pi * 2 MHz * 20 ns further while retuned: a new phase.
    (found,) = check(_lowered(_after_a_wait(True)), BUS)
    assert "the drive on line 1 at 56 updates its tone 0 cycles after the drive on line 0" in found
    assert check(_lowered(_after_a_wait(False)), BUS) == []


@pulse.kernel
def turned_together(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    sync(d, e)
    shift_phase(d.tone, 0.5)
    shift_phase(e.tone, 0.5)
    drive(d, gaussian(16, 0.1, 4.0))
    drive(e, gaussian(16, 0.1, 4.0))


@pulse.kernel
def left_turned(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    sync(d, e)
    shift_phase(d.tone, 0.5)
    shift_phase(e.tone, 0.5)


def test_a_controller_has_no_update_buses_by_default():
    assert Controller().update_buses == ()
    assert "update_buses" not in Controller().as_dict()
    assert check(_lowered(turned_together), Controller()) == []


def test_pulses_that_keep_their_line_s_tone_are_not_updates():
    # Other envelopes and amplitudes at the same frequency and phase.
    assert check(_lowered(same_tones), BUS) == []
    # A retuned tone gains phase at its detuning between pulses, as it runs on.
    events = _lowered(retuned).export_to_controller()["events"]
    phases = [e["phase_rad"] for e in events if e["kind"] == "drive"]
    assert phases[0] == 0.0 and phases[1] != 0.0
    one_line = Controller(update_buses=[UpdateBus(drive_lines=[0], cycles_per_update=100)])
    assert check(_lowered(retuned), one_line) == []


def test_updates_on_one_bus_must_start_its_cycles_per_update_apart():
    lowered = _lowered(turned_together)
    assert check(lowered, BUS) == [_violation("drive", 1, 16, "drive", 0, 16, 0)]
    # A line off the bus updates as it likes.
    alone = Controller(update_buses=[UpdateBus(drive_lines=[0], cycles_per_update=8)])
    assert check(lowered, alone) == []
    machine = ControlSystem(controllers=[BUS])
    with pytest.raises(ControllerLimitError, match=r"update bus 0 .* 0 cycles after"):
        pulse.compile(turned_together, schedule="asap", control_system=machine).lower(Q[0], Q[1])


@pulse.kernel
def turned_by(q, r, angle: float):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    sync(d, e)
    shift_phase(d.tone, angle)
    shift_phase(e.tone, angle)
    drive(d, gaussian(16, 0.1, 4.0))
    drive(e, gaussian(16, 0.1, 4.0))


def test_a_phase_a_float_sets_is_checked_with_each_call_s_value():
    machine = ControlSystem(controllers=[BUS])
    compiled = pulse.compile(turned_by, schedule="asap", control_system=machine)
    compiled.lower(Q[0], Q[1], 0.0)
    with pytest.raises(ControllerLimitError, match="update bus 0"):
        compiled.lower(Q[0], Q[1], 0.5)


def test_a_frame_update_is_an_update():
    assert check(_lowered(left_turned), BUS) == [
        _violation("frame_update", 1, 16, "frame_update", 0, 16, 0)
    ]


@pulse.kernel
def apart(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(24, 0.1))
    shift_phase(d.tone, 0.5)
    shift_phase(e.tone, 0.5)
    drive(d, gaussian(16, 0.1, 4.0))
    drive(e, gaussian(16, 0.1, 4.0))


def test_the_cycles_per_update_are_the_controller_s_own():
    lowered = _lowered(apart)
    buses = [UpdateBus(drive_lines=[0, 1], cycles_per_update=6)]
    # 8 cycles apart on the 2 GHz program clock, 4 on a 1 GHz controller.
    assert check(lowered, Controller(update_buses=buses)) == []
    (found,) = check(lowered, Controller(clock_ghz=1.0, update_buses=buses))
    assert "the drive on line 1 at 12 updates its tone 4 cycles after the drive on line 0 at 8" in (
        found
    )


@pulse.kernel
def in_arms(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    ro = get_readout_line(q)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    m = readout(ro, square(40, 0.05))
    sync(ro, d, e)
    if m:
        shift_phase(d.tone, 0.5)
        drive(d, gaussian(16, 0.1, 4.0))
    else:
        shift_phase(e.tone, 0.5)
        drive(e, gaussian(16, 0.1, 4.0))


def test_updates_in_the_two_arms_of_a_branch_never_meet_on_the_bus():
    assert check(_lowered(in_arms), BUS) == []


@pulse.kernel
def turning_loop(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    for _ in range(100):
        drive(d, square(16, 0.1))
        drive(e, square(16, 0.1))
        shift_phase(d.tone, 0.1)
        shift_phase(e.tone, 0.1)
        sync(d, e)


def test_a_rolled_loop_is_checked_at_every_iteration():
    rolled = _lowered(turning_loop, unroll_threshold=0)
    unrolled = _lowered(turning_loop, unroll_threshold=10**6)
    found = check(rolled, BUS)
    # 99 iterations take the turns of the one before; the last's are frame updates.
    assert len(found) == 100
    assert "the frame_update on line 1 at 1600" in found[-1]
    assert found == check(unrolled, BUS)
    assert found[0] == _violation("drive", 1, 16, "drive", 0, 16, 0)


@pulse.kernel
def three_turns(q, r):
    d, ro, e = get_drive_line(q), get_readout_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    readout(ro, square(16, 0.05))
    drive(e, square(16, 0.1))
    shift_phase(d.tone, 0.5)
    shift_phase(ro.tone, 0.5)
    shift_phase(e.tone, 0.5)
    drive(d, gaussian(16, 0.1, 4.0))
    readout(ro, square(16, 0.05))
    drive(e, gaussian(16, 0.1, 4.0))


def test_each_controller_checks_the_buses_of_its_own_lines():
    def system(first, second):
        return ControlSystem(
            controllers=[
                Controller(drive_lines=[0], readout_lines=[0], update_buses=first),
                Controller(drive_lines=[1], readout_lines=[1], update_buses=second),
            ]
        )

    def compile_on(machine):
        return pulse.compile(three_turns, schedule="asap", control_system=machine).lower(Q[0], Q[1])

    # A bus reaches only its controller's lines: the drive of qudit 1 plays elsewhere.
    compile_on(system([{"drive_lines": [0, 1], "cycles_per_update": 8}], []))
    with pytest.raises(ControllerLimitError) as caught:
        compile_on(system([{"drive_lines": [0], "readout_lines": [0], "cycles_per_update": 8}], []))
    (violation,) = caught.value.violations
    assert violation.startswith(
        "controllers[0]: update bus 0 (drive line of qudit 0 and readout line of qudit 0): "
    )
    assert "at 16 updates its tone 0 cycles after" in violation


@pulse.kernel
def turns_on_every_line(*qs):
    drives = []
    for q in qs:
        drives.append(get_drive_line(q))
    for d in drives:
        drive(d, square(16, 0.1))
    for d in drives:
        shift_phase(d.tone, 0.5)
        drive(d, gaussian(16, 0.1, 4.0))


class _Passes(list):
    """A list that counts the passes made over it."""

    passes = 0

    def __iter__(self):
        _Passes.passes += 1
        return super().__iter__()


def _bus_reads(count, monkeypatch, listed=True):
    """Compiling and exporting every controller of *count*, two qudits each
    and a bus per line: the events read through another controller's view
    of them (``_SeenBy``), the passes over the updates per bus check, and
    the exports."""
    from cudaq_pulse import _system
    from cudaq_pulse.quantum_systems import PhysicalQudit

    def buses(lines):
        return [UpdateBus(drive_lines=[q], cycles_per_update=8) for q in lines]

    controllers = [
        Controller(drive_lines=[2 * k, 2 * k + 1], update_buses=buses([2 * k, 2 * k + 1]))
        for k in range(count)
    ]
    if not listed:
        controllers.append(Controller(update_buses=buses([0, 1])))

    qs = pulse.quantum_system(
        name="buses",
        clock_ghz=1.0,
        qudits={
            q: PhysicalQudit(q, 5.0e9 + 1.0e7 * q, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for q in range(2 * count)
        },
        control_system=ControlSystem(controllers=controllers),
    )
    counts = {"seen": 0, "checks": 0}
    seen, updates = _system._SeenBy._seen, controller_module._updates

    def counted_seen(self, e):
        counts["seen"] += 1
        return seen(self, e)

    def counted_updates(*args):
        counts["checks"] += 1
        found = updates(*args)
        return None if found is None else _Passes(found)

    monkeypatch.setattr(_system._SeenBy, "_seen", counted_seen)
    monkeypatch.setattr(controller_module, "_updates", counted_updates)
    _Passes.passes = 0
    lowered = pulse.compile(turns_on_every_line, schedule="asap", quantum_system=qs).lower(
        *(qs.qudits[q] for q in range(2 * count))
    )
    exports = [lowered.export_to_controller(controller=k) for k in range(len(controllers))]
    monkeypatch.undo()
    return counts["seen"], _Passes.passes / counts["checks"], exports


def test_each_controller_s_bus_check_reads_its_own_updates_once(monkeypatch):
    # A controller's bus check reads the updates on its lines, not every
    # event of the program through its view of them, and makes one pass over
    # them whatever its number of buses.
    for count in (4, 16):
        seen, passes, exports = _bus_reads(count, monkeypatch)
        events = sum(len(e["events"]) for e in exports)
        assert events == 4 * count
        assert seen <= events
        assert passes == 1
    # A controller with buses that lists no lines has every line on its
    # buses, another's too, and reads them through its view of every event.
    seen, passes, exports = _bus_reads(4, monkeypatch, listed=False)
    assert seen >= sum(len(e["events"]) for e in exports)
    assert passes == 1


def test_exports_list_the_buses_and_descriptions_read_them_back():
    machine = ControlSystem(controllers=[BUS])
    lowered = pulse.compile(same_tones, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    # As a system file states them.
    listed: list[Any] = [{"drive_lines": [0, 1], "readout_lines": [], "cycles_per_update": 8}]
    assert lowered.export_to_controller()["limits"]["update_buses"] == listed
    assert lowered.export_to_controller(version=2)["controller"]["update_buses"] == listed
    again = Controller(**BUS.as_dict())
    assert again == BUS and hash(again) == hash(BUS)
    assert Controller(update_buses=listed) == BUS
    assert pickle.loads(pickle.dumps(BUS)) == BUS
    loaded = pulse.controller(
        "reference.controller", drive_lines=[0, 1], readout_lines=[0, 1], update_buses=listed
    )
    assert loaded.update_buses == BUS.update_buses
    wired = Controller(drive_lines=[0, 1], readout_lines=[0, 1], update_buses=listed)
    qs = ladder_target(2, control_system=ControlSystem(controllers=[wired]))
    assert pulse.QuantumSystem.from_dict(qs.as_dict()).control_system == qs.control_system


@pytest.mark.parametrize(
    ("buses", "error", "message"),
    [
        ([{"drive_lines": []}], pulse.InvalidValueError, "UpdateBus lists no lines"),
        ([{"drive_lines": [0], "cycles_per_update": 0}], pulse.InvalidValueError, "at least 1"),
        ([{"drive_lines": [0, 0]}], pulse.InvalidValueError, "lists a carrier twice"),
        ([{"readout_lines": [-1]}], pulse.InvalidValueError, "carrier indices"),
        ([{"lines": [0]}], pulse.InvalidValueError, "unexpected keyword argument 'lines'"),
        (
            [UpdateBus(drive_lines=[0]), UpdateBus(drive_lines=[0, 1])],
            pulse.InvalidValueError,
            "the drive line of qudit 0 is on another bus already",
        ),
        (UpdateBus(drive_lines=[0]), pulse.InvalidTypeError, "is a list of"),
        ([[0, 1]], pulse.InvalidTypeError, "is not a cudaq_pulse.controller.UpdateBus"),
    ],
)
def test_a_bad_bus_is_refused(buses, error, message):
    with pytest.raises(error, match=message):
        Controller(update_buses=buses)


@pytest.mark.parametrize(
    ("bus", "field"),
    [
        ({"drive_lines": 0}, "drive_lines"),
        ({"drive_lines": [0.5]}, "drive_lines"),
        ({"drive_lines": ["q0"]}, "drive_lines"),
        ({"readout_lines": [True]}, "readout_lines"),
        ({"drive_lines": [0], "cycles_per_update": "8"}, "cycles_per_update"),
        ({"drive_lines": [0], "cycles_per_update": True}, "cycles_per_update"),
    ],
)
def test_a_bus_field_of_the_wrong_type_is_refused_even_in_a_mapping(bus, field):
    with pytest.raises(pulse.InvalidTypeError, match=field):
        UpdateBus(**bus)
    with pytest.raises(pulse.InvalidTypeError, match=rf"update_buses\[1\]: UpdateBus\.{field}"):
        Controller(update_buses=[{"drive_lines": [7]}, bus])


# ── Spacing ─────────────────────────────────────────────────────────────────

SPACED = Controller(
    update_buses=[UpdateBus(drive_lines=[0, 1], cycles_per_update=8)], space_updates=True
)


def _spaced(kernel, controller=SPACED, **options):
    machine = ControlSystem(controllers=[controller])
    return pulse.compile(kernel, schedule="asap", control_system=machine, **options).lower(
        Q[0], Q[1]
    )


def _starts(lowered, kind="drive"):
    return [
        (e["line"], e["start_cycles"])
        for e in lowered.export_to_controller()["events"]
        if e["kind"] == kind
    ]


def test_spacing_is_asked_for_and_holds_the_later_update_back():
    assert SPACED.as_dict()["space_updates"] is True
    assert "space_updates" not in Controller().as_dict()
    assert Controller(**SPACED.as_dict()) == SPACED
    with pytest.raises(pulse.InvalidValueError, match="space_updates must be a bool"):
        Controller(space_updates=1)  # type: ignore[arg-type]
    with pytest.raises(ControllerLimitError, match="update bus 0"):
        _spaced(turned_together, BUS)
    lowered = _spaced(turned_together)
    assert _starts(lowered) == [(0, 0), (1, 0), (0, 16), (1, 24)]
    assert check(lowered, SPACED) == []
    assert lowered.export_to_controller()["limits"]["space_updates"] is True


@pulse.kernel
def turned_then_synced(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(16, 0.1))
    drive(e, square(16, 0.1))
    sync(d, e)
    shift_phase(d.tone, 0.5)
    shift_phase(e.tone, 0.5)
    drive(d, gaussian(16, 0.1, 4.0))
    drive(e, gaussian(16, 0.1, 4.0))
    sync(d, e)
    drive(d, square(16, 0.1))


def test_a_held_update_moves_what_follows_it_through_syncs():
    # e's second drive waits 8 cycles, so the sync, and d's third drive, follow.
    assert _starts(_spaced(turned_then_synced)) == [(0, 0), (1, 0), (0, 16), (1, 24), (0, 40)]


def test_a_frame_update_is_held_back_too():
    lowered = _spaced(left_turned)
    assert _starts(lowered, "frame_update") == [(0, 16), (1, 24)]
    assert check(lowered, SPACED) == []


def test_a_rolled_loop_is_spaced_in_every_iteration():
    rolled = _spaced(turning_loop, unroll_threshold=0)
    assert check(rolled, SPACED) == []
    starts = _starts(rolled)
    # e's drive is one op, held back in every iteration: 8 cycles after d's.
    assert starts[:4] == [(0, 0), (1, 8), (0, 24), (1, 32)]
    assert starts[-1] == (1, 99 * 24 + 8)


def test_updates_in_the_two_arms_of_a_branch_need_no_spacing():
    spaced, plain = _spaced(in_arms), _lowered(in_arms)
    assert _starts(spaced) == _starts(plain)


def test_the_spaced_export_and_the_simulator_agree():
    lowered = _spaced(turned_then_synced)
    simulated = [(e.qudit, e.start) for e in lowered.schedule if e.kind == "drive"]
    assert simulated == [(0, 0), (1, 0), (0, 16), (1, 24), (0, 40)]
    assert len(pulse.simulate(lowered).measurements) == 0


def test_spacing_that_does_not_settle_is_an_error(monkeypatch):
    import cudaq_pulse._bus_spacing as spacing

    monkeypatch.setattr(spacing, "MAX_ROUNDS", 1)
    with pytest.raises(pulse.CompilationError, match="did not settle after 1 reschedules"):
        _spaced(turning_loop, unroll_threshold=10**6)


# ── Spacing under each schedule ─────────────────────────────────────────────

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
THREE = Controller(
    update_buses=[UpdateBus(drive_lines=[0, 1, 2], cycles_per_update=8)], space_updates=True
)


@pulse.kernel
def three_turned(a, b, c):
    lines = [get_drive_line(q) for q in (a, b, c)]
    for line in lines:
        drive(line, square(40, 0.1))
    for index, line in enumerate(lines):
        shift_phase(line.tone, 0.5 + index)
        wait(line, 20)
        drive(line, square(40, 0.1))


def _under(kernel, policy, controller=THREE, qudits=3, **options):
    machine = ControlSystem(controllers=[controller])
    compiled = pulse.compile(kernel, schedule=policy, control_system=machine, **options)
    return compiled.lower(*Q[:qudits])


def _length(lowered):
    return max(e.start_cycles + e.duration_cycles for e in lowered.schedule)


@pytest.mark.level0
@pytest.mark.parametrize("policy", POLICIES)
def test_three_updates_at_one_cycle_are_spaced_under_every_schedule(policy):
    lowered = _under(three_turned, policy)
    first = [(0, 0), (1, 8), (2, 16)] if policy.startswith("alap") else [(0, 0), (1, 0), (2, 0)]
    # The early schedules hold the later updates back; the late ones, which
    # end every line with the program, move the earlier ones ahead.
    assert _starts(lowered) == [*first, (0, 60), (1, 68), (2, 76)]
    assert _length(lowered) == 116
    assert check(lowered, THREE) == []
    # The waits that moved pulses ahead placed them and are gone: the module
    # and the export hold the kernel's three waits, each right after its
    # line's first pulse.
    assert _starts(lowered, "wait") == [(line, start + 40) for line, start in first]


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel", [turned_together, turned_then_synced, left_turned], ids=lambda k: k.__name__
)
def test_two_lines_are_spaced_under_every_schedule(kernel, policy):
    lowered = _under(kernel, policy, SPACED, 2)
    assert check(lowered, SPACED) == []
    assert _length(lowered) == _length(_under(kernel, "asap", SPACED, 2))


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("threshold", [0, 10**6], ids=["kept", "written out"])
def test_a_loop_is_spaced_under_every_schedule(policy, threshold):
    lowered = _under(turning_loop, policy, SPACED, 2, unroll_threshold=threshold)
    assert check(lowered, SPACED) == []


@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_that_settles_held_back_is_not_spaced_from_its_end(policy, monkeypatch):
    import cudaq_pulse._bus_spacing as spacing

    def fail(*args, **kwargs):
        raise AssertionError("spaced from the end")

    plain = _under(left_turned, policy, SPACED, 2)
    monkeypatch.setattr(spacing, "_from_the_end", fail)
    assert _starts(_under(left_turned, policy, SPACED, 2), "frame_update") == _starts(
        plain, "frame_update"
    )


def test_spacing_from_the_end_that_does_not_settle_keeps_the_first_error(monkeypatch):
    import cudaq_pulse._bus_spacing as spacing

    monkeypatch.setattr(spacing, "MAX_ROUNDS", 1)
    for policy in ("alap", "alap_rcp"):
        with pytest.raises(pulse.CompilationError, match="did not settle after 1 reschedules"):
            _under(three_turned, policy)


def _generated(seed):
    """Steps on three drive lines of one bus, and how often they repeat."""
    import random

    rng = random.Random(seed)
    steps = []
    for _ in range(rng.randint(4, 12)):
        kind = rng.choice(["drive", "drive", "phase", "phase", "wait", "sync", "frequency"])
        line = rng.randrange(3)
        value: Any
        if kind == "drive":
            value = rng.choice([16, 24, 40])
        elif kind == "phase":
            value = rng.choice([0.25, 0.5, 1.0])
        elif kind == "frequency":
            value = rng.choice([1e6, -2e6])
        elif kind == "wait":
            value = rng.choice([4, 8, 20])
        else:
            value = (line + rng.randint(1, 2)) % 3
        steps.append((kind, line, value))
    return steps, rng.choice([1, 1, 3])


def _generated_kernel(steps, rounds):
    def body(a, b, c):
        lines = [get_drive_line(q) for q in (a, b, c)]
        for _ in range(rounds):
            for kind, line, value in steps:
                if kind == "drive":
                    drive(lines[line], square(value, 0.1))
                elif kind == "phase":
                    shift_phase(lines[line].tone, value)
                elif kind == "frequency":
                    shift_frequency(lines[line].tone, value)
                elif kind == "wait":
                    wait(lines[line], value)
                else:
                    sync(lines[line], lines[value])

    return pulse.kernel(body, unroll_threshold=0)


def _spaced_or_refused(kernel, policy):
    try:
        return _under(kernel, policy)
    except pulse.CompilationError as error:
        assert "Controller.space_updates" in str(error)
        return None


# Generated kernels that settle only spaced from the end; 523 needs the last
# clash taken first and a change no pulse plays moved to after the pulse it
# clashed with, 16 and 207 such a change held back, 202 the first found of
# two clashes at one cycle taken.
@pytest.mark.parametrize("seed", [16, 68, 202, 207, 523])
@pytest.mark.parametrize("policy", ["alap", "alap_rcp"])
def test_generated_kernels_settle_spaced_from_the_end(seed, policy, monkeypatch):
    import cudaq_pulse._bus_spacing as spacing

    kernel = _generated_kernel(*_generated(seed))
    lowered = _under(kernel, policy)
    assert check(lowered, THREE) == []
    monkeypatch.setattr(spacing, "_from_the_end", lambda *args: None)
    with pytest.raises(pulse.CompilationError, match="Controller.space_updates"):
        _under(kernel, policy)


_SPACED_SEEDS = list(range(20))


@pytest.mark.level2
@pytest.mark.parametrize("seed", _SPACED_SEEDS)
def test_generated_kernels_are_spaced_or_refused_under_every_schedule(seed, monkeypatch):
    import cudaq_pulse._bus_spacing as spacing

    steps, rounds = _generated(seed)
    kernel = _generated_kernel(steps, rounds)
    spaced = {policy: _spaced_or_refused(kernel, policy) for policy in POLICIES}
    for lowered in spaced.values():
        assert lowered is None or (check(lowered, THREE) == [])
    # What settles held back is the program it was before spacing from the
    # end existed; the early schedules never space from the end.
    monkeypatch.setattr(spacing, "_from_the_end", lambda *args: None)
    for policy in POLICIES:
        before = _spaced_or_refused(kernel, policy)
        if before is not None or not policy.startswith("alap"):
            assert (before is None) == (spaced[policy] is None)
            assert before is None or _starts(before) == _starts(spaced[policy])


@pytest.mark.level3
def test_generated_kernels_are_spaced_or_refused_under_every_schedule_at_every_seed():
    _seeds.every_seed(
        test_generated_kernels_are_spaced_or_refused_under_every_schedule,
        range(120),
        keep="_SPACED_SEEDS",
        monkeypatch=True,
    )


@pulse.kernel
def three_turned_by(a, b, c, amplitude: float):
    lines = [get_drive_line(q) for q in (a, b, c)]
    for line in lines:
        drive(line, square(40, amplitude))
    for index, line in enumerate(lines):
        shift_phase(line.tone, 0.5 + index)
        wait(line, 20)
        drive(line, square(40, 0.1))


@pulse.classical(max_latency_ns=400)
def _first_bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def three_turned_then_called(a, b, c):
    three_turned(a, b, c)
    _first_bit.submit([readout(get_readout_line(a), square(40, 0.05))])


@pulse.kernel
def three_turned_waiting(a, b, c, length: float):
    lines = [get_drive_line(q) for q in (a, b, c)]
    for line in lines:
        drive(line, square(40, 0.1))
    for index, line in enumerate(lines):
        shift_phase(line.tone, 0.5 + index)
        wait(line, length)
        drive(line, square(40, 0.1))


# A call's values, or the simulation of a classical call, schedule the
# module again from its ops, which would not keep a pulse moved ahead: only
# the schedule that spaced the module placed it. Such a program is refused
# under the late schedules as before; the early ones hold it back.
@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel, args",
    [(three_turned_by, (0.1,)), (three_turned_then_called, ())],
    ids=["values", "classical call"],
)
def test_a_program_scheduled_again_later_is_not_spaced_from_its_end(kernel, args, policy):
    machine = ControlSystem(controllers=[THREE])
    compiled = pulse.compile(kernel, schedule=policy, control_system=machine)
    if policy.startswith("alap"):
        with pytest.raises(pulse.CompilationError, match="did not settle"):
            compiled.lower(*Q[:3], *args)
        return
    lowered = compiled.lower(*Q[:3], *args)
    assert _starts(lowered)[3:6] == [(0, 60), (1, 68), (2, 76)]
    assert check(lowered, THREE) == []


# A call whose float value sets a wait length is checked where it is made,
# so a program with one is spaced from its end under the late schedules: it
# compiles, and a call whose schedule clashes on the bus is refused. This
# one, scheduled again from its ops without the moves, clashes for every
# length; the early schedules hold its updates back for every length.
@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_with_a_float_wait_length_is_spaced_and_each_call_checked(policy):
    machine = ControlSystem(controllers=[THREE])
    compiled = pulse.compile(three_turned_waiting, schedule=policy, control_system=machine)
    for length in (0.0, 4.0, 8.0, 20.0, 36.0):
        if policy.startswith("alap"):
            with pytest.raises(ControllerLimitError, match="update bus 0"):
                compiled.lower(*Q[:3], length)
            continue
        lowered = compiled.lower(*Q[:3], length)
        assert check(lowered, THREE) == []
        shift = int(length)
        assert _starts(lowered)[3:] == [(0, 40 + shift), (1, 48 + shift), (2, 56 + shift)]


# Compiled again with only other line delays, it is spaced again the same
# way: its calls are refused, or spaced, as those of a fresh compile.
@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_with_a_float_wait_length_compiled_again_is_spaced_the_same(policy):
    traced = pulse.kernel(three_turned_waiting.__pulse_kernel_fn__)
    for delays in ({0: 1.0}, {1: 2.0}):
        machine = _bus_system(False, delays)
        calls = []
        for kernel in (traced, pulse.kernel(three_turned_waiting.__pulse_kernel_fn__)):
            compiled = pulse.compile(kernel, schedule=policy, control_system=machine)
            try:
                calls.append(_starts(compiled.lower(*Q[:3], 20.0)))
            except ControllerLimitError as error:
                calls.append(str(error))
        assert calls[0] == calls[1]
        assert isinstance(calls[0], str) == policy.startswith("alap")


@pulse.kernel
def three_turned_waiting_then_called(a, b, c, length: float):
    three_turned_waiting(a, b, c, length)
    _first_bit.submit([readout(get_readout_line(a), square(40, 0.05))])


# A classical call's simulation schedules the module again whatever its
# float values set, so a kernel with both is not spaced from its end: under
# the late schedules its compile raises as before, for every length, and no
# call is checked against the bus.
@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_with_a_float_wait_length_and_a_classical_call_is_not_spaced_from_its_end(
    policy,
):
    machine = ControlSystem(controllers=[THREE])
    compiled = pulse.compile(
        three_turned_waiting_then_called, schedule=policy, control_system=machine
    )
    for length in (0.0, 4.0, 20.0):
        if policy.startswith("alap"):
            with pytest.raises(pulse.CompilationError, match="did not settle"):
                compiled.lower(*Q[:3], length)
            continue
        assert check(compiled.lower(*Q[:3], length), THREE) == []


@pulse.kernel
def three_turned_after_a_block(a, b, c):
    _turned_block(a)
    three_turned(a, b, c)


def test_a_kernel_with_a_block_keeps_no_wait_that_moved_a_pulse():
    # A called kernel with a schedule of its own keeps the module before
    # scheduling beside the scheduled one; neither holds a removed wait.
    lowered = _under(three_turned_after_a_block, "alap")
    assert check(lowered, THREE) == []
    assert _starts(lowered)[-3:] == [(0, 84), (1, 92), (2, 100)]
    assert b"spacing_wait" not in pickle.dumps(lowered)


# ── Compiling again for other line delays ───────────────────────────────────


def _bus_system(two: bool, delays: dict[int, float]) -> ControlSystem:
    """Qudits 0 to 3 on one controller with a bus on the drive lines of 0 to
    2, or on two, each with a bus on its two drive lines; each drive line
    delayed by the ns *delays* gives by qudit."""

    def lines(qudits):
        return [DriveLine(q, delay_ns=delays.get(q, 0.0)) for q in qudits]

    if not two:
        return ControlSystem(
            controllers=[
                Controller(
                    drive_lines=lines(range(4)),
                    readout_lines=list(range(4)),
                    update_buses=[UpdateBus(drive_lines=[0, 1, 2], cycles_per_update=8)],
                    space_updates=True,
                )
            ]
        )
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=lines(qudits),
                readout_lines=list(qudits),
                update_buses=[UpdateBus(drive_lines=list(qudits), cycles_per_update=cycles)],
                space_updates=True,
                alignment_tolerance_cycles=1,
            )
            for qudits, cycles in (((0, 1), 8), ((2, 3), 12))
        ]
    )


@pulse.kernel
def _turned_inline(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))


@pulse.kernel(schedule="asap")
def _turned_block(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.7)
    drive(d, square(24, 0.1))


def _bus_program(seed: int, argument: str = "") -> tuple[pulse.Kernel, bool, list[int]]:
    """A kernel on qudits 0 to 3 of drives, phase and frequency changes,
    waits, syncs, measured branches and called kernels (inlined, or with a
    schedule of their own), its rounds kept or written out, whether it is
    on two controllers (``_bus_system``), and how often it was traced. With
    *argument* ``"amplitude"`` or ``"phase"``, the first drive's amplitude
    or the first phase change is the kernel's float argument."""
    import random

    rng = random.Random(seed)
    two = rng.random() < 0.4
    count = 4 if two else 3
    kinds = ["drive", "drive", "phase", "phase", "frequency", "wait", "sync", "branch", "call"]
    kinds += ["block"] * (rng.random() < 0.3)
    steps = []
    for _ in range(rng.randint(4, 10)):
        kind = rng.choice(kinds)
        line = rng.randrange(count)
        value: Any = None
        if kind == "drive":
            value = rng.choice([16, 24, 40])
        elif kind == "phase":
            value = rng.choice([0.25, 0.5, 1.0])
        elif kind == "frequency":
            value = rng.choice([1e6, -2e6])
        elif kind == "wait":
            value = rng.choice([4, 8, 20])
        elif kind == "sync":
            value = (line + rng.randint(1, count - 1)) % count
        elif kind == "branch":
            value = (rng.randrange(count), rng.randrange(count))
        steps.append((kind, line, value))
    rounds = rng.choice([1, 3])
    threshold = rng.choice([0, 10**6])
    traces = [0]

    takes = {"drive": argument == "amplitude", "phase": argument == "phase"}

    def steps_on(qudits, x):
        traces[0] += 1
        lines = [get_drive_line(q) for q in qudits]
        ro = get_readout_line(qudits[0])
        first = dict(takes)
        for _ in range(rounds):
            for kind, line, value in steps:
                given, first[kind] = first.get(kind), False
                if kind == "drive":
                    drive(lines[line], square(value, x if given else 0.1))
                elif kind == "phase":
                    shift_phase(lines[line].tone, x if given else value)
                elif kind == "frequency":
                    shift_frequency(lines[line].tone, value)
                elif kind == "wait":
                    wait(lines[line], value)
                elif kind == "sync":
                    sync(lines[line], lines[value])
                elif kind == "branch":
                    m = readout(ro, square(16, 0.05))
                    sync(ro, *lines)
                    if m:
                        shift_phase(lines[value[0]].tone, 0.5)
                        drive(lines[value[0]], square(16, 0.1))
                    else:
                        shift_phase(lines[value[1]].tone, 0.25)
                        drive(lines[value[1]], square(16, 0.1))
                elif kind == "call":
                    _turned_inline(qudits[line])
                else:
                    _turned_block(qudits[line])

    if argument:

        def body(a, b, c, e, x: float):
            steps_on((a, b, c, e)[:count], x)

    else:

        def body(a, b, c, e):  # type: ignore[misc]
            steps_on((a, b, c, e)[:count], None)

    return pulse.kernel(body, unroll_threshold=threshold), two, traces


def _compiled_for(kernel, policy, machine, qudits=4, values=()):
    """The bytes of *kernel* compiled for *machine* and called with
    *values*: the module, its events, and each controller's export, to it
    and to the emulator; or the error."""
    import json

    try:
        compiled = pulse.compile(kernel, schedule=policy, control_system=machine)
        lowered = compiled.lower(*Q[:qudits], *values)
    except pulse.CompilationError as error:
        return f"{type(error).__name__}: {error}", None
    controllers = range(len(machine.controllers))
    return (
        lowered.mlir(),
        repr(lowered.schedule),
        [
            json.dumps(lowered.export_to_controller(controller=k), sort_keys=True)
            for k in controllers
        ],
        [_emulator_export(lowered, k) for k in controllers],
    ), lowered


def _emulator_export(lowered, controller):
    import json

    try:
        return json.dumps(lowered.export_to_emulator(controller=controller), sort_keys=True)
    except AssertionError:
        # The export to the emulator of one of several controllers fails
        # alike for a program compiled anew (without spacing too).
        return "AssertionError"


# Traced with the first, then compiled again with each of the others.
BUS_DELAYS = ({0: 1.0}, {1: 2.0}, {}, {0: 4.0, 2: 1.5}, {0: 1.5, 3: 6.0})


def _counted(name: str) -> tuple[Any, list[int]]:
    """A body that calls the kernel *name*, and how often it was traced."""
    traces = [0]

    def three(a, b, c):
        traces[0] += 1
        three_turned(a, b, c)

    def two(a, b):
        traces[0] += 1
        same_tones(a, b)

    return (three if name == "three_turned" else two), traces


# Other delays alone schedule the kernel's trace again, and space again the
# module before spacing of one that spacing held or moved: no trace.
@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "name, qudits, spaced", [("three_turned", 3, True), ("same_tones", 2, False)]
)
def test_new_delays_alone_give_the_bytes_of_a_fresh_compile(name, qudits, spaced, policy):
    body, traces = _counted(name)
    traced = pulse.kernel(body)
    for k, delays in enumerate(BUS_DELAYS):
        machine = _bus_system(False, delays)
        before = traces[0]
        again, lowered = _compiled_for(traced, policy, machine, qudits)
        assert traces[0] - before == (k == 0)
        fresh, _ = _compiled_for(pulse.kernel(_counted(name)[0]), policy, machine, qudits)
        assert again == fresh
        assert lowered.rescheduled_for_line_delays == (k > 0)
        # Only a program that spacing moved keeps its module before spacing.
        assert (getattr(lowered, "_unspaced", None) is not None) == spaced


# A program keeps its module before spacing for a compile with other line
# delays alone; a pickle leaves it out (it pickles no native module but the
# program's own), and an unpickled program is compiled anew.
@pytest.mark.parametrize("policy", POLICIES)
def test_a_spaced_program_pickles_without_its_module_before_spacing(policy):
    import json

    body, _ = _counted("three_turned")
    machine = _bus_system(False, {0: 1.0})
    lowered = pulse.compile(pulse.kernel(body), schedule=policy, control_system=machine).lower(
        *Q[:3]
    )
    assert lowered._unspaced is not None
    back = pickle.loads(pickle.dumps(lowered))
    assert getattr(back, "_unspaced", None) is None
    assert back.mlir() == lowered.mlir()
    assert json.dumps(back.export_to_controller(), sort_keys=True) == json.dumps(
        lowered.export_to_controller(), sort_keys=True
    )


_AGAIN_SEEDS = list(range(6))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("seed", _AGAIN_SEEDS)
def test_generated_programs_compiled_again_give_the_bytes_of_a_fresh_compile(seed, policy):
    kernel, two, traces = _bus_program(seed)
    kept = False
    for delays in BUS_DELAYS:
        machine = _bus_system(two, delays)
        traced = traces[0]
        again, lowered = _compiled_for(kernel, policy, machine)
        # Traced until a compile with line delays keeps its trace; then
        # other delays alone schedule that trace again.
        assert traces[0] == traced + (not kept)
        kept = kept or (lowered is not None and bool(delays))
        # No wait that moved a pulse ahead is left (each is marked).
        assert lowered is None or "spacing_wait" not in lowered.mlir()
        fresh, _ = _compiled_for(_bus_program(seed)[0], policy, machine)
        assert again == fresh


@pytest.mark.level3
def test_generated_programs_compiled_again_give_the_bytes_of_a_fresh_compile_at_every_seed():
    _seeds.every_seed(
        test_generated_programs_compiled_again_give_the_bytes_of_a_fresh_compile,
        range(60),
        over={"policy": POLICIES},
        keep="_AGAIN_SEEDS",
    )


# A kernel with float values compiled again with only other line delays
# gives the pulses of a fresh compile under `asap` and `alap`, but not
# always its bytes: a call of a module scheduled again for other line delays
# does not fold a constant phase change into the drive after it, or merge
# back-to-back drives of one square pulse into one, as a fresh compile's
# call does. Under `rcp` and `alap_rcp`, which place a program by its drives
# and readouts, other ops can then start at other cycles.


def _calls_for(kernel, policy, machine, value):
    """*kernel* compiled for *machine* and called with *value*, or
    ``None`` when the compile refuses it."""
    try:
        return pulse.compile(kernel, schedule=policy, control_system=machine).lower(*Q[:4], value)
    except pulse.CompilationError:
        return None


def _pulses(lowered, machine):
    """The drives and readouts of each controller export of *lowered*,
    back-to-back drives of one square pulse on a tone that runs on merged
    into one, and the readouts a condition names by line and start rather
    than by event index."""
    import copy

    exports = [lowered.export_to_controller(controller=k) for k in range(len(machine.controllers))]
    named = {e["index"]: (e["line"], e["start_cycles"]) for x in exports for e in x["events"]}

    def continues(before, event, clock, native):
        keys = ("kind", "line", "tone", "amplitude", "frequency_hz", "conditions", "iteration")
        if any(before.get(k) != event.get(k) for k in keys):
            return False
        if before["end_cycles"] != event["start_cycles"]:
            return False
        if before["waveform"]["shape"] != "square" or event["waveform"]["shape"] != "square":
            return False
        if event["frequency_hz"] is None or event["phase_rad"] is None:
            # A tone a branch sets: the export gives neither drive a phase.
            return before["phase_rad"] is None
        # The later drive's phase is the earlier one's advanced by the
        # tone's offset from the line's frequency.
        offset = event["frequency_hz"] - native[event["line"]]
        ns = (event["start_cycles"] - before["start_cycles"]) / clock
        turn = event["phase_rad"] - before["phase_rad"] - 2 * math.pi * offset * ns * 1e-9
        return abs(math.remainder(turn, 2 * math.pi)) < 1e-9

    result = []
    for export in exports:
        native = {line["line"]: line["native_frequency_hz"] for line in export["lines"]}
        pulses: list[dict[str, Any]] = []
        for given in export["events"]:
            if given["kind"] not in ("drive", "readout"):
                continue
            kept = {k: v for k, v in given.items() if k not in ("index", "frame_updates")}
            event = copy.deepcopy(kept)
            for condition in event["conditions"]:
                condition["readouts"] = [named.get(i, i) for i in condition["readouts"]]
            drives = [e for e in pulses if e["kind"] == "drive" and e["line"] == event["line"]]
            before = drives[-1] if drives else None
            if before is not None and continues(before, event, export["clock_ghz"], native):
                before["end_cycles"] = event["end_cycles"]
                before["duration_cycles"] += event["duration_cycles"]
                before["waveform"]["params"]["duration"] += event["waveform"]["params"]["duration"]
                continue
            pulses.append(event)
        result.append(pulses)
    return result


def _amplitude_given(a, b, c, e, amplitude: float):
    d0, d1, d2 = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    shift_frequency(d0.tone, 2e6)
    drive(d0, square(8, 0.1))
    drive(d0, square(12, amplitude))
    drive(d2, square(8, 0.1))
    sync(d1, d2)
    drive(d1, square(16, 0.1))


def _drives(lowered):
    return [
        (e["line"], e["start_cycles"], e["duration_cycles"])
        for e in lowered.export_to_controller()["events"]
        if e["kind"] == "drive"
    ]


def test_new_delays_alone_give_a_float_amplitude_the_pulses_of_a_fresh_compile():
    traced = pulse.kernel(_amplitude_given)
    _calls_for(traced, "asap", _bus_system(False, {0: 5.0, 2: 3.0}), 0.1)
    machine = _bus_system(False, {0: 5.0, 2: 0.5})
    again = _calls_for(traced, "asap", machine, 0.1)
    fresh = _calls_for(pulse.kernel(_amplitude_given), "asap", machine, 0.1)
    assert again.rescheduled_for_line_delays and not fresh.rescheduled_for_line_delays
    assert again.schedule == fresh.schedule
    assert check(again, machine.controllers[0]) == []
    # The two drives on line 0 are two events in both: an amplitude given
    # equal to the one written does not merge them.
    assert _drives(again) == _drives(fresh) == [(0, 10, 8), (0, 18, 12), (2, 1, 8), (1, 8, 16)]
    assert _pulses(again, machine) == _pulses(fresh, machine)


_FLOAT_VALUE_SEEDS = list(range(2))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("value", ["amplitude", "phase"])
@pytest.mark.parametrize("seed", _FLOAT_VALUE_SEEDS)
def test_generated_programs_with_a_float_value_compiled_again_give_the_pulses_of_a_fresh_compile(
    seed, value, policy
):
    kernel, two, _ = _bus_program(seed, value)
    given = 0.1 if value == "amplitude" else 0.5
    for delays in BUS_DELAYS:
        machine = _bus_system(two, delays)
        again = _calls_for(kernel, policy, machine, given)
        fresh = _calls_for(_bus_program(seed, value)[0], policy, machine, given)
        assert (again is None) == (fresh is None)
        if again is None:
            continue
        assert again.schedule == fresh.schedule
        assert [check(again, c) for c in machine.controllers] == [
            check(fresh, c) for c in machine.controllers
        ]
        if policy in ("asap", "alap") or value == "phase":
            assert _pulses(again, machine) == _pulses(fresh, machine)


@pytest.mark.level3
def test_generated_programs_with_a_float_value_at_every_seed():
    _seeds.every_seed(
        test_generated_programs_with_a_float_value_compiled_again_give_the_pulses_of_a_fresh_compile,
        range(30),
        over={"value": ["amplitude", "phase"], "policy": POLICIES},
        keep="_FLOAT_VALUE_SEEDS",
    )


# ── The fast check of rolled loops ──────────────────────────────────────────


def _loops(trips: int) -> dict[str, pulse.Kernel]:
    """Kernels of rolled loops of *trips* iterations on the two lines of BUS."""

    @pulse.kernel
    def lockstep(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            drive(e, square(16, 0.1))
            shift_phase(d.tone, 0.1)
            shift_phase(e.tone, 0.1)
            sync(d, e)

    @pulse.kernel
    def apart(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        wait(e, 8)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            drive(e, square(16, 0.1))
            shift_phase(d.tone, 0.1)
            shift_phase(e.tone, 0.1)

    # Entered from another tone on d, and a turned one on e: only iteration 0 clashes.
    @pulse.kernel
    def entered(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        drive(d, square(16, 0.1), tone=d.tones[(1, 2)])
        drive(e, square(16, 0.1))
        sync(d, e)
        shift_phase(e.tone, 0.2)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            drive(e, square(16, 0.1))
            sync(d, e)

    # d leaves its frequency and comes back in every iteration: a new phase.
    @pulse.kernel
    def excursions(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            drive(e, square(16, 0.1))
            shift_frequency(d.tone, 2.0e6)
            wait(d, 40)
            shift_frequency(d.tone, -2.0e6)
            shift_phase(e.tone, 0.1)
            sync(d, e)

    @pulse.kernel
    def excursions_alone(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            drive(e, square(16, 0.1))
            shift_frequency(d.tone, 2.0e6)
            wait(d, 40)
            shift_frequency(d.tone, -2.0e6)
            sync(d, e)

    @pulse.kernel
    def nested(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.1)
            for _ in range(9):
                drive(e, square(16, 0.1))
                shift_phase(e.tone, 0.1)
            sync(d, e)

    @pulse.kernel
    def nested_quiet(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.1)
            for _ in range(9):
                drive(e, square(16, 0.1))
            sync(d, e)

    # Only what follows the loop clashes, against its last iteration's tone.
    @pulse.kernel
    def leaving(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        drive(e, square(16, 0.1))
        for _ in range(trips):
            drive(d, square(16, 0.1))
        sync(d, e)
        shift_phase(e.tone, 0.3)
        drive(d, square(16, 0.1), tone=d.tones[(1, 2)])
        drive(e, square(16, 0.1))

    @pulse.kernel
    def detuned(q, r):
        d, e = get_drive_line(q), get_drive_line(r)
        shift_frequency(d.tone, 1.0e6)
        for _ in range(trips):
            drive(d, square(16, 0.1))
            wait(d, 8)
            drive(e, square(16, 0.1))
            shift_phase(e.tone, 0.1)
            sync(d, e)

    return {
        k.__name__: k
        for k in (
            lockstep,
            apart,
            entered,
            excursions,
            excursions_alone,
            nested,
            nested_quiet,
            leaving,
            detuned,
        )
    }


def _every(lowered, limits):
    """The bus violations of a walk of every execution."""
    lines, events, *_ = controller_module._walk(lowered)
    return controller_module._bus_violations(lowered, events, limits, lines, None, None)


@pytest.mark.pairwise
@pytest.mark.parametrize("trips", [3, 40])
@pytest.mark.parametrize("cycles", [8, 20])
@pytest.mark.parametrize(
    "name",
    [
        "lockstep",
        "apart",
        "entered",
        "excursions",
        "excursions_alone",
        "nested",
        "nested_quiet",
        "leaving",
        "detuned",
    ],
)
def test_the_fast_check_of_rolled_loops_finds_what_every_execution_has(name, cycles, trips):
    kernel = _loops(trips)[name]
    limits = Controller(update_buses=[UpdateBus(drive_lines=[0, 1], cycles_per_update=cycles)])
    rolled = _lowered(kernel, unroll_threshold=0)
    unrolled = _lowered(kernel, unroll_threshold=10**6)
    every = _every(rolled, limits)
    # A loop kept rolled walks updates at one time in another order, so which
    # of them is "the one before" can differ; how many clash cannot.
    assert len(every) == len(_every(unrolled, limits))
    fast = controller_module._bus_fast(rolled, rolled._concrete(), limits)
    assert bool(fast) == bool(every)
    assert list(check(rolled, limits)) == every
    assert list(check(unrolled, limits)) == _every(unrolled, limits)


def test_the_kernels_of_the_fast_check_cover_both_verdicts():
    limits = Controller(update_buses=[UpdateBus(drive_lines=[0, 1], cycles_per_update=8)])
    found = {
        name: bool(_every(_lowered(k, unroll_threshold=0), limits))
        for name, k in _loops(40).items()
    }
    assert found == {
        "lockstep": True,
        "apart": False,
        "entered": True,
        "excursions": True,
        "excursions_alone": False,
        "nested": True,
        "nested_quiet": False,
        "leaving": True,
        "detuned": False,
    }
