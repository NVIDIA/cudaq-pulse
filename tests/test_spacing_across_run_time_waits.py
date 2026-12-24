# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A controller that issues one instruction per ``instruction_cycles`` and
idles no less than ``min_idle_cycles`` starts two operations of a line
exactly ``instruction_cycles`` apart or at least the sum apart. A wait whose
length a run gives moves what follows it by any length within its bounds,
in whole timesteps of the program, so compiling refuses a program in which
some length within the bounds starts two operations of a line at a distance
the controller cannot issue, and names those lengths; ``check`` lists the
same. A line of a controller with a clock of its own moves by a timestep's
worth of its own cycles."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

from tests._handles import ladder_target

SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]
# Two operations of a line start 24 apart or at least 32.
SPACED = {"instruction_cycles": 24, "min_idle_cycles": 8}
# The second drive of `_spaced`, with both waits at their lowest length 16.
REFUSED = (
    "line 0: drive at 188 starts 24 cycles after the drive at 164 with the waits of run-time "
    "length at their lowest lengths, and 25 to 31 cycles after it when the wait of run-time "
    "length on line 0 between them lasts 17 to 23 cycles; the controller needs exactly 24 or "
    "at least 32"
)


@pulse.classical(max_latency_ns=50, link="service")
def gap(outcome: pulse.Bits) -> int:
    return 23


@pulse.classical(max_latency_ns=50, link="service", latency_mode="blocking")
def gap_when_it_comes(outcome: pulse.Bits) -> int:
    return 23


def _system(controllers: int = 1, **limits):
    """Qudits 0 and 1, on one controller or one each, with *limits*."""
    if controllers == 1:
        made = [pulse.Controller(**limits)]
        more = {}
    else:
        slow = {"peer_latency_cycles": 5, "clock_skew_cycles": 3, "alignment_tolerance_cycles": 3}
        made = [
            pulse.Controller(drive_lines=[q], readout_lines=[q], **slow, **limits) for q in (0, 1)
        ]
        more = {"reference_clock_ghz": 0.25}
    system = pulse.ControlSystem(controllers=made, links={"service": Link(fixed_ns=4)}, **more)
    return ladder_target(2, control_system=system)


def _spaced(bounds, rounds: int = 1, unroll_threshold: int = 10**6):
    """An answer, then a wait of the answer's length within *bounds*, a
    drive, another such wait and a drive on one line, *rounds* times: the
    second wait alone lies between the two drives, under every policy."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def spaced(q):
        d, r = get_drive_line(q), get_readout_line(q)
        for _ in range(rounds):
            outcome = readout(r, square(40, 0.05))
            length = gap.submit([outcome]).result()
            sync(d, r)
            wait(d, length, bounds=bounds)
            drive(d, square(8, 0.1))
            wait(d, length, bounds=bounds)
            drive(d, square(8, 0.1))

    return spaced


def _refused(kernel, qpu, schedule, *qudits) -> str:
    with pytest.raises(ControllerLimitError) as refused:
        pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
            *(qpu.qudits[q] for q in qudits or (0,))
        )
    # The message is wrapped one violation a line.
    return " ".join(str(refused.value).split())


def _lower(kernel, qpu, schedule="asap"):
    return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(qpu.qudits[0])


@pytest.mark.parametrize(
    "schedule",
    [s if s in ("asap", "alap") else pytest.param(s, marks=pytest.mark.level1) for s in SCHEDULES],
)
@pytest.mark.level0
def test_lengths_within_the_bounds_that_break_the_spacing_are_refused(schedule):
    text = _refused(_spaced((16, 64)), _system(**SPACED), schedule)
    assert text == f"the program exceeds the controller's limits: {REFUSED}"


@pytest.mark.parametrize("bounds", [(24, 64), (16, 16)])
@pytest.mark.level0
def test_bounds_whose_every_length_fits_compile(bounds):
    lowered = _lower(_spaced(bounds), _system(**SPACED))
    assert list(check(lowered)) == []


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_wait_without_a_highest_length_is_refused(schedule):
    text = _refused(_spaced((16, None)), _system(**SPACED), schedule)
    assert text.endswith(REFUSED)


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_controller_that_needs_no_idle_issues_every_longer_distance(schedule):
    lowered = _lower(_spaced((16, None)), _system(instruction_cycles=24), schedule)
    assert list(check(lowered)) == []


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_check_lists_what_compiling_refuses(schedule):
    qpu = _system()
    lowered = _lower(_spaced((16, 64)), qpu, schedule)
    assert list(check(lowered, pulse.Controller(**SPACED))) == [REFUSED]


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_kept_loop_is_refused_as_its_rounds_written_out(schedule):
    qpu = _system(**SPACED)
    kept = _refused(_spaced((16, 64), rounds=3, unroll_threshold=0), qpu, schedule)
    written = _refused(_spaced((16, 64), rounds=3), qpu, schedule)
    assert kept == written
    assert kept.count("lasts 17 to 23 cycles") == 3


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_an_answer_taken_when_it_comes_moves_what_follows(schedule):
    @pulse.kernel
    def taken(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(40, 0.05))
        future = gap_when_it_comes.submit([outcome])
        drive(d, square(8, 0.1))
        wait(d, 16)
        x = future.result()
        sync(d, r)
        if x:
            drive(d, square(8, 0.1))

    qpu = _system(**SPACED)
    if schedule in ("asap", "rcp"):
        # The first drive starts the program, far from the answer.
        assert list(check(_lower(taken, qpu, schedule))) == []
        return
    assert _refused(taken, qpu, schedule).endswith(
        "line 0: drive at 148 starts 24 cycles after the drive at 124 with the waits of run-time "
        "length at their lowest lengths, and 25 to 31 cycles after it when the wait for an answer "
        "on link 0 between them lasts 1 to 7 cycles; the controller needs exactly 24 or at least 32"
    )


@pytest.mark.parametrize("lowest", [5, 13])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_line_of_another_controller_that_a_sync_holds(schedule, lowest):
    @pulse.kernel
    def both(a, b):
        d, r, e = get_drive_line(a), get_readout_line(a), get_drive_line(b)
        outcome = readout(r, square(40, 0.05))
        length = gap.submit([outcome]).result()
        sync(d, r)
        wait(d, length, bounds=(0, 64))
        sync(d, e)
        drive(e, square(8, 0.1))
        wait(d, length, bounds=(lowest, 64))
        sync(d, e)
        drive(e, square(8, 0.1))

    qpu = _system(2, **SPACED)
    if lowest == 13:
        # 32 cycles apart at the lowest length: every longer one fits.
        lowered = pulse.compile(both, quantum_system=qpu, schedule=schedule).lower(*qpu.qudits[:2])
        assert list(check(lowered)) == []
        return
    assert _refused(both, qpu, schedule, 0, 1).endswith(
        "controllers[1]: line 2: drive at 183 starts 24 cycles after the drive at 159 with the "
        "waits of run-time length at their lowest lengths, and 25 to 31 cycles after it when the "
        "wait of run-time length on line 0 between them lasts 6 to 12 cycles; the controller needs "
        "exactly 24 or at least 32"
    )


# A kept loop of more rounds than a check walks one by one (64).
@pytest.mark.parametrize("controllers", [1, 2])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("where", ["in each round", "before the loop"])
def test_a_long_kept_loop_is_refused_as_written_out(where, schedule, controllers):
    def rounds_of(unroll_threshold):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def rounds(q):
            d, r = get_drive_line(q), get_readout_line(q)
            outcome = readout(r, square(40, 0.05))
            length = gap.submit([outcome]).result()
            sync(d, r)
            wait(d, length, bounds=(0, 64))
            drive(d, square(8, 0.1))
            if where == "before the loop":
                wait(d, length, bounds=(16, 64))
            for _ in range(100):
                if where == "in each round":
                    wait(d, length, bounds=(16, 64))
                drive(d, square(8, 0.1))
                if where == "before the loop":
                    wait(d, 24)

        return rounds

    qpu = _system(controllers, **SPACED)
    kept = _refused(rounds_of(0), qpu, schedule)
    assert kept == _refused(rounds_of(10**6), qpu, schedule)
    if where == "before the loop":
        assert kept.count("lasts 17 to 23 cycles") == 1
    else:
        # Ten violations are listed, then how many more.
        assert kept.count("lasts 17 to 23 cycles") == 10
        assert kept.endswith("... and 90 more")


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_only_the_lengths_up_to_the_highest_are_named(schedule):
    text = _refused(_spaced((16, 20)), _system(**SPACED), schedule)
    assert text.endswith(
        "and 25 to 28 cycles after it when the wait of run-time length on line 0 between them "
        "lasts 17 to 20 cycles; the controller needs exactly 24 or at least 32"
    )


@pytest.mark.parametrize("bounds", [(16, 64), (24, 64), (16, 16), (16, 20), (16, None), (8, 15)])
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_compiling_refuses_what_the_walk_lists(monkeypatch, schedule, bounds):
    """The native check measures the lowest lengths alone; compiling walks
    a program it passes whose waits can last longer."""
    import cudaq_pulse.controller as controller

    qpu = _system()
    lowered = _lower(_spaced(bounds), qpu, schedule)
    limits = pulse.Controller(**SPACED)
    # (8, 15) breaks the spacing at the lowest lengths already.
    assert bool(controller._native_check(lowered, limits)) == (bounds == (8, 15))
    with monkeypatch.context() as patch:
        patch.setattr(controller, "_found_natively", lambda *args, **kwargs: True)
        walked = list(check(lowered, limits))
    assert list(check(lowered, limits)) == walked
    assert bool(walked) == (bounds != (24, 64) and bounds != (16, 16))


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_refusal_states_the_first_distance_that_breaks_the_spacing(schedule):
    with pytest.raises(ControllerLimitError) as refused:
        _lower(_spaced((16, 64)), _system(**SPACED), schedule)
    (entry,) = refused.value.exceeded
    assert (entry["limit"], entry["line"], entry["value"], entry["bound"]) == (
        "min_idle_cycles",
        0,
        25,
        32,
    )


def test_a_program_without_waits_of_run_time_length_never_reaches_the_rule(monkeypatch):
    import cudaq_pulse._run_time_spacing as rule

    def reached(*args, **kwargs):
        raise AssertionError("reached")

    monkeypatch.setattr(rule, "moves", reached)

    @pulse.kernel
    def fixed(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(40, 0.05))
        length = gap.submit([outcome]).result()
        sync(d, r)
        drive(d, square(8, 0.1))
        wait(d, 16)
        drive(d, square(8, 0.1))
        wait(d, length, bounds=(16, 16))
        drive(d, square(8, 0.1))

    for schedule in SCHEDULES:
        assert list(check(_lower(fixed, _system(**SPACED), schedule))) == []
        assert list(check(_lower(_spaced((16, 64)), _system(instruction_cycles=24)))) == []


def test_a_call_whose_float_value_sets_a_length_is_refused_alike():
    """A float wait length is checked call by call, after the native check
    of the call's values: that check measures the longer lengths too, and
    refuses the call as compiling refuses the length written in."""

    @pulse.kernel
    def waits(q, tau: float):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(40, 0.05))
        length = gap.submit([outcome]).result()
        sync(d, r)
        wait(d, tau)
        drive(d, square(8, 0.1))
        wait(d, length, bounds=(16, 64))
        drive(d, square(8, 0.1))

    @pulse.kernel
    def fixed(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(40, 0.05))
        length = gap.submit([outcome]).result()
        sync(d, r)
        wait(d, 16)
        drive(d, square(8, 0.1))
        wait(d, length, bounds=(16, 64))
        drive(d, square(8, 0.1))

    qpu = _system(**SPACED)
    refused = (
        "line 0: drive at 164 starts 24 cycles after the drive at 140 with the waits of "
        "run-time length at their lowest lengths, and 25 to 31 cycles after it when the wait of "
        "run-time length on line 0 between them lasts 17 to 23 cycles; the controller needs "
        "exactly 24 or at least 32"
    )
    assert _refused(fixed, qpu, "alap").endswith(refused)
    compiled = pulse.compile(waits, quantum_system=qpu, schedule="alap")
    with pytest.raises(ControllerLimitError) as caught:
        compiled.lower(qpu.qudits[0], 16.0)
    assert " ".join(str(caught.value).split()).endswith(refused)


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_wait_that_moves_its_own_line_from_issue_on_needs_no_walk(monkeypatch, schedule):
    """Two operations a wait of its own line separates start further apart
    than its lowest length: from instruction_cycles on, no longer length
    breaks the spacing, so the check walks nothing more."""
    import cudaq_pulse._run_time_spacing as rule

    def reached(*args, **kwargs):
        raise AssertionError("reached")

    monkeypatch.setattr(rule, "unrolled", reached)
    monkeypatch.setattr(rule, "rolled", reached)
    lowered = _lower(_spaced((24, 64)), _system(**SPACED), schedule)
    assert list(check(lowered)) == []


# Own clocks and timesteps. Qudits 0 and 1 on a controller with `limits`
# at `own` GHz, 2 and 3 on one at `other` GHz (none when it is the
# program clock and `own` is too); the program clock is `program` GHz.
def _clocked(program, own, other=None, **limits):
    made = [pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], clock_ghz=own, **limits)]
    if other is not None or own != program:
        made.append(
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], clock_ghz=other or program)
        )
    system = pulse.ControlSystem(controllers=made, links={"service": Link(fixed_ns=4)})
    return ladder_target(4, control_system=system, clock_ghz=program)


def _two_drives(length, bounds):
    """A readout of 48 cycles and its answer, then two drives of *length*
    with a wait of the answer's length within *bounds* between them."""

    @pulse.kernel
    def two(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(48, 0.05))
        cycles = gap.submit([outcome]).result()
        sync(d, r)
        drive(d, square(length, 0.1))
        wait(d, cycles, bounds=bounds)
        drive(d, square(length, 0.1))

    return two


@pytest.mark.parametrize(
    ("clocks", "limits", "length", "bounds", "refused"),
    [
        # 2/3 of a cycle each: a timestep of 3 program cycles moves the
        # second drive 2 of the controller's 12 + 2 cycles; 14 is issued.
        ((3.0, 2.0), {"instruction_cycles": 12, "min_idle_cycles": 2}, 9, (9, 30), None),
        (
            (3.0, 2.0),
            {"instruction_cycles": 12, "min_idle_cycles": 3},
            9,
            (9, 30),
            "drive at 146 starts 12 cycles after the drive at 134 with the waits of run-time "
            "length at their lowest lengths, and 14 cycles after it when the wait of run-time "
            "length on line 0 between them lasts 12 cycles, in timesteps of 3 cycles; the "
            "controller needs exactly 12 or at least 15",
        ),
        # Half a cycle each: timesteps of 2 program cycles, 1 of its own.
        (
            (1.0, 0.5),
            {"instruction_cycles": 12, "min_idle_cycles": 4},
            8,
            (16, 40),
            "drive at 59 starts 12 cycles after the drive at 47 with the waits of run-time "
            "length at their lowest lengths, and 13 to 15 cycles after it when the wait of "
            "run-time length on line 0 between them lasts 18 to 22 cycles, in timesteps of 2 "
            "cycles; the controller needs exactly 12 or at least 16",
        ),
        # A line on the program clock moves in the timesteps of the slower
        # controller beside it: 2 cycles, and 26 is issued.
        ((1.0, 1.0, 0.5), {"instruction_cycles": 24, "min_idle_cycles": 2}, 8, (16, 40), None),
        (
            (1.0, 1.0, 0.5),
            {"instruction_cycles": 24, "min_idle_cycles": 3},
            8,
            (16, 40),
            "drive at 118 starts 24 cycles after the drive at 94 with the waits of run-time "
            "length at their lowest lengths, and 26 cycles after it when the wait of run-time "
            "length on line 0 between them lasts 18 cycles, in timesteps of 2 cycles; the "
            "controller needs exactly 24 or at least 27",
        ),
        # Timesteps of 4 cycles: 28 is the first longer distance.
        (
            (1.0, 1.0),
            {"instruction_cycles": 24, "min_idle_cycles": 4, "cycles_per_timestep": 4},
            8,
            (16, 40),
            None,
        ),
        (
            (1.0, 1.0),
            {"instruction_cycles": 24, "min_idle_cycles": 8, "cycles_per_timestep": 4},
            8,
            (16, 40),
            "drive at 120 starts 24 cycles after the drive at 96 with the waits of run-time "
            "length at their lowest lengths, and 28 cycles after it when the wait of run-time "
            "length on line 0 between them lasts 20 cycles, in timesteps of 4 cycles; the "
            "controller needs exactly 24 or at least 32",
        ),
    ],
)
def test_a_line_moves_in_timesteps_of_its_own_cycles(clocks, limits, length, bounds, refused):
    qpu = _clocked(*clocks, **limits)
    kernel = _two_drives(length, bounds)
    if refused is None:
        lowered = pulse.compile(kernel, quantum_system=qpu, schedule="alap").lower(qpu.qudits[0])
        assert list(check(lowered)) == []
        return
    assert _refused(kernel, qpu, "alap").endswith(refused)


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("rounds", [10**8, 10**9])
def test_a_kept_loop_of_any_rounds_is_refused_at_once(rounds, schedule):
    """The refusal of a kept loop counts its rounds past the first ten; it
    does not walk them."""
    import time

    @pulse.kernel(unroll_threshold=0)
    def kept(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(40, 0.05))
        length = gap.submit([outcome]).result()
        sync(d, r)
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            wait(d, length, bounds=(16, 64))

    qpu = _system(**SPACED)
    began = time.perf_counter()
    text = _refused(kept, qpu, schedule)
    assert time.perf_counter() - began < 5
    assert text.count("lasts 17 to 23 cycles") == 10
    # Under asap and rcp the first drive starts before the answer is due.
    assert text.endswith(f"... and {rounds - (11 if schedule.startswith('alap') else 12)} more")


@pytest.mark.parametrize(("answer", "waited"), [(16, 16), (17, 18), (18, 18), (19, 20)])
def test_an_answer_between_two_timesteps_waits_until_the_next(answer, waited):
    """With a controller at half the program clock the lines move in
    timesteps of 2 cycles: the run rounds a waited answer up to one, so an
    emulated shot ends on the grid the spacing check counts on."""
    from cudaq_pulse.classical import emulation

    @pulse.classical(max_latency_ns=50, link="service")
    def given(outcome: pulse.Bits) -> int:
        return answer

    @pulse.kernel
    def two(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(48, 0.05))
        cycles = given.submit([outcome]).result()
        sync(d, r)
        drive(d, square(8, 0.1))
        wait(d, cycles, bounds=(16, 40))
        drive(d, square(8, 0.1))

    qpu = _clocked(1.0, 1.0, 0.5, instruction_cycles=24, min_idle_cycles=2)
    lowered = pulse.compile(two, quantum_system=qpu, schedule="alap").lower(qpu.qudits[0])
    run = emulation.emulate(
        lowered, shots_count=1, seed=1, transport=emulation.Transport(fixed_ns=1, jitter_ns=0)
    )
    # The second drive ends 8 cycles after the wait, which starts at 102.
    assert list(run.ends_ns) == [102.0 + waited + 8]


@pytest.mark.parametrize("answer", [3, 16, 17, 18, 19, 38, 39, 40, 41])
def test_the_run_and_the_emulator_round_an_answer_alike(answer):
    """The length a controller computes from the exported expression, held
    to the wait's bounds, is the whole timesteps the emulated shot waits:
    the answer rounded up to a timestep of 2 cycles, then held to them."""
    from cudaq_pulse.classical import emulation
    from cudaq_pulse.controller import evaluate_expression

    @pulse.classical(max_latency_ns=50, link="service")
    def given(outcome: pulse.Bits) -> int:
        return answer

    @pulse.kernel
    def two(q):
        d, r = get_drive_line(q), get_readout_line(q)
        outcome = readout(r, square(48, 0.05))
        cycles = given.submit([outcome]).result()
        sync(d, r)
        drive(d, square(8, 0.1))
        wait(d, cycles, bounds=(16, 40))
        drive(d, square(8, 0.1))

    qpu = _clocked(1.0, 1.0, 0.5, instruction_cycles=24, min_idle_cycles=2)
    lowered = pulse.compile(two, quantum_system=qpu, schedule="alap").lower(qpu.qudits[0])
    events = lowered.export_to_controller(controller=0)["events"]
    [called] = [e["index"] for e in events if e["kind"] == "answer"]
    [waited] = [e for e in events if e["kind"] == "wait"]
    length = evaluate_expression(waited["length"], answers={called: [answer]})
    length = min(max(length, waited["min_cycles"]), waited["max_cycles"])
    assert length == min(max(-(-answer // 2) * 2, 16), 40)
    run = emulation.emulate(
        lowered, shots_count=1, seed=1, transport=emulation.Transport(fixed_ns=1, jitter_ns=0)
    )
    assert list(run.ends_ns) == [waited["start_cycles"] + length + 8]
