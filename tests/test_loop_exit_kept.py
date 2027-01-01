# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop left at run time on a control system that can leave a counted loop
early: a plain ``break`` on a readout is kept. The loop is left where the
break is; what follows it is placed for the loop left in its first round and
moves later as more rounds run.
"""

from __future__ import annotations

import inspect

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.compiler import Leave, Pulse
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
)

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]


@pulse.kernel
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


def _controller(**fields):
    return pulse.Controller(drive_lines=[0], readout_lines=[0], **fields)


def _on(controller):
    return pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(controllers=[controller]),
        }
    )


def test_the_loop_is_kept_and_left_where_the_break_is():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (loop,) = program.timing.loops
    assert loop.trips == 8 and loop.leave_cycles == 600
    (left,) = program.timing.breaks
    assert left.cause == "loop_exit"
    # What follows is placed for the loop left in its first round, 600 cycles
    # in; at the latest the budget of 8 rounds of 680 cycles runs out.
    assert left.bounds_cycles == (600, 8 * 680)
    assert left.shift_cycles == (0, 8 * 680 - 600)
    assert "loop left at run time: 1 to 8 rounds" in str(program.timing)


def test_the_export_refuses_and_detail_lists_the_leave_point():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    for version in (1, 2):
        with pytest.raises(pulse.UnsupportedError, match="leaves a loop at run time"):
            program.export_to_controller(version=version)
    with pytest.raises(pulse.UnsupportedError, match="leaves a loop at run time"):
        program.export_to_emulator()
    leaves = [event for event in program.detail().events if isinstance(event, Leave)]
    assert [event.start_cycles for event in leaves] == [600 + 680 * k for k in range(8)]
    assert all(not event.runs_out for event in leaves)


def test_a_run_stops_measuring_once_it_reads_zero():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    records = np.asarray(pulse.simulate(program, levels=2, shots_count=200, seed=7).records)
    for row in records.tolist():
        ran = [level for level in row if level != -1]
        assert row == ran + [-1] * (len(row) - len(ran))
        # Every round before the last read one; the last read zero, unless
        # the budget ran out.
        assert all(level == 1 for level in ran[:-1])


def test_a_controller_that_cannot_leave_a_loop_refuses_it_by_name():
    lacking = _controller(supports=[c for c in pulse.Capability if c != "loop_exit"])
    system = _on(lacking)
    with pytest.raises(ControllerLimitError, match="needs 'loop_exit'") as refused:
        pulse.compile(reset_until_zero, quantum_system=system).lower(system.qudits[0], 8)
    # Named once, not once per round.
    assert str(refused.value).count("needs 'loop_exit'") == 1
    # Said what to do instead, it compiles there.
    assert pulse.compile(reset_until_zero, quantum_system=system, loop_exit="run_out").lower(
        system.qudits[0], 8
    )


@pulse.kernel
def reset_nine_times(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


def test_more_loops_left_at_run_time_than_the_schedule_counts_are_refused():
    # The times of what follows such loops are counted for each set of them
    # that runs out, at most 2**8 sets.
    program = pulse.compile(reset_nine_times, quantum_system=QS)
    with pytest.raises(pulse.CompilationError, match="more than 8 loops in this kernel") as refused:
        program.lower(Q0, 2)
    assert refused.value.code == "limit_exceeded"
    # Said what to do instead, it compiles.
    run_out = pulse.compile(reset_nine_times, quantum_system=QS, loop_exit="run_out")
    assert run_out.lower(Q0, 2).timing.exact


def test_loop_exit_cycles_delay_what_follows_the_loop():
    def lowered(controller):
        system = _on(controller)
        return pulse.compile(reset_until_zero, quantum_system=system).lower(system.qudits[0], 8)

    slow = _controller(loop_exit_cycles=8)
    assert slow.as_dict()["loop_exit_cycles"] == 8
    assert "loop_exit_cycles" not in _controller().as_dict()
    plain, later = lowered(_controller()), lowered(slow)
    assert later.timing.loops[0].leave_cycles == plain.timing.loops[0].leave_cycles
    # The drive after the loop: placed for the loop left in its first round.
    assert plain.schedule[-1].start_cycles == 600
    assert later.schedule[-1].start_cycles == 600 + 8
    # Run out, the loop ends where it ends either way.
    assert later.timing.breaks[0].shift_cycles[1] + 8 == plain.timing.breaks[0].shift_cycles[1]


@pytest.mark.parametrize("cycles", [-1, 1.5])
def test_loop_exit_cycles_are_whole_and_not_negative(cycles):
    with pytest.raises((ValueError, TypeError)):
        _controller(loop_exit_cycles=cycles)


@pytest.mark.parametrize("budget", [1, 2])
def test_a_short_loop_is_kept_one_loop(budget):
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, budget)
    assert [loop.trips for loop in program.timing.loops] == [budget]
    assert program.timing.breaks[0].cause == "loop_exit"


def test_the_program_tree_holds_the_leave_point():
    from cudaq_pulse.backends._walk_native import read

    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (loop,) = [
        node for node in read(program._module).tree(program.arguments)[1] if node[0] == "for"
    ]
    leaves = [node for node in loop[2] if node[0] == "leave"]
    assert len(leaves) == 1
    _, _, start, shifts, lines, readouts, runs_out = leaves[0]
    assert (start, shifts, lines, runs_out) == (600, [680], (0, 1), False)
    assert len(readouts) == 1


def test_the_timing_names_the_line_of_the_break():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (left,) = program.timing.breaks
    source, first = inspect.getsourcelines(reset_until_zero.__wrapped__)
    at = first + next(k for k, text in enumerate(source) if "if not m:" in text)
    assert (left.source_file, left.source_line) == (__file__, at)
    assert f"test_loop_exit_kept.py:{at}  loop left at run time" in str(program.timing)


def _run_out(tries=8, system=QS):
    compiled = pulse.compile(reset_until_zero, quantum_system=system, loop_exit="run_out")
    return compiled.lower(system.qudits[0], tries)


def test_a_loop_run_out_lists_its_leave_point_in_detail():
    program = _run_out()
    events = program.detail().events
    leaves = [event for event in events if isinstance(event, Leave)]
    # One per round, where the kept loop is left, and each runs out.
    assert [event.start_cycles for event in leaves] == [600 + 680 * k for k in range(8)]
    assert all(event.runs_out for event in leaves)
    assert [event.iteration for event in leaves] == [(k,) for k in range(8)]
    # The rest of each round follows its leave point, unconditional: the
    # flip of the round, and the drive after the loop where the budget ends.
    drives = [
        event for event in events if type(event).__name__ == "Pulse" and event.kind == "drive"
    ]
    assert [event.start_cycles for event in drives] == [600 + 680 * k for k in range(8)] + [8 * 680]
    assert all(not event.conditions for event in drives)


def test_the_export_refuses_a_loop_run_out_by_name():
    program = _run_out()
    for version in (1, 2):
        with pytest.raises(pulse.UnsupportedError, match="leaves a loop at run time"):
            program.export_to_controller(version=version)


def test_the_program_tree_holds_the_leave_point_of_a_loop_run_out():
    from cudaq_pulse.backends._walk_native import read

    program = _run_out()
    (loop,) = [
        node for node in read(program._module).tree(program.arguments)[1] if node[0] == "for"
    ]
    kinds = [node[0] for node in loop[2]]
    assert "if" not in kinds and kinds.count("leave") == 1
    _, _, start, shifts, lines, readouts, runs_out = loop[2][kinds.index("leave")]
    assert (start, shifts, lines, runs_out) == (600, [680], (0, 1), True)
    assert len(readouts) == 1
    # The rest of the round follows it.
    assert "drive" in kinds[kinds.index("leave") :]


def test_a_loop_run_out_needs_a_branch_not_a_loop_exit():
    lacking = _controller(supports=[c for c in pulse.Capability if c != "loop_exit"])
    assert _run_out(system=_on(lacking)).timing.loops[0].trips == 8
    no_branch = _controller(supports=[c for c in pulse.Capability if c != "branch"])
    with pytest.raises(ControllerLimitError, match="needs 'branch'"):
        _run_out(system=_on(no_branch))


@pulse.kernel
def flip_then_reset(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, flip)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


def _drives_outside_the_loop(program):
    return [
        event.start_cycles
        for event in program.detail().events
        if isinstance(event, Pulse) and event.kind == "drive" and not event.iteration
    ]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_what_follows_a_loop_left_at_run_time_stays_at_the_leave_point(schedule):
    compiled = pulse.compile(flip_then_reset, quantum_system=QS, schedule=schedule)
    program = compiled.lower(Q0, 8)
    (loop,) = program.timing.loops
    (left,) = program.timing.breaks
    before, after = _drives_outside_the_loop(program)
    # The drive after the loop starts where the loop is left in its first
    # round, under either schedule; at the latest the budget runs out.
    assert after == loop.leave_cycles == left.bounds_cycles[0]
    assert before < loop.leave_cycles < left.bounds_cycles[1]


def test_alap_places_what_comes_before_a_left_loop_late():
    def lowered(schedule):
        return pulse.compile(flip_then_reset, quantum_system=QS, schedule=schedule).lower(Q0, 8)

    asap, alap = lowered("asap"), lowered("alap")
    (early, _), (late, _) = _drives_outside_the_loop(asap), _drives_outside_the_loop(alap)
    flip = asap.schedule[0].duration_cycles
    # Under asap the first flip starts the program; under alap it ends
    # where the first round's sync needs its line, after the readout.
    assert early == 0
    assert late > early
    first_readout = min(
        event.start_cycles
        for event in alap.detail().events
        if isinstance(event, Pulse) and event.kind == "readout"
    )
    assert late + flip > first_readout
    # The leave point and the budget are the same under both.
    assert alap.timing.loops[0].leave_cycles == asap.timing.loops[0].leave_cycles
    assert alap.timing.breaks[0].bounds_cycles == asap.timing.breaks[0].bounds_cycles


@pulse.kernel
def reset_then_measure(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, flip)  # |1>: every round reads 1, and the loop runs its budget
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
    drive(d, flip)
    sync(d, r)
    readout(r, ro)


def _rows(program):
    records = pulse.simulate(program, levels=2, shots_count=100, seed=5).records
    found: dict[tuple[int, ...], int] = {}
    for row in np.asarray(records).tolist():
        found[tuple(row)] = found.get(tuple(row), 0) + 1
    return found


def test_a_simulation_runs_what_follows_a_loop_left_late():
    # Left in a later round, or never: what follows the loop runs past where
    # the schedule places it, and the simulation evolves the program to the
    # latest end of every way out, as the same loop run out does.
    for tries in (2, 3):
        kept = pulse.compile(reset_then_measure, quantum_system=QS).lower(Q0, tries)
        run_out = pulse.compile(reset_then_measure, quantum_system=QS, loop_exit="run_out")
        rows = _rows(kept)
        assert rows == _rows(run_out.lower(Q0, tries))
        assert all(row[-1] != -1 for row in rows)


def test_the_longest_program_counts_what_follows_a_loop_run_long():
    # As scheduled its latest op ends at 5440 cycles (the budget's rounds,
    # with what follows the loop placed after the first); run to the end of
    # its budget, the drive after the loop ends at 5520
    # (timing.latest_end_cycles). The limit holds the longest.
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    assert program.timing.latest_end_cycles == 5520
    fits = _on(_controller(max_program_duration=2760.0))
    pulse.compile(reset_until_zero, quantum_system=fits).lower(fits.qudits[0], 8)
    over = _on(_controller(max_program_duration=2750.0))
    with pytest.raises(
        pulse.CompilationError,
        match=r"lasts up to 5520 cycles, where it runs each loop it leaves at run time to the end "
        r"\(its latest op as scheduled ends at 5440\)",
    ):
        pulse.compile(reset_until_zero, quantum_system=over).lower(over.qudits[0], 8)


@pulse.kernel
def reset_twice(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(2):
        for _ in range(tries):
            m = readout(r, ro)
            sync(d, r)
            if not m:
                break
            drive(d, flip)
            sync(d, r)


def _break_line(kernel):
    lines, first = inspect.getsourcelines(kernel.__wrapped__)
    return first + next(k for k, text in enumerate(lines) if "if not m:" in text)


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_a_schedule_by_the_limits_refuses_a_loop_left_at_run_time(schedule):
    with pytest.raises(pulse.CompilationError, match=f"schedule='{schedule}' does not place") as e:
        pulse.compile(reset_until_zero, quantum_system=QS, schedule=schedule).lower(Q0, 4)
    assert e.value.code == "unsupported_construct"
    assert e.value.location.line == _break_line(reset_until_zero)


@pulse.kernel
def reset_twice_written(qudit, tries: int):
    # reset_twice as its refusal says: the inner loop's code once for each
    # round of the outer loop.
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel
def reset_thrice(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(3):
        for _ in range(tries):
            m = readout(r, ro)
            sync(d, r)
            if not m:
                break
            drive(d, flip)
            sync(d, r)
    drive(d, flip)


def test_a_short_loop_left_at_run_time_inside_another_is_told_to_grow_its_budget():
    # Keeping every loop one loop would keep the outer one too, which is
    # refused: the advice is the budget, and a budget over the threshold is
    # kept while the outer loop is written out.
    with pytest.raises(pulse.CompilationError, match="short enough") as e:
        pulse.compile(reset_thrice, quantum_system=QS, unroll_threshold=12).lower(Q0, 3)
    assert "unroll_threshold=0" not in str(e.value)
    assert "budget over the unroll threshold" in str(e.value)
    kept = pulse.compile(reset_twice, quantum_system=QS, unroll_threshold=40).lower(Q0, 20)
    assert {point.cause for point in kept.timing.breaks} == {"loop_exit"}


def test_a_loop_left_at_run_time_inside_a_kept_loop_is_refused():
    with pytest.raises(pulse.CompilationError, match="inside another loop that stays a loop") as e:
        pulse.compile(reset_twice, quantum_system=QS).lower(Q0, 4)
    assert e.value.code == "unsupported_construct"
    assert e.value.location.line == _break_line(reset_twice)
    # Its advice works: the loop moved out of the other one is kept.
    assert "its code written once for each of its rounds" in str(e.value)
    written = pulse.compile(reset_twice_written, quantum_system=QS).lower(Q0, 4)
    assert [point.cause for point in written.timing.breaks] == ["loop_exit", "loop_exit"]
    # Run out, the inner loop is a loop of rounds that run as waits once left.
    run_out = pulse.compile(reset_twice, quantum_system=QS, loop_exit="run_out")
    assert run_out.lower(Q0, 4).timing.exact


@pulse.kernel
def turn_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        shift_phase(d.tone, 0.3)
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


@pulse.kernel
def turn_written_out(qudit, rounds: int):
    # turn_until_zero left in round `rounds`: the rounds before it run
    # whole, then that round up to the break.
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(rounds):
        readout(r, ro)
        sync(d, r)
        shift_phase(d.tone, 0.3)
        drive(d, flip)
        sync(d, r)
    readout(r, ro)
    sync(d, r)
    drive(d, flip)


def test_detail_lists_what_follows_a_left_loop_for_its_first_round():
    program = pulse.compile(turn_until_zero, quantum_system=QS).lower(Q0, 3)
    events = program.detail().events
    leaves = [event for event in events if isinstance(event, Leave)]
    (after,) = [
        event
        for event in events
        if isinstance(event, Pulse) and event.kind == "drive" and not event.iteration
    ]
    # Left in round 0: no turn of the tone yet.
    assert (after.start_cycles, after.phase_rad) == (600, 0.0)
    assert {(leave.round_cycles, leave.ran_out_cycles) for leave in leaves} == {(680, 1440)}
    assert after.tone_leaves == (leaves[0].index,)
    assert after.tone_steps_rad == (pytest.approx(0.3),)
    # Left in round k, a backend moves it by k rounds: as the program that
    # runs those rounds written out plays it.
    shifts = leaves[0]
    for k in range(3):
        written = pulse.compile(turn_written_out, quantum_system=QS).lower(Q0, k)
        (drive_after,) = [
            event
            for event in written.detail().events
            if isinstance(event, Pulse) and event.kind == "drive"
        ][-1:]
        assert drive_after.start_cycles == after.start_cycles + k * shifts.round_cycles
        assert drive_after.phase_rad == pytest.approx(after.phase_rad + k * after.tone_steps_rad[0])


def test_a_kept_loop_needs_no_runtime_phase_and_a_loop_run_out_does():
    # The controller's phase register carries each round's turn of the tone;
    # run out, the rounds after the leave point play in measured branches.
    without = _on(_controller(supports=[c for c in pulse.Capability if c != "runtime_phase"]))
    pulse.compile(turn_until_zero, quantum_system=without).lower(without.qudits[0], 3)
    with pytest.raises(ControllerLimitError, match="needs 'runtime_phase'"):
        pulse.compile(turn_until_zero, quantum_system=without, loop_exit="run_out").lower(
            without.qudits[0], 3
        )


@pytest.mark.parametrize("loop_exit", [None, "run_out"])
def test_a_controller_that_names_no_lines_compiles_a_loop_left_at_run_time(loop_exit):
    # Its limits are checked by a walk that runs without the GIL.
    system = _on(pulse.Controller())
    options = {} if loop_exit is None else {"loop_exit": loop_exit}
    program = pulse.compile(reset_until_zero, quantum_system=system, **options)
    assert program.lower(system.qudits[0], 8).timing.latest_end_cycles == 5520


def test_walks_of_a_loop_left_at_run_time_run_beside_other_threads():
    import threading

    module = pulse.compile(turn_until_zero, quantum_system=QS).lower(Q0, 16)._module
    assert module.leaves_loops()
    stop = threading.Event()

    def walk():
        for _ in range(100):
            module.rolled_again(False)
            module.rolled_again(True)

    def read():
        while not stop.is_set():
            module.event_tree(10**6)
            module.event_count(10**6)

    walkers = [threading.Thread(target=walk, daemon=True) for _ in range(2)]
    readers = [threading.Thread(target=read, daemon=True) for _ in range(2)]
    for thread in walkers + readers:
        thread.start()
    for thread in walkers:
        thread.join(timeout=120)
    stop.set()
    for thread in readers:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in walkers + readers)


def test_what_follows_a_loop_left_at_once_is_not_spaced_from_the_rest_of_its_round():
    # With loop_exit_cycles=0 the drive after the loop starts where the
    # break is, as does the rest of the round it skips: never on one path.
    system = _on(_controller(loop_exit_cycles=0))
    program = pulse.compile(reset_until_zero, quantum_system=system).lower(system.qudits[0], 3)
    starts = [
        event.start_cycles
        for event in program.detail().events
        if isinstance(event, Pulse) and event.kind == "drive" and not event.iteration
    ]
    assert starts == [600]


@pulse.kernel
def second_tone_in_the_rounds(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        second = d.tones[(1, 2)]
        drive(d, flip, tone=second)
        sync(d, r)


def test_a_tone_fetched_in_the_rounds_is_named_in_the_refusal():
    with pytest.raises(pulse.CompilationError, match="so it must stay one loop") as e:
        pulse.compile(second_tone_in_the_rounds, quantum_system=QS).lower(Q0, 3)
    assert "fetch a tone before the loop" in str(e.value)


@pulse.kernel
def between_two_loops(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    half = d1.get_calibration(pulse.gates.X90)
    drive(d1, half)
    drive(d0, flip)
    sync(d0, r0)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)
    drive(d1, half)
    drive(d0, flip)
    drive(d0, flip)
    sync(d0, r0)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)


# Each loop left in round `k` of `n` (`n`: run out), its rounds written out.
# What follows a loop that may be left waits for the leave on every line (a
# sync of every line at its first leave point and at its end), and the loop
# starts once every line is free, as d1 is used before it (a sync of every
# line before it).
@pulse.kernel(unroll_threshold=100_000)
def between_two_loops_written(a, b, n: int, k1: int, k2: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    half = d1.get_calibration(pulse.gates.X90)
    drive(d1, half)
    drive(d0, flip)
    sync(d0, r0)
    sync(d0, r0, d1)
    for i in range(min(k1 + 1, n)):
        readout(r0, ro)
        sync(d0, r0)
        if i == 0:
            sync(d0, r0, d1)
        if i < k1:
            drive(d0, flip)
            sync(d0, r0)
    sync(d0, r0, d1)
    drive(d1, half)
    drive(d0, flip)
    drive(d0, flip)
    sync(d0, r0)
    sync(d0, r0, d1)
    for i in range(min(k2 + 1, n)):
        readout(r0, ro)
        sync(d0, r0)
        if i == 0:
            sync(d0, r0, d1)
        if i < k2:
            drive(d0, flip)
            sync(d0, r0)
    sync(d0, r0, d1)


def _moved(event, groups, ks, n):
    pairs = list(zip(groups, ks, strict=False))
    ran = tuple(sorted(group[0].index for group, k in pairs if k == n))
    rounds = {group[0].index: k * group[0].round_cycles for group, k in pairs}
    return max(
        [0]
        + [
            cycles + sum(rounds[j] for j in counted)
            for (ran_out, counted), cycles in event.later_by_way_out.items()
            if ran_out == ran
        ]
    )


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_what_is_between_two_left_loops_waits_for_the_first_and_ends_in_the_program(schedule):
    n = 2
    q1 = QS.qudits[1]
    program = pulse.compile(between_two_loops, quantum_system=QS, schedule=schedule)
    kept = program.lower(Q0, q1, n)
    events = kept.detail().events
    leaves = [event for event in events if isinstance(event, Leave)]
    groups = [leaves[:n], leaves[n:]]
    outside = [e for e in events if isinstance(e, Pulse) and not e.iteration]
    d1_line = outside[0].line
    # The drive on q1 between the loops.
    (between,) = [e for e in outside[2:] if e.line == d1_line]
    assert between.start_cycles >= groups[0][0].start_cycles
    longest = 0
    for ks in ((k1, k2) for k1 in range(n + 1) for k2 in range(n + 1)):
        compiled = pulse.compile(between_two_loops_written, quantum_system=QS, schedule=schedule)
        written = compiled.lower(Q0, q1, n, *ks)
        pulses = [e for e in written.detail().events if isinstance(e, Pulse)]
        on_d1 = [e for e in pulses if e.line == d1_line]
        assert (
            between.start_cycles + _moved(between, groups[:1], ks, n) == on_d1[-1].start_cycles
        ), ks
        end = written.timing.latest_end_cycles
        assert on_d1[-1].start_cycles + on_d1[-1].duration_cycles <= end, ks
        longest = max(longest, end)
    # Nothing follows the second loop: its own longest run is the latest end.
    assert kept.timing.latest_end_cycles == longest


@pulse.kernel
def busy_neighbour(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    half = d1.get_calibration(pulse.gates.X90)
    for _ in range(9):
        drive(d1, half)
    drive(d0, flip)
    sync(d0, r0)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)
    drive(d1, half)


def _one_controller(**fields):
    return _on(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **fields))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_line_busy_past_the_first_leave_point_holds_the_loop_back(schedule):
    system = _one_controller()
    compiled = pulse.compile(busy_neighbour, quantum_system=system, schedule=schedule)
    program = compiled.lower(system.qudits[0], system.qudits[1], 3)
    events = program.detail().events
    leaves = [e for e in events if isinstance(e, Leave)]
    drives = [e for e in events if isinstance(e, Pulse) and e.qudit == 1]
    # Nine drives keep q1's drive line busy to 720, past where the loop's
    # first round would be left (680). The loop holds that line too, so it
    # starts once it is free: its first readout at 720, left at 1320.
    assert [e.start_cycles for e in drives[:9]] == [80 * i for i in range(9)]
    assert leaves[0].start_cycles == 1320
    assert drives[-1].line in leaves[0].lines
    # The drive after the loop starts at the leave point and moves with it;
    # run out, two more rounds of 680 and the last drive of 80 on.
    assert drives[-1].start_cycles == 1320
    assert (leaves[0].round_cycles, leaves[0].ran_out_cycles) == (680, 1440)
    assert program.timing.latest_end_cycles == 1320 + 1440 + 80


@pulse.kernel
def apart_on_two_controllers(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    r1 = get_readout_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro0 = r0.get_calibration(pulse.gates.READOUT)
    half = d1.get_calibration(pulse.gates.X90)
    ro1 = r1.get_calibration(pulse.gates.READOUT)
    drive(d0, flip)
    sync(d0, r0)
    drive(d1, half)
    sync(d1, r1)
    for _ in range(tries):
        m = readout(r0, ro0)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)
    for _ in range(tries):
        m = readout(r1, ro1)
        sync(d1, r1)
        if not m:
            break
        drive(d1, half)
        drive(d1, half)
        drive(d1, half)
        sync(d1, r1)


def test_loops_left_on_two_controllers_do_not_move_each_other():
    system = pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(
                controllers=[
                    pulse.Controller(drive_lines=[0], readout_lines=[0]),
                    pulse.Controller(drive_lines=[1], readout_lines=[1]),
                ]
            ),
        }
    )
    compiled = pulse.compile(apart_on_two_controllers, quantum_system=system, schedule="asap")
    program = compiled.lower(system.qudits[0], system.qudits[1], 3)
    for controller in (0, 1):
        detail = program.detail(controller=controller)
        own = {line["line"] for line in detail.lines}
        leaves = [e for e in detail.events if isinstance(e, Leave)]
        assert len(leaves) == 3
        assert all(set(leave.lines) <= own for leave in leaves)
    # Each loop runs out on its own controller; the latest end is the later
    # of the two, not their sum.
    ends = []
    for controller in (0, 1):
        detail = program.detail(controller=controller)
        (first, *_) = [e for e in detail.events if isinstance(e, Leave)]
        last = max(
            e.start_cycles + e.duration_cycles
            for e in detail.events
            if isinstance(e, Pulse) and e.iteration == (2,)
        )
        ends.append(last)
    assert program.timing.latest_end_cycles == max(ends)


@pulse.kernel
def reset_twice_in_a_row(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, flip)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pytest.mark.parametrize("exit_cycles", [0, 40])
def test_two_loops_with_nothing_after_end_at_their_longest_run(exit_cycles):
    # Both run out: the first drive (80), then each loop's two rounds of a
    # readout and a drive (680 each) with a drive (80) between them:
    # 80 + 2 * 680 + 80 + 2 * 680. Left in a round, a loop ends its exit
    # cycles after the leave point, earlier than running the round out
    # (600 + 40 < 680), so exit cycles of 40 leave the latest end alone.
    system = _on(_controller(loop_exit_cycles=exit_cycles))
    program = pulse.compile(reset_twice_in_a_row, quantum_system=system).lower(system.qudits[0], 2)
    assert program.timing.latest_end_cycles == 2880


@pulse.kernel
def unequal_after_the_break(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d1, square(40, 0.1))
        drive(d0, flip)
        sync(d0, r0)


def test_rounds_alap_cannot_place_alike_are_a_compilation_error():
    q1 = QS.qudits[1]
    asap = pulse.compile(unequal_after_the_break, quantum_system=QS, schedule="asap")
    assert asap.lower(Q0, q1, 3).timing.latest_end_cycles == 2040
    with pytest.raises(pulse.CompilationError, match="must be placed alike") as e:
        pulse.compile(unequal_after_the_break, quantum_system=QS, schedule="alap").lower(Q0, q1, 3)
    assert e.value.code == "unsupported_construct"
    assert e.value.location.line == _break_line(unequal_after_the_break)


@pulse.kernel
def drive_fetched_after(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)
    d1 = get_drive_line(b)
    drive(d1, d1.get_calibration(pulse.gates.X90))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_line_fetched_after_the_loop_is_held_too(schedule):
    q1 = QS.qudits[1]
    program = pulse.compile(drive_fetched_after, quantum_system=QS, schedule=schedule)
    events = program.lower(Q0, q1, 3).detail().events
    (first, *_) = [e for e in events if isinstance(e, Leave)]
    last = [e for e in events if isinstance(e, Pulse)][-1]
    # q1's drive waits for where the loop is left (600), and the leave
    # point holds its line.
    assert last.qudit == 1
    assert last.start_cycles == first.start_cycles == 600
    assert last.line in first.lines
    # Run out: two more rounds of 680, and the loop's last drive of 80.
    assert program.lower(Q0, q1, 3).timing.latest_end_cycles == 600 + 1440 + 80


@pulse.kernel
def drive_fetched_in_an_arm_after(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    before = readout(r0, ro)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0)
    if before:
        d1 = get_drive_line(b)
        drive(d1, d1.get_calibration(pulse.gates.X90))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_line_fetched_in_an_arm_after_the_loop_is_held_too(schedule):
    q1 = QS.qudits[1]
    program = pulse.compile(drive_fetched_in_an_arm_after, quantum_system=QS, schedule=schedule)
    events = program.lower(Q0, q1, 3).detail().events
    (first, *_) = [e for e in events if isinstance(e, Leave)]
    last = [e for e in events if isinstance(e, Pulse) and e.qudit == 1]
    # q1's drive in the arm of the if after the loop waits for where the
    # loop is left (1200, after the readout before it), as fetched before.
    assert [e.start_cycles for e in last] == [first.start_cycles] == [1200]
    assert last[0].line in first.lines


@pulse.kernel
def alike_then_unequal(a, b, tries: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    ro = r0.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0, d1)
        if not m:
            break
        drive(d0, flip)
        sync(d0, r0, d1)
    for _ in range(tries):
        m = readout(r0, ro)
        sync(d0, r0, d1)
        if m:
            break
        drive(d1, square(40, 0.1))
        drive(d0, flip)
        sync(d0, r0, d1)


def test_the_refusal_names_the_loop_whose_rounds_are_apart():
    lines, first = inspect.getsourcelines(alike_then_unequal.__wrapped__)
    second = first + next(k for k, text in enumerate(lines) if "if m:" in text)
    with pytest.raises(pulse.CompilationError, match=f"line {second}"):
        pulse.compile(alike_then_unequal, quantum_system=QS, schedule="alap").lower(
            Q0, QS.qudits[1], 3
        )


def _two_controllers(first_exit=0, second_exit=0):
    return pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(
                controllers=[
                    pulse.Controller(
                        drive_lines=[0], readout_lines=[0], loop_exit_cycles=first_exit
                    ),
                    pulse.Controller(
                        drive_lines=[1], readout_lines=[1], loop_exit_cycles=second_exit
                    ),
                ]
            ),
        }
    )


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_another_controllers_exit_cycles_do_not_delay_the_loop(schedule):
    system = _two_controllers(0, 40)
    program = pulse.compile(reset_twice_in_a_row, quantum_system=system, schedule=schedule)
    lowered = program.lower(system.qudits[0], 2)
    leaves = [e for e in lowered.detail(controller=0).events if isinstance(e, Leave)]
    # Controller 0 takes no exit cycles: left at once, what follows starts
    # at the leave point.
    assert [e.ran_out_cycles for e in leaves] == [760] * 4
    assert lowered.timing.latest_end_cycles == 2880


@pulse.kernel
def left_loop_helper(d, r, flip, ro):
    for _ in range(2):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel
def helper_on_both_controllers(a, b):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    r1 = get_readout_line(b)
    flip = d0.get_calibration(pulse.gates.X)
    half = d1.get_calibration(pulse.gates.X90)
    left_loop_helper(d0, r0, flip, r0.get_calibration(pulse.gates.READOUT))
    left_loop_helper(d1, r1, half, r1.get_calibration(pulse.gates.READOUT))
    drive(d0, flip)
    drive(d1, half)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_one_helper_left_on_two_controllers_is_two_breaks(schedule):
    system = _two_controllers()
    program = pulse.compile(helper_on_both_controllers, quantum_system=system, schedule=schedule)
    lowered = program.lower(system.qudits[0], system.qudits[1])
    exits = [b for b in lowered.timing.breaks if b.cause == "loop_exit"]
    assert len(exits) == 2
    assert {tuple(b.held_lines) for b in exits} == {(0, 1), (2, 3)}
    # Each runs out on its own controller: 600 to the first leave, 680 more
    # and its last drive (760), then the drive after (80).
    assert lowered.timing.latest_end_cycles == 600 + 760 + 80
