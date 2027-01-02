# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program too long for its controller's lines, split into programs the
controller runs one after another in one shot (``ScheduledKernel.programs``),
and the windows it is cut into (``pulse-program-window``).

The windows of one schedule, put back at the cycles they were cut at with
the controller's gaps between them, are that schedule: the same drives,
readouts and waits at the same cycles, on the same lines, with the same
waveforms and frequencies, and the same phases once a tone detuned from its
line gains the phase of the gaps. A random oracle checks this over cut
places, loops (nested, and rolled with measured branches) and detuned tones.
Each window, simulated from the whole program's state where it starts,
reaches the whole's state where it ends.
"""

from __future__ import annotations

import dataclasses
import math
import random

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Capability, CompilationError, Controller
from cudaq_pulse._program_pieces import at_round_starts, legal_cuts, programs_at, window
from cudaq_pulse.controller import ControllerLimitError, ReadoutLine, Shot, check
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._exports import written_out_differs
from tests._handles import LADDER, Q
from tests.test_load_program_length import as_written

NO_LOOPS = [c for c in Capability if c is not Capability.LOOP]
THREE = Controller(drive_lines=[0, 1, 2], readout_lines=[0, 1, 2], supports=NO_LOOPS)
END = 1 << 62


@pulse.kernel(unroll_threshold=0)
def rep(a, b, c, rounds: int):
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    shift_frequency(da.tone, 3.0e6)
    for _ in range(rounds):
        drive(db, square(20, 0.1))
        sync(da, db)
        drive(da, gaussian(40, 0.2, 10.0))
        drive(db, square(40, 0.1))
        shift_phase(dc.tone, 0.3)
        drive(dc, square(24, 0.05))
        sync(db, rb)
        m = readout(rb, square(200, 0.05))
        sync(db, rb)
        if m:
            drive(db, square(40, 0.2))
        sync(da, db, dc, rb)


@pulse.kernel(unroll_threshold=0)
def nested(a, b, c, rounds: int):
    da, dc = get_drive_line(a), get_drive_line(c)
    shift_frequency(dc.tone, -7.0e6)
    drive(da, square(16, 0.1))
    for _ in range(rounds):
        for _ in range(3):
            drive(da, gaussian(32, 0.15, 8.0))
            shift_phase(da.tone, 0.17)
        wait(dc, 12)
        drive(dc, square(28, 0.07))
        sync(da, dc)
    drive(dc, square(20, 0.1))


@pulse.kernel
def straight(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    shift_frequency(db.tone, 11.0e6)
    for k in range(6):
        drive(da, square(20 + 4 * k, 0.1))
        drive(db, gaussian(24, 0.1, 6.0))
        sync(da, db)
        set_phase(db.tone, 0.1 * k)


KERNELS = {"rep": (rep, True), "nested": (nested, True), "straight": (straight, False)}


def rows(program, offset=0, gap_ns=0.0):
    """The drives, readouts and waits of *program*'s export, at *offset*
    cycles later, each phase less the phase *gap_ns* adds to its tone."""
    lines = {line["line"]: line for line in program["lines"]}
    events = program["events"]
    found = []
    for event in events:
        if event["kind"] not in ("drive", "readout", "wait"):
            continue
        line = lines[event["line"]]
        phase = event.get("phase_rad")
        if phase is not None and event.get("frequency_hz") is not None:
            detuning = event["frequency_hz"] - line["native_frequency_hz"]
            phase -= 2 * math.pi * detuning * gap_ns * 1e-9
        branches = tuple(
            sorted(
                (
                    condition["arm"],
                    lines[events[ref]["line"]]["qudit"],
                    events[ref]["start_cycles"] + offset,
                )
                for condition in event.get("conditions", ())
                for ref in condition["readouts"]
            )
        )
        frequency = event.get("frequency_hz")
        found.append(
            (
                event["start_cycles"] + offset,
                (line["role"], line.get("qudit")),
                event["kind"],
                event["duration_cycles"],
                None if frequency is None else round(frequency, 3),
                branches,
                repr(event.get("waveform")),
                phase,
            )
        )
    return sorted(found, key=lambda row: row[:3])


def assert_same(whole, stitched):
    assert len(whole) == len(stitched)
    for a, b in zip(whole, stitched, strict=True):
        assert a[:7] == b[:7]
        assert (a[7] is None) == (b[7] is None), (a, b)
        if a[7] is not None:
            assert abs(math.remainder(a[7] - b[7], 2 * math.pi)) < 1e-7, (a, b)


def gaps_are_seen(whole, first_cut) -> bool:
    """Whether every tone keeps one frequency from before *first_cut*, so
    that the phase a gap adds is its detuning times the gap."""
    first, frequencies = {}, {}
    for event in whole["events"]:
        if event["kind"] in ("drive", "readout") and event.get("frequency_hz") is not None:
            first.setdefault(event["line"], event["start_cycles"])
            frequencies.setdefault(event["line"], set()).add(event["frequency_hz"])
    return all(len(f) == 1 for f in frequencies.values()) and all(
        t < first_cut for t in first.values()
    )


def stitched_trial(rng):
    name = rng.choice(sorted(KERNELS))
    kernel, rounds = KERNELS[name]
    args = (Q[0], Q[1], Q[2]) + ((rng.randint(1, 9),) if rounds else ())
    schedule = rng.choice(["asap", "alap"])
    lowered = pulse.compile(
        kernel, quantum_system=LADDER, control_system=THREE, schedule=schedule
    ).lower(*args)
    whole = lowered.export_to_controller()
    places, _ = legal_cuts(whole["events"], True)
    if not places:
        return
    cuts = sorted(rng.sample(places, rng.randint(1, min(4, len(places)))))
    gap = rng.choice([0.0, 13.5, 333.25, 2000.0])
    # rows() charges each gap at the event's own detuning: right where every
    # tone keeps one frequency from before the first cut and no set_phase
    # follows a gap (test_gaps_add_the_phase_of_real_waits covers the rest).
    if name == "straight" or not gaps_are_seen(whole, cuts[0]):
        gap = 0.0
    bounds = [0, *cuts, END]
    stitched = []
    for k, piece in enumerate(programs_at(lowered, cuts, gap)):
        stitched += rows(piece.export_to_controller(), bounds[k], k * gap)
        # A window is a program of its own.
        piece.export_to_controller(version=2)
        assert "pulse.schedule_state<timed>" in piece.mlir()
    assert_same(rows(whole), sorted(stitched, key=lambda row: row[:3]))


@pytest.mark.parametrize("seed", range(4))
def test_windows_put_back_with_their_gaps_are_the_whole_schedule(seed):
    rng = random.Random(seed)
    for _ in range(10):
        stitched_trial(rng)


@pytest.mark.level2
@pytest.mark.parametrize("seed", range(4, 12))
def test_windows_put_back_with_their_gaps_are_the_whole_schedule_more_seeds(seed):
    rng = random.Random(seed)
    for _ in range(60):
        stitched_trial(rng)


@pulse.kernel(unroll_threshold=0)
def two(a, b, rounds: int):
    da, db, rb = get_drive_line(a), get_drive_line(b), get_readout_line(b)
    shift_frequency(da.tone, 4.0e6)
    drive(da, gaussian(40, 0.05, 10.0))
    for _ in range(rounds):
        drive(db, gaussian(40, 0.04, 10.0))
        sync(da, db)
        drive(da, gaussian(40, 0.03, 10.0))
        shift_phase(da.tone, 0.4)
        sync(db, rb)
        m = readout(rb, square(60, 0.05))
        sync(db, rb)
        if m:
            drive(db, gaussian(40, 0.05, 10.0))
        sync(da, db, rb)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_each_window_simulates_to_the_whole_s_state_where_it_ends(schedule):
    controller = Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=NO_LOOPS)
    lowered = pulse.compile(
        two, quantum_system=LADDER, control_system=controller, schedule=schedule
    ).lower(Q[0], Q[1], 3)
    clock = LADDER.clock_ghz
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    end = round(float(lowered.duration) * clock)
    bounds = [0, places[len(places) // 3], places[2 * len(places) // 3], end]
    pieces = programs_at(lowered, bounds[1:3], 0.0)
    # Gaps of 50 ns move the detuned tone on: the state a program starts its
    # tones in matters.
    moved = programs_at(lowered, bounds[1:3], 50.0)
    for k in range(3):
        a, b = bounds[k], bounds[k + 1]
        start = pulse.simulate(lowered, levels=2, t_end=a / clock).density_matrix if a else None
        target = pulse.simulate(lowered, levels=2, t_end=b / clock).density_matrix
        got = pulse.simulate(pieces[k], levels=2, initial_state=start, t_end=(b - a) / clock)
        assert np.max(np.abs(np.asarray(got.density_matrix) - np.asarray(target))) < 1e-9
        if k:
            off = pulse.simulate(moved[k], levels=2, initial_state=start, t_end=(b - a) / clock)
            assert np.max(np.abs(np.asarray(off.density_matrix) - np.asarray(target))) > 1e-6


def test_a_window_loads_as_the_program_it_is():
    lowered = pulse.compile(rep, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], Q[2], 5
    )
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    piece = window(lowered, places[len(places) // 2], END)
    text, order = as_written(piece, "piece")
    loaded = pulse.load(text, entry="piece", qudits=order, control_system=THREE)
    assert list(loaded.schedule) == list(piece.schedule)


def test_a_window_is_refused_where_it_cuts_through_an_operation_or_a_branch():
    lowered = pulse.compile(rep, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], Q[2], 3
    )
    events = lowered.export_to_controller()["events"]
    drives = [e for e in events if e["kind"] == "drive" and e["duration_cycles"] > 1]
    middle = drives[0]["start_cycles"] + drives[0]["duration_cycles"] // 2
    with pytest.raises(CompilationError, match="across the edge of the window"):
        window(lowered, middle, END)
    readouts = [e for e in events if e["kind"] == "readout"]
    after = readouts[0]["end_cycles"]
    with pytest.raises(CompilationError, match="reads an outcome"):
        window(lowered, after, END)


# ── Compiling splits ─────────────────────────────────────────────────────────


@pulse.kernel(unroll_threshold=0)
def rounds_of(q, a, rounds: int):
    d, r = get_drive_line(q), get_readout_line(a)
    for _ in range(rounds):
        drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))
        sync(d, r)
        readout(r, square(40, 0.05))
        sync(d, r)


def controller(shot=None, steps=1, **limits):
    return Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions=limits or {"drive": 1000},
        shot=shot,
        cycles_per_timestep=steps,
    )


CONTINUE = Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue")


def test_a_program_too_long_for_a_line_is_split_into_programs_that_fit():
    from cudaq_pulse.summary import summary

    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    programs = lowered.programs
    assert len(programs) > 1
    assert lowered.program_starts[0] == 0
    assert list(lowered.program_starts) == sorted(lowered.program_starts)
    # Each fits: compiling it alone for the controller refuses nothing.
    for piece in programs:
        assert check(piece) == []
    whole = rows(
        pulse.compile(
            rounds_of, quantum_system=LADDER, control_system=controller(None, drive=10**6)
        )
        .lower(Q[0], Q[1], 1000)
        .export_to_controller()
    )
    stitched = []
    for k, (piece, start) in enumerate(zip(programs, lowered.program_starts, strict=True)):
        stitched += rows(piece.export_to_controller(), start, k * 2000.0)
    assert_same(whole, sorted(stitched, key=lambda row: row[:3]))
    report = summary(lowered)["programs"]
    assert [p["start_cycles"] for p in report] == list(lowered.program_starts)
    # The shot runs them one after another, the gap between each.
    alone = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(None, drive=10**6)
    ).lower(Q[0], Q[1], 1000)
    assert float(lowered.shot_duration()) == pytest.approx(
        float(alone.shot_duration()) + (len(programs) - 1) * 2000.0
    )


def test_a_program_that_fits_is_one_program():
    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 100)
    assert lowered.programs == (lowered,)
    assert lowered.program_starts == (0,)


@pytest.mark.parametrize(
    "shot, words",
    [
        (None, "how many programs one shot runs (Shot.programs_per_shot)"),
        (Shot(programs_per_shot=16), "the time between programs (Shot.program_gap)"),
        (
            Shot(programs_per_shot=16, program_gap=2000.0),
            "whether a line's tone keeps its phase from one program to the next "
            "(Shot.tones_across_programs is not stated)",
        ),
        (
            Shot(programs_per_shot=2, program_gap=2000.0, tones_across_programs="continue"),
            # 3000 instructions on the drive line (its 2 drives and a sync a
            # round), 1000 a program.
            "it needs at least 3 programs, and one shot runs 2 (Shot.programs_per_shot)",
        ),
    ],
)
def test_a_split_the_controller_does_not_state_is_refused_naming_the_fact(shot, words):
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(rounds_of, quantum_system=LADDER, control_system=controller(shot)).lower(
            Q[0], Q[1], 1000
        )
    text = str(info.value)
    assert "at most" in text and "rounds fit" in text
    assert words in text


def test_a_loaded_program_is_split_as_a_compiled_one():
    free = controller(None, drive=10**6)
    lowered = pulse.compile(rounds_of, quantum_system=LADDER, control_system=free).lower(
        Q[0], Q[1], 1000
    )
    text, order = as_written(lowered, "rounds_of")
    loaded = pulse.load(text, entry="rounds_of", qudits=order, control_system=controller(CONTINUE))
    compiled = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    assert loaded.program_starts == compiled.program_starts
    for a, b in zip(loaded.programs, compiled.programs, strict=True):
        assert list(a.schedule) == list(b.schedule)


def test_a_controller_with_a_timestep_splits_on_it():
    # Every operation of the kernel lasts a whole 8 cycles; the controller
    # starts operations only every 8 of its cycles, on the program clock.
    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE, steps=8)
    ).lower(Q[0], Q[1], 1000)
    assert len(lowered.programs) > 1
    assert all(start % 8 == 0 for start in lowered.program_starts)
    whole = rows(
        pulse.compile(
            rounds_of, quantum_system=LADDER, control_system=controller(None, steps=8, drive=10**6)
        )
        .lower(Q[0], Q[1], 1000)
        .export_to_controller()
    )
    stitched = []
    for k, (piece, start) in enumerate(zip(lowered.programs, lowered.program_starts, strict=True)):
        assert check(piece) == []
        stitched += rows(piece.export_to_controller(), start, k * 2000.0)
    assert_same(whole, sorted(stitched, key=lambda row: row[:3]))


@pulse.kernel(unroll_threshold=0)
def qec(d0, a0, d1, a1, d2, rounds: int):
    """A repetition round: ancilla half pulses around CZ marks, both
    ancillas read out on one line, a measured reset."""
    d = [get_drive_line(q) for q in (d0, d1, d2)]
    a = [get_drive_line(q) for q in (a0, a1)]
    ra = [get_readout_line(q) for q in (a0, a1)]
    half = square(16, 0.1)
    cz = square(40, 0.0)
    for _ in range(rounds):
        for j in range(2):
            drive(a[j], half)
        for j in range(2):
            for k in (j, j + 1):
                sync(a[j], d[k])
                drive(a[j], cz)
                drive(d[k], cz)
        for j in range(2):
            drive(a[j], half)
        sync(*(a + ra))
        m = [readout(ra[j], square(400, 0.05)) for j in range(2)]
        for j in range(2):
            sync(a[j], ra[j])
            if m[j]:
                drive(a[j], square(40, 0.2))
        sync(*(d + a + ra))


def qec_split(cut_at):
    shot = Shot(
        programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue", cut_at=cut_at
    )
    five = Controller(
        drive_lines=[0, 1, 2, 3, 4],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 9000, "readout": 3000},
        shot=shot,
    )
    return pulse.compile(qec, quantum_system=LADDER, control_system=five).lower(*Q[:5], 3000)


def round_of(lowered):
    """Where the loop's first round starts, and its period."""
    from cudaq_pulse.controller import _rolled_walk

    (loop,) = [item for item in _rolled_walk(lowered)[1] if item["kind"] == "loop"]
    return loop["start_cycles"], loop["period_cycles"]


def test_inside_a_loop_a_program_is_cut_only_where_a_round_starts():
    idle, rounds = qec_split("idle"), qec_split("round")
    first, period = round_of(rounds)
    # The latest idle cycle lies inside a round: the ancillas are between
    # their half pulses through the gap.
    assert any((start - first) % period for start in idle.program_starts[1:])
    # Cut where a round starts, and as few programs.
    assert all((start - first) % period == 0 for start in rounds.program_starts)
    assert len(rounds.programs) == len(idle.programs)
    for lowered in (idle, rounds):
        stitched = []
        for k, (piece, start) in enumerate(
            zip(lowered.programs, lowered.program_starts, strict=True)
        ):
            assert check(piece) == []
            stitched += rows(piece.export_to_controller(), start, k * 2000.0)
        whole = rows(lowered.export_to_controller())
        assert_same(whole, sorted(stitched, key=lambda row: row[:3]))


def test_a_round_that_does_not_fit_a_line_is_refused_where_cuts_are_at_rounds():
    shot = Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue")
    small = Controller(
        drive_lines=[0, 1, 2, 3, 4],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 6},
        shot=shot,
    )
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(qec, quantum_system=LADDER, control_system=small).lower(*Q[:5], 3)
    assert "a program is cut only where a round starts (Shot.cut_at is 'round')" in str(info.value)


# -- What a review found ------------------------------------------------------


def gapped_body(da, db, mode, gap):
    """Three stretches, each ended by a sync; with *gap*, real waits of
    400 cycles on both lines after the first two."""
    shift_frequency(db.tone, 3.0e6)
    drive(db, square(20, 0.03))
    sync(da, db)
    drive(da, square(40, 0.03))
    sync(da, db)
    if gap:
        wait(da, 400)
        wait(db, 400)
        sync(da, db)
    wait(db, 2)
    if mode == "retune":
        shift_frequency(db.tone, 7.0e6)
    elif mode == "set":
        set_phase(db.tone, 0.0)
    else:
        shift_frequency(da.tone, 1.0e6)
    drive(db, square(20, 0.03))
    sync(da, db)
    drive(da, square(40, 0.03))
    sync(da, db)
    if gap:
        wait(da, 400)
        wait(db, 400)
        sync(da, db)
    drive(db, square(20, 0.03))


@pulse.kernel
def gaps_plain(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "plain", False)


@pulse.kernel
def gaps_plain_waits(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "plain", True)


@pulse.kernel
def gaps_retune(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "retune", False)


@pulse.kernel
def gaps_retune_waits(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "retune", True)


@pulse.kernel
def gaps_set(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "set", False)


@pulse.kernel
def gaps_set_waits(a, b):
    gapped_body(get_drive_line(a), get_drive_line(b), "set", True)


@pulse.kernel
def gap_idle(a, b):
    wait(get_drive_line(a), 400)
    wait(get_drive_line(b), 400)


@pytest.mark.parametrize(
    "kernel, waits",
    [
        (gaps_plain, gaps_plain_waits),
        (gaps_retune, gaps_retune_waits),
        (gaps_set, gaps_set_waits),
    ],
)
def test_gaps_add_the_phase_of_real_waits(kernel, waits):
    """Programs run 400 cycles apart are the program with waits of 400
    cycles where they were cut: a tone retuned, or its phase set, between
    two gaps gains each gap at its detuning in that gap."""
    two = Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=NO_LOOPS)
    options = {"quantum_system": LADDER, "control_system": two, "schedule": "asap"}
    whole = pulse.compile(kernel, **options).lower(Q[0], Q[1])
    gapped = pulse.compile(waits, **options).lower(Q[0], Q[1])
    events = whole.export_to_controller()["events"]
    cuts = [e["end_cycles"] for e in events if e["kind"] == "drive" and e["line"] == 0][:2]
    gap_ns = 400 / LADDER.clock_ghz
    pieces = programs_at(whole, cuts, gap_ns)
    stitched = []
    for k, piece in enumerate(pieces):
        stitched += rows(piece.export_to_controller(), [0, *cuts][k] + k * 400)
    reference = [
        row
        for row in rows(gapped.export_to_controller())
        if not (row[2] == "wait" and row[3] == 400)
    ]
    assert_same(reference, sorted(stitched, key=lambda row: row[:3]))
    # And so is the state: the programs simulated one after another, each
    # gap an idle 400 cycles.
    idle = pulse.compile(gap_idle, **options).lower(Q[0], Q[1])
    rho = None
    bounds = [0, *cuts]
    for k, piece in enumerate(pieces):
        end = None if k == 2 else (bounds[k + 1] - bounds[k]) / LADDER.clock_ghz
        rho = pulse.simulate(piece, levels=2, initial_state=rho, t_end=end).density_matrix
        if k < 2:
            rho = pulse.simulate(idle, levels=2, initial_state=rho).density_matrix
    target = pulse.simulate(gapped, levels=2).density_matrix
    assert np.max(np.abs(np.asarray(rho) - np.asarray(target))) < 1e-9


@pulse.kernel(unroll_threshold=0)
def conditioned_phase(a, b, rounds: int):
    db, rb = get_drive_line(b), get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(16, 0.1))
        sync(db, rb)
        m = readout(rb, square(40, 0.05))
        sync(db, rb)
        if m:
            shift_phase(db.tone, math.pi)


def test_no_cut_separates_a_readout_from_a_zero_length_change_on_it():
    lowered = pulse.compile(conditioned_phase, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], 4
    )
    events = lowered.export_to_controller()["events"]
    places, _ = legal_cuts(events, True)
    for event in events:
        for condition in event.get("conditions", ()):
            for ref in condition["readouts"]:
                start = events[ref]["start_cycles"]
                assert not [p for p in places if start < p <= event["start_cycles"]]
    for place in places:
        try:
            window(lowered, place, END)
        except CompilationError as error:
            # Refused for the tone the branch changes, never for an outcome
            # read across the cut.
            assert "a tone is changed in a measured branch" in str(error)


@pulse.kernel(unroll_threshold=0)
def drifting(a, b, c, rounds: int):
    """Lines that repeat at different periods."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    for _ in range(rounds):
        drive(dc, square(20, 0.02))
        drive(da, square(30, 0.02))
        sync(da, db)
        drive(db, square(30, 0.02))
        sync(da, db)


def test_a_place_the_window_pass_refuses_is_one_where_the_program_does_not_fit():
    controller = dataclasses.replace(
        THREE,
        max_line_instructions={"drive": 1500},
        shot=Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue"),
    )
    try:
        lowered = pulse.compile(drifting, quantum_system=LADDER, control_system=controller).lower(
            Q[0], Q[1], Q[2], 1200
        )
    except ControllerLimitError as error:
        text = str(error)
        assert "the program is not split" in text
        assert str(END) not in text
    else:
        assert len(lowered.programs) > 1
        assert check(lowered) == []


class Merging:
    """A backend that writes each round's two drives as one instruction."""

    name = "merging_rule"

    def control_system(self):
        return controller()

    def emit(self, program):
        return program

    def run(self, artifact, *, shots_count=1):
        return None

    def count_instructions(self, program):
        drives = {}
        for event in program["events"]:
            if event["kind"] == "drive":
                drives[event["line"]] = drives.get(event["line"], 0) + 1
        return {line: (n + 1) // 2 for line, n in drives.items()}


def test_the_fewest_programs_are_counted_as_the_backend_counts():
    from cudaq_pulse import backends

    backends.register("merging_rule", Merging)
    try:
        held = dataclasses.replace(
            controller(
                Shot(programs_per_shot=3, program_gap=2000.0, tones_across_programs="continue")
            ),
            backend="merging_rule",
            max_line_instructions={"drive": 600},
        )
        # A round's two drives are fused into one: 1300 drives on the line,
        # 650 as the backend counts them. Its own count (a drive and a sync
        # a round) is 2600, past 3 programs of 600. Two programs fit.
        lowered = pulse.compile(rounds_of, quantum_system=LADDER, control_system=held).lower(
            Q[0], Q[1], 1300
        )
        assert len(lowered.programs) == 2
    finally:
        backends.unregister("merging_rule")


def test_check_and_summary_agree_with_compile_on_a_split_program():
    from cudaq_pulse.summary import summary

    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    assert len(lowered.programs) > 1
    assert check(lowered) == []
    assert summary(lowered)["violation_count"] == 0


def test_programs_play_the_whole_program_s_readouts_in_order():
    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    whole = [
        (e["start_cycles"], e["line"])
        for e in pulse.compile(
            rounds_of, quantum_system=LADDER, control_system=controller(None, drive=10**6)
        )
        .lower(Q[0], Q[1], 1000)
        .export_to_controller()["events"]
        if e["kind"] == "readout"
    ]
    played = []
    for piece, start in zip(lowered.programs, lowered.program_starts, strict=True):
        played += [
            (e["start_cycles"] + start, e["line"])
            for e in piece.export_to_controller()["events"]
            if e["kind"] == "readout"
        ]
    assert played == whole


# -- Oscillators that restart with each program ---------------------------------


RESTART = Shot(programs_per_shot=16, program_gap=1999.93, tones_across_programs="restart")


def test_on_oscillators_that_restart_every_drive_phase_moves_on_by_the_line_s_turns():
    """Each program's drive phases are those on oscillators that ran on,
    moved on by 2 pi f H_k: f the line's frequency, H_k the time from the
    shot's start to the program's. Its readout phases are those on
    oscillators that ran on: a readout's probe and its acquisition restart
    together, so moving the probe alone would turn the IQ it measures."""
    lowered = pulse.compile(rep, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], Q[2], 6
    )
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    cuts = [places[len(places) // 3], places[2 * len(places) // 3]]
    ran_on = programs_at(lowered, cuts, 1999.93)
    restarted = programs_at(lowered, cuts, 1999.93, restart=True)
    for k, (a, b) in enumerate(zip(ran_on, restarted, strict=True)):
        h_ns = [0, *cuts][k] / LADDER.clock_ghz + k * 1999.93
        ea, eb = a.export_to_controller(), b.export_to_controller()
        native = {line["line"]: line["native_frequency_hz"] for line in eb["lines"]}
        pa = [e for e in ea["events"] if e["kind"] in ("drive", "readout")]
        pb = [e for e in eb["events"] if e["kind"] in ("drive", "readout")]
        assert len(pa) == len(pb)
        assert {e["kind"] for e in pb} == {"drive", "readout"}
        for x, y in zip(pa, pb, strict=True):
            turns = 2 * math.pi * native[y["line"]] * h_ns * 1e-9 if y["kind"] == "drive" else 0.0
            assert abs(math.remainder(y["phase_rad"] - x["phase_rad"] - turns, 2 * math.pi)) < 1e-6


@pulse.kernel
def one_qubit(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 2.0e6)
    drive(d, gaussian(40, 0.05, 10.0))
    drive(d, gaussian(40, 0.04, 10.0))
    set_phase(d.tone, 0.3)
    drive(d, gaussian(40, 0.05, 10.0))
    shift_phase(d.tone, 0.7)
    drive(d, gaussian(40, 0.03, 10.0))


def test_one_qubit_on_a_restarted_oscillator_evolves_as_on_one_that_ran_on():
    """The qubit's state handed to a program whose oscillator restarted is,
    in that program's frame, turned by the line's turns since the shot's
    start; the restart's correction turns every pulse to match, so the
    qubit evolves as it does on an oscillator that ran on."""
    one = Controller(drive_lines=[0], readout_lines=[0], supports=NO_LOOPS)
    lowered = pulse.compile(one_qubit, quantum_system=LADDER, control_system=one).lower(Q[0])
    clock = LADDER.clock_ghz
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    cuts = places[:2]
    end = round(float(lowered.duration) * clock)
    bounds = [0, *cuts, end]
    gap = 37.31
    frequency = 5.0e9  # qudit 0's, its drive line's

    def chain(restart, turned):
        rho = None
        for k, piece in enumerate(programs_at(lowered, cuts, gap, restart=restart)):
            h_ns = bounds[k] / clock + k * gap
            turn = np.diag([1.0, np.exp(1j * 2 * math.pi * frequency * h_ns * 1e-9)])
            if not turned:
                turn = np.eye(2)
            if rho is not None:
                rho = turn.conj().T @ rho @ turn
            rho = np.asarray(
                pulse.simulate(
                    piece, levels=2, initial_state=rho, t_end=(bounds[k + 1] - bounds[k]) / clock
                ).density_matrix
            )
            rho = turn @ rho @ turn.conj().T
        return rho

    ran_on = chain(False, False)
    assert np.max(np.abs(chain(True, True) - ran_on)) < 1e-9
    # Without the correction the restarted oscillator turns the pulses away.
    assert np.max(np.abs(chain(False, True) - ran_on)) > 1e-3


def test_restart_needs_the_quantum_system_s_absolute_frequencies():
    from cudaq_pulse.quantum_systems import PhysicalQudit

    own = pulse.quantum_system(
        name="own_carriers",
        qudits={i: PhysicalQudit(i, None, 50.0, 30.0) for i in range(4)},
        clock_ghz=LADDER.clock_ghz,
    )
    assert own.frequency_frame == "own_carrier"
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(rounds_of, quantum_system=own, control_system=controller(RESTART)).lower(
            own.qudits[0], own.qudits[1], 1000
        )
    assert "does not state its absolute frequencies" in str(info.value)


@pulse.kernel(unroll_threshold=0)
def set_after_shift(a, b, c):
    """A set_phase of dc's tone after a shift of it, in a kept loop of one
    round that plays nothing on the tone before them: ALAP places both at
    cycle 128, the set_phase after the shift, as the loop written out."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    drive(da, gaussian(40, 0.06, 10.0))
    sync(da, db, dc, rb)
    drive(dc, gaussian(12, 0.03, 3.0))
    sync(da, db, dc, rb)
    for _ in range(0, 1):
        wait(dc, 4)
        sync(da, db, dc, rb)
        wait(db, 2)
        for _ in range(2):
            drive(db, square(8, 0.03))
            shift_phase(db.tone, 0.892)
        drive(db, square(4, 0.01))
        sync(da, db, dc, rb)
        wait(da, 2)
        wait(db, 2)
        wait(dc, 2)
        shift_phase(dc.tone, -2.5074)
        for _ in range(3):
            drive(db, square(16, 0.03))
            shift_phase(db.tone, 0.792)
        set_phase(dc.tone, -2.7772)
        sync(dc, db)
        shift_phase(da.tone, 2.8739)
        drive(da, square(4, 0.01))
        drive(db, square(4, 0.01))
        drive(dc, square(4, 0.01))
        sync(da, db, dc, rb)
    wait(da, 2)
    drive(db, gaussian(20, 0.03, 5.0))
    set_phase(da.tone, 1.4668)
    drive(dc, gaussian(33, 0.06, 8.25))
    drive(da, square(4, 0.01))
    sync(da, db, dc, rb)


def pulse_phases(program, offset=0):
    """Each drive and readout: (cycle, qudit, kind, phase)."""
    qudit = {line["line"]: line["qudit"] for line in program["lines"]}
    return [
        (event["start_cycles"] + offset, qudit[event["line"]], event["kind"], event["phase_rad"])
        for event in program["events"]
        if event["kind"] in ("drive", "readout")
    ]


def assert_same_phases(stitched, whole, where):
    stitched, whole = sorted(stitched), sorted(whole)
    assert [x[:3] for x in stitched] == [x[:3] for x in whole], where
    for x, y in zip(stitched, whole, strict=True):
        assert abs(math.remainder(x[3] - y[3], 2 * math.pi)) < 1e-9, (where, x, y)


OUT_OF_ORDER = "before one that comes before it in the program"


def cut_or_refused(lowered, cuts):
    """The pieces' pulses at *cuts* (gap 0), or None where the window pass
    refuses a cut between two operations of one tone out of program order."""
    try:
        pieces = programs_at(lowered, cuts, 0.0)
    except CompilationError as error:
        assert OUT_OF_ORDER in str(error), str(error)
        return None
    stitched = []
    for piece, start in zip(pieces, [0, *cuts], strict=True):
        stitched += pulse_phases(piece.export_to_controller(), start)
    return stitched


def test_every_cut_after_a_set_that_follows_a_shift_gives_the_whole_phases():
    """The set_phase follows the shift on dc's tone (both at cycle 128), as
    in the program: no cut lies between them out of program order, so each
    one is taken and gives the whole program's phases."""
    lowered = pulse.compile(
        set_after_shift, quantum_system=LADDER, control_system=THREE, schedule="alap"
    ).lower(Q[0], Q[1], Q[2])
    whole = pulse_phases(lowered.export_to_controller())
    dc = [phase for _, qudit, kind, phase in sorted(whole) if qudit == 2 and kind == "drive"]
    assert dc[1:] == pytest.approx([-2.7772] * 2)
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    assert 56 in places
    for cuts in [[place] for place in places] + [places]:
        stitched = cut_or_refused(lowered, cuts)
        assert stitched is not None, cuts
        assert_same_phases(stitched, whole, cuts)


def split_phases(kernel, control_system, schedule, *args):
    """The split program's pulses, put back at their starts, or None where
    it is refused."""
    try:
        split = pulse.compile(
            kernel, quantum_system=LADDER, control_system=control_system, schedule=schedule
        ).lower(*args)
    except ControllerLimitError:
        return None, ()
    stitched = []
    for piece, start in zip(split.programs or (split,), split.program_starts, strict=True):
        stitched += pulse_phases(piece.export_to_controller(), start)
    return stitched, split.program_starts


@pytest.mark.parametrize("cut_at", ["idle", "round"])
def test_a_split_keeps_a_tone_s_operations_in_program_order(cut_at):
    shot = Shot(
        programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue", cut_at=cut_at
    )
    whole = pulse.compile(
        set_after_shift, quantum_system=LADDER, control_system=THREE, schedule="alap"
    ).lower(Q[0], Q[1], Q[2])
    split_some = False
    for most in range(3, 20):
        small = dataclasses.replace(THREE, max_line_instructions={"drive": most}, shot=shot)
        stitched, starts = split_phases(set_after_shift, small, "alap", Q[0], Q[1], Q[2])
        if stitched is None:
            continue
        split_some = split_some or len(starts) > 1
        assert_same_phases(stitched, pulse_phases(whole.export_to_controller()), starts)
    assert split_some


@pulse.kernel(unroll_threshold=0)
def readout_then_changes(a, b, c):
    """ALAP starts rb's set_phase and shift_frequency at cycle 0, before the
    readout (cycle 16) that comes before them on that tone."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    drive(db, square(40, 0.05))
    readout(rb, square(60, 0.05))
    for _ in range(1):
        drive(da, square(12, 0.02))
        set_phase(rb.tone, 1.0)
        drive(da, square(64, 0.03))
        shift_frequency(rb.tone, -7.5e6)
        sync(rb, da)
        wait(da, 4)
    readout(rb, square(60, 0.05))
    sync(da, db, dc, rb)
    drive(da, square(4, 0.01))
    sync(da, db, dc, rb)


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_a_cut_where_no_tone_runs_out_of_order_keeps_every_phase(schedule):
    """Changes the schedule starts before the readout they follow stay
    where they start in every window (a cut at 76, after both, gives the
    readout at 76 its phase); a cut between them is refused."""
    lowered = pulse.compile(
        readout_then_changes, quantum_system=LADDER, control_system=THREE, schedule=schedule
    ).lower(Q[0], Q[1], Q[2])
    whole = pulse_phases(lowered.export_to_controller())
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    kept = 0
    for place in places:
        stitched = cut_or_refused(lowered, [place])
        if stitched is not None:
            kept += 1
            assert_same_phases(stitched, whole, place)
    assert kept
    if schedule in ("alap", "alap_rcp"):
        assert 76 in places and cut_or_refused(lowered, [76]) is not None


@pulse.kernel(unroll_threshold=0)
def drive_before_rounds(a, b, c):
    """ASAP starts dc's drive at cycle 9, before rounds 1 and 2 of the loop
    whose shifts of dc's tone come before it."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    for _ in range(3):
        drive(da, square(20, 0.05))
        shift_phase(dc.tone, 0.7758)
    wait(dc, 9)
    drive(da, square(4, 0.01))
    drive(db, square(4, 0.01))
    drive(dc, square(4, 0.01))
    sync(da, db, dc, rb)


@pytest.mark.parametrize("cut_at", ["idle", "round"])
def test_a_pulse_started_before_the_changes_it_follows_is_not_cut_from_them(cut_at):
    whole = pulse.compile(
        drive_before_rounds, quantum_system=LADDER, control_system=THREE, schedule="asap"
    ).lower(Q[0], Q[1], Q[2])
    expected = pulse_phases(whole.export_to_controller())
    assert [p for t, q, k, p in expected if q == 2] == pytest.approx([3 * 0.7758])
    shot = Shot(
        programs_per_shot=16, program_gap=0.0, tones_across_programs="continue", cut_at=cut_at
    )
    small = dataclasses.replace(THREE, max_line_instructions={"drive": 2}, shot=shot)
    stitched, _ = split_phases(drive_before_rounds, small, "asap", Q[0], Q[1], Q[2])
    assert stitched is None
    for place in legal_cuts(whole.export_to_controller()["events"], True)[0]:
        stitched = cut_or_refused(whole, [place])
        if stitched is not None:
            assert_same_phases(stitched, expected, place)


@pulse.kernel(unroll_threshold=0)
def drive_at_readout_tone(a, b):
    db, rb = get_drive_line(b), get_readout_line(b)
    for _ in range(4):
        drive(db, gaussian(40, 0.05, 10.0))
        drive(db, square(16, 0.02), tone=rb.tone)
        sync(db, rb)
        readout(rb, square(60, 0.05))
        sync(db, rb)


@pulse.kernel(unroll_threshold=0)
def readout_at_drive_tone(a, b):
    db, rb = get_drive_line(b), get_readout_line(b)
    for _ in range(4):
        drive(db, gaussian(40, 0.05, 10.0))
        sync(db, rb)
        readout(rb, square(60, 0.05), tone=db.tone)
        sync(db, rb)


@pytest.mark.parametrize("kernel", [drive_at_readout_tone, readout_at_drive_tone])
def test_on_oscillators_that_restart_each_drive_moves_on_and_no_readout_does(kernel):
    """A tone that both a drive and a readout play: under restart each
    drive's phase moves on by 2 pi f H_k (f its tone's frequency) and each
    readout's does not."""
    lowered = pulse.compile(kernel, quantum_system=LADDER, control_system=THREE).lower(Q[0], Q[1])
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    cuts = [places[len(places) // 3], places[2 * len(places) // 3]]
    ran_on = programs_at(lowered, cuts, 1999.93)
    restarted = programs_at(lowered, cuts, 1999.93, restart=True)
    for k, (a, b) in enumerate(zip(ran_on, restarted, strict=True)):
        h_ns = [0, *cuts][k] / LADDER.clock_ghz + k * 1999.93
        pa = [e for e in a.export_to_controller()["events"] if e["kind"] in ("drive", "readout")]
        pb = [e for e in b.export_to_controller()["events"] if e["kind"] in ("drive", "readout")]
        assert len(pa) == len(pb)
        for x, y in zip(pa, pb, strict=True):
            turns = 2 * math.pi * y["frequency_hz"] * h_ns * 1e-9 if y["kind"] == "drive" else 0.0
            assert abs(math.remainder(y["phase_rad"] - x["phase_rad"] - turns, 2 * math.pi)) < 1e-6


def test_the_cut_search_goes_back_where_the_latest_cut_leads_nowhere(monkeypatch):
    """From the latest place the first program fits to (20), the next fits
    only to 30, and from 30 nothing fits: the search moves the first cut back
    to 10, from where the rest fits."""
    from cudaq_pulse import _line_programs, _program_pieces

    fitting = {(0, 10), (0, 20), (20, 30), (10, END)}
    built = []

    class Cutter:
        def __init__(self, lowered, gap_ns, restart):
            pass

        def piece(self, starts, end):
            built.append((starts[-1], end))
            return (starts[-1], end)

    monkeypatch.setattr(_program_pieces, "_Cutter", Cutter)
    monkeypatch.setattr(
        _line_programs,
        "instruction_violations",
        lambda made, controllers, system: [] if made in fitting else ["over"],
    )
    shot = Shot(
        programs_per_shot=4, program_gap=1.0, tones_across_programs="continue", cut_at="idle"
    )
    pieces, why = _program_pieces._greedy(None, [], None, shot, [10, 20, 30])
    assert why == ""
    assert pieces == [((0, 10), 0), ((10, END), 10)]
    # Without a way through, the refusal says the search went back.
    fitting.discard((10, END))
    pieces, why = _program_pieces._greedy(None, [], None, shot, [10, 20, 30])
    assert pieces is None
    assert why.startswith("from cycle 30 to its end it holds more than a line holds")
    assert why.endswith("nor with an earlier place for a cut before it")
    # It goes back over a bounded number of windows.
    fitting.clear()
    fitting.update({(0, p) for p in range(1, 400)} | {(p, 400) for p in range(1, 400)})
    built.clear()
    pieces, why = _program_pieces._greedy(None, [], None, shot, list(range(1, 401)))
    assert pieces is None
    assert "the search went back over 64 more windows and stopped" in why
    assert len(built) < 100


def test_a_loop_whose_lines_drift_apart_is_refused_where_no_split_exists():
    """Lines at periods of 20 and 60 cycles over 1200 rounds: a cut writes
    out the rounds that lie across it, at most 256, so no place from cycle
    15360 to 64320 cuts it, and the program between holds 2448 instructions
    on a line that holds 1500. The search goes back and finds no split."""
    controller = dataclasses.replace(
        THREE,
        max_line_instructions={"drive": 1500},
        shot=Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue"),
    )
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(drifting, quantum_system=LADDER, control_system=controller).lower(
            Q[0], Q[1], Q[2], 1200
        )
    text = str(info.value)
    assert "rounds would be written out" in text
    assert "nor with an earlier place for a cut before it" in text


@pulse.kernel(unroll_threshold=0)
def reset_rounds(q, rounds: int):
    """Active reset: a measured branch drives the qubit's native tone back
    to the ground state, and the round then changes that tone's phase."""
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, gaussian(40, 0.2, 10.0))
        sync(d, r)
        m = readout(r, square(200, 0.05))
        sync(d, r)
        if m:
            drive(d, gaussian(40, 0.4, 10.0))
        sync(d, r)
        shift_phase(d.tone, 0.4)


def test_a_conditional_reset_on_a_native_tone_keeps_its_cut():
    """Both arms of the reset leave the tone in one state at a round's
    start, so a split cuts there."""
    one = Controller(
        drive_lines=[0],
        readout_lines=[0],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 20},
        shot=Shot(
            programs_per_shot=16,
            program_gap=2000.0,
            tones_across_programs="continue",
            cut_at="round",
        ),
    )
    whole = pulse.compile(
        reset_rounds,
        quantum_system=LADDER,
        control_system=dataclasses.replace(one, max_line_instructions=None, shot=None),
    ).lower(Q[0], 6)
    stitched, starts = split_phases(reset_rounds, one, "asap", Q[0], 6)
    assert stitched is not None and len(starts) > 1
    assert_same_phases(stitched, pulse_phases(whole.export_to_controller()), starts)


@pulse.kernel(unroll_threshold=0)
def branch_then_early_retune(a, b, c):
    """A drive in a measured branch on db (cycles 60 to 76), then a kept
    loop whose changes of db's tone come after it in the program: made after
    the branch, as the loop written out makes them, so the tone's phase at a
    later cut does not depend on whether the branch ran."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    sync(db, rb)
    m = readout(rb, square(60, 0.05))
    sync(db, rb)
    if m:
        drive(db, square(16, 0.07))
    for _ in range(2):
        drive(da, square(20, 0.05))
        shift_phase(db.tone, 2.8236)
        drive(da, square(48, 0.03))
        shift_frequency(db.tone, -1.0e6)
        sync(db, da)
    drive(db, square(24, 0.02))
    sync(da, db, dc, rb)
    drive(da, square(4, 0.01))
    drive(db, square(4, 0.01))
    sync(da, db, dc, rb)


def _lowered_as(kernel, unroll_threshold):
    # *kernel* with its loops kept (0) or written out (10**6).
    again = pulse.kernel(kernel.__wrapped__, unroll_threshold=unroll_threshold)
    return pulse.compile(again, quantum_system=LADDER, control_system=THREE, schedule="asap").lower(
        Q[0], Q[1], Q[2]
    )


def _drives_and_readouts(lowered):
    # What each drive and readout plays, and when; not where a loop lists it.
    said = ("kind", "line", "start_cycles", "duration_cycles", "frequency_hz", "phase_rad")
    events = lowered.export_to_controller()["events"]
    return [{k: e[k] for k in said} for e in events if e["kind"] in ("drive", "readout")]


def _as_written_out(kernel):
    # The kept kernel's drives and readouts, and the written-out one's, a
    # phase the kept export leaves to the run (None) left out of both.
    kept = _drives_and_readouts(_lowered_as(kernel, 0))
    written = _drives_and_readouts(_lowered_as(kernel, 10**6))
    if len(kept) == len(written):
        for a, b in zip(kept, written, strict=True):
            if a["phase_rad"] is None:
                b["phase_rad"] = None
    return kept, written


def test_a_cut_after_a_branch_before_a_kept_retune_keeps_the_tones_phase():
    # The kept loop makes its changes of db's tone where the loop written out
    # does, after the branch: the kernel plays as written out, and a cut
    # anywhere gives the whole program's phases (it used to place them at
    # cycle 0, before the branch's drive ended, and refuse cuts after it).
    lowered = _lowered_as(branch_then_early_retune, 0)
    # Kept, not written out: a loop written out would pass whatever the kept
    # placement does.
    assert lowered.timing.loops
    kept, written = _as_written_out(branch_then_early_retune)
    assert not written_out_differs(written, kept)
    whole = pulse_phases(lowered.export_to_controller())
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    cut = 0
    for place in places:
        try:
            pieces = programs_at(lowered, [place], 0.0)
        except CompilationError as error:
            assert OUT_OF_ORDER in str(error)
            continue
        stitched = []
        for piece, start in zip(pieces, [0, place], strict=True):
            stitched += pulse_phases(piece.export_to_controller(), start)
        assert_same_phases(stitched, whole, place)
        cut += 1
    assert cut


@pulse.kernel(unroll_threshold=0)
def reset_first(q, rounds: int):
    """An active reset whose arm is the tone's first pulse."""
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        sync(d, r)
        m = readout(r, square(200, 0.05))
        sync(d, r)
        if m:
            drive(d, gaussian(40, 0.4, 10.0))
        sync(d, r)


def test_a_reset_that_is_its_tone_s_first_pulse_keeps_every_round_cut():
    one = Controller(drive_lines=[0], readout_lines=[0], supports=NO_LOOPS)
    lowered = pulse.compile(reset_first, quantum_system=LADDER, control_system=one).lower(Q[0], 4)
    whole = pulse_phases(lowered.export_to_controller())
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    rounds = at_round_starts(lowered, places)
    assert len(rounds) >= 3
    for place in rounds:
        stitched = cut_or_refused(lowered, [place])
        assert stitched is not None, place
        assert_same_phases(stitched, whole, place)
    small = dataclasses.replace(
        one,
        max_line_instructions={"drive": 8},
        shot=Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue"),
    )
    stitched, starts = split_phases(reset_first, small, "asap", Q[0], 4)
    assert stitched is not None and len(starts) > 1
    assert_same_phases(stitched, whole, starts)


@pulse.kernel(unroll_threshold=0)
def two_arms_then_retune(a, b, c):
    """Two measured arms drive db (they end at different cycles); a kept loop
    after them retunes db's tone after they end, as written out."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb, rc = get_readout_line(b), get_readout_line(c)
    sync(db, rb, rc)
    m1 = readout(rb, square(60, 0.05))
    m2 = readout(rc, square(60, 0.05))
    sync(db, rb, rc)
    if m1:
        drive(db, square(40, 0.07))
    if m2:
        drive(db, square(56, 0.07))
    for _ in range(1):
        drive(da, square(20, 0.05))
        shift_frequency(db.tone, -12820512.821)
        sync(db, da)
    drive(db, square(24, 0.02))
    sync(da, db, dc, rb, rc)
    drive(da, square(4, 0.01))
    drive(db, square(4, 0.01))
    sync(da, db, dc, rb, rc)


@pulse.kernel(unroll_threshold=0)
def reset_rounds_then_retune(a, b, c):
    """An active reset in two rounds, each ending at its own cycle; a kept
    loop after them retunes db's tone after they end, as written out."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    for _ in range(2):
        sync(db, rb)
        m = readout(rb, square(60, 0.05))
        sync(db, rb)
        if m:
            drive(db, square(40, 0.07))
        sync(db, rb)
    for _ in range(1):
        drive(da, square(20, 0.05))
        shift_frequency(db.tone, -10.0e6)
        sync(db, da)
    drive(db, square(24, 0.02))
    sync(da, db, dc, rb)
    drive(da, square(4, 0.01))
    drive(db, square(4, 0.01))
    sync(da, db, dc, rb)


@pytest.mark.parametrize("kernel", [two_arms_then_retune, reset_rounds_then_retune])
def test_a_cut_after_the_arms_keeps_the_phase_of_a_retune_after_them(kernel):
    """The kept loop retunes the tone after the last arm ends, as the loop
    written out does, so the tone's phase at a cut after the arms is known
    before the program runs: each such cut gives the whole program's phases
    (a retune placed before the arms ended used to make them refused)."""
    lowered = _lowered_as(kernel, 0)
    assert lowered.timing.loops
    kept, written = _as_written_out(kernel)
    assert not written_out_differs(written, kept)
    events = lowered.export_to_controller()["events"]
    whole = pulse_phases(lowered.export_to_controller())
    arms_end = max(e["end_cycles"] for e in events if e.get("conditions"))
    after = [p for p in legal_cuts(events, True)[0] if p >= arms_end]
    assert after
    for place in after:
        pieces = programs_at(lowered, [place], 0.0)
        stitched = []
        for piece, start in zip(pieces, [0, place], strict=True):
            stitched += pulse_phases(piece.export_to_controller(), start)
        assert_same_phases(stitched, whole, place)
