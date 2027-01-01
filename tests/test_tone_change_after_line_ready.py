# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A change of a tone's phase or frequency starts no earlier than its line
is ready: after the waits, pulses and syncs before it on that line. So its
``start_cycles`` is the cycle it takes effect at, in the scheduled-program
tree, in the controller export and in the simulator, with its loops kept
rolled or written out, under every policy.

- Three programs that placed a change before that cycle: in a loop of one
  round after waits (a change listed at cycle 0 that takes effect at 64), in
  a kept loop after a drive on its tone (a change before that drive), and
  after a sync.
- Changes after waits and syncs, outside loops and in kept loops, in a
  kernel called with its own schedule, and after a kept call whose
  definition holds the line.
- Random programs of drives, waits, syncs, frequency changes and loops:
  every change starts at or after its line and its tone are free, and the
  phases the tree's starts give each drive are the export's.
"""

from __future__ import annotations

import collections
import importlib.util
import math
import random
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import Q, ladder_target, with_line_delays

POLICIES = ["asap", "alap", "rcp", "alap_rcp"]
CHANGES = ("shift_frequency", "set_frequency")
# Every loop kept rolled; every loop written out.
ROLLED, WRITTEN_OUT = 0, 10**6


def seed_23(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(1):
        wait(d1, 32)
        drive(d0, square(40, 0.1))
        wait(d0, 56)
        for _ in range(1):
            wait(d1, 32)
            set_frequency(d0.tone, 5002264818.8)
            shift_frequency(d0.tone, df / 4)
            shift_frequency(d1.tone, df / 4)
            shift_frequency(d1.tone, 729855.9)
        drive(d1, square(64, 0.1))
        shift_frequency(d0.tone, -df)
    sync(d0, d1)
    shift_frequency(d0.tone, df)
    shift_frequency(d1.tone, df / 4)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_23_merged(a, b, df: float):
    """seed_23 with the two shifts of d1's tone in the inner loop as one."""
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(1):
        wait(d1, 32)
        drive(d0, square(40, 0.1))
        wait(d0, 56)
        for _ in range(1):
            wait(d1, 32)
            set_frequency(d0.tone, 5002264818.8)
            shift_frequency(d0.tone, df / 4)
            shift_frequency(d1.tone, df / 4 + 729855.9)
        drive(d1, square(64, 0.1))
        shift_frequency(d0.tone, -df)
    sync(d0, d1)
    shift_frequency(d0.tone, df)
    shift_frequency(d1.tone, df / 4)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_36(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(24, 0.1))
    for _ in range(2):
        wait(d1, 32)
        set_frequency(d0.tone, 5.1e9 + 3852375.2)
        shift_frequency(d1.tone, -df)
    set_frequency(d0.tone, 5.0e9 + -66235.0)
    wait(d0, 8)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_5(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    wait(d1, 8)
    for _ in range(1):
        drive(d1, square(16, 0.1))
        sync(d0, d1)
        shift_frequency(d0.tone, df / 4)
    for _ in range(2):
        drive(d1, square(16, 0.1))
        drive(d0, square(16, 0.1))
    shift_frequency(d0.tone, -df)
    shift_frequency(d0.tone, 4409760.0)
    drive(d1, square(24, 0.1))
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


DF = 1234567.0
# Each change of each program, in the order it runs, as (line, kind, hertz).
SEEDS: dict[str, tuple[Any, list[tuple[int, str, float]]]] = {
    "seed 23": (
        seed_23,
        [
            (0, "set_frequency", 5002264818.8),
            (0, "shift_frequency", DF / 4),
            (1, "shift_frequency", DF / 4),
            (1, "shift_frequency", 729855.9),
            (0, "shift_frequency", -DF),
            (0, "shift_frequency", DF),
            (1, "shift_frequency", DF / 4),
        ],
    ),
    "seed 36": (
        seed_36,
        [
            (0, "set_frequency", 5.1e9 + 3852375.2),
            (1, "shift_frequency", -DF),
            (0, "set_frequency", 5.1e9 + 3852375.2),
            (1, "shift_frequency", -DF),
            (0, "set_frequency", 5.0e9 - 66235.0),
        ],
    ),
    "seed 5": (
        seed_5,
        [
            (0, "shift_frequency", DF / 4),
            (0, "shift_frequency", -DF),
            (0, "shift_frequency", 4409760.0),
        ],
    ),
}
# Where each program's changes take effect, in the order they run: after
# the waits and syncs before each on its line.
STARTS = {
    "seed 23": [128, 128, 64, 64, 128, 128, 128],
    "seed 36": [56, 32, 56, 64, 56],
    "seed 5": [24, 80, 80],
}


def _lowered(kernel, threshold: int | None, policy: str = "alap", *values) -> Any:
    compiled = pulse.compile(pulse.kernel(kernel), schedule=policy, unroll_threshold=threshold)
    return compiled.lower(Q[0], Q[1], *values)


def _run(sites: list[Any]) -> list[tuple]:
    """The tree's nodes in the order they run, each loop's rounds written
    out: (kind, line, tone, start, duration) for a drive, a wait or a change
    of frequency, ("sync", lines) for a sync."""
    out: list[tuple] = []

    def walk(nodes: list[Any], rounds: tuple[int, ...]) -> None:
        for node in nodes:
            if node[0] == "for":
                for k in range(node[1]):
                    walk(node[2], (*rounds, k))
            elif node[0] == "sync":
                out.append(("sync", tuple(node[2])))
            elif node[0] in ("drive", "wait", *CHANGES):
                start = node[4] + sum(k * s for k, s in zip(rounds, node[6], strict=True))
                out.append((node[0], node[2], node[3], start, node[5]))

    walk(sites, ())
    return out


def _late(run: list[tuple]) -> list[tuple]:
    """The changes of *run* that start before their line or their tone is
    free there: before the end of the ops before them on the line (a sync
    holds each of its lines until the last of them is free), the end of the
    drives on the tone, or a change of the tone before them."""
    line_free: dict[int, int] = collections.defaultdict(int)
    tone_free: dict[int, int] = collections.defaultdict(int)
    early = []
    for item in run:
        if item[0] == "sync":
            met = max(line_free[line] for line in item[1])
            for line in item[1]:
                line_free[line] = met
        elif item[0] in CHANGES:
            _, _, tone, start, _ = item
            if start < max(line_free[tone], tone_free[tone]):
                early.append((item, max(line_free[tone], tone_free[tone])))
            tone_free[tone] = max(tone_free[tone], start)
        else:
            kind, line, tone, start, duration = item
            line_free[line] = max(line_free[line], start + duration)
            if kind == "drive":
                tone_free[tone] = max(tone_free[tone], start + duration)
    return early


def _phases(run: list[tuple], amounts: list[tuple[int, str, float]], natives, clock_hz):
    """Each drive's (phase in turns, frequency) at its (line, start), from
    the tree's starts and the changes' amounts: a tone turns at its
    frequency's offset from the line's native frequency from each change."""
    state = {tone: [0.0, 0, 0.0] for tone in natives}
    by_tone = {tone: iter([a for a in amounts if a[0] == tone]) for tone in natives}
    found = {}
    for item in run:
        if item[0] == "sync" or item[0] == "wait":
            continue
        kind, line, tone, start, _ = item
        offset, since, turns = state[tone]
        now = turns + offset * (start - since) / clock_hz
        if kind == "drive":
            found[(line, start)] = (now, natives[tone] + offset)
            continue
        _, said, hertz = next(by_tone[tone])
        assert said == kind
        offset = offset + hertz if kind == "shift_frequency" else hertz - natives[tone]
        state[tone] = [offset, start, now]
    return found


def _agrees_with_export(scheduled, amounts) -> None:
    """The phase and frequency the tree's starts give each drive are the
    ones the export gives it."""
    exported = scheduled.export_to_controller()
    natives = {k: line["native_frequency_hz"] for k, line in enumerate(exported["lines"])}
    run = _run(scheduled._module.site_tree()[1])
    phases = _phases(run, amounts, natives, exported["clock_ghz"] * 1e9)
    drives = [event for event in exported["events"] if event["kind"] == "drive"]
    assert drives
    for event in drives:
        turns, hertz = phases[(event["line"], event["start_cycles"])]
        apart = math.remainder(2 * math.pi * turns - event["phase_rad"], 2 * math.pi)
        assert abs(apart) < 1e-6, (event, 2 * math.pi * turns)
        assert hertz == pytest.approx(event["frequency_hz"], abs=1e-3)


def _drive_phases(scheduled) -> list[tuple]:
    """Each drive of the export: line, start, phase and frequency."""
    return sorted(
        (e["line"], e["start_cycles"], e["phase_rad"], e["frequency_hz"])
        for e in scheduled.export_to_controller()["events"]
        if e["kind"] == "drive"
    )


def _same_program(kept, written) -> int:
    """Whether a program with its loops kept gives every drive the phase and
    frequency the same program written out gives it: at each drive both
    start on a line (the passes can join two drives in one form). Returns
    how many drives were compared."""
    a = {x[:2]: x[2:] for x in _drive_phases(kept)}
    b = {x[:2]: x[2:] for x in _drive_phases(written)}
    common = sorted(set(a) & set(b))
    for key in common:
        (pa, fa), (pb, fb) = a[key], b[key]
        assert abs(math.remainder(pa - pb, 2 * math.pi)) < 1e-6, (key, a[key], b[key])
        assert fa == pytest.approx(fb, abs=1e-3), (key, a[key], b[key])
    return len(common)


def _starts(scheduled) -> list[int]:
    return [item[3] for item in _run(scheduled._module.site_tree()[1]) if item[0] in CHANGES]


@pytest.mark.parametrize("name", list(SEEDS))
def test_a_change_starts_where_it_takes_effect_rolled_or_written_out(name):
    kernel, amounts = SEEDS[name]
    forms = {t: _lowered(kernel, t, "alap", DF) for t in (ROLLED, None, WRITTEN_OUT)}
    written = forms[WRITTEN_OUT]
    assert _starts(written) == STARTS[name]
    _agrees_with_export(written, amounts)
    for scheduled in forms.values():
        assert not _late(_run(scheduled._module.site_tree()[1]))
        assert _same_program(scheduled, written)
    states = [
        np.asarray(pulse.simulate(s, levels=2, seed=7).density_matrix) for s in forms.values()
    ]
    for state in states[1:]:
        np.testing.assert_allclose(state, states[0], atol=1e-9)


def test_the_simulator_makes_the_change_at_its_start():
    """The second shift of d1's tone in seed 23 starts at 64, with the one
    before it: merged into that one, the simulated state is the same."""
    for threshold in (ROLLED, WRITTEN_OUT):
        written = _lowered(seed_23, threshold, "alap", DF)
        merged = _lowered(seed_23_merged, threshold, "alap", DF)
        np.testing.assert_allclose(
            np.asarray(pulse.simulate(written, levels=2, seed=7).density_matrix),
            np.asarray(pulse.simulate(merged, levels=2, seed=7).density_matrix),
            atol=1e-9,
        )


def after_a_wait(a, b):
    d0 = get_drive_line(a)
    drive(d0, square(40, 0.25))
    wait(d0, 32)
    shift_frequency(d0.tone, 2.0e6)
    drive(d0, square(40, 0.25))


def after_a_sync(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d1, square(200, 0.1))
    drive(d0, square(40, 0.25))
    sync(d0, d1)
    shift_frequency(d0.tone, 2.0e6)
    drive(d0, square(40, 0.25))
    drive(d1, square(16, 0.1))


def after_waits_in_kept_loops(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(24, 0.1))
    for _ in range(3):
        wait(d0, 32)
        shift_frequency(d0.tone, 1.0e6)
        wait(d1, 56)
        drive(d0, square(24, 0.1))
    drive(d1, square(16, 0.1))


def after_syncs_in_kept_loops(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(3):
        drive(d1, square(64, 0.1))
        for _ in range(2):
            sync(d0, d1)
            set_frequency(d0.tone, 5.0e9 + 3.0e6)
            shift_frequency(d1.tone, -2.0e6)
            wait(d1, 8)
        drive(d0, square(16, 0.1))
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


AFTER = {
    "after a wait": (after_a_wait, [(0, "shift_frequency", 2.0e6)], [72]),
    "after a sync": (after_a_sync, [(0, "shift_frequency", 2.0e6)], [200]),
    "after waits in a kept loop": (
        after_waits_in_kept_loops,
        [(0, "shift_frequency", 1.0e6)] * 3,
        None,
    ),
    "after syncs in a kept loop": (
        after_syncs_in_kept_loops,
        [(0, "set_frequency", 5.0e9 + 3.0e6), (1, "shift_frequency", -2.0e6)] * 6,
        None,
    ),
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", list(AFTER))
def test_a_change_after_waits_and_syncs_starts_once_its_line_is_ready(name, policy):
    kernel, amounts, starts = AFTER[name]
    written = _lowered(kernel, WRITTEN_OUT, policy)
    rolled = _lowered(kernel, ROLLED, policy)
    _agrees_with_export(written, amounts)
    for scheduled in (written, rolled):
        assert not _late(_run(scheduled._module.site_tree()[1]))
    if starts is not None and policy in ("asap", "rcp"):
        assert _starts(written) == starts
    assert _same_program(rolled, written)


@pulse.kernel(schedule="asap")
def gate_with_a_wait(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.2))
    wait(d, 32)
    shift_frequency(d.tone, 2.0e6)
    drive(d, square(40, 0.2))
    wait(d, 32)


def rounds_of_the_gate(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d1, square(64, 0.1))
    for _ in range(3):
        gate_with_a_wait(a)
        sync(d0, d1)
        shift_frequency(d0.tone, 1.0e6)
        drive(d0, square(16, 0.1))


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_change_in_and_after_a_kernel_with_its_own_schedule(policy):
    amounts = [(0, "shift_frequency", 2.0e6), (0, "shift_frequency", 1.0e6)] * 3
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = _lowered(rounds_of_the_gate, threshold, policy)
        assert not _late(_run(scheduled._module.site_tree()[1]))
        _agrees_with_export(scheduled, amounts)
        # In each round: after the gate's wait, then after its last wait.
        assert _starts(scheduled) == [72, 144, 232, 304, 392, 464]


_T = "!pulse.drive_line, !pulse.tone"
_DRIVE = "!pulse.drive_line, !pulse.waveform, !pulse.tone"
_WAIT = "(!pulse.drive_line, !pulse.duration) -> !pulse.drive_line"


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


# A definition that drives, waits, changes its tone, drives and holds its
# line 32 cycles more; a caller that changes the tone after the call.
KEPT_CALL = f"""
module {{
  func.func private @gate(%d: !pulse.drive_line, %t: !pulse.tone) -> ({_T})
      attributes {{pulse.length_cycles = 144 : i64,
                   pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %n40 = arith.constant 40 : i64
    %n32 = arith.constant 32 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %hz = arith.constant 2.0e6 : f64
    %w = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %hold = pulse.duration_from_int %n32 : (i64) -> !pulse.duration
    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVE} -> {_T}
    %d2 = pulse.wait %d1, %hold {_at(40, 32)} : {_WAIT}
    %t2 = pulse.shift_frequency %t1, %hz {_at(72, 0)} : !pulse.tone, f64 -> !pulse.tone
    %d3, %t3 = pulse.drive %d2, %w, %t2 {_at(72, 40)} : {_DRIVE} -> {_T}
    %d4 = pulse.wait %d3, %hold {_at(112, 32)} : {_WAIT}
    return %d4, %t3 : {_T}
  }}
  func.func @shot(%q: !pulse.qudit) {{
    %n16 = arith.constant 16 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %hz = arith.constant 1.0e6 : f64
    %w = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %d1, %t1 = pulse.call @gate(%d, %t) : ({_T}) -> ({_T})
    %t2 = pulse.shift_frequency %t1, %hz : !pulse.tone, f64 -> !pulse.tone
    %d2, %t3 = pulse.drive %d1, %w, %t2 : {_DRIVE} -> {_T}
    return
  }}
}}
"""


def _early(scheduled, delays_cycles: dict[int, int]) -> list[tuple]:
    """The changes of any kind that start before their line or their tone is
    free, in the tree written out round by round: ops on a line after the
    ones before them, a sync holding its lines to the latest (each its own
    delay late), a branch leaving each line at the later of its arms."""
    early: list[tuple] = []

    def run(nodes, rounds, line_free, tone_free):
        for node in nodes:
            kind = node[0]
            if kind == "for":
                for k in range(node[1]):
                    run(node[2], (*rounds, k), line_free, tone_free)
            elif kind == "if":
                arms = []
                for arm in (node[1], node[2]):
                    state = (dict(line_free), dict(tone_free))
                    run(arm, rounds, *state)
                    arms.append(state)
                for key in set(arms[0][0]) | set(arms[1][0]):
                    line_free[key] = max(arms[0][0].get(key, 0), arms[1][0].get(key, 0))
                for key in set(arms[0][1]) | set(arms[1][1]):
                    tone_free[key] = max(arms[0][1].get(key, 0), arms[1][1].get(key, 0))
            elif kind == "sync":
                delay = [delays_cycles.get(line, 0) for line in node[2]]
                met = max(line_free.get(ln, d) - d for ln, d in zip(node[2], delay, strict=True))
                for ln, d in zip(node[2], delay, strict=True):
                    line_free[ln] = met + d
            elif kind in ("drive", "readout", "wait", *CHANGES, "shift_phase", "set_phase"):
                start = node[4] + sum(k * p for k, p in zip(rounds, node[6], strict=True))
                if kind in ("drive", "readout", "wait"):
                    line = node[2]
                    free = line_free.get(line, delays_cycles.get(line, 0))
                    line_free[line] = max(free, start + node[5])
                    if kind != "wait":
                        tone_free[node[3]] = max(tone_free.get(node[3], 0), start + node[5])
                else:
                    tone = node[3]
                    ready = max(
                        line_free.get(tone, delays_cycles.get(tone, 0)), tone_free.get(tone, 0)
                    )
                    if start < ready:
                        early.append((kind, tone, start, ready))
                    tone_free[tone] = max(tone_free.get(tone, 0), start)

    run(scheduled._module.site_tree()[1], (), {}, {})
    return early


def carried_syncs(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    wait(d1, 16)
    wait(d0, 32)
    for _ in range(100):
        shift_frequency(d2.tone, -2398291.3)
        sync(d0, ro)
        wait(d0, 56)
        sync(d0, d1, d2, ro)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))


def measured_rounds(a, b, c):
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(7):
        shift_phase(d2.tone, -1.89)
        set_frequency(d1.tone, 5098362006.7)
        if readout(ro, square(16, 0.05)):
            drive(d1, square(8, 0.1))
        else:
            shift_frequency(d2.tone, -2025571.5)
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))


def after_delayed_syncs(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(4):
        sync(d0, d2)
        drive(d0, square(16, 0.1))
        drive(d0, square(8, 0.1))
        shift_phase(d1.tone, -2.516)
        sync(d0, ro)
    sync(d2, ro)
    shift_frequency(ro.tone, -3140242.3)
    wait(ro, 8)
    sync(d1, d2)
    set_frequency(ro.tone, 5101270558.1)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))
    readout(ro, square(16, 0.05))


# Each with the line delays (ns) of its system.
SHAPES = {
    # A hundred rounds of syncs that carry the line: read from the rounds
    # before, no budget runs out.
    "carried syncs": (carried_syncs, {}),
    # A change at a round's start after the round before changed its tone in
    # an arm of a branch on a measurement.
    "measured rounds": (measured_rounds, {}),
    # A sync of lines of other delays before a change and a wait.
    "after delayed syncs": (after_delayed_syncs, {("drive", 1): 24.0, ("readout", 1): 8.0}),
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", list(SHAPES))
def test_a_change_waits_for_its_line_after_many_rounds_branches_and_delays(name, policy):
    kernel, delays = SHAPES[name]
    controllers = [pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3])]
    system = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=with_line_delays(controllers, delays))
    )
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = pulse.compile(
            pulse.kernel(kernel), schedule=policy, unroll_threshold=threshold, quantum_system=system
        ).lower(*system.qudits[:3])
        lines = scheduled._module.site_tree()[0]
        cycles = {
            i: round(delays.get(tuple(line), 0.0) * system.clock_ghz)
            for i, line in enumerate(lines)
        }
        assert not _early(scheduled, cycles), (threshold, _early(scheduled, cycles)[:3])


def _random_kernel(seed: int, folder: Path) -> tuple[Any, list[tuple[int, str, float]]]:
    """A kernel of random drives, waits, syncs, frequency changes and loops
    on two qudits, written to a file of its own so that it is traced as any
    kernel is; and its changes in the order they run."""
    rng = random.Random(seed)
    body: list[str] = []
    # Each change's (line, kind, hertz), and the loops around it.
    changes: list[tuple[tuple[int, ...], tuple[int, str, float]]] = []

    def statements(depth: int, indent: str, trips: tuple[int, ...]) -> None:
        for _ in range(rng.randint(2, 6)):
            pick = rng.random()
            line = rng.choice((0, 1))
            if pick < 0.25:
                body.append(f"{indent}drive(d{line}, square({rng.choice((16, 24, 40))}, 0.1))")
            elif pick < 0.42:
                body.append(f"{indent}wait(d{line}, {rng.choice((8, 16, 32, 56))})")
            elif pick < 0.52:
                body.append(f"{indent}sync(d0, d1)")
            elif pick < 0.82:
                if rng.random() < 0.7:
                    hertz = round(rng.choice((-1, 1)) * rng.uniform(1e5, 5e6), 1)
                    body.append(f"{indent}shift_frequency(d{line}.tone, {hertz!r})")
                    changes.append((trips, (line, "shift_frequency", hertz)))
                else:
                    hertz = round((5.0e9 if line == 0 else 5.1e9) + rng.uniform(-4e6, 4e6), 1)
                    body.append(f"{indent}set_frequency(d{line}.tone, {hertz!r})")
                    changes.append((trips, (line, "set_frequency", hertz)))
            elif depth < 2:
                count = rng.randint(1, 4)
                body.append(f"{indent}for _ in range({count}):")
                changes.append(((), (-1, "for", count)))
                statements(depth + 1, indent + "    ", (*trips, count))
                changes.append(((), (-1, "end", 0)))
            else:
                body.append(f"{indent}drive(d{line}, square(24, 0.1))")

    statements(0, "    ", ())
    source = "\n".join(
        [
            "from cudaq_pulse.ops import drive, get_drive_line, set_frequency, "
            "shift_frequency, square, sync, wait",
            "",
            "",
            "def program(a, b):",
            "    d0 = get_drive_line(a)",
            "    d1 = get_drive_line(b)",
            *body,
            "    drive(d0, square(16, 0.1))",
            "    drive(d1, square(16, 0.1))",
            "",
        ]
    )
    path = folder / f"random_tone_change_{seed}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The changes in the order they run: each loop's body once a round.
    def expand(items: list, at: int) -> tuple[list, int]:
        out: list = []
        while at < len(items):
            _, item = items[at]
            if item[1] == "for":
                inner, after = expand(items, at + 1)
                out += inner * item[2]
                at = after
            elif item[1] == "end":
                return out, at + 1
            else:
                out.append(item)
                at += 1
        return out, at

    return module.program, expand(changes, 0)[0]


def _random_check(seeds, policies, folder: Path, same: bool = False) -> int:
    """Each program's changes start no earlier than their lines and tones
    are free, and, written out, the tree's starts give the export's phases.
    With `same`, kept or at the default threshold, the export also gives
    each drive the phase and frequency it has written out. How many forms
    had drives to compare."""
    compared = 0
    for seed in seeds:
        kernel, amounts = _random_kernel(seed, folder)
        for policy in policies:
            written = _lowered(kernel, WRITTEN_OUT, policy)
            _agrees_with_export(written, amounts)
            for threshold in (ROLLED, None, WRITTEN_OUT):
                scheduled = _lowered(kernel, threshold, policy)
                run = _run(scheduled._module.site_tree()[1])
                assert not _late(run), (seed, policy, threshold, _late(run)[:2])
                if same and threshold != WRITTEN_OUT:
                    compared += _same_program(scheduled, written) > 0
    return compared


def test_random_programs_start_each_change_where_it_takes_effect(tmp_path):
    _random_check(range(8), ("asap", "alap"), tmp_path)


@pytest.mark.level2
def test_many_random_programs_start_each_change_where_it_takes_effect(tmp_path):
    _random_check(range(8, 160), POLICIES, tmp_path)


# A kept loop whose line is ready at another time in its first round than
# the pattern of its other rounds gives (the line comes in early, then the
# rounds hold it) has its changes at the earliest pattern no round is before:
# later than written out in the first round. One start and a period per loop
# cannot say the first round apart, and writing that round out before the
# loop is not done here. About 3% of these programs do so.
@pytest.mark.level2
@pytest.mark.xfail(reason="a kept loop's first round is not placed apart", strict=False)
def test_kept_random_programs_give_the_drives_their_written_out_phases(tmp_path):
    assert _random_check(range(160), POLICIES, tmp_path, same=True) > 1000


def _stated(carried: bool, busy: bool = False, rounds: int = 5) -> str:
    """A loop of five rounds that states a period of 72 cycles: a call on
    qudit a each round, and a change of qudit b's tone, which the loop does
    not play, by a constant amount or by one the rounds carry (0.1, then
    0.25 more each round). With `busy`, b plays before the loop."""
    from tests.test_stated_period import T, _gate

    amount = "%p0" if carried else "%k"
    before = "%b, %bt = pulse.call @y(%b_, %bt_) : ({T}) -> ({T})".replace("{T}", T) if busy else ""
    line_b = "%b_, %bt_" if busy else "%b, %bt"
    return f"""
module {{
{_gate("x", 40, 0.25)}
{_gate("y", 16, 0.1)}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    {line_b} = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
    {before}
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {rounds} : index
    %k = arith.constant 0.25 : f64
    %z = arith.constant 0.1 : f64
    %o:5 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt, %p0 = %z) -> ({T}, {T}, f64) {{
      %a1, %at1 = pulse.call @x(%a0, %at0) : ({T}) -> ({T})
      %bt1 = pulse.shift_phase %bt0, {amount} : !pulse.tone, f64 -> !pulse.tone
      %p1 = arith.addf %p0, %k : f64
      scf.yield %a1, %at1, %b0, %bt1, %p1 : {T}, {T}, f64
    }} {{pulse.period_cycles = 72 : i64}}
    %b9, %bt9 = pulse.call @y(%o#2, %o#3) : ({T}) -> ({T})
    return
  }}
}}
"""


# Lines kept busy before a nest of loops and only synced in it: where they
# are free is flat for some rounds, then rises, and is not one start and
# period per loop. Reduced from random programs of that kind.
def busy_then_synced(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    for _ in range(2):
        for _ in range(3):
            shift_frequency(d1.tone, 2174001.7)
            sync(d1, d2)
            sync(d0, d2)
        drive(d0, square(40, 0.1))


def busy_then_synced_and_driven(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    for _ in range(2):
        for _ in range(3):
            shift_frequency(d1.tone, 2174001.7)
            sync(d1, d2)
            sync(d0, d2)
        drive(d0, square(40, 0.1))
        drive(d1, square(16, 0.1))


def busy_then_synced_five_by_four(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    for _ in range(5):
        for _ in range(4):
            shift_phase(d1.tone, 0.731)
            sync(d1, d2)
            sync(d0, d2)
        drive(d0, square(40, 0.1))


def six_deep(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(4):
            for _ in range(4):
                set_phase(d1.tone, 2.564)
                drive(d2, square(24, 0.1))
                for _ in range(4):
                    for _ in range(4):
                        for _ in range(3):
                            sync(d1, d2, ro)
                            sync(d0, ro)
                        set_frequency(d1.tone, 5102448521.8)
                        sync(d1, d2, ro)
                    wait(ro, 16)


LATE_SOURCES = {
    "late 11": """\
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa: F403

@pulse.kernel(schedule="asap")
def gate(q):
    d = get_drive_line(q)
    drive(d, square(24, 0.2))
    wait(d, 16)
    shift_frequency(d.tone, 1.5e6)
    drive(d, square(16, 0.2))
    wait(d, 8)

def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    ph = 0.1
    fr = 1.0e5
    drive(d0, square(400, 0.1))
    shift_phase(d2.tone, -2.904)
    for _ in range(5):
        sync(d0, ro)
        sync(d0, d1, d2)
        for _ in range(5):
            if readout(ro, square(16, 0.05)):
                drive(d2, square(24, 0.1))
            else:
                drive(d1, square(24, 0.1))
                drive(d1, square(24, 0.1))
                wait(d2, 16)
            sync(d0, d2, ro)
            if readout(ro, square(16, 0.05)):
                drive(d1, square(40, 0.1))
                drive(d1, square(24, 0.1))
            else:
                sync(d0, d1)
        drive(d2, square(40, 0.1))
        if readout(ro, square(16, 0.05)):
            sync(d0, d1)
            shift_phase(d1.tone, 2.432)
            drive(d1, square(40, 0.1))
        else:
            set_phase(ro.tone, -0.615)
    readout(ro, square(16, 0.05))
    set_phase(d0.tone, 2.141)
    for _ in range(5):
        for _ in range(2):
            set_phase(d1.tone, 0.743)
            set_frequency(d1.tone, 5100902679.5)
            shift_frequency(d0.tone, 3450724.9)
            shift_phase(d2.tone, 2.649)
        for _ in range(5):
            sync(d0, d1)
            sync(d0, d2)
        sync(d0, d1)
        shift_frequency(d0.tone, 2147967.4)
    for _ in range(3):
        for _ in range(4):
            sync(d0, d1)
            for _ in range(9):
                wait(ro, 56)
                shift_phase(ro.tone, 0.264)
                if readout(ro, square(16, 0.05)):
                    set_phase(d2.tone, 2.988)
                else:
                    sync(d0, d1)
                    shift_frequency(d0.tone, -4050952.5)
            set_frequency(d2.tone, 5196977234.7)
            set_phase(d1.tone, 2.985)
        if readout(ro, square(16, 0.05)):
            drive(d1, square(24, 0.1))
            shift_frequency(d2.tone, 3421783.5)
        else:
            drive(d1, square(24, 0.1))
            drive(d1, square(8, 0.1))
        shift_frequency(d0.tone, 955026.2)
        for _ in range(2):
            shift_phase(d2.tone, 1.559)
            shift_phase(d1.tone, 1.93)
            if readout(ro, square(16, 0.05)):
                wait(ro, 32)
                drive(d1, square(16, 0.1))
                drive(d1, square(24, 0.1))
            else:
                drive(d1, square(24, 0.1))
                sync(d0, d2)
        sync(d0, d2)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))
    readout(ro, square(16, 0.05))
""",
    "late 293": """\
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa: F403

@pulse.kernel(schedule="asap")
def gate(q):
    d = get_drive_line(q)
    drive(d, square(24, 0.2))
    wait(d, 16)
    shift_frequency(d.tone, 1.5e6)
    drive(d, square(16, 0.2))
    wait(d, 8)

def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    ph = 0.1
    fr = 1.0e5
    drive(d2, square(3000, 0.1))
    drive(d0, square(8, 0.1))
    for _ in range(5):
        shift_phase(ro.tone, 0.0)
        for _ in range(5):
            for _ in range(2):
                readout(ro, square(16, 0.05))
                sync(d1, d2)
                wait(d1, 56)
                for _ in range(5):
                    drive(d1, square(24, 0.1))
                    shift_frequency(d1.tone, -1108872.9)
                    sync(d1, d2)
            for _ in range(2):
                shift_frequency(ro.tone, -499464.6)
                sync(d0, d1, d2)
                wait(ro, 8)
            for _ in range(9):
                for _ in range(4):
                    set_frequency(d2.tone, 5203133678.2)
                    shift_frequency(d1.tone, 2174001.7)
                    sync(d1, d2)
                    sync(d0, d2)
                    drive(d0, square(8, 0.1))
                drive(d0, square(40, 0.1))
            shift_phase(d0.tone, -0.206)
        shift_frequency(d1.tone, 2081718.8)
        drive(d0, square(16, 0.1))
        for _ in range(2):
            drive(d0, square(24, 0.1))
            drive(d0, square(8, 0.1))
            wait(d0, 8)
    wait(d0, 32)
    drive(d1, square(40, 0.1))
    drive(d1, square(24, 0.1))
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))
    readout(ro, square(16, 0.05))
""",
}


def _past(scheduled) -> list[tuple]:
    """The changes that start after the drive or readout that plays with
    them, in the tree written out round by round: after the start of the
    next pulse on their tone."""
    past: list[tuple] = []

    def run(nodes, rounds, pending):
        for node in nodes:
            kind = node[0]
            if kind == "for":
                for k in range(node[1]):
                    run(node[2], (*rounds, k), pending)
            elif kind == "if":
                arms = [dict(pending), dict(pending)]
                run(node[1], rounds, arms[0])
                run(node[2], rounds, arms[1])
                pending.clear()
                for key in set(arms[0]) | set(arms[1]):
                    pending[key] = max(arms[0].get(key, -1), arms[1].get(key, -1))
            elif kind in ("drive", "readout", *CHANGES, "shift_phase", "set_phase"):
                start = node[4] + sum(k * p for k, p in zip(rounds, node[6], strict=True))
                tone = node[3]
                if kind in ("drive", "readout"):
                    if pending.get(tone, -1) > start:
                        past.append((tone, pending[tone], start))
                    pending.pop(tone, None)
                else:
                    pending[tone] = max(pending.get(tone, -1), start)

    run(scheduled._module.site_tree()[1], (), {})
    return past


BUSY = {
    "busy then synced": busy_then_synced,
    "busy then synced and driven": busy_then_synced_and_driven,
    "busy then synced, five by four": busy_then_synced_five_by_four,
    "six deep": six_deep,
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", [*BUSY, *LATE_SOURCES])
def test_a_line_busy_before_a_nest_gives_one_pattern_per_loop(name, policy, tmp_path):
    # No refusal. In the reduced programs also no change before its line or
    # tone is free, nor (but where stated) after the pulse that plays with
    # it.
    if name in BUSY:
        kernel = BUSY[name]
    else:
        path = tmp_path / "late.py"
        path.write_text(LATE_SOURCES[name])
        spec = importlib.util.spec_from_file_location("late_program", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = module.program
    system = ladder_target(4)
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = pulse.compile(
            pulse.kernel(kernel), schedule=policy, unroll_threshold=threshold, quantum_system=system
        ).lower(*system.qudits[:3])
        if name in BUSY:
            assert not _early(scheduled, {}), (threshold, _early(scheduled, {})[:3])
            assert not _past(scheduled), (threshold, _past(scheduled)[:3])


def _nest_source(kind: str) -> str:
    """Programs whose line d1 is busy before a deep nest and only synced in
    it: `wide` 4 loops of 5 rounds, 16 syncs a round; `deep` 8 loops of 5
    rounds; `six` 6 loops of 2 rounds with the change in the innermost."""
    head = (
        "from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, "
        "shift_phase, square, sync\n\n"
        "def program(a, b, c):\n"
        "    d0 = get_drive_line(a)\n"
        "    d1 = get_drive_line(b)\n"
        "    d2 = get_drive_line(c)\n"
        "    ro = get_readout_line(b)\n"
    )
    if kind == "six":
        body, indent = [], "    "
        for _ in range(6):
            body.append(f"{indent}for _ in range(2):\n")
            indent += "    "
        body.append(f"{indent}sync(d0, d1, ro)\n{indent}shift_phase(d1.tone, -1.518)\n")
        body.append(f"{indent}drive(d0, square(8, 0.1))\n")
        return head + "".join(body) + "    drive(d1, square(16, 0.1))\n"
    loops, syncs = (4, 16) if kind == "wide" else (8, 1)
    body = ["    drive(d1, square(800, 0.1))\n", "    for _ in range(5):\n"]
    body.append("        drive(d1, square(16, 0.1))\n")
    indent = "        "
    for _ in range(loops):
        body.append(f"{indent}for _ in range(5):\n")
        indent += "    "
    for _ in range(syncs):
        body.append(f"{indent}sync(d1, d2)\n{indent}drive(d2, square(8, 0.1))\n")
        if kind == "wide":
            body.append(f"{indent}sync(d1, d0)\n{indent}drive(d0, square(8, 0.1))\n")
    body.append("        shift_phase(d1.tone, 0.1)\n        sync(d1, d2)\n")
    return head + "".join(body) + "    drive(d0, square(16, 0.1))\n"


def _loaded(source: str, folder: Path):
    path = folder / "nest.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("nest_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.program


@pytest.mark.parametrize("kind", ["wide", "deep", "six"])
def test_a_deep_nest_is_read_in_a_thread_of_a_megabyte_of_stack(kind, tmp_path):
    # Reading where the line is free nests no deeper than a thread's stack
    # allows: in a thread of 1 MB every policy compiles, with no change
    # after the pulse that plays with it.
    import threading

    program = _loaded(_nest_source(kind), tmp_path)
    system = ladder_target(4)
    found: list[Any] = []

    def run() -> None:
        try:
            for policy in POLICIES:
                scheduled = pulse.compile(
                    pulse.kernel(program),
                    schedule=policy,
                    unroll_threshold=ROLLED,
                    quantum_system=system,
                ).lower(*system.qudits[:3])
                found.append(_past(scheduled) + _early(scheduled, {}))
        except Exception as error:  # noqa: BLE001
            found.append(error)

    before = threading.stack_size(1 << 20)
    try:
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(before)
    assert len(found) == len(POLICIES), found
    assert all(item == [] for item in found), found


def refit_then_after(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(4):
            drive(d0, square(8, 0.1))
            sync(d0, d2, ro)
            set_frequency(d1.tone, 5097348926.2)
            sync(d1, d2, ro)
            set_frequency(d1.tone, 5103978473.4)
        drive(d1, square(16, 0.1))
    set_phase(d1.tone, 2.217)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_change_after_a_loop_is_after_the_changes_its_rounds_made(policy):
    # The rounds' changes are kept later than the drive after them in some
    # rounds: the change after the loop is still after them.
    system = ladder_target(4)
    scheduled = pulse.compile(
        pulse.kernel(refit_then_after),
        schedule=policy,
        unroll_threshold=ROLLED,
        quantum_system=system,
    ).lower(*system.qudits[:3])
    assert not _early(scheduled, {}), _early(scheduled, {})[:3]


LATE_518 = """\
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa: F403

@pulse.kernel(schedule="asap")
def gate(q):
    d = get_drive_line(q)
    drive(d, square(24, 0.2))
    wait(d, 16)
    shift_frequency(d.tone, 1.5e6)
    drive(d, square(16, 0.2))
    wait(d, 8)

def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    ph = 0.1
    fr = 1.0e5
    drive(d0, square(1600, 0.1))
    drive(d2, square(3000, 0.1))
    for _ in range(7):
        if readout(ro, square(16, 0.05)):
            wait(ro, 16)
            set_frequency(d0.tone, 4998943646.9)
        else:
            wait(ro, 16)
        set_frequency(ro.tone, 5103130992.1)
        for _ in range(7):
            for _ in range(5):
                for _ in range(4):
                    sync(d0, d1, ro)
                    readout(ro, square(16, 0.05))
                    drive(d1, square(24, 0.1))
                    if readout(ro, square(16, 0.05)):
                        drive(d1, square(24, 0.1))
                        drive(d1, square(8, 0.1))
                    else:
                        set_phase(d2.tone, 0.874)
                        shift_frequency(d0.tone, 2807799.4)
                wait(ro, 16)
            readout(ro, square(32, 0.05))
            if readout(ro, square(16, 0.05)):
                set_phase(d2.tone, -0.605)
                drive(d1, square(24, 0.1))
                drive(d1, square(24, 0.1))
            else:
                sync(d0, d1, ro)
            wait(d1, 16)
        shift_phase(d0.tone, 0.471)
        sync(d2, ro)
    set_phase(d2.tone, 1.632)
    wait(d1, 8)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))
    readout(ro, square(16, 0.05))
"""

LATE_210 = """\
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa: F403

@pulse.kernel(schedule="asap")
def gate(q):
    d = get_drive_line(q)
    drive(d, square(24, 0.2))
    wait(d, 16)
    shift_frequency(d.tone, 1.5e6)
    drive(d, square(16, 0.2))
    wait(d, 8)

def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    ph = 0.1
    fr = 1.0e5
    drive(d2, square(400, 0.1))
    wait(ro, 32)
    for _ in range(4):
        for _ in range(9):
            for _ in range(5):
                set_frequency(ro.tone, 5101857092.4)
                set_phase(d2.tone, 2.161)
                shift_phase(d0.tone, 2.194)
            drive(d0, square(8, 0.1))
            sync(d0, d2, ro)
            set_frequency(d1.tone, 5097348926.2)
            for _ in range(5):
                sync(d1, d2, ro)
                set_frequency(d1.tone, 5103978473.4)
        sync(d0, d2, ro)
        set_phase(d0.tone, 0.996)
        drive(d1, square(16, 0.1))
    for _ in range(7):
        sync(d1, d2, ro)
        for _ in range(5):
            for _ in range(2):
                set_frequency(d2.tone, 5197496613.0)
                set_phase(d1.tone, 2.217)
            wait(ro, 32)
        wait(d1, 32)
        wait(d1, 56)
        for _ in range(5):
            wait(d1, 16)
            for _ in range(7):
                drive(d0, square(8, 0.1))
                set_phase(d0.tone, -2.425)
                set_phase(d2.tone, -0.397)
            for _ in range(4):
                shift_frequency(ro.tone, 1794923.1)
                wait(d1, 56)
            gate(a)
    for _ in range(9):
        sync(d0, d2)
        sync(d0, d1, d2)
    wait(d0, 8)
    shift_frequency(d0.tone, -1423224.0)
    for _ in range(3):
        set_phase(ro.tone, -2.107)
        sync(d0, d2, ro)
        sync(d0, d2)
        for _ in range(4):
            for _ in range(7):
                for _ in range(5):
                    shift_frequency(d1.tone, 2969276.9)
                    sync(d0, d2, ro)
                drive(d0, square(8, 0.1))
                set_phase(ro.tone, -2.01)
                gate(a)
            wait(d1, 8)
            drive(d1, square(24, 0.1))
            drive(d1, square(24, 0.1))
            wait(d0, 56)
        shift_phase(d0.tone, -1.367)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))
    drive(d2, square(16, 0.1))
    readout(ro, square(16, 0.05))
"""

# A nest whose first change of the tone is its own last in the round:
# raising it does not settle, so its loop's period rises instead.
UNSETTLED = """\
    for _ in range(2):
        for _ in range(3):
            shift_frequency(d1.tone, 2174001.7)
            sync(d1, d2)
            sync(d0, d2)
        drive(d0, square(40, 0.1))
"""


def _change_places(scheduled) -> list[tuple]:
    """Each change's kind, start and periods, in program order."""
    found: list[tuple] = []

    def walk(nodes):
        for node in nodes:
            if node[0] == "for":
                walk(node[2])
            elif node[0] == "if":
                walk(node[1])
                walk(node[2])
            elif node[0] in (*CHANGES, "shift_phase", "set_phase"):
                found.append((node[0], node[4], tuple(node[6])))

    walk(scheduled._module.site_tree()[1])
    return found


@pytest.mark.parametrize(
    ("source", "policy"),
    # late 210 calls a kernel with its own schedule, which rcp does not take.
    [
        pytest.param(
            "late 518",
            "alap",
            marks=pytest.mark.xfail(
                reason="the last set_phase is not at the drive that plays it", strict=True
            ),
        ),
        ("late 210", "asap"),
        ("late 210", "alap"),
    ],
)
def test_a_loop_that_does_not_settle_moves_no_change_of_another_loop(source, policy, tmp_path):
    # The loop whose period rises redoes only its own changes: those of the
    # program before it are where they are without it. (Under alap late
    # 518's last set_phase is held at the drive that plays it, which the
    # inserted loop moves: it is at that drive's start in both.)
    program = {"late 518": LATE_518, "late 210": LATE_210}[source]
    lines = program.splitlines(keepends=True)
    at = max(i for i, line in enumerate(lines) if line.startswith("    drive(d0, square(16"))
    both = "".join(lines[:at]) + UNSETTLED + "".join(lines[at:])
    system = ladder_target(4)
    places = []
    for name, text in (("alone", program), ("both", both)):
        folder = tmp_path / name
        folder.mkdir()
        scheduled = pulse.compile(
            pulse.kernel(_loaded(text, folder)),
            schedule=policy,
            unroll_threshold=ROLLED,
            quantum_system=system,
        ).lower(*system.qudits[:3])
        places.append(_change_places(scheduled))
        if source == "late 518":
            top = scheduled._module.site_tree()[1]
            last = max(i for i, node in enumerate(top) if node[0] == "set_phase")
            drive = next(
                node for node in top[last + 1 :] if node[0] == "drive" and node[3] == top[last][3]
            )
            assert top[last][4] == drive[4], (name, top[last][4], drive[4])
    alone, both_places = places
    if source == "late 518":
        alone = alone[:-1]
    assert both_places[: len(alone)] == alone


def measured_arm(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    wait(ro, 32)
    shift_phase(d0.tone, -0.443)
    wait(ro, 16)
    for _ in range(2):
        if readout(ro, square(16, 0.05)):
            drive(d1, square(40, 0.1))
        else:
            set_frequency(d1.tone, 5103021125.5)
            wait(d1, 56)
        sync(d1, d2)
        drive(d2, square(24, 0.1))
        drive(d1, square(16, 0.1))
    drive(d0, square(16, 0.1))


def _ends_and_changes(nodes, rounds=(), ends=None, made=None):
    """Each readout's end and each set_frequency's start, in the order they
    run (both arms of a branch)."""
    ends = [] if ends is None else ends
    made = [] if made is None else made
    for node in nodes:
        if node[0] == "for":
            for k in range(node[1]):
                _ends_and_changes(node[2], (*rounds, k), ends, made)
        elif node[0] == "if":
            _ends_and_changes(node[1], rounds, ends, made)
            _ends_and_changes(node[2], rounds, ends, made)
        elif node[0] in ("readout", "set_frequency"):
            at = node[4] + sum(k * p for k, p in zip(rounds, node[6], strict=True))
            if node[0] == "readout":
                ends.append(at + node[5])
            else:
                made.append(at)
    return ends, made


@pytest.mark.parametrize("policy", POLICIES)
def test_a_change_in_a_measured_arm_is_made_once_its_readout_ends(policy):
    system = ladder_target(4)
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = pulse.compile(
            pulse.kernel(measured_arm),
            schedule=policy,
            unroll_threshold=threshold,
            quantum_system=system,
        ).lower(*system.qudits[:3])
        ends, made = _ends_and_changes(scheduled._module.site_tree()[1])
        # Each round's change after that round's readout.
        assert len(made) == 2
        assert all(change >= end for change, end in zip(made, ends, strict=False))


_HEADER = "from cudaq_pulse.ops import *  # noqa: F403\n\n"

# Programs reduced from random ones: changes merged once after an inner
# loop, changes after a loop whose rounds carry the tone through a branch on
# a measurement, and lines and tones read on different patterns.
ROUNDS_BEFORE = {
    "merged after an inner loop": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    drive(d1, square(40, 0.1))
    for _ in range(2):
        for _ in range(3):
            for _ in range(2):
                shift_frequency(d1.tone, 1.0e6)
            sync(d1, ro)
            sync(d0, d2, ro)
        drive(d0, square(24, 0.1))
    drive(d1, square(16, 0.1))
    drive(d0, square(16, 0.1))
""",
    "merged before a measured arm": """\
def program(a, b, c):
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(2):
            set_frequency(d2.tone, 5201265416.1)
        if readout(ro, square(16, 0.05)):
            readout(ro, square(16, 0.05))
        else:
            shift_frequency(d2.tone, -737868.6)
    drive(d2, square(16, 0.1))
""",
    "after rounds with a measured arm": """\
def program(a, b, c):
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    fr = 100000.0
    for _ in range(2):
        shift_frequency(d2.tone, -4646739.2)
        for _ in range(2):
            if readout(ro, square(16, 0.05)):
                set_frequency(ro.tone, 5099095571.7)
            else:
                set_phase(d2.tone, -2.783)
        fr = fr + 42598.9
""",
    "after rounds with a measured arm, written out": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    ro = get_readout_line(b)
    for _ in range(3):
        set_frequency(d1.tone, 5101209543.1)
        for _ in range(5):
            if readout(ro, square(16, 0.05)):
                readout(ro, square(32, 0.05))
            else:
                drive(d0, square(24, 0.1))
                set_phase(d1.tone, -2.997)
        wait(d0, 56)
""",
    "line and tone on two patterns": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    d2 = get_drive_line(c)
    fr = 100000.0
    drive(d2, square(1600, 0.1))
    for _ in range(2):
        shift_frequency(d0.tone, fr)
        for _ in range(2):
            for _ in range(2):
                set_phase(d0.tone, 1.621)
                for _ in range(2):
                    drive(d0, square(24, 0.1))
            sync(d0, d2)
        fr = fr + 79369.4
""",
    "four deep with a readout each round": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(2):
            for _ in range(2):
                for _ in range(2):
                    set_phase(ro.tone, 0.615)
                    wait(d0, 56)
                    sync(d0, d1)
                    readout(ro, square(16, 0.05))
                sync(d1, d2)
                drive(d0, square(16, 0.1))
            drive(d2, square(40, 0.1))
            for _ in range(2):
                sync(d1, ro)
                sync(d0, d1, d2)
        readout(ro, square(32, 0.05))
""",
    "merged changes before a readout nest": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(2):
            wait(ro, 32)
        for _ in range(2):
            for _ in range(2):
                set_frequency(d0.tone, 5001204903.1)
            for _ in range(2):
                shift_phase(d0.tone, 1.969)
                sync(d0, ro)
                readout(ro, square(16, 0.05))
""",
    "merged changes, then synced rounds": """\
def program(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(400, 0.1))
    for _ in range(2):
        for _ in range(2):
            wait(d1, 32)
            shift_phase(d0.tone, -2.12)
        for _ in range(2):
            set_phase(d0.tone, -2.404)
            sync(d0, d1)
""",
    "rounds that free the line on no one pattern": """\
def program(a, b, c):
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    ro = get_readout_line(b)
    for _ in range(2):
        for _ in range(2):
            set_phase(d2.tone, 2.737)
        drive(d2, square(24, 0.1))
        for _ in range(2):
            readout(ro, square(32, 0.05))
            for _ in range(2):
                set_frequency(d2.tone, 5201698378.1)
                sync(d1, d2, ro)
""",
}


# Early in the tree only (the export has each change where the loop
# written out has it): the rounds' syncs under asap and rcp.
_ROUNDS_BEFORE_OPEN = {
    ("merged changes, then synced rounds", "asap"),
    ("merged changes, then synced rounds", "rcp"),
}


@pytest.mark.parametrize(
    ("name", "policy"),
    [
        pytest.param(
            name,
            policy,
            marks=pytest.mark.xfail(reason="a change early in the tree", strict=True),
        )
        if (name, policy) in _ROUNDS_BEFORE_OPEN
        else (name, policy)
        for name in ROUNDS_BEFORE
        for policy in POLICIES
    ],
)
def test_a_change_is_after_the_changes_of_the_rounds_before(name, policy, tmp_path):
    # No change before its line or its tone is free, merged or after a loop
    # with measured arms, nor after the pulse that plays with it.
    program = _loaded(_HEADER + ROUNDS_BEFORE[name], tmp_path)
    system = ladder_target(4)
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = pulse.compile(
            pulse.kernel(program),
            schedule=policy,
            unroll_threshold=threshold,
            quantum_system=system,
        ).lower(*system.qudits[:3])
        assert not _early(scheduled, {}), (threshold, _early(scheduled, {})[:3])
        assert not _past(scheduled), (threshold, _past(scheduled)[:3])


def test_an_unread_line_with_no_pulse_to_hold_the_change_puts_it_after_the_program(tmp_path):
    # The nest is too deep to read where d1 is free, and no drive or readout
    # plays with the change: it is made once every op of the program has
    # ended, never before d1 is free.
    source = _nest_source("deep").replace("        drive(d1, square(16, 0.1))\n", "")
    program = _loaded(source, tmp_path)
    system = ladder_target(4)
    for policy in ("asap", "alap"):
        scheduled = pulse.compile(
            pulse.kernel(program), schedule=policy, unroll_threshold=ROLLED, quantum_system=system
        ).lower(*system.qudits[:3])
        assert not _early(scheduled, {}), (policy, _early(scheduled, {})[:3])


def test_an_unread_line_holds_the_change_at_a_drive_on_another_line(tmp_path):
    # As where the line is read: the drive on d0 that plays with the change
    # holds it, without an error.
    source = _nest_source("deep").replace(
        "        drive(d1, square(16, 0.1))\n",
        "        drive(d0, square(16, 0.1), tone=d1.tone)\n",
    )
    program = _loaded(source, tmp_path)
    system = ladder_target(4)
    scheduled = pulse.compile(
        pulse.kernel(program), schedule="asap", unroll_threshold=ROLLED, quantum_system=system
    ).lower(*system.qudits[:3])
    assert not _past(scheduled), _past(scheduled)[:3]
