# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept as a loop whose square drives meet closer than its
controller allows fuses as its rounds written out do: the drive before the
loop with the first round's first drive, a round's last drive with the next
round's first, and the last round's last drive with the drive after the
loop. On a controller that issues two operations of a line exactly
``instruction_cycles`` apart or at least ``instruction_cycles +
min_idle_cycles`` apart, eight-cycle drives one after another that stay
apart are refused: kept, such a loop compiles as it does written out. A
loop the controller takes as it is stays as it is, even where written out
its drives would fuse.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Qudit
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import ladder_target
from tests.test_spacing_across_run_time_waits import SPACED, _system, gap

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Fewer rounds than a check walks one by one (64), and more.
ROUNDS = (3, 70)
WRITTEN = 10**6


@pulse.kernel
def _pulse_of(d):
    drive(d, square(8, 0.1))


def _programs(rounds: int, unroll_threshold: int) -> dict:
    """Kernels of two qudits, each with a loop of *rounds* rounds kept
    (*unroll_threshold* 0) or written out."""
    k = pulse.kernel(unroll_threshold=unroll_threshold)

    @k
    def train(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            drive(d, square(8, 0.1))

    @k
    def before(a, b):
        d = get_drive_line(a)
        drive(d, square(8, 0.1))
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            wait(d, 40)

    @k
    def boundary(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            wait(d, 32)
            drive(d, square(8, 0.1))

    @k
    def after(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            wait(d, 40)
            drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))

    @k
    def all_three(a, b):
        d = get_drive_line(a)
        drive(d, square(8, 0.1))
        for _ in range(rounds):
            drive(d, square(16, 0.1))
            wait(d, 40)
            drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))

    @k
    def two_lines(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            drive(e, square(16, 0.1))
            wait(e, 32)
            drive(e, square(8, 0.1))

    @k
    def nested(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            for _ in range(4):
                drive(d, square(8, 0.1))
            wait(d, 32)

    @k
    def nested_train(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            for _ in range(2):
                drive(d, square(8, 0.1))

    @k
    def nested_before(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        drive(e, square(8, 0.1))
        for _ in range(rounds):
            for _ in range(3):
                drive(d, square(8, 0.1))
                drive(e, square(24, 0.1))
                wait(d, 32)
            wait(d, 16)

    @k
    def amplitudes(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            drive(d, square(32, 0.1))
            drive(d, square(32, 0.2))

    @k
    def phase(a, b):
        d = get_drive_line(a)
        for _ in range(rounds):
            drive(d, square(32, 0.1))
            shift_phase(d.tone, 0.5)

    @k
    def called(a, b):
        d = get_drive_line(a)
        _pulse_of(d)
        for _ in range(rounds):
            _pulse_of(d)

    @k
    def other_tone(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        drive(d, square(16, 0.1))
        for _ in range(rounds):
            drive(e, square(16, 0.1))
            shift_phase(d.tone, 0.25)
        drive(d, square(16, 0.1))

    @k
    def synced(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            sync(d, e)
            drive(e, square(32, 0.1))
            drive(d, square(8, 0.1))

    return {
        kernel.__name__: kernel
        for kernel in (
            train,
            before,
            boundary,
            after,
            all_three,
            two_lines,
            nested,
            nested_train,
            nested_before,
            amplitudes,
            phase,
            called,
            other_tone,
            synced,
        )
    }


def _held(rounds: int, unroll_threshold: int):
    """A wait of run-time length between the drives of each round."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def held(a, b):
        d, r = get_drive_line(a), get_readout_line(a)
        drive(d, square(8, 0.1))
        for _ in range(rounds):
            outcome = readout(r, square(40, 0.05))
            length = gap.submit([outcome]).result()
            sync(d, r)
            drive(d, square(8, 0.1))
            wait(d, length, bounds=(32, 64))
            drive(d, square(8, 0.1))

    return held


def _events(kernel, qpu, policy: str) -> str | list:
    """The refusal of *kernel* under *policy*, or its drives and waits."""
    try:
        lowered = pulse.compile(kernel, quantum_system=qpu, schedule=policy).lower(*qpu.qudits[:2])
    except ControllerLimitError as refused:
        return " ".join(str(refused).split())
    return [
        [event["kind"], event["line"], event["start_cycles"], event["duration_cycles"]]
        for event in lowered.export_to_controller()["events"]
    ]


def outcomes() -> list:
    """Kept and written out, each program under each policy."""
    qpu = _system(1, **SPACED)
    found = []
    for rounds in ROUNDS:
        kept, written = _programs(rounds, 0), _programs(rounds, WRITTEN)
        kept["held"], written["held"] = _held(rounds, 0), _held(rounds, WRITTEN)
        for name in kept:
            for policy in POLICIES:
                found.append(
                    [
                        f"{name}/{rounds}/{policy}",
                        _events(kept[name], qpu, policy),
                        _events(written[name], qpu, policy),
                    ]
                )
    return found


def walked() -> list:
    """outcomes() in a process whose passes walk every round."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


# The programs whose drives meet closer than the controller allows: kept,
# they compile as written out.
MEET = (
    "train",
    "before",
    "boundary",
    "after",
    "all_three",
    "two_lines",
    "nested_train",
    "called",
)
# Programs the controller refuses kept as main compiles them, and takes
# kept now, with more drives than written out: what fuses only where the
# controller needs it to.
RESCUED = ("nested_before",)


def test_kept_compiles_as_written_out_and_walking_changes_nothing():
    skipped = json.loads(json.dumps(outcomes()))
    rescued = [name for name, kept, _ in skipped if name.split("/")[0] in RESCUED]
    assert rescued
    assert not [n for n, kept, _ in skipped if n in rescued and isinstance(kept, str)]
    meet = [one for one in skipped if one[0].split("/")[0] in MEET]
    refused = [name for name, kept, _ in meet if isinstance(kept, str)]
    assert not refused, refused
    differ = [name for name, kept, written in meet if kept != written]
    assert not differ, f"{len(differ)} of {len(meet)} differ kept and written out: {differ}"
    walk = walked()
    differ = [one[0] for one, other in zip(skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(skipped)} differ skipped and walked: {differ}"


def _drives(kernel, qpu, policy: str = "asap") -> list:
    lowered = pulse.compile(kernel, quantum_system=qpu, schedule=policy).lower(*qpu.qudits[:2])
    return [
        (event["start_cycles"], event["duration_cycles"])
        for event in lowered.export_to_controller()["events"]
        if event["kind"] == "drive"
    ]


def test_the_refused_kept_loops_compile_to_one_drive_and_to_fused_pairs():
    """The two loops a controller refused kept and took written out."""
    qpu = _system(1, **SPACED)
    for unroll_threshold in (0, WRITTEN):
        programs = _programs(4, unroll_threshold)
        assert _drives(programs["train"], qpu) == [(0, 32)]
        # One drive before the loop and the first round's fuse; each
        # round's wait then stands before a drive of 16 cycles.
        assert _drives(_programs(3, unroll_threshold)["before"], qpu) == [
            (0, 16),
            (56, 8),
            (104, 8),
        ]
        assert _drives(programs["boundary"], qpu) == [
            (0, 8),
            (40, 16),
            (88, 16),
            (136, 16),
            (184, 8),
        ]


def test_drives_apart_stay_apart():
    """A wait between drives, an amplitude or a phase that differs: the
    drives of a kept loop stay apart, as written out."""
    qpu = ladder_target(2)
    for unroll_threshold in (0, WRITTEN):
        programs = _programs(3, unroll_threshold)
        assert _drives(programs["amplitudes"], qpu) == [(32 * i, 32) for i in range(6)]
        assert _drives(programs["phase"], qpu) == [(32 * i, 32) for i in range(3)]


def _kept_loop(kernel, qpu) -> tuple[bool, int]:
    """Whether *kernel* keeps a loop, and how many drives its module has."""
    text = pulse.compile(kernel, quantum_system=qpu, schedule="asap").lower(*qpu.qudits[:2]).mlir()
    return "scf.for" in text, text.count("pulse.drive %")


def test_loops_the_controller_takes_stay_as_they_are():
    """Without a controller, or on one that takes drives as they meet, a
    kept loop's drives stay apart, though written out they fuse."""
    exact = _system(1, instruction_cycles=8, min_idle_cycles=8)
    for qpu in (ladder_target(2), exact):
        programs = _programs(4, 0)
        assert _kept_loop(programs["train"], qpu) == (True, 1)
        assert _kept_loop(programs["boundary"], qpu) == (True, 2)
        assert _kept_loop(programs["before"], qpu) == (True, 2)
    # Written out, they fuse.
    assert _drives(_programs(4, WRITTEN)["train"], exact) == [(0, 32)]
    assert _drives(_programs(4, 0)["train"], exact) == [(8 * i, 8) for i in range(4)]


# Main's events, (line, start, length), of a loop of 4 rounds of a drive on
# d and one on e, of these lengths, placed by the limits (one drive at a
# time): the controller takes them as rcp and alap_rcp place them, so the
# loop's drives stay apart.
PLACED = {
    (8, 16): [(0, 0, 8), (0, 24, 8), (0, 48, 8), (0, 72, 8)]
    + [(1, 8, 16), (1, 32, 16), (1, 56, 16), (1, 80, 16)],
    (16, 8): [(0, 0, 16), (0, 24, 16), (0, 48, 16), (0, 72, 16)]
    + [(1, 16, 8), (1, 40, 8), (1, 64, 8), (1, 88, 8)],
    (8, 24): [(0, 0, 8), (0, 32, 8), (0, 64, 8), (0, 96, 8)]
    + [(1, 8, 24), (1, 40, 24), (1, 72, 24), (1, 104, 24)],
}


def _both(first: int, second: int):
    @pulse.kernel(unroll_threshold=0)
    def both(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        for _ in range(4):
            drive(d, square(first, 0.1))
            drive(e, square(second, 0.1))

    return both


def test_a_program_placed_by_the_limits_compiles_as_before():
    """Refused as asap or alap places it, a program that rcp or alap_rcp
    places within the limits compiles so, its loop's drives apart."""
    system = pulse.ControlSystem(controllers=[pulse.Controller(**SPACED)], max_concurrent_drives=1)
    qpu = ladder_target(2, control_system=system)
    for (first, second), events in PLACED.items():
        both = _both(first, second)
        for policy, placed in (("asap", "rcp"), ("alap", "alap_rcp")):
            lowered = pulse.compile(both, quantum_system=qpu, schedule=policy).lower(
                *qpu.qudits[:2]
            )
            assert lowered.options.schedule == placed
            found = sorted(
                (e["line"], e["start_cycles"], e["duration_cycles"])
                for e in lowered.export_to_controller()["events"]
            )
            assert found == events, (first, second, policy)


def test_the_schedule_asked_for_is_fused_before_one_placed_by_the_limits():
    """Refused as asked and placed by the limits, a program is fused as
    asked first, then placed by the limits fused: alap fused takes it, as
    it takes its rounds written out; asap fused does not, so rcp places it
    fused, as written out."""
    system = pulse.ControlSystem(controllers=[pulse.Controller(**SPACED)], max_concurrent_drives=1)
    qpu = ladder_target(2, control_system=system)
    fused = [(0, 0, 24), (0, 56, 16), (0, 104, 16)]
    expected = {"asap": ("rcp", [*fused, (1, 24, 24)]), "alap": ("alap", [*fused, (1, 128, 24)])}

    def program(unroll_threshold):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def stepped(a, b):
            d, e = get_drive_line(a), get_drive_line(b)
            drive(d, square(8, 0.1))
            for _ in range(0, 6, 2):
                drive(e, square(8, 0.1))
                drive(d, square(16, 0.1))
                wait(d, 32)

        return stepped

    for policy, (placed, drives) in expected.items():
        for unroll_threshold in (0, WRITTEN):
            lowered = pulse.compile(
                program(unroll_threshold), quantum_system=qpu, schedule=policy
            ).lower(*qpu.qudits[:2])
            found = sorted(
                (e["line"], e["start_cycles"], e["duration_cycles"])
                for e in lowered.export_to_controller()["events"]
                if e["kind"] == "drive"
            )
            assert (lowered.options.schedule, found) == (placed, drives), (policy, unroll_threshold)


def test_a_fused_program_binds_its_values_as_written_out():
    """A kept loop fused for the controller, of a float parameter's
    amplitude: each call's value gives the events written out give, and the
    module stays a loop."""
    qpu = _system(1, **SPACED)

    def scaled(unroll_threshold):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def kernel(a, b, amp: float):
            d = get_drive_line(a)
            drive(d, square(8, amp))
            for _ in range(3):
                drive(d, square(8, amp))
                wait(d, 40)

        return pulse.compile(kernel, quantum_system=qpu, schedule="asap")

    def events(compiled, amp: float) -> list:
        # A kept loop's events name their round; written out, none.
        exported = compiled.lower(*qpu.qudits[:2], amp).export_to_controller()["events"]
        return [{k: v for k, v in e.items() if k != "iteration"} for e in exported]

    kept, written = scaled(0), scaled(WRITTEN)
    for amp in (0.1, 0.2, 0.1):
        assert events(kept, amp) == events(written, amp)
    exported = kept.lower(*qpu.qudits[:2], 0.1).export_to_controller()["events"]
    assert any(e["iteration"] for e in exported)
    # Its options name the fused pass; they compare, hash and pickle as any.
    options = kept.lower(*qpu.qudits[:2], 0.1).options
    assert options != written.lower(*qpu.qudits[:2], 0.1).options
    again = pickle.loads(pickle.dumps(options))
    assert again == options and hash(again) == hash(options)


def test_qudit_and_list_parameters_fuse_as_written_out():
    qpu = _system(1, **SPACED)
    k = pulse.kernel(unroll_threshold=0)

    @k
    def by_qudit(a: Qudit, b: Qudit):
        d = get_drive_line(a)
        for _ in range(4):
            drive(d, square(8, 0.1))

    @k
    def by_list(a, b, amps: list[float]):
        d = get_drive_line(a)
        for _ in range(4):
            drive(d, square(8, 0.1))

    for kernel, args in ((by_qudit, ()), (by_list, ([0.1, 0.2],))):
        lowered = pulse.compile(kernel, quantum_system=qpu, schedule="asap").lower(
            *qpu.qudits[:2], *args
        )
        drives = [
            (e["start_cycles"], e["duration_cycles"])
            for e in lowered.export_to_controller()["events"]
            if e["kind"] == "drive"
        ]
        assert drives == [(0, 32)], kernel


def test_a_billion_rounds_compile_in_bounded_time():
    """Kept loops of 10**9 rounds whose drives meet across rounds compile,
    lower and pass the check in bounded time and memory, to a loop of
    10**9 - 1 or - 2 rounds. A round of one drive does not fuse over so many
    rounds (the pulse would last 8 * 10**9 cycles): refused, as before."""
    qpu = _system(1, **SPACED)
    programs = _programs(10**9, 0)
    for name in ("before", "boundary", "after", "all_three"):
        start = time.perf_counter()
        lowered = pulse.compile(programs[name], quantum_system=qpu, schedule="asap").lower(
            *qpu.qudits[:2]
        )
        assert check(lowered) == [], name
        took = time.perf_counter() - start
        assert took < 20, (name, took)
    start = time.perf_counter()
    with pytest.raises(ControllerLimitError, match="needs exactly 24 or at least 32"):
        pulse.compile(programs["train"], quantum_system=qpu, schedule="asap").lower(*qpu.qudits[:2])
    assert time.perf_counter() - start < 20


def _meets_only_through_a_nested_loop(rounds: int):
    """Rounds whose drives meet only through a loop nested in them: a
    nested loop that starts each round, after a drive before the loop and
    up to a drive that ends the round; and one that ends each round, up to
    a drive after the loop. Kept, not written
    out, as the nested loops of so few rounds would be."""

    @pulse.kernel(unroll_threshold=0)
    def at_the_start(a, b):
        d = get_drive_line(a)
        drive(d, square(8, 0.1))
        for _ in range(rounds):
            for _ in range(2):
                drive(d, square(8, 0.1))
                wait(d, 32)
            drive(d, square(8, 0.1))

    @pulse.kernel(unroll_threshold=0)
    def at_the_end(a, b):
        d = get_drive_line(a)
        drive(d, square(8, 0.1))
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            for _ in range(2):
                wait(d, 32)
                drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))

    return at_the_start, at_the_end


@pytest.mark.parametrize("policy", POLICIES)
def test_rounds_meeting_through_a_nested_loop_stay_refused(policy):
    """Kept, such a loop is refused as before, at once: its rounds are not
    written out one at a time, each round's last drive meeting the next
    one's first drive through the nested loop."""
    qpu = _system(1, **SPACED)
    names = ("at_the_start", "at_the_end")
    for name, kernel in zip(names, _meets_only_through_a_nested_loop(10**4), strict=True):
        start = time.perf_counter()
        with pytest.raises(ControllerLimitError, match="needs exactly 24 or at least 32"):
            pulse.compile(kernel, quantum_system=qpu, schedule=policy).lower(*qpu.qudits[:2])
        took = time.perf_counter() - start
        assert took < 5, (name, policy, took)


if __name__ == "__main__":
    print(json.dumps(outcomes()))
