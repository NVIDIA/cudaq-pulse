# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop of requests whose answer shifts the phase of a tone that no
pulse in the loop plays schedules as written out, whether the passes leave
rounds out or walk every one of them, and lowers under `alap` and
`alap_rcp` in time about linear in its rounds, as under `asap`.

Going backward, a round that left the tone where it was while every other
value moved was taken as steady, and the rounds left out moved each phase
change with the rest: the rounds those changes then differed in were
peeled off one per pass, each pass walking the rounds written out before,
in time that grew with the cube of the rounds.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, shift_phase, square

from tests._work import cpu_seconds_each

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

QS = pulse.quantum_system("transmon_surface17")
POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pulse.classical(max_latency_ns=20)
def flip(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


# The loop and a drive of the tone after it; the loop alone; and the loop
# in a loop of 3 rounds, the drive after both.
SHAPES = ("played", "unplayed", "nested")


def _kernel(rounds: int, threshold: int, shape: str = "played"):
    outer = 3 if shape == "nested" else 1

    @pulse.kernel(unroll_threshold=threshold)
    def k(qudit):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        for _ in range(outer):
            for _ in range(rounds):
                answer = flip.submit([readout(r, square(24, 0.05))])
                if answer.result():
                    shift_phase(d.tone, 0.25)
        if shape != "unplayed":
            drive(d, square(16, 0.1))

    return k


def _compiled(rounds: int, policy: str, threshold: int = 0, shape: str = "played"):
    return pulse.compile(_kernel(rounds, threshold, shape), quantum_system=QS, schedule=policy)


def _lower(compiled):
    with warnings.catch_warnings():
        # A loop of requests whose answer nothing bounds in time.
        warnings.simplefilter("ignore")
        return compiled.lower(QS.qudit("X1"))


def events(rounds: int, policy: str, threshold: int, shape: str = "played") -> list:
    """The export's events with the phase each plays at, in one order whatever order
    the export lists them in."""
    exported = _lower(_compiled(rounds, policy, threshold, shape)).export_to_controller()
    keys = ("start_cycles", "line", "kind", "duration_cycles", "phase_rad", "frequency_hz")
    return sorted(([e.get(k) for k in keys] for e in exported["events"]), key=repr)


def outcomes() -> list:
    """Kept and written out, 40 rounds, each shape under each policy."""
    return [[events(40, p, t, shape) for t in (0, 10**6)] for p in POLICIES for shape in SHAPES]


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


# alap peeled it; every policy and shape at level 1
# (test_kept_written_out_and_walked_agree).
@pytest.mark.level0
def test_a_kept_loop_whose_answer_shifts_a_phase_schedules_as_written_out():
    assert events(40, "alap", 0) == events(40, "alap", 10**6)


def test_kept_written_out_and_walked_agree():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(p, shape) for p in POLICIES for shape in SHAPES]
    differ = [name for name, (kept, written) in zip(names, skipped, strict=True) if kept != written]
    assert not differ, f"differ kept and written out: {differ}"
    differ = [
        name for name, one, other in zip(names, skipped, walked(), strict=True) if one != other
    ]
    assert not differ, f"differ skipped and walked: {differ}"


@pytest.mark.parametrize("shape", ["played", "nested"])
@pytest.mark.parametrize("policy", ["alap", "alap_rcp"])
def test_lowering_grows_about_linearly_in_the_rounds(policy, shape):
    # Four times the rounds: a walk of every round once takes about four
    # times as long, one that peels a round per pass sixteen to sixty-four.
    # Against asap at the most rounds, which leaves them out.
    few, many = 200, 800
    # Compiled again for each call: a compiled kernel keeps what it lowered.
    runs = {"few": (few, policy), "many": (many, policy), "asap": (many, "asap")}
    seconds = cpu_seconds_each(
        {name: lambda r=r: _lower(_compiled(*r, shape=shape)) for name, r in runs.items()}
    )
    floor = 0.002
    assert seconds["many"] < 8 * max(seconds["few"], floor), seconds
    assert seconds["many"] < 20 * max(seconds["asap"], floor), seconds


if __name__ == "__main__":
    print(json.dumps(outcomes()))
