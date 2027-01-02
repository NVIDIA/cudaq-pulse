# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop around a kept loop of requests is scheduled as written out.

A round of a loop around a kept loop of requests may hold more requests
than the link has slots, which the requests then wait for in every round.
The rounds after one that moves the link's slots as it moves the rest
repeat it: they are left out under every policy, so that a loop of 10**9
rounds is scheduled in bounded time and memory (tests/test_scheduler_1e9),
and the program kept is the program written out, its rounds left out or
walked one by one.

The programs are random: loops of 2 to 33 rounds nested 1 to 3 deep
around a loop of 2 to 12 rounds of 1 to 3 requests each, on a link of 1,
2, 3 or 64 slots; the loops in an arm of a branch whose other arm makes a
request too, or not; the round in a kernel of its own that the loop calls,
or not.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square

from tests import _seeds

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: only the
# child of `_walked` sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
QS = pulse.quantum_system("transmon_surface17")
Q, OTHER = QS.qudit("X1"), QS.qudit("D1")
# The rcp policies drive one line at a time: the two drive lines take turns.
_LANES = {"max_concurrent_drives": 1, "max_concurrent_readouts": 1}
_NEST_SEEDS = [*range(20)]


@pulse.classical(max_latency_ns=10, link="service")
def ask(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.classical(max_latency_ns=40, link="service")
def ask_long(outcome: pulse.Bits) -> bool:
    return not outcome[0]


def _source(seed: int) -> tuple[str, int]:
    """The kernel `k` of `seed` and the slots of its link."""
    rng = random.Random(seed)
    depth = rng.choice([1, 2, 3])
    trips = [rng.choice([2, 5, 9, 17, 33]) for _ in range(depth)]
    rounds = rng.choice([2, 3, 5, 7, 12])
    # At most 1500 rounds of requests written out.
    while math.prod(trips) * rounds > 1500:
        trips[trips.index(max(trips))] //= 2
    asks = rng.choice([1, 2, 3])
    in_arm = rng.random() < 0.5
    called = rng.random() < 0.5
    slots = rng.choice([1, 2, 3, 64])
    step = [f"m = readout(r, square({rng.choice([8, 16, 40])}, 0.05))"]
    step += [f"a{i} = {rng.choice(['ask', 'ask_long'])}.submit([m])" for i in range(asks)]
    driven = [rng.choice(["d", "o"]) for _ in range(asks)]
    for i, line in enumerate(driven):
        step += [f"if a{i}.result():", f"    drive({line}, square({rng.choice([4, 12, 24])}, 0.1))"]
    # Each round takes the lines it drives (an unused one is not asked for).
    step.insert(0, "d, r = get_drive_line(q), get_readout_line(q)")
    if "o" in driven:
        step.insert(1, "o = get_drive_line(other)")
    lines = []
    if called:
        lines += ["@pulse.kernel", "def step(q, other):"] + ["    " + s for s in step] + [""]
        body = ["step(q, other)"]
    else:
        body = step
    lines += ["def k(q, other):"]
    lines += [
        "    d, r = get_drive_line(q), get_readout_line(q)",
        "    drive(d, square(16, 0.1))",
    ]
    indent = "    "
    if in_arm:
        lines += [f"{indent}if readout(r, square(48, 0.05)):"]
        indent += "    "
    for trip in [*trips, rounds]:
        lines += [f"{indent}for _ in range({trip}):"]
        indent += "    "
    lines += [indent + s for s in body]
    if in_arm:
        lines += [
            "    else:",
            "        if ask.submit([readout(r, square(16, 0.05))]).result():",
            "            drive(d, square(4, 0.2))",
        ]
    lines += ["    drive(d, square(16, 0.1))"]
    return "\n".join(lines) + "\n", slots


def _kernel(seed: int, unroll_threshold: int):
    source, _ = _source(seed)
    scope = dict(vars(pulse.ops)) | {"pulse": pulse, "ask": ask, "ask_long": ask_long}
    exec(source, scope)
    return pulse.kernel(scope["k"], unroll_threshold=unroll_threshold)


def _rows(seed: int, policy: str, unroll_threshold: int) -> list:
    """The schedule and the requests of `seed` under `policy`."""
    _, slots = _source(seed)
    system = pulse.ControlSystem(
        links={"service": Link(fixed_ns=4, slots=slots)}, **(_LANES if "rcp" in policy else {})
    )
    kernel = _kernel(seed, unroll_threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = pulse.compile(
            kernel,
            quantum_system=QS,
            control_system=system,
            schedule=policy,
        ).lower(Q, OTHER)
    return _program_rows(program)


def _program_rows(program) -> list:
    """The events of `program` and its requests, each in order of time."""
    events = [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule]
    calls = [(c.submit_cycles, c.due_cycles) for c in program.classical_report()]
    return [sorted(events), sorted(calls)]


def _all_rows(seeds, unroll_threshold: int) -> dict:
    return {
        f"{seed} {policy}": _rows(seed, policy, unroll_threshold)
        for seed in seeds
        for policy in POLICIES
    }


def _walked(seeds) -> dict:
    """_all_rows(seeds, 0) in a process whose passes walk every round."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, json.dumps(list(seeds))],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout.splitlines()[-1])


@pulse.kernel(unroll_threshold=0)
def nest_kept(q):
    d, r = get_drive_line(q), get_readout_line(q)
    if readout(r, square(48, 0.05)):
        for _ in range(12):
            for _ in range(7):
                if ask.submit([readout(r, square(16, 0.05))]).result():
                    drive(d, square(12, 0.1))
    elif ask.submit([readout(r, square(16, 0.05))]).result():
        drive(d, square(4, 0.2))


@pulse.kernel(unroll_threshold=10**4)
def nest_written_out(q):
    d, r = get_drive_line(q), get_readout_line(q)
    if readout(r, square(48, 0.05)):
        for _ in range(12):
            for _ in range(7):
                if ask.submit([readout(r, square(16, 0.05))]).result():
                    drive(d, square(12, 0.1))
    elif ask.submit([readout(r, square(16, 0.05))]).result():
        drive(d, square(4, 0.2))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_around_a_kept_loop_of_requests_on_three_slots_is_the_loop_written_out(policy):
    """12 rounds of 7 requests each, on 3 slots, in an arm whose other arm
    makes a request too (tests/skip_walk_cases/kept_requests_nested_rounds_7
    in Python): the requests wait for the slots in every round, and the
    outer loop, walked round by round before, now leaves its rounds out."""
    system = pulse.ControlSystem(
        links={"service": Link(fixed_ns=4, slots=3)}, **(_LANES if "rcp" in policy else {})
    )
    rows = []
    for kernel in (nest_kept, nest_written_out):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            program = pulse.compile(
                kernel, quantum_system=QS, control_system=system, schedule=policy
            ).lower(Q)
        rows.append(_program_rows(program))
    assert rows[0] == rows[1]
    assert len(rows[0][1]) == 12 * 7 + 1


@pytest.mark.parametrize("seed", _NEST_SEEDS)
def test_a_kept_nest_of_requests_is_the_nest_written_out(seed):
    kept = _all_rows([seed], 0)
    written = _all_rows([seed], 10**4)
    differ = [name for name in kept if kept[name] != written[name]]
    assert not differ, (_source(seed)[0], differ)


@pytest.mark.level3
@pytest.mark.parametrize(
    "first_seed",
    [pytest.param(seed, id=f"{seed}-{seed + 19}") for seed in range(0, 200, 20)],
)
def test_a_kept_nest_of_requests_is_the_nest_written_out_at_every_seed(first_seed):
    # All 200 seeds in one case took 24 to 47 minutes under the sanitizers;
    # batches let CI spread them over shards and workers.
    _seeds.every_seed(
        test_a_kept_nest_of_requests_is_the_nest_written_out,
        range(first_seed, first_seed + 20),
        keep="_NEST_SEEDS",
    )


def test_a_kept_nest_of_requests_is_scheduled_alike_skipped_and_walked():
    skipped = json.loads(json.dumps(_all_rows(_NEST_SEEDS, 0)))
    walked = _walked(_NEST_SEEDS)
    differ = [name for name in skipped if skipped[name] != walked[name]]
    assert not differ, differ


@pytest.mark.level3
@pytest.mark.parametrize(
    "first_seed",
    [pytest.param(seed, id=f"{seed}-{seed + 9}") for seed in range(0, 200, 10)],
)
def test_a_kept_nest_of_requests_is_scheduled_alike_skipped_and_walked_at_every_seed(first_seed):
    # Each walked child gets a separate timeout, and CI can shard the batches.
    seeds = range(first_seed, first_seed + 10)
    skipped = json.loads(json.dumps(_all_rows(seeds, 0)))
    walked = _walked(seeds)
    differ = [name for name in skipped if skipped[name] != walked[name]]
    assert not differ, differ


if __name__ == "__main__":
    print(json.dumps(_all_rows(json.loads(sys.argv[1]), 0)))
