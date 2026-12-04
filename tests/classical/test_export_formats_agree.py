# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two formats of the controller export say the same of every program:
the one that keeps loops rolled, written out, is the flat one, key by key.
Checked on generated kernels with loops, syncs, answers waited for, answers
taken by their budget, waits whose length is an answer and changes of a
tone's phase, on one controller, for which the rolled format is written. On
two controllers (a link per controller, and one shared) the flat export of
each controller's part is checked for what must hold of it alone.
"""

from __future__ import annotations

import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._exports import written_out_differs
from tests._handles import Q, ladder_target

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})


def _two_controllers(per_controller: bool) -> pulse.QuantumSystem:
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=per_controller)},
    )
    return ladder_target(4, control_system=system)


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def gap(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _source(rng: random.Random) -> str:
    """The text of a kernel ``k(a, b)`` drawn with *rng*."""
    count = [0]

    def name(prefix: str) -> str:
        count[0] += 1
        return f"{prefix}{count[0]}"

    def unit(depth: int, indent: int) -> list[str]:
        pad = "    " * indent
        k = rng.random()
        line = rng.choice(["da", "db"])
        if k < 0.16:
            length, amplitude = rng.choice([12, 20, 40]), rng.choice([0.1, 0.2])
            return [f"{pad}drive({line}, square({length}, {amplitude}))"]
        if k < 0.24:
            return [f"{pad}wait({line}, {rng.choice([8, 16, 100])})"]
        if k < 0.32:
            return [f"{pad}shift_phase({line}.tone, {rng.choice([0.25, 0.5, 1.0])})"]
        if k < 0.42:
            lines = ["da, db", "db, rb", "da, db, rb", "da, rb", "db, rb, ra", "da, ra"]
            return [f"{pad}sync({rng.choice(lines)})"]
        if k < 0.62:
            m, f = name("m"), name("f")
            out = [
                f"{pad}{m} = readout(rb, square({rng.choice([100, 400, 800])}, 0.05))",
                f"{pad}{f} = waited.submit([{m}]).result()",
            ]
            synced = rng.choice(["db, rb", "da, db, rb", "db, rb", None, "da, rb"])
            if synced:
                out.append(f"{pad}sync({synced})")
            if rng.random() < 0.8:
                on = rng.choice(["da", "db"])
                out += [f"{pad}if {f}:", f"{pad}    drive({on}, square(40, 0.2))"]
            if rng.random() < 0.3:
                out.append(f"{pad}sync({rng.choice(['da, db', 'db, rb', 'da, db, rb'])})")
            return out
        if k < 0.72:
            m, g = name("m"), name("g")
            return [
                f"{pad}{m} = readout(rb, square(200, 0.05))",
                f"{pad}{g} = decide.submit([{m}]).result()",
                f"{pad}sync(db, rb)",
                f"{pad}if {g}:",
                f"{pad}    drive(db, square(20, 0.2))",
            ]
        if k < 0.82:
            m, t = name("m"), name("t")
            out = [
                f"{pad}{m} = readout(rb, square(400, 0.05))",
                f"{pad}{t} = gap.submit([{m}]).result()",
                f"{pad}wait(db, {t} * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))",
            ]
            if rng.random() < 0.6:
                out.append(f"{pad}sync({rng.choice(['db, rb', 'da, db, rb'])})")
            return out
        if depth < 2:
            body: list[str] = []
            for _ in range(rng.randint(1, 4)):
                body += unit(depth + 1, indent + 1)
            return [f"{pad}for _ in range({rng.randint(2, 5)}):", *body]
        return [f"{pad}drive({line}, square(20, 0.1))"]

    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    ra = get_readout_line(a)",
        "    rb = get_readout_line(b)",
    ]
    for _ in range(rng.randint(2, 5)):
        lines += unit(0, 1)
    return "\n".join(lines) + "\n"


def _programs(seed: int):
    """The kernel of *seed* lowered on one controller and on two (a link
    per controller, and one shared), kept rolled and written out; those the
    compiler refuses are left out."""
    scope = {"pulse": pulse, "waited": waited, "decide": decide, "gap": gap}
    exec(compile(_source(random.Random(seed)), f"<generated {seed}>", "exec"), scope)  # noqa: S102
    per, shared = _two_controllers(True), _two_controllers(False)
    for label, options, qudits in (
        ("one controller", {"control_system": ONE}, (Q[0], Q[1])),
        ("a link per controller", {"quantum_system": per}, (per.qudits[0], per.qudits[2])),
        ("a shared link", {"quantum_system": shared}, (shared.qudits[0], shared.qudits[2])),
    ):
        for threshold in (0, 1000):
            try:
                kernel = pulse.kernel(scope["k"], unroll_threshold=threshold)
                lowered = pulse.compile(kernel, **options).lower(*qudits)
            except pulse.PulseError:
                continue
            yield f"{label}, unroll_threshold={threshold}", lowered


# The seeds whose kernel has a sync after a loop kept rolled that holds a
# wait whose length is an answer, and the first of the rest.
_SEEDS = [380, 819, 997, *range(40)]


def _compare(seed: int) -> tuple[int, int]:
    """How many flat exports of the kernel of *seed* were checked, and how
    many of them were compared with the rolled export written out. The
    format that keeps loops rolled is written for one controller, so on two
    controllers only the flat export of each controller's part is checked."""
    checked = compared = 0
    for label, lowered in _programs(seed):
        for part in ({}, {"controller": 0}, {"controller": 1}):
            try:
                flat = lowered.export_to_controller(version=1, **part)
            except pulse.PulseError:
                continue
            # No sync is listed before its segment starts.
            starts = [segment["start_cycles"] for segment in flat["segments"]]
            for event in flat["events"]:
                if event["kind"] == "sync" and event["start_cycles"] is not None:
                    assert event["start_cycles"] >= starts[event.get("segment", 0)], (
                        seed,
                        label,
                        part,
                        event,
                    )
            checked += 1
            try:
                rolled = lowered.export_to_controller(version=2, **part)
            except pulse.PulseError:
                continue
            written_out = controller.unroll(rolled)
            differ = written_out_differs(flat, written_out)
            assert not differ, (seed, label, part, differ)
            compared += 1
    return checked, compared


@pytest.mark.parametrize("seed", [pytest.param(380, marks=pytest.mark.level0), *_SEEDS[1:]])
def test_the_rolled_export_written_out_is_the_flat_export(seed):
    checked, compared = _compare(seed)
    assert compared and checked >= compared


@pytest.mark.level2
def test_the_rolled_export_written_out_is_the_flat_export_for_a_thousand_kernels():
    counts = [_compare(seed) for seed in range(40, 1000)]
    compared = sum(n for _, n in counts)
    # Each kernel on one controller, kept rolled and written out, and the
    # flat exports of two controllers' parts besides.
    assert compared >= 1900 and sum(n for n, _ in counts) > compared
