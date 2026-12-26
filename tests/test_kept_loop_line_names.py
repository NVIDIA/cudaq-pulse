# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two names for one line across kept loops (an alias, a second fetch, a
name rebound from one line to another) compile kept, nested or not, and
their export equals the written-out program's. The schedule is the same
whether the passes leave rounds out or walk every one of them.

A line is one linear value: every name bound to it is a view of the line's
current value, and a kept loop carries the line once, whatever names the
body left on it. Carried once per name, the line had two values in the
loop, and the program failed to compile.

Besides the shapes written here, programs are generated from a fixed seed:
fetches, aliases and uses of the drive lines of two qudits and the readout
line of one, before, in and after two nested loops.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
)

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

QS = pulse.quantum_system("transmon_surface17")


# Two pulses of different amplitudes: written out, the pulse that ends one
# round and the one that starts the next do not fuse into one.
@pulse.kernel
def _two(d):
    drive(d, square(40, 0.1))
    drive(d, square(16, 0.2))


@pulse.kernel
def _read(r):
    readout(r, square(24, 0.05))
    readout(r, square(16, 0.07))


def _outer_fetch_inner_refetch(q, o):
    # The outer body's name is left on the line's value before the inner loop.
    for _ in range(3):
        p = get_drive_line(q)
        for _ in range(4):
            d = get_drive_line(q)
            _two(d)
    _two(p)


def _fetched_twice(q, o):
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            p = get_drive_line(q)
            _two(d)
    _two(p)


def _fetched_again_after_drive(q, o):
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            _two(d)
            p = get_drive_line(q)
    _two(p)


def _alias_after_drive(q, o):
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            _two(d)
            p = d
    _two(p)


def _rebound_to_driven_line(q, o):
    # Inner loop fetches the other line and leaves it; the outer body
    # rebinds the name to the driven line.
    for _ in range(3):
        for _ in range(4):
            x = get_drive_line(o)
            d = get_drive_line(q)
            _two(d)
        x = get_drive_line(q)
    _two(x)


def _rebound_from_other_line(q, o):
    # Bound to one line before the loop, rebound in the body to another.
    x = get_drive_line(o)
    drive(x, square(8, 0.3))
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            x = get_drive_line(q)
            _two(d)
    _two(x)


def _alias_of_name_bound_before(q, o):
    e = get_drive_line(o)
    for _ in range(3):
        f = e
        d = get_drive_line(q)
        _two(d)
        _two(f)
    _two(e)


def _two_names_for_a_tone(q, o):
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            t = d.tone
            u = d.tone
            shift_phase(t, 0.25)
            _two(d)
    shift_phase(u, 0.5)
    _two(d)


@pulse.classical(max_latency_ns=20)
def _flip(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


def _alias_in_measured_arm(q, o):
    r = get_readout_line(q)
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            answer = _flip.submit([readout(r, square(24, 0.05))])
            if answer.result():
                p = d
                _two(p)
            else:
                p = get_drive_line(q)
            _two(d)
    _two(p)


def _two_names_one_driven_in_measured_arm(q, o):
    r = get_readout_line(q)
    for _ in range(3):
        for _ in range(4):
            d = get_drive_line(q)
            e = get_drive_line(q)
            answer = _flip.submit([readout(r, square(24, 0.05))])
            if answer.result():
                _two(e)
            _two(d)
    _two(e)


def _two_names_for_a_readout_line(q, o):
    for _ in range(3):
        for _ in range(4):
            r = get_readout_line(q)
            s = get_readout_line(q)
            readout(r, square(24, 0.05))
            _two(get_drive_line(q))
    readout(s, square(16, 0.07))


SHAPES = {
    "outer_fetch_inner_refetch": _outer_fetch_inner_refetch,
    "fetched_twice": _fetched_twice,
    "fetched_again_after_drive": _fetched_again_after_drive,
    "alias_after_drive": _alias_after_drive,
    "rebound_to_driven_line": _rebound_to_driven_line,
    "rebound_from_other_line": _rebound_from_other_line,
    "alias_of_name_bound_before": _alias_of_name_bound_before,
    "alias_in_measured_arm": _alias_in_measured_arm,
    "two_names_one_driven_in_measured_arm": _two_names_one_driven_in_measured_arm,
    "two_names_for_a_readout_line": _two_names_for_a_readout_line,
    "two_names_for_a_tone": _two_names_for_a_tone,
}

# Drive names and their lines; one readout name and its line. A name keeps
# its kind, so every round of a body uses it as the first did.
_DRIVES = ("d", "e", "p")
_DRIVE_LINES = ("get_drive_line(q)", "get_drive_line(o)")
_READS = ("r", "s")
_READ_LINES = ("get_readout_line(q)",)


def _program(rng: random.Random) -> str:
    """The source of one kernel ``k(q, o)``: statements before, in and after
    a kept loop, and a loop nested in it in most programs."""
    bound: set[str] = set()

    def statement(indent: str) -> str:
        kind = rng.random()
        names, lines, use = (
            (_DRIVES, _DRIVE_LINES, "_two")
            if rng.random() < 0.75
            else (_READS, _READ_LINES, "_read")
        )
        have = [n for n in names if n in bound]
        name = rng.choice(names)
        if kind < 0.35 or not have:
            bound.add(name)
            return f"{indent}{name} = {rng.choice(lines)}"
        if kind < 0.55:
            bound.add(name)
            return f"{indent}{name} = {rng.choice(have)}"
        if kind < 0.65:
            a, b = rng.sample(have, 2) if len(have) > 1 else (have[0], have[0])
            return f"{indent}{a}, {b} = {b}, {a}"
        if kind < 0.75:
            return f"{indent}shift_phase({rng.choice(have)}.tone, 0.25)"
        if kind < 0.82:
            return f"{indent}{use}({rng.choice(lines)})"
        return f"{indent}{use}({rng.choice(have)})"

    def block(indent: str, low: int, high: int) -> list[str]:
        return [statement(indent) for _ in range(rng.randint(low, high))]

    out = ["def k(q, o):"]
    out += block("    ", 0, 2)
    out.append(f"    for _ in range({rng.choice((2, 3))}):")
    header = len(out)
    out += block("        ", 0, 2)
    if rng.random() < 0.8:
        out.append(f"        for _ in range({rng.choice((2, 4))}):")
        out += block("            ", 1, 3)
        out += block("        ", 0, 2)
    elif len(out) == header:
        out += block("        ", 1, 1)
    out += block("    ", 1, 2)
    # A body of names only uses no line: the program drives each line it names.
    if not any("_two(" in s or "_read(" in s for s in out):
        out.append("    _two(get_drive_line(q))")
    return "\n".join(out) + "\n"


_NAMESPACE = {
    "_two": _two,
    "_read": _read,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "shift_phase": shift_phase,
}


def generated(count: int, seed: int = 1232) -> dict[str, str]:
    rng = random.Random(seed)
    return {f"generated_{i:02}": _program(rng) for i in range(count)}


GENERATED = generated(60)


def _kernel_fn(name: str):
    if name in SHAPES:
        return SHAPES[name]
    namespace = dict(_NAMESPACE)
    exec(compile(GENERATED[name], name, "exec"), namespace)
    return namespace["k"]


POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Kept, the default threshold, written out.
THRESHOLDS = (0, None, 10**6)


def events(name: str, policy: str, threshold: int | None) -> list:
    fn = _kernel_fn(name)
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits[:2])
    # In time order: kept and written out list them in program order. The
    # pulses, with the phase and frequency of their tones; a tone change is
    # in the phase of the pulses after it (where a change no pulse follows
    # is placed is not what these programs are about).
    return sorted(
        [
            e["start_cycles"],
            e["line"],
            e["kind"],
            e["duration_cycles"],
            e.get("phase_rad"),
            e.get("frequency_hz"),
        ]
        for e in lowered.export_to_controller()["events"]
        if e["kind"] != "frame_update"
    )


NAMES = [*SHAPES, *GENERATED]


def outcomes() -> list:
    """Kept, at the default threshold and written out, every kernel under every policy."""
    return [[events(n, p, t) for t in THRESHOLDS] for n in NAMES for p in POLICIES]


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


# Level 1 with the rest, and every policy, in
# test_kept_written_out_and_walked_agree (level 0 is at its cap).
@pytest.mark.parametrize(
    "name",
    [
        "outer_fetch_inner_refetch",
        pytest.param("fetched_twice", marks=pytest.mark.level1),
        pytest.param("rebound_from_other_line", marks=pytest.mark.level1),
    ],
)
def test_two_names_for_a_line_compile_kept_as_written_out(name):
    written = events(name, "alap", 10**6)
    assert events(name, "alap", 0) == written
    assert events(name, "alap", None) == written


def test_generated_programs_use_the_lines_by_name():
    # The seed gives programs of every kind of statement, in nested loops.
    source = "".join(GENERATED.values())
    for text in (
        " = get_drive_line(",
        " = get_readout_line(",
        "shift_phase(",
        ", ",
        "            ",
    ):
        assert text in source
    assert any(f"    {a} = {b}\n" in source for a in _DRIVES for b in _DRIVES if a != b)


def test_kept_written_out_and_walked_agree():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(n, p) for n in NAMES for p in POLICIES]
    differ = [
        name
        for name, (kept, default, written) in zip(names, skipped, strict=True)
        if not kept == default == written
    ]
    assert not differ, f"{len(differ)} of {len(names)} differ kept and written out: {differ}"
    walk = walked()
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ}"


if __name__ == "__main__":
    print(json.dumps(outcomes()))
