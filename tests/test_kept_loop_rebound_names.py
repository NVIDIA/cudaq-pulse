# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Names a loop's body rebinds compile kept as they compile written out: the
same schedule, or the same refusal.

Four shapes failed kept and compiled written out:

- a line both arms of a measured if fetch, each as its own, then driven by
  name after the if: fetched again after the if, as a fetch again is;
- a list place that enters a kept loop on one line and leaves it on another,
  or a list made in one kept loop whose place a later one rebinds: the
  place holds, after the loop, the line its last round left;
- a number an arm of a measured if binds alone in a kept loop, with a value
  before it: the rounds differ, so the loop is written out, and read after
  64 rounds the number would hold more values than a choice holds: refused
  so kept, at the default threshold and written out alike;
- a waveform the body rebinds: the loop does not carry it; when the next
  round reads it before rebinding it, a loop of at most 1,024 rounds is
  written out and a longer one refused; when the body binds it first (from
  a waveform function, its algebra or its scale), the loop is kept and the
  name holds the body's waveform after it.

A refusal of a longer loop costs what a refusal of a short one costs: no
loop is written out past 1,024 rounds, counted over the loops around it
being written out too.

Besides the shapes written here, programs are generated from a fixed seed:
lines, lists of lines, numbers and waveforms, rebound in loops and in the
arms of measured ifs (on a readout, or on the answer of a classical call).

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
)

from tests._tools import under_sanitizers

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

QS = pulse.quantum_system("transmon_surface17")


# Pulses of different amplitudes around each drive: written out, the pulse
# that ends one round and the one that starts the next do not fuse into one.
@pulse.kernel
def _two(d):
    drive(d, square(40, 0.1))
    drive(d, square(16, 0.2))


@pulse.kernel
def _drv(d, w):
    drive(d, square(4, 0.66))
    drive(d, w)
    drive(d, square(4, 0.77))


@pulse.kernel
def _read(r):
    readout(r, square(24, 0.05))
    readout(r, square(16, 0.07))


@pulse.classical(max_latency_ns=20)
def _flip(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


_FLIP = "_flip.submit([readout(r, square(24, 0.05))]).result()"
_READ = "readout(r, square(24, 0.05))"

# Each shape, and whether it compiles (None) or the text its refusal holds.
SHAPES: dict[str, tuple[str, str | None]] = {
    # One line, fetched by both arms, driven after the if.
    "fetched_in_both": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    if {_READ}:
        d = get_drive_line(o)
    else:
        d = get_drive_line(o)
    _two(d)
""",
        None,
    ),
    "fetched_in_both_in_a_loop": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    for _ in range(2):
        if {_READ}:
            d = get_drive_line(o)
        else:
            d = get_drive_line(o)
        tp = (d,)
    _two(d)
""",
        None,
    ),
    "fetched_in_both_then_its_tone": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    e = get_drive_line(q)
    for _ in range(2):
        t = e.tone
        if {_FLIP}:
            d = get_drive_line(o)
        else:
            d = get_drive_line(o)
    _two(d)
""",
        None,
    ),
    "fetched_in_both_fetched_after": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    for _ in range(2):
        e = get_drive_line(q)
        if {_READ}:
            p = get_drive_line(o)
        else:
            p = get_drive_line(o)
    d = get_drive_line(o)
    _two(d)
""",
        None,
    ),
    # A list place entering the loop on one line and leaving on another.
    "list_place_rebound": (
        """
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    ls = [p]
    for _ in range(3):
        p = p
        ls[0] = d
    e = get_drive_line(q)
    _two(e)
    _two(ls[0])
""",
        None,
    ),
    "list_place_rebound_after_a_drive": (
        """
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    ls = [p]
    for _ in range(3):
        _two(d)
        ls[0] = d
    _two(ls[0])
""",
        None,
    ),
    "list_place_driven_in_the_body": (
        """
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    ls = [p]
    for _ in range(3):
        ls[0] = d
        _two(ls[0])
    _two(ls[0])
""",
        None,
    ),
    "list_place_read_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    ls = [p]
    for _ in range(3):
        _two(ls[0])
        ls[0] = d
    _two(ls[0])
""",
        None,
    ),
    "list_places_swapped": (
        """
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    ls = [p, d]
    for _ in range(3):
        ls[0], ls[1] = ls[1], ls[0]
    _two(ls[0])
""",
        None,
    ),
    # A list made in one kept loop, its place rebound in a later one.
    "list_made_in_an_earlier_loop": (
        """
def k(q, o):
    d = get_drive_line(q)
    for _ in range(3):
        _two(d)
        ls = [d]
    for _ in range(3):
        ls[0] = d
    _two(ls[0])
""",
        None,
    ),
    "list_made_then_driven": (
        """
def k(q, o):
    d = get_drive_line(q)
    for _ in range(3):
        ls = [d]
        _two(d)
    _two(ls[0])
""",
        None,
    ),
    "list_place_in_an_inner_loop": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [e, e]
    for _ in range(3):
        for _ in range(2):
            ls[0] = d
        e = get_drive_line(o)
    _two(ls[0])
""",
        None,
    ),
    # A place bound to a line the body fetches, in the loop or a loop in it.
    "list_place_fetched_in_the_body": (
        """
def k(q, o):
    d = get_drive_line(q)
    ls = [d]
    for _ in range(3):
        _two(d)
        p = get_drive_line(o)
        ls[0] = p
    _two(ls[0])
""",
        None,
    ),
    "list_place_fetched_in_an_inner_loop": (
        """
def k(q, o):
    d = get_drive_line(q)
    ls = [d]
    for _ in range(3):
        _two(d)
        for _ in range(3):
            _two(d)
            p = get_drive_line(o)
            ls[0] = p
        _two(p)
    _two(ls[0])
""",
        None,
    ),
    # A place picked by the outer loop's variable, rebound in an inner loop
    # to a line it held before an operation on it.
    "list_place_picked_by_the_outer_loop": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d, e]
    for i0 in range(2):
        for i1 in range(2):
            ls[i0 % 2] = e
        p = ls[0]
        _two(p)
""",
        None,
    ),
    "list_place_read_then_another_rebound_inside": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d, e]
    for i0 in range(3):
        f = ls[0]
        _two(f)
        for i1 in range(3):
            ls[1] = d
""",
        None,
    ),
    "list_places_swapped_then_rebound_inside": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d, e]
    for i0 in range(2):
        ls[0], ls[1] = ls[1], ls[0]
        _two(d)
        for i1 in range(2):
            ls[0] = d
""",
        None,
    ),
    "list_place_of_one_line_twice": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(q)
    ls = [e, d]
    for i0 in range(2):
        _two(ls[1])
    for i0 in range(3):
        ls[0] = e
""",
        None,
    ),
    # An arm reads a list place that an inner loop rebinds to another line
    # before rebinding the list: each round the arm binds p to d, as p held.
    "list_place_read_in_an_arm_rebound_inside": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    ls = [d, e]
    for i0 in range(3):
        if {_READ}:
            p = ls[0]
        for i1 in range(2):
            ls[i1 % 2] = e
            ls = [d, d]
            _two(p)
""",
        None,
    ),
    # A number an arm binds alone, with a value before the loop.
    "number_one_arm": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    x = 0.1
    for _ in range(3):
        if {_READ}:
            x = 0.2
    shift_phase(d.tone, x)
""",
        None,
    ),
    "number_one_arm_classical": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    x = 0.1
    for _ in range(3):
        _two(d)
        if {_FLIP}:
            x = 0.3
    shift_phase(d.tone, x)
""",
        None,
    ),
    "number_one_arm_in_an_inner_loop": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    x = 0.1
    for _ in range(2):
        for _ in range(2):
            if {_READ}:
                x = 0.2
        shift_phase(d.tone, x)
    _two(d)
""",
        None,
    ),
    "number_one_arm_unread": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    x = 0.1
    for _ in range(3):
        if {_READ}:
            x = 0.2
        _two(d)
""",
        None,
    ),
    "number_one_arm_read_in_the_body": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    x = 0.1
    for _ in range(3):
        shift_phase(d.tone, x)
        _two(d)
        if {_READ}:
            x = 0.2
""",
        None,
    ),
    # A waveform the body rebinds.
    "waveform_read_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.1)
    for _ in range(3):
        _drv(d, w)
        w = square(8, 0.3)
""",
        None,
    ),
    "waveform_read_first_same_duration": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.1)
    for _ in range(3):
        _drv(d, w)
        w = square(16, 0.3)
""",
        None,
    ),
    "waveform_scaled": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.1)
    for _ in range(3):
        _drv(d, w)
        w = w * 0.5
""",
        None,
    ),
    "waveform_scaled_bound_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    v = square(16, 0.4)
    for _ in range(3):
        w = v * 0.5
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    "waveform_made_then_scaled": (
        """
def k(q, o):
    d = get_drive_line(q)
    for _ in range(3):
        w = square(8, 0.3)
        w = w * 0.5
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    "waveform_sum_bound_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    v = square(16, 0.4)
    u = square(16, 0.2)
    for _ in range(3):
        w = v + u
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    # A chain of 1,200 scales, made again after the loop.
    "waveform_scaled_many_times": (
        """
def k(q, o):
    d = get_drive_line(q)
    v = square(8, 0.2)
    for i in range(3):
        w = v
        for a in list(range(1200)):
            w = w * 0.9999
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    "waveform_bound_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.1)
    for _ in range(3):
        w = square(8, 0.3)
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    "waveform_first_bound_in_the_body": (
        """
def k(q, o):
    d = get_drive_line(q)
    for _ in range(3):
        w = square(8, 0.3)
        _drv(d, w)
    _drv(d, w)
""",
        None,
    ),
    "waveform_bound_after_its_drive": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.1)
    for _ in range(3):
        _drv(d, square(8, 0.2))
        w = square(8, 0.3)
    _drv(d, w)
""",
        None,
    ),
}

_LN = ("d", "e", "p")
# The seed of the generated programs.
SEED = 1


def _program(rng: random.Random, condition: str) -> str:
    """The source of one kernel ``k(q, o)``: fetches and aliases of drive
    lines, a list of them, a number and a waveform, rebound in loops and in
    the arms of measured ifs, and read before, in and after the loops."""
    bound: set[str] = set()

    def statement(ind: str, depth: int, in_if: bool = False) -> list[str]:
        k = rng.random()
        lines = [n for n in _LN if n in bound]
        if k < 0.12:
            n = rng.choice(_LN)
            bound.add(n)
            return [f"{ind}{n} = get_drive_line({rng.choice('qo')})"]
        if k < 0.22:
            n = rng.choice(_LN)
            bound.add(n)
            return [f"{ind}{n} = {rng.choice(lines)}"]
        if k < 0.28:
            bound.add("ls")
            return [f"{ind}ls = [{rng.choice(lines)}]"]
        if k < 0.34 and "ls" in bound:
            return [f"{ind}ls[0] = {rng.choice(lines)}"]
        if k < 0.37 and "ls" in bound:
            n = rng.choice(_LN)
            bound.add(n)
            return [f"{ind}{n} = ls[0]"]
        if k < 0.44:
            bound.add("x")
            return [f"{ind}x = {rng.choice((0.1, 0.2, 0.3))}"]
        if k < 0.48 and "x" in bound:
            return [f"{ind}shift_phase({rng.choice(lines)}.tone, x)"]
        if k < 0.55:
            bound.add("w")
            return [f"{ind}w = square({rng.choice((8, 16))}, {rng.choice((0.1, 0.3))})"]
        if k < 0.61 and "w" in bound:
            return [f"{ind}_drv({rng.choice(lines)}, w)"]
        if k < 0.70 and not in_if and depth < 3:
            out = [f"{ind}if {condition}:", *statement(ind + "    ", depth, True)]
            if rng.random() < 0.5:
                out += [f"{ind}else:", *statement(ind + "    ", depth, True)]
            return out
        if k < 0.80 and depth < 3:
            out = [f"{ind}for _ in range({rng.choice((2, 3))}):"]
            for _ in range(rng.randint(1, 3)):
                out += statement(ind + "    ", depth + 1, in_if)
            return out
        if k < 0.83:
            return [f"{ind}_read(r)"]
        return [f"{ind}_two({rng.choice(lines)})"]

    out = ["def k(q, o):", "    r = get_readout_line(q)", "    d = get_drive_line(q)"]
    bound.add("d")
    for _ in range(rng.randint(0, 2)):
        out += statement("    ", 0)
    out.append(f"    for _ in range({rng.choice((2, 3))}):")
    for _ in range(rng.randint(1, 4)):
        out += statement("        ", 1)
    for _ in range(rng.randint(0, 2)):
        out += statement("    ", 0)
    for n in _LN:
        if n in bound and rng.random() < 0.5:
            out.append(f"    _two({n})")
    if "ls" in bound and rng.random() < 0.5:
        out.append("    _two(ls[0])")
    if "x" in bound and rng.random() < 0.5:
        out.append("    shift_phase(d.tone, x)")
    if "w" in bound and rng.random() < 0.5:
        out.append("    _drv(d, w)")
    out.append("    _two(get_drive_line(q))")
    return "\n".join(out) + "\n"


def generated(count: int, seed: int = SEED) -> dict[str, str]:
    rng = random.Random(seed)
    return {f"generated_{i:02}": _program(rng, _FLIP if i % 2 else _READ) for i in range(count)}


GENERATED = generated(30)


# A loop whose rounds differ, written out, in a kernel of its own.
@pulse.kernel
def _rounds_differ(d):
    w = square(16, 0.15)
    for _ in range(500):
        _drv(d, w)
        w = square(8, 0.1)


_NAMESPACE = {
    "np": np,
    "SimpleNamespace": SimpleNamespace,
    "_rounds_differ": _rounds_differ,
    "_two": _two,
    "_drv": _drv,
    "_read": _read,
    "_flip": _flip,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "readout": readout,
    "shift_phase": shift_phase,
    "square": square,
}


def _kernel_fn(name: str):
    source = SHAPES[name][0] if name in SHAPES else GENERATED[name]
    namespace = dict(_NAMESPACE)
    exec(compile(source, name, "exec"), namespace)
    return namespace["k"]


POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Kept, the default threshold, written out.
THRESHOLDS = (0, None, 10**6)


def events(name: str, policy: str, threshold: int | None) -> list | str:
    """The program's pulses in time order, or the text of its refusal."""
    fn = _kernel_fn(name)
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    try:
        lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits[:2])
    except (pulse.CompilationError, RuntimeError) as e:
        return str(e).splitlines()[0]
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


def _child() -> Any:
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


def test_generated_programs_rebind_names_in_loops_and_measured_arms():
    source = "".join(GENERATED.values())
    for text in (f"if {_READ}:", f"if {_FLIP}:", "ls[0] = ", "x = ", "w = square(", "else:\n"):
        assert text in source


def test_kept_written_out_and_walked_agree():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(n, p) for n in NAMES for p in POLICIES]
    differ = [
        name
        for name, (kept, default, written) in zip(names, skipped, strict=True)
        if not kept == default == written
    ]
    assert not differ, f"{len(differ)} of {len(names)} differ kept and written out: {differ}"
    for (name, policy), (_, _, written) in zip(names, skipped, strict=True):
        if name in SHAPES:
            refusal = SHAPES[name][1]
            if refusal is None:
                assert not isinstance(written, str), (name, policy, written)
            else:
                assert isinstance(written, str) and refusal in written, (name, policy, written)
    # The generated programs compile and refuse both.
    refused = {
        name for (name, _), (_, _, w) in zip(names, skipped, strict=True) if isinstance(w, str)
    }
    assert refused & set(GENERATED) and set(GENERATED) - refused
    walk = _child()
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ}"


def _long(name: str, rounds: int, threshold: int | None) -> tuple[list | str, float]:
    """The scf.for loops of a shape with its first loop of *rounds* rounds,
    or the text of its refusal, and the seconds the compile took."""
    source = SHAPES[name][0].replace("range(3)", f"range({rounds})", 1)
    namespace = dict(_NAMESPACE)
    exec(compile(source, name, "exec"), namespace)
    fn = namespace["k"]
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    start = time.perf_counter()
    try:
        lowered = pulse.compile(kernel, quantum_system=QS).lower(*QS.qudits[:2])
        found: list | str = [lowered.mlir().count("scf.for")]
    except pulse.CompilationError as e:
        found = str(e).splitlines()[0]
    return found, time.perf_counter() - start


_KEPT = {
    "list_place_rebound_after_a_drive": [1],
    "list_place_driven_in_the_body": [1],
    "list_made_in_an_earlier_loop": [1],
    "waveform_bound_first": [1],
    "waveform_first_bound_in_the_body": [1],
    "waveform_bound_after_its_drive": [1],
    "waveform_scaled_bound_first": [1],
    "waveform_made_then_scaled": [1],
    "waveform_sum_bound_first": [1],
    "number_one_arm_unread": [1],
}

_ROUNDS_DIFFER = "so the rounds of the loop at line"


@pytest.mark.parametrize(
    ("name", "verdict"),
    [
        *_KEPT.items(),
        # Only its first round differs: written out, and the rest kept.
        ("list_place_read_first", [1]),
        ("waveform_read_first", _ROUNDS_DIFFER),
        ("number_one_arm", "would have more than 64 values"),
    ],
)
def test_a_long_loop_is_kept_or_refused_at_the_cost_of_a_short_one(name, verdict):
    # A million rounds: kept and at the default threshold, the loop is one
    # body or refused as one, never written out round by round.
    for threshold in (0, None):
        found, seconds = _long(name, 10**6, threshold)
        assert seconds < 5, (threshold, seconds)
        if isinstance(verdict, list):
            assert found == verdict, (threshold, found)
        else:
            assert isinstance(found, str) and verdict in found, (threshold, found)


@pytest.mark.parametrize(
    ("name", "longer"),
    [
        ("list_place_read_first", [1]),
        ("waveform_read_first", _ROUNDS_DIFFER),
        # Never read after the loop: a longer loop is kept, x not carried.
        ("number_one_arm_unread", [1]),
    ],
)
def test_a_loop_whose_rounds_differ_is_written_out_up_to_1024_rounds(name, longer):
    assert _long(name, 1024, 0)[0] == [0]
    found = _long(name, 1025, 0)[0]
    if isinstance(longer, list):
        assert found == longer, found
    else:
        assert isinstance(found, str) and longer in found, found


_TOO_MANY = (
    "the value the measurement-conditioned if at line {} chose for 'x' would have more than "
    "64 values, one for each combination of measurement outcomes it depends on; use it "
    "inside the arms of the ifs instead"
)


@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("number_one_arm", 7),
        ("number_one_arm_classical", 8),
        ("number_one_arm_read_in_the_body", 9),
    ],
)
@pytest.mark.parametrize("before", ["0.1", "False", "np.float64(0.1)", "np.int64(1)"])
def test_a_number_an_arm_binds_alone_agrees_past_64_rounds(name, line, before):
    # Written out, after 64 rounds the number holds more values than a
    # choice may: kept, at the default threshold and written out refuse
    # alike, with no advice that leads to another refusal. So for a bool
    # and a NumPy scalar before the loop.
    for rounds in (63, 64, 65, 1024, 1025):
        source = SHAPES[name][0].replace("range(3)", f"range({rounds})", 1)
        source = source.replace("x = 0.1", f"x = {before}", 1)
        SHAPES["_rounds"] = (source, None)
        try:
            found = [events("_rounds", "asap", t) for t in THRESHOLDS]
        finally:
            del SHAPES["_rounds"]
        assert found[0] == found[1] == found[2], (rounds, found)
        compiles = rounds < 64 or (rounds == 64 and name.endswith("in_the_body"))
        if compiles:
            assert not isinstance(found[0], str), (rounds, found[0])
        else:
            assert found[0] == _TOO_MANY.format(line), (rounds, found[0])


def _nested(outer: int, inner: int, threshold: int) -> tuple[list | str, float]:
    source = f"""
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    w = square(16, 0.1)
    for _ in range({outer}):
        _drv(d, w)
        w = square(8, 0.3)
        v = square(16, 0.1)
        for _ in range({inner}):
            _drv(p, v)
            v = square(8, 0.2)
"""
    SHAPES["_nested"] = (source, None)
    start = time.perf_counter()
    try:
        return events("_nested", "asap", threshold), time.perf_counter() - start
    finally:
        del SHAPES["_nested"]


def test_loops_written_out_inside_loops_written_out_count_their_rounds_together():
    # Each loop drives the waveform the round before bound: both are written
    # out, 25 x 25 rounds, as at a threshold that writes out both.
    kept, _ = _nested(25, 25, 0)
    assert not isinstance(kept, str)
    assert kept == _nested(25, 25, 10**6)[0]
    # 50 x 50 and 1,024 x 1,024 rounds are more than 1,024 in all: refused,
    # naming the loop around, at the cost of a short loop.
    for outer, inner in ((50, 50), (1024, 1024)):
        for threshold in (0, None):
            found, seconds = _nested(outer, inner, threshold)
            assert seconds < 5, (outer, threshold, seconds)
            assert isinstance(found, str) and _ROUNDS_DIFFER in found, found
            assert found.endswith(_INSIDE.format("line 6")), found


_PASS = (
    ", which with the rounds of the loops written out before it or around it come to more "
    "than 1,024"
)
_INSIDE = ", inside the loop at {}, written out too" + _PASS


def _drives_read_first(around: str, rounds: int = 600, depth: int = 1) -> str:
    """A kernel whose innermost loop of *rounds* rounds drives the waveform
    the round before bound, inside *depth* loops of the header *around*."""
    body = "def k(q, o):\n    r = get_readout_line(q)\n    d = get_drive_line(q)\n"
    body += "    w = square(16, 0.15)\n    t = 0\n"
    ind = "    "
    for _ in range(depth):
        body += f"{ind}{around}\n"
        ind += "    "
    body += f"{ind}for j in range({rounds}):\n{ind}    _drv(d, w)\n{ind}    w = square(8, 0.1)\n"
    return body


class _Hint:
    """Two items, with a length hint that is wrong."""

    def __init__(self, hint: int) -> None:
        self.left, self.hint = 2, hint

    def __iter__(self) -> _Hint:
        return self

    def __next__(self) -> int:
        if not self.left:
            raise StopIteration
        self.left -= 1
        return self.left

    def __length_hint__(self) -> int:
        return self.hint


_NAMESPACE["_Hint"] = _Hint

# Loops whose rounds differ, written out inside loops, and what kept and the
# default threshold give: None where they compile as written out, else the
# end of the refusal. The rounds written out count, whatever loops are
# around them: the compile's first round past 1,024 is refused.
_NESTS = {
    # Two rounds the default threshold writes out, each with 500 rounds.
    "few_rounds_around": (_drives_read_first("for i in range(2):", 500), None),
    "few_rounds_around_past_them": (_drives_read_first("for i in range(2):", 600), _PASS),
    "few_rounds_around_binding_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    for i in range(2):
        w = square(16, 0.15)
        for j in range(500):
            _drv(d, w)
            w = square(8, 0.1)
""",
        None,
    ),
    "few_rounds_around_a_call": (
        """
def k(q, o):
    d = get_drive_line(q)
    for i in range(2):
        _rounds_differ(d)
""",
        None,
    ),
    # Three levels of two rounds: 8 x 100, then 8 x 1,000 and 1,024 x 9.
    "few_rounds_three_deep": (_drives_read_first("for i in range(2):", 100, 3), None),
    "few_rounds_three_deep_past_them": (
        _drives_read_first("for i in range(2):", 1000, 3),
        _PASS,
    ),
    "few_rounds_ten_deep_past_them": (_drives_read_first("for i in range(2):", 9, 10), _PASS),
    # Repeating a nest must use the waveform entering it this time.
    "a_different_waveform_each_visit": (
        """
def k(q, o):
    d = get_drive_line(q)
    for width in (16, 24, 32):
        w = square(width, 0.15)
        for i in range(3):
            for j in range(9):
                _drv(d, w)
                w = square(8, 0.1)
""",
        None,
    ),
    # A later visit can skip the inner assignment altogether.
    "an_empty_inner_loop_on_the_second_visit": (
        """
def k(q, o):
    d = get_drive_line(q)
    for n in (9, 0, 9):
        w = square(16, 0.15)
        for i in range(3):
            for j in range(n):
                _drv(d, w)
                w = square(8, 0.1)
        _drv(d, w)
""",
        None,
    ),
    "a_name_added_to_around": (
        _drives_read_first("for i in range(10):\n        t += 1", 100),
        None,
    ),
    "a_name_added_to_around_past_them": (
        _drives_read_first("for i in range(10):\n        t += 1", 600),
        _PASS,
    ),
    "a_tuple_around": (_drives_read_first("for a in (1, 2):"), _PASS),
    "a_list_around": (_drives_read_first("for a in [0] * 10:"), _PASS),
    "a_generator_around": (_drives_read_first("for a in (x for x in range(10)):"), _PASS),
    "zip_around": (_drives_read_first("for a, b in zip(range(10), range(10)):"), _PASS),
    "enumerate_around": (_drives_read_first("for a, b in enumerate([0] * 10):"), _PASS),
    "a_long_hint_around": (_drives_read_first(f"for a in _Hint({10**6}):"), _PASS),
    "a_negative_hint_around": (_drives_read_first("for a in _Hint(-1):"), _PASS),
    # A measured if ends the body of the loop around, or does not.
    "a_measured_if_ends_the_body": (
        """
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    for a in [0] * 10:
        if readout(r, square(24, 0.05)):
            v = square(16, 0.15)
            for j in range(600):
                _drv(d, v)
                v = square(8, 0.1)
""",
        _PASS,
    ),
    "a_measured_if_in_rounds_that_differ": (
        """
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    w = square(16, 0.15)
    for i in range(40):
        _drv(d, w)
        w = square(8, 0.1)
        if readout(r, square(24, 0.05)):
            v = square(16, 0.15)
            for j in range(40):
                _drv(d, v)
                v = square(8, 0.1)
""",
        _INSIDE.format("line 6"),
    ),
    # The rounds of the loop around differ too: it is named, with its file.
    "rounds_differ_around_a_call": (
        """
def k(q, o):
    d = get_drive_line(q)
    w = square(16, 0.15)
    for i in range(3):
        _drv(d, w)
        w = square(8, 0.1)
        _rounds_differ(d)
""",
        _INSIDE.format("line 5 of rounds_differ_around_a_call"),
    ),
}


@pytest.mark.parametrize("name", list(_NESTS))
def test_the_rounds_written_out_count_whatever_loops_are_around_them(name):
    source, refusal = _NESTS[name]
    SHAPES[name] = (source, None)
    found = []
    try:
        for threshold in THRESHOLDS:
            start = time.perf_counter()
            found.append(events(name, "asap", threshold))
            seconds = time.perf_counter() - start
            if (
                threshold is not None
                and threshold < 10**6
                and isinstance(found[-1], str)
                and not under_sanitizers()
            ):
                # Refused at the cost of a short loop on uninstrumented builds.
                assert seconds < 1, (threshold, seconds)
    finally:
        del SHAPES[name]
    kept, default, written = found
    assert kept == default, (kept, default)
    assert not isinstance(written, str), written
    if refusal is None:
        assert kept == written
    else:
        assert isinstance(kept, str) and _ROUNDS_DIFFER in kept, kept
        assert kept.endswith(refusal), kept


# Programs past 1,024 rounds that kept, the default threshold and written
# out give alike: None where they compile, else the start of the refusal.
_PAST = {
    # The body sets a place of the list it entered with, then binds the
    # name to a new list: the next round reads none of its places.
    "a_place_set_then_the_list_rebound": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for i in range(1025):
        _two(ls[0])
        ls[0] = e
        ls = [d]
""",
        None,
    ),
    "places_set_inside_then_the_list_rebound": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d, e]
    for i0 in range(1100):
        _two(ls[0])
        for i1 in range(2):
            ls[i1 % 2] = e
        ls = [d, d]
    _two(ls[0])
""",
        None,
    ),
    "an_arm_reads_a_place_then_the_list_rebound": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    ls = [d, e]
    for i0 in range(1100):
        if {_READ}:
            p = ls[0]
        ls[0] = e
        ls = [d, d]
    _two(p)
""",
        None,
    ),
    "list_place_read_in_an_arm_rebound_inside_1100_rounds": (
        SHAPES["list_place_read_in_an_arm_rebound_inside"][0].replace("range(3)", "range(1100)"),
        None,
    ),
    # Its second round raises: the error, not the advice for long loops.
    "the_second_round_raises": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for i in range(2000):
        _two(ls[0])
        if ls[0] is not d:
            raise ValueError("boom")
        ls[0] = e
""",
        "kernel raised ValueError('boom')",
    ),
    # A waveform an if chooses, made in its arm inside a loop of rounds
    # that differ, in a loop over a list.
    "a_waveform_made_in_an_arm_around_rounds_that_differ": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    w = square(16, 0.15)
    for a in [0] * 10:
        if {_READ}:
            for j in range(600):
                _drv(d, w)
                w = square(8, 0.1)
        _two(d)
""",
        "the value the measurement-conditioned if at line 7 chose for 'w'",
    ),
    # A loop whose rounds differ, written out inside the arm of an if in
    # a loop traced as one body, read in that loop's own list of code.
    "rounds_that_differ_inside_an_arm_inside_a_kept_loop": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    ls = [d, e]
    x = 0.05
    w = square(8, 0.12)
    if {_FLIP}:
        for i0 in range(2):
            shift_phase(ls[1].tone, x)
            if {_READ}:
                for i1 in range(2):
                    ls[0], ls[1] = ls[1], ls[0]
                    for i2 in range(2):
                        _two(p)
                    for i2 in range(2):
                        w = square(8, 0.1) * 0.5
                        _two(e)
            else:
                _two(d)
    _drv(d, w)
""",
        "the value the measurement-conditioned if at line 10 chose for 'w'",
    ),
    # An outer loop traced as one body twice (it acquires a line, and
    # binds a name before the loop again): the rounds its first trace
    # counted are not counted again.
    **{
        f"an_outer_loop_traced_twice_{rounds}_rounds_inside": (
            f"""
def k(q, o):
    d = get_drive_line(q)
    t = 0
    for a in range(3):
        e = get_drive_line(o)
        t = 1
        ls = [d]
        box = [ls]
        for i in range({rounds}):
            _two(box[0][0])
            ls[0] = e
            ls = [d]
        _two(e)
""",
            None,
        )
        for rounds in (342, 400, 520, 600)
    },
    "an_outer_loop_traced_twice_around_a_waveform_read_first": (
        """
def k(q, o):
    d = get_drive_line(q)
    v = square(16, 0.15)
    for i in range(10):
        v = square(16, 0.15)
        for j in range(600):
            _drv(d, v)
            v = square(8, 0.1)
        _two(d)
""",
        None,
    ),
    # Only the first round differs from the next: it is written out, and
    # the rest kept as one body, however many rounds.
    "a_name_and_a_place_agree_each_round": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    ls = [d]
    for i in range(2000):
        if ls[0] is not p:
            raise ValueError("mismatch")
        _two(ls[0])
        ls[0] = e
        p = e
""",
        None,
    ),
    "its_second_round_raises_its_own_error": (
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for i in range(2000):
        if ls[0] is e:
            raise ValueError("real")
        _two(ls[0])
        ls[0] = e
""",
        "kernel raised ValueError('real')",
    ),
    "a_short_loop_whose_rounds_differ_then_a_long_one_alike": (
        f"""
def body(r, d, n, flag):
    x = 0.1
    for j in range(n):
        _two(d)
        if flag:
            if {_READ}:
                x = 0.2
    shift_phase(d.tone, x)
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    body(r, d, 2, True)
    body(r, d, 3000, False)
""",
        None,
    ),
    "a_short_place_crossing_then_a_long_loop_alike": (
        """
def body(ls, d, n):
    for _ in range(n):
        _two(ls[0])
        ls[0] = d
def k(q, o):
    d = get_drive_line(q)
    p = get_drive_line(o)
    body([p], d, 2)
    body([d], d, 3000)
""",
        None,
    ),
    # A list the next round may read through another holder, or not.
    **{
        f"a_list_held_{name}": (
            f"""
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
{before}
    for i in range(1100):
{body}
""",
            None,
        )
        for name, before, body in (
            ("by_its_name", "    ls = [d]", "        _two(ls[0])\n        ls[0] = e"),
            (
                "two_lists_deep",
                "    ls = [d]\n    box = [[ls]]",
                "        _two(box[0][0][0])\n        ls[0] = e\n        ls = [d]",
            ),
            (
                "in_a_dict_in_a_dict",
                '    ls = [d]\n    cfg = {"a": {"b": ls}}',
                '        _two(cfg["a"]["b"][0])\n        ls[0] = e\n        ls = [d]',
            ),
            (
                "in_a_tuple_in_a_list",
                "    ls = [d]\n    box = [(ls,)]",
                "        _two(box[0][0][0])\n        ls[0] = e\n        ls = [d]",
            ),
            (
                "in_a_list",
                "    ls = [d]\n    box = [ls]",
                "        _two(box[0][0])\n        ls[0] = e\n        ls = [d]",
            ),
            (
                "in_a_list_its_name_rebound_to",
                "    ls = [d]",
                "        _two(ls[0] if type(ls[0]) is not list else ls[0][0])\n"
                "        ls[0] = e\n        ls = [ls]",
            ),
            (
                "by_an_attribute",
                "    ls = [d]\n    h = SimpleNamespace(ls=ls)",
                "        _two(h.ls[0])\n        ls[0] = e\n        ls = [d]",
            ),
            (
                "by_an_attribute_and_its_name",
                "    h = SimpleNamespace(ls=[d])\n    ls = h.ls",
                "        _two(h.ls[0])\n        ls[0] = e\n        ls = [d]",
            ),
            (
                "by_an_attribute_only",
                "    h = SimpleNamespace(ls=[d])",
                "        _two(h.ls[0])\n        h.ls[0] = e",
            ),
            (
                "by_a_dict_only",
                '    cfg = {"ls": [d]}',
                '        _two(cfg["ls"][0])\n        cfg["ls"][0] = e',
            ),
            (
                "in_a_tuple_made_in_the_body",
                "    ls = [d]",
                "        t = (ls,)\n        ls = [d]\n        _two(t[0][0])\n"
                "        t[0][0] = e\n        ls = t[0]",
            ),
        )
    },
}


@pytest.mark.parametrize("name", list(_PAST))
def test_long_loops_compile_or_refuse_alike(name):
    source, refusal = _PAST[name]
    SHAPES[name] = (source, None)
    try:
        found = [events(name, "asap", t) for t in THRESHOLDS]
    finally:
        del SHAPES[name]
    assert found[0] == found[1] == found[2], found
    if refusal is None:
        assert not isinstance(found[0], str), found[0]
    else:
        assert isinstance(found[0], str) and found[0].startswith(refusal), found[0]


if __name__ == "__main__":
    print(json.dumps(outcomes()))


def _alike(name: str, source: str) -> list:
    SHAPES[name] = (source, None)
    try:
        return [events(name, "asap", t) for t in THRESHOLDS]
    finally:
        del SHAPES[name]


def test_an_error_only_a_trace_again_raises_is_not_the_programs():
    # The place and the name change channels every round: traced again with
    # the place on its next channel but the name on its first, the body
    # raises where the program does not. Kept, it is refused for its rounds.
    kept, default, written = _alike(
        "alternating",
        """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    ls = [d]
    for i in range(2000):
        if ls[0] is not p:
            raise ValueError("mismatch")
        _two(ls[0])
        ls[0] = e if ls[0] is d else d
        p = ls[0]
""",
    )
    assert not isinstance(written, str), written
    assert kept == default, (kept, default)
    assert isinstance(kept, str) and "the first round reads a list place" in kept, kept
    assert "mismatch" not in kept


_R = "readout(r, square(24, 0.05))"


@pytest.mark.parametrize(
    "source",
    [
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    for a in [0] * 20:
        x = 0.1
        for j in range(60):
            if {_R}:
                x = 0.2
        shift_phase(d.tone, x)
        _two(d)
""",
        "def k(q, o):\n    r = get_readout_line(q)\n    d = get_drive_line(q)\n"
        + "".join(
            f"""    x = 0.1
    for j in range(60):
        if {_R}:
            x = 0.2
    shift_phase(d.tone, x)
"""
            for _ in range(18)
        ),
    ],
)
def test_a_number_an_arm_binds_alone_past_the_rounds_left_names_the_limit(source):
    # 60 rounds: written out, the number holds fewer than 64 values; it is
    # the rounds written out before it that leave it none.
    kept, default, written = _alike("short_after_many", source)
    assert not isinstance(written, str), written
    assert kept == default, (kept, default)
    assert isinstance(kept, str), kept
    assert "64 values" not in kept
    assert kept.endswith(
        "(at most 1,024 rounds of loops whose rounds differ are written out in a compile "
        "without one, and the loops written out before it or around it leave too few for its "
        "rounds)"
    ), kept


def test_the_advice_names_the_threshold_that_writes_the_loop_out():
    found, _ = _long("waveform_read_first", 1025, 0)
    assert isinstance(found, str), found
    # 1,025 rounds of two calls.
    assert "Give an unroll_threshold of at least 2,050, its rounds times its calls" in found
    assert found.endswith("this loop has 1,025"), found


_SHORT_THEN_LONG = {
    "at_one_header": """
def k(q, o):
    d = get_drive_line(q)
    for n in [2, 3000]:
        w = square(16, 0.15)
        for j in range(n):
            _drv(d, w)
            w = square(8, 0.1)
""",
    "in_a_helper": """
def body(d, n):
    w = square(16, 0.15)
    for j in range(n):
        _drv(d, w)
        w = square(8, 0.1)
def k(q, o):
    d = get_drive_line(q)
    body(d, 2)
    body(d, 3000)
""",
}


@pytest.mark.parametrize("name", list(_SHORT_THEN_LONG))
def test_a_long_loop_after_a_short_one_at_its_header_is_refused_as_at_the_default(name):
    # The short loop is written out at the default threshold, untraced as
    # one body; the long one after it is still counted, and refused.
    kept, default, written = _alike(name, _SHORT_THEN_LONG[name])
    assert not isinstance(written, str), written
    assert kept == default, (kept, default)
    assert isinstance(kept, str), kept
    assert kept.startswith("each round drives the waveform 'w' held as the round began"), kept
    assert kept.endswith("this loop has 3,000"), kept


def test_a_place_left_on_another_line_in_a_loop_left_while_it_runs_is_refused():
    # Traced again with the place on its new line, through the trace of a
    # loop left while the program runs: refused, as a loop that must stay
    # one loop and cannot.
    source = f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for i in range(500):
        _two(ls[0])
        ls[0] = e
        if {_R}:
            break
"""
    namespace = dict(_NAMESPACE)
    exec(compile(source, "left", "exec"), namespace)
    kernel = pulse.kernel(loop_exit="run_out")(namespace["k"])
    with pytest.raises(pulse.CompilationError, match="so it must stay one loop, and it cannot"):
        pulse.compile(kernel, quantum_system=QS).lower(*QS.qudits[:2])


def _all_qudits(source: str, threshold: int | None) -> list | str:
    """events() of a kernel of as many qudits as it takes."""
    namespace = dict(_NAMESPACE)
    exec(compile(source, "all_qudits", "exec"), namespace)
    fn = namespace["k"]
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    try:
        lowered = pulse.compile(kernel, quantum_system=QS, schedule="asap").lower(
            *QS.qudits[: fn.__code__.co_argcount]
        )
    except (pulse.CompilationError, RuntimeError) as e:
        return str(e).splitlines()[0]
    return sorted(
        [e["start_cycles"], e["line"], e["kind"], e["duration_cycles"], e.get("phase_rad")]
        for e in lowered.export_to_controller()["events"]
        if e["kind"] != "frame_update"
    )


_SPENT = """
    w = square(16, 0.15)
    for j in range(1024):
        _drv(d, w)
        w = square(8, 0.1)
"""

# After 1,024 rounds written out, a loop whose rounds differ with no round
# after the one traced (one round, or two with the first written out): it
# is written out, at no more than its trace costs, never refused, and a
# trace of a round that does not exist raises nothing.
_NO_NEXT_ROUND = {
    "one_round_crossing_a_place": """
    ls = [d]
    for i in range(1):
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        ls[0] = e
""",
    "one_round_whose_next_round_would_raise": """
    ls = [d]
    for i in range(1):
        if ls[0] is e:
            raise ValueError("never")
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        ls[0] = e
""",
    "one_round_driving_a_waveform_read_first": """
    v = square(16, 0.15)
    for i in range(1):
        _drv(d, v)
        _two(d)
        _two(d)
        _two(d)
        _two(d)
        _two(d)
        _two(d)
        _two(d)
        v = square(8, 0.1)
""",
    "two_rounds_whose_third_would_raise": """
    ls = [d]
    for i in range(2):
        if ls[0] is f:
            raise ValueError("never")
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        _two(ls[0])
        ls[0] = e if ls[0] is d else (f if ls[0] is e else d)
""",
}


@pytest.mark.parametrize("name", list(_NO_NEXT_ROUND))
def test_a_loop_with_no_round_after_the_one_traced_is_written_out(name):
    source = (
        "def k(q, o, z):\n    d = get_drive_line(q)\n    e = get_drive_line(o)\n"
        "    f = get_drive_line(z)\n" + _SPENT + _NO_NEXT_ROUND[name]
    )
    found = [_all_qudits(source, t) for t in THRESHOLDS]
    assert not isinstance(found[2], str), found[2]
    assert found[0] == found[1] == found[2], [f if isinstance(f, str) else len(f) for f in found]
