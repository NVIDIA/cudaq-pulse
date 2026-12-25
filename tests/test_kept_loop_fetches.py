# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loops whose body fetches a line it leaves as it was (fetched, never
driven) compile kept, nested in other kept loops or not, and their export
equals the written-out program's. The schedule is the same whether the
passes leave rounds out or walk every one of them.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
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


# Two drives of different amplitudes: written out, the drive that ends one
# round and the one that starts the next do not fuse into one.
@pulse.kernel
def _two(d):
    drive(d, square(40, 0.1))
    drive(d, square(16, 0.2))


def _nested(outer: int, inner: int, use: bool):
    def k(qudit, other):
        for _ in range(outer):
            for _ in range(inner):
                d, o = get_drive_line(qudit), get_drive_line(other)
                _two(d)
                if use:
                    _two(o)

    return k


def _unused_readout(qudit, other):
    for _ in range(3):
        for _ in range(4):
            d, r = get_drive_line(qudit), get_readout_line(qudit)  # noqa: F841
            _two(d)


def _used_after(qudit, other):
    # Fetched and left as it was in both loops, driven after them, by the
    # name and fetched again.
    for _ in range(3):
        for _ in range(4):
            d, o = get_drive_line(qudit), get_drive_line(other)
            _two(d)
    _two(o)
    drive(get_drive_line(other), square(24, 0.3))


def _used_in_outer(qudit, other):
    # Left as it was by the inner loop, driven by the outer one.
    for _ in range(3):
        for _ in range(4):
            d, o = get_drive_line(qudit), get_drive_line(other)
            _two(d)
        _two(o)


def _flat_then_used(qudit, other):
    for _ in range(4):
        d, o = get_drive_line(qudit), get_drive_line(other)
        _two(d)
    _two(o)
    drive(get_drive_line(other), square(24, 0.3))


def _two_names(qudit, other):
    # Two names for the line left as it was.
    for _ in range(3):
        for _ in range(4):
            d, o = get_drive_line(qudit), get_drive_line(other)
            p = o
            _two(d)
    _two(p)
    _two(o)


def _three_deep(qudit, other):
    # Lines fetched at each depth, driven at some and not at others.
    for _ in range(2):
        d = get_drive_line(qudit)
        e = get_drive_line(other)
        for _ in range(3):
            r = get_readout_line(other)
            shift_phase(d.tone, 0.25)
            for _ in range(4):
                d, o, r = get_drive_line(qudit), get_drive_line(other), get_readout_line(qudit)  # noqa: F841
                _two(d)
            readout(r, square(24, 0.05))
        _two(e)


KERNELS = {
    "nested_unused": _nested(3, 4, False),
    "nested_used": _nested(3, 4, True),
    "outer_one_round": _nested(1, 4, False),
    "unused_readout": _unused_readout,
    "used_after": _used_after,
    "used_in_outer": _used_in_outer,
    "flat_then_used": _flat_then_used,
    "two_names": _two_names,
    "three_deep": _three_deep,
}
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Kept, the default threshold, written out.
THRESHOLDS = (0, None, 10**6)


def events(name: str, policy: str, threshold: int | None) -> list:
    fn = KERNELS[name]
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits[:2])
    # In time order: kept and written out list them in program order.
    return sorted(
        [e["start_cycles"], e["line"], e["kind"], e["duration_cycles"]]
        for e in lowered.export_to_controller()["events"]
    )


def outcomes() -> list:
    """Kept, at the default threshold and written out, every kernel under every policy."""
    return [[events(n, p, t) for t in THRESHOLDS] for n in KERNELS for p in POLICIES]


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


# The rest, and every policy, at level 1 (test_kept_written_out_and_walked_agree).
@pytest.mark.level0
@pytest.mark.parametrize("name", ["nested_unused", "used_after"])
def test_a_line_fetched_and_left_compiles_kept_as_written_out(name):
    written = events(name, "alap", 10**6)
    assert events(name, "alap", 0) == written
    assert events(name, "alap", None) == written


def test_kept_written_out_and_walked_agree():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(n, p) for n in KERNELS for p in POLICIES]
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
