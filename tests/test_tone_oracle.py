# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tones' frequencies and phases against a reference model.

The tone-state core (cudaq-pulse/Analysis/ToneChanges.h) is checked on one
tone through ``_tone_pulses``. Random programs (two qudits, tones with and
without a line of their own, waits, syncs, nested loops, measured branches
and kernel calls) are lowered written out, and every drive and readout of
the export is checked against ``tests/explain.py``, a separate walk of the
printed MLIR, under the rule the compiler applies today: a change takes
effect at the cycle the schedule gives it. Pulse fusion is off, so that a
program kept and written out has the same drives.

Run as a script for a whole range of seeds:

    python -m tests.test_tone_oracle <first seed> <last seed> [straight]

prints one JSON line per program and policy and a summary.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.classical import Link
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.ops import drive, get_drive_line, shift_frequency, square, wait

from tests._handles import ladder_target
from tests.explain import explain, rows, same

POLICIES = (None, "asap", "alap", "rcp", "alap_rcp")
WRITTEN_OUT = 10**7
_CONTROL = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3])],
    links={"fb": Link(fixed_ns=4, feedback_ns=8)},
)
_SYSTEMS = {clock: ladder_target(4, clock_ghz=clock) for clock in (1.0, 2.0)}
_TONES = ("TA", "TB", "U", "V", "W")
_OWN = {"TA": "da", "TB": "db"}
_HOME = {"U": "da", "V": "da", "W": "db"}
_HEADER = """
import cudaq_pulse as pulse
from cudaq_pulse.ops import *
from cudaq_pulse.ops import set_phase, shift_frequency

@pulse.kernel
def sub(x, t):
    drive(x, square(4, 0.05), tone=t)
    shift_phase(t, 0.3)
    shift_frequency(t, 2e6)

@pulse.kernel
def sub2(x, y, t):
    shift_phase(t, -0.7)
    wait(y, 5)
    drive(y, square(3, 0.05), tone=t)
    shift_frequency(t, -1e6)
"""


def _waveform(r: random.Random) -> str:
    kind = r.randrange(3)
    amplitude = round(r.uniform(0.02, 0.15), 3)
    if kind == 0:
        return f"square({r.choice([2, 4, 5, 8, 12, 16])}, {amplitude})"
    if kind == 1:
        n = r.choice([8, 12, 16])
        return f"gaussian({n}, {amplitude}, {n / 4})"
    return f"square({r.choice([2, 4, 8])}, complex({amplitude}, {round(r.uniform(-0.1, 0.1), 3)}))"


def _drive(r: random.Random) -> str:
    tone = r.choice(_TONES)
    if tone in _OWN:
        line = _OWN[tone] if r.random() < 0.85 else r.choice(["da", "db"])
    else:
        line = _HOME[tone] if r.random() < 0.6 else r.choice(["da", "db"])
    on = "" if _OWN.get(tone) == line else f", tone={tone}"
    return f"drive({line}, {_waveform(r)}{on})"


def _change(r: random.Random, depth: int) -> str:
    tone = r.choice(_TONES)
    k = r.random()
    if k < 0.35:
        return f"shift_phase({tone}, {round(r.uniform(-3, 3), 4)})"
    if k < 0.55:
        return f"set_phase({tone}, {round(r.uniform(-3, 3), 4)})"
    hertz = r.choice([1e6, -2.5e6, 3e6, 12345.6, 1.0e8] if depth == 0 else [5e4, -2e4, 1e6, 3e6])
    return f"shift_frequency({tone}, {hertz!r})"


def _body(
    r: random.Random, depth: int, budget: list[int], context: dict[str, Any], straight: bool
) -> list[str]:
    out: list[str] = []
    for _ in range(r.randrange(1, 6)):
        k = r.random()
        if k < 0.34:
            out.append(_drive(r))
        elif k < 0.60:
            out.append(_change(r, depth))
        elif k < 0.68:
            out.append(f"wait({r.choice(['da', 'db'])}, {r.choice([1, 3, 7, 30, 101])})")
        elif k < 0.72:
            out.append("sync(da, db)")
        elif k < 0.78 and context["calls"]:
            out.append(r.choice(["sub(da, U)", "sub(db, W)", "sub(da, TA)", "sub2(da, db, V)"]))
        elif k < 0.86 and budget[0] > 0 and context["ifs"] < 2:
            budget[0] -= 1
            context["ifs"] += 1
            out.append("m = readout(rb, square(10, 0.05))")
            if r.random() < 0.7:
                out.append(r.choice(["sync(rb, da, db)", "sync(rb, da)", "sync(rb, db)"]))
            out.append("if m:")
            out += ["    " + s for s in _body(r, depth + 1, budget, context, straight)]
            if r.random() < 0.5:
                out.append("else:")
                out += ["    " + s for s in _body(r, depth + 1, budget, context, straight)]
        elif not straight and depth < 3 and budget[0] > 0:
            budget[0] -= 1
            out.append(f"for _ in range({r.choice([2, 3, 4])}):")
            out += ["    " + s for s in _body(r, depth + 1, budget, context, straight)]
        else:
            out.append(_drive(r))
    return out


def program(seed: int, straight: bool = False) -> tuple[str, float]:
    """The source of generated program `seed` (a kernel ``k(a, b)``) and
    its clock in GHz; `straight` draws one with no loop."""
    r = random.Random(seed)
    context = {"calls": r.random() < 0.3, "ifs": 0}
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        "    TA = da.tone",
        "    TB = db.tone",
        "    U = da.tones[(1, 2)]",
        "    V = da.tones[(0, 2)]",
        "    W = db.tones[(1, 2)]",
    ]
    body: list[str] = []
    for _ in range(r.randrange(1, 4)):
        body += _body(r, 0, [4], context, straight)
    body += [
        _drive(r),
        _drive(r),
        "drive(da, square(4, 0.1), tone=U)",
        "drive(db, square(4, 0.1), tone=W)",
        "drive(da, square(4, 0.1), tone=V)",
    ]
    lines += ["    " + s for s in body]
    return "\n".join(lines) + "\n", r.choice([1.0, 2.0])


def lowered(source: str, clock: float, threshold: int, policy: str | None) -> Any:
    """`source` compiled for `policy` with pulse fusion off, so that a
    program kept and written out has the same drives, and lowered."""
    scope: dict[str, Any] = {}
    exec(_HEADER + source, scope)  # noqa: S102 - the generator's own source
    system = _SYSTEMS[clock]
    options: dict[str, Any] = {} if policy is None else {"schedule": policy}
    passes = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]
    kernel = pulse.kernel(scope["k"], unroll_threshold=threshold)
    compiled = pulse.compile(
        kernel, control_system=_CONTROL, quantum_system=system, passes=passes, **options
    )
    return compiled.lower(system.qudits[0], system.qudits[1])


def check(seed: int, straight: bool, policy: str | None) -> str:
    """``"explained"`` when the written-out export of program `seed` is the
    reference model's under today's rule, ``"not read"`` when the model
    does not read the program, ``"unknown in the model"`` when the only
    rows that differ are ones the model leaves unknown, and what differs
    otherwise."""
    source, clock = program(seed, straight)
    low = lowered(source, clock, WRITTEN_OUT, policy)
    model = explain(low, "placed")
    if model is None:
        return "not read"
    exported = rows(low)
    if same(model, exported):
        return "explained"
    if len(model) != len(exported):
        return f"differs: {len(model)} rows in the model, {len(exported)} exported"
    left = list(exported)
    unknown = []
    for row in model:
        match = next((e for e in left if same([row], [e])), None)
        if match is None:
            unknown.append(row)
        else:
            left.remove(match)
    pairs = list(zip(unknown, left, strict=True))
    # The model is exact in a frequency: one it leaves unknown, the export
    # must too, and one it knows, the export must have.
    if all(m[:3] == e[:3] and m[3] is None for m, e in pairs):
        # The export compares a tone the arms of a branch leave at its
        # frequency by the end of its latest drive only where an arm changes
        # it; the model always does, and may leave unknown what is known:
        # the phase, and the frequency where the arms leave it apart.
        return "unknown in the model"
    return f"differs: (model, export) {pairs[:3]}"


# The core, on one tone. Clock 1 GHz (10^6 fs a cycle), the tone at 5 GHz.
_CLOCK_FS = 1_000_000
_NATIVE = 5.0e9


def _pulses(*steps: tuple[str, float, int]) -> list[tuple[float, float]]:
    return list(native._tone_pulses(_CLOCK_FS, _NATIVE, list(steps)))


def test_a_detuned_tone_turns_at_its_frequency_between_its_pulses() -> None:
    # set_frequency 1 MHz above, a pulse at 0 and one 250 ns later.
    got = _pulses(("set_frequency", 5.001e9, 1), ("pulse", 0, 0), ("pulse", 0, 250))
    assert got[0] == (5.001e9, 0.0)
    assert got[1][0] == 5.001e9
    assert got[1][1] == pytest.approx(2 * math.pi * 1e6 * 250e-9)


def test_changes_between_two_pulses_take_effect_at_the_second() -> None:
    # A shift there and back between two pulses: no time at the other
    # frequency, so no phase from it.
    got = _pulses(
        ("pulse", 0, 0),
        ("shift_frequency", 1.0e6, 1),
        ("shift_frequency", -1.0e6, 1),
        ("pulse", 0, 252),
    )
    assert got == [(_NATIVE, 0.0), (_NATIVE, 0.0)]


def test_ten_shifts_of_a_tenth_of_a_hertz_are_one_of_a_hertz() -> None:
    ten = _pulses(
        ("pulse", 0, 0), ("shift_frequency", 0.1, 10), ("pulse", 0, 16), ("pulse", 0, 1_000_016)
    )
    one = _pulses(
        ("pulse", 0, 0), ("shift_frequency", 1.0, 1), ("pulse", 0, 16), ("pulse", 0, 1_000_016)
    )
    assert ten == one
    assert ten[1][0] == 5_000_000_001.0
    # Summed in double, a shift at a time, it is not.
    total = _NATIVE
    for _ in range(10):
        total += 0.1
    assert total != 5_000_000_001.0


def test_a_loop_of_changes_is_its_round_raised_to_the_trip_count() -> None:
    rounds = 100_000_000
    folded = _pulses(
        ("pulse", 0, 0), ("shift_frequency", 1.0, 1), ("power", 0, rounds), ("pulse", 0, 16)
    )
    assert folded == [(_NATIVE, 0.0), (_NATIVE + rounds, 0.0)]
    # A round that sets and then shifts is the same round after any count.
    round_ = (
        ("set_frequency", 5.2e9, 1),
        ("shift_frequency", 3.0e6, 1),
        ("set_phase", 0.5, 1),
        ("shift_phase", 0.25, 1),
    )
    once = _pulses(("pulse", 0, 0), *round_, ("pulse", 0, 8))
    many = _pulses(("pulse", 0, 0), *round_, ("power", 0, 7), ("pulse", 0, 8))
    assert once == many == [(_NATIVE, 0.0), (5.203e9, 0.75)]
    # Phase shifts add once a round, counted in turns: seven of 0.25.
    shifts = _pulses(("pulse", 0, 0), ("shift_phase", 0.25, 1), ("power", 0, 7), ("pulse", 0, 8))
    assert shifts[1][1] == pytest.approx(math.remainder(7 * 0.25, 2 * math.pi), abs=1e-15)


def test_a_change_repeated_equals_its_power() -> None:
    by_count = _pulses(("pulse", 0, 0), ("shift_phase", 0.1, 3), ("pulse", 0, 4))
    by_power = _pulses(("pulse", 0, 0), ("shift_phase", 0.1, 1), ("power", 0, 3), ("pulse", 0, 4))
    written = _pulses(
        ("pulse", 0, 0),
        ("shift_phase", 0.1, 1),
        ("shift_phase", 0.1, 1),
        ("shift_phase", 0.1, 1),
        ("pulse", 0, 4),
    )
    assert by_count == by_power == written


def test_the_reference_model_reads_a_change_before_a_wait() -> None:
    # The conventions page's excursion: today the shift runs through the
    # wait; at their pulse, the two shifts cancel.
    @pulse.kernel
    def excursion(q):
        d = get_drive_line(q)
        drive(d, square(2, 0.3))
        shift_frequency(d.tone, 1.0e6)
        wait(d, 250)
        shift_frequency(d.tone, -1.0e6)
        drive(d, square(2, 0.3))

    system = ladder_target(1, clock_ghz=1.0)
    low = pulse.compile(excursion, quantum_system=system).lower(system.qudits[0])
    exported = rows(low)
    assert same(explain(low, "placed") or [], exported)
    assert exported[1][3] == pytest.approx(2 * math.pi * 1e6 * 250e-9)
    assert explain(low, "pulse") == [(0, 0, _NATIVE, 0.0), (252, 0, _NATIVE, 0.0)]


@pytest.mark.parametrize("straight", [True, False], ids=["straight", "loops"])
def test_the_written_out_export_is_the_reference_model_s(straight: bool) -> None:
    for seed in range(24):
        for policy in POLICIES:
            assert check(seed, straight, policy) == "explained", (seed, policy)


@pytest.mark.level2
@pytest.mark.parametrize("straight", [True, False], ids=["straight", "loops"])
def test_the_written_out_export_is_the_reference_model_s_over_more_programs(straight: bool) -> None:
    unknown = 0
    for seed in range(24, 400):
        for policy in POLICIES:
            verdict = check(seed, straight, policy)
            assert verdict in ("explained", "unknown in the model"), (seed, policy, verdict)
            unknown += verdict != "explained"
    # At most one program in a hundred, under each policy.
    assert unknown <= (400 - 24) * len(POLICIES) // 100


def main(argv: list[str]) -> None:
    first, last = int(argv[0]), int(argv[1])
    straight = len(argv) > 2 and argv[2] == "straight"
    total = Counter()
    for seed in range(first, last):
        for policy in POLICIES:
            try:
                verdict = check(seed, straight, policy)
            except Exception as error:  # noqa: BLE001 - counted and printed
                verdict = f"error: {type(error).__name__}: {str(error)[:120]}"
            total[verdict.split(":")[0]] += 1
            print(json.dumps({"seed": seed, "policy": policy, "verdict": verdict}), flush=True)
    print(json.dumps({"summary": dict(total)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
