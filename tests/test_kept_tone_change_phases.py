# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop gives every drive and readout the tone state the same loop
written out gives it: the same frequency and the same phase.

A phase or frequency change of a tone is made where the program reaches it
on the tone's line, once its tone is free; a tone detuned from where its
phase is counted gains phase from there. A change in a kept loop whose
rounds play nothing on its tone or line was made at the start of each round
instead, later than written out in every round past the first: a tone the
loop shifts the frequency of, and drives only after the loop, gained another
phase by that drive (17 rounds of a 2 MHz shift and a readout, then a drive:
1.66 rad kept, 0 written out under asap).

The cases compare the events of the export, kept and written out
(`unroll_threshold` 0 and 10**6), under the four policies: each drive and
readout with its start, length, line, amplitude, frequency, phase and the
conditions it is played under. Where a change is listed (a `frame_update`
event, or a run-time update of a drive) is left out: a change takes effect
where the program reaches it on its tone's line, and a loop kept can list it
at another cycle before that. Random programs of loops, branches on answers,
phase and frequency changes, drives, readouts and waits give the same drives
and readouts kept and written out, and the same whether the schedule passes
leave repeated rounds out or walk every one. The library reads
CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: the walked side runs in a
process of its own.
"""

from __future__ import annotations

import hashlib
import json
import linecache
import math
import os
import random
import resource
import subprocess
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    wait,
)

assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

ROOT = Path(__file__).parent.parent
QS = pulse.quantum_system("transmon_surface17")
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
KEPT, WRITTEN = 0, 10**6


@pulse.classical(max_latency_ns=20)
def flip(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.classical(max_latency_ns=200)
def flip_late(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.kernel
def _shifted(d):
    shift_phase(d.tone, 0.375)


@pulse.kernel
def _shifted_and_driven(d):
    shift_phase(d.tone, 0.125)
    drive(d, square(8, 0.3))
    drive(d, square(8, 0.7))


_SCOPE = {
    "drive": drive,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "readout": readout,
    "set_frequency": set_frequency,
    "set_phase": set_phase,
    "shift_frequency": shift_frequency,
    "shift_phase": shift_phase,
    "square": square,
    "wait": wait,
    "flip": flip,
    "flip_late": flip_late,
    "_shifted": _shifted,
    "_shifted_and_driven": _shifted_and_driven,
}


def undriven_tone_shifted(q0, q1):
    """The loop shifts the frequency of a tone it never drives, then a drive
    plays the tone."""
    d0, r0 = get_drive_line(q0), get_readout_line(q0)
    for _ in range(17):
        shift_frequency(d0.tone, -2e6)
        readout(r0, square(24, 0.05))
    drive(d0, square(16, 0.2))


def _conditions(conditions) -> list:
    # Which branch and which readouts or answers a condition names are
    # indices of events, which differ between a loop kept and written out.
    return [
        [
            c.get("arm"),
            c.get("test"),
            c.get("result"),
            len(c.get("readouts") or []),
            len(c.get("answers") or []),
        ]
        for c in conditions or []
    ]


def _event(event: dict) -> str:
    amplitude = event.get("amplitude") or {}
    row = [
        event["kind"],
        event.get("line"),
        event.get("start_cycles"),
        event.get("duration_cycles"),
        event.get("frequency_hz"),
        event.get("phase_rad"),
        amplitude.get("re"),
        amplitude.get("im"),
        _conditions(event.get("conditions")),
    ]
    return json.dumps(row, default=str)


def events(fn, policy: str, threshold: int) -> list | str:
    """The drives and readouts of `fn` on qudits 0 and 1, each as `_event`
    lists it, in order; or the refusal."""
    try:
        kernel = pulse.kernel(unroll_threshold=threshold)(fn)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(
                *QS.qudits[:2]
            )
        return sorted(
            _event(e)
            for e in lowered.export_to_controller()["events"]
            if e["kind"] in ("drive", "readout")
        )
    except Exception as error:  # noqa: BLE001 - a refusal is compared too
        return f"refused: {type(error).__name__}: {str(error)[:300]}"


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_shifted_but_not_driven_in_a_kept_loop(policy):
    kept = events(undriven_tone_shifted, policy, KEPT)
    written = events(undriven_tone_shifted, policy, WRITTEN)
    assert not isinstance(kept, str), kept

    def phases(listed: list) -> list:
        return [json.loads(e)[5] for e in listed if json.loads(e)[0] == "drive"]

    assert phases(kept) == phases(written)
    if policy in ("asap", "rcp"):
        # Every shift is made where the tone is free, at 0, and the drive
        # starts there: no time at the shifted frequency before it plays.
        assert phases(kept) == [0.0]
    assert kept == written


# ── Random programs ─────────────────────────────────────────────────────


def _program(rng: random.Random, name: str) -> str:
    """The source of a random program `name`: loops (one or two deep, some
    in a loop around) of readouts, branches on their answers, phase and
    frequency changes of tones played in the loop or only after it, drives
    and waits; then drives on both tones."""
    amplitude = iter(range(1, 10**6))

    def pair(pad: str, q: str) -> list[str]:
        a = next(amplitude) * 0.001
        return [
            f"{pad}drive(d{q}, square({rng.choice([8, 16, 24])}, {0.1 + a:.3f}))",
            f"{pad}drive(d{q}, square(8, {0.5 + a:.3f}))",
        ]

    def change(pad: str) -> list[str]:
        q = rng.choice("01")
        c = rng.random()
        if c < 0.35:
            return [f"{pad}shift_phase(d{q}.tone, {rng.choice([0.25, 0.5, 1.0, -0.3])})"]
        if c < 0.55:
            return [f"{pad}shift_frequency(d{q}.tone, {rng.choice([1e6, -2e6])})"]
        if c < 0.62:
            return [f"{pad}set_frequency(d{q}.tone, {rng.choice([3.9e9, 4.0e9])})"]
        if c < 0.72:
            return [f"{pad}set_phase(d{q}.tone, {rng.choice([0.25, 0.7])})"]
        if c < 0.8:
            return [f"{pad}_shifted(d{q})"]
        if c < 0.86:
            return [f"{pad}_shifted_and_driven(d{q})"]
        if c < 0.94:
            return pair(pad, q)
        return [f"{pad}wait(d{q}, {rng.choice([8, 32])})"]

    def body(pad: str, depth: int) -> list[str]:
        out: list[str] = []
        for _ in range(rng.randint(1, 3)):
            c = rng.random()
            if c < 0.45:
                r, fn = rng.choice("01"), rng.choice(["flip", "flip", "flip_late"])
                out.append(
                    f"{pad}a = {fn}.submit([readout(r{r}, square({rng.choice([16, 24])}, 0.05))])"
                )
                out.append(f"{pad}if a.result():")
                for _ in range(rng.randint(1, 2)):
                    out += change(pad + "    ")
                if rng.random() < 0.3:
                    out.append(f"{pad}else:")
                    out += change(pad + "    ")
            elif c < 0.7:
                out += change(pad)
            elif c < 0.82:
                out.append(f"{pad}readout(r{rng.choice('01')}, square(24, 0.05))")
            elif c < 0.9 and depth < 2:
                out.append(f"{pad}for _ in range({rng.choice([1, 2, 3, 5])}):")
                out += body(pad + "    ", depth + 1)
            else:
                out += pair(pad, rng.choice("01"))
        return out

    lines = [
        f"def {name}(q0, q1):",
        "    d0, r0 = get_drive_line(q0), get_readout_line(q0)",
        "    d1, r1 = get_drive_line(q1), get_readout_line(q1)",
    ]
    if rng.random() < 0.2:
        lines += change("    ")
    pad = "    "
    outer = rng.random() < 0.4
    if outer:
        lines.append(f"{pad}for _ in range({rng.choice([1, 2, 3, 4])}):")
        pad += "    "
        if rng.random() < 0.3:
            lines += change(pad)
    lines.append(f"{pad}for _ in range({rng.choice([1, 2, 3, 5, 9, 17, 30])}):")
    lines += body(pad + "    ", 1 if outer else 0)
    if outer and rng.random() < 0.5:
        lines += change(pad)
    for q in "01":
        if rng.random() < 0.8:
            lines += pair("    ", q)
    return "\n".join(lines) + "\n"


def programs(seed: int, count: int) -> dict:
    """`count` random programs of `seed`, by name, their text kept for
    tracebacks."""
    rng = random.Random(seed)
    names = [f"p{seed}_{i}" for i in range(count)]
    source = "\n\n".join(_program(rng, name) for name in names)
    file = f"<kept tone changes {hashlib.sha256(source.encode()).hexdigest()[:12]}>"
    linecache.cache[file] = (len(source), None, source.splitlines(True), file)
    scope = dict(_SCOPE)
    exec(compile(source, file, "exec"), scope)  # noqa: S102 - generated here
    return {name: scope[name] for name in names}


def all_events(seed: int, count: int, threshold: int) -> dict:
    return {
        f"{name}|{policy}": events(fn, policy, threshold)
        for name, fn in programs(seed, count).items()
        for policy in POLICIES
    }


def _differ(seed: int, count: int) -> list:
    kept, written = all_events(seed, count, KEPT), all_events(seed, count, WRITTEN)
    return [key for key in kept if not isinstance(written[key], str) and kept[key] != written[key]]


# A program a kept loop still gives other drives than written out: a phase
# the controller is left to find at run time, where the loop written out
# knows it (p7_19, a call that drives in a branch). Checked to differ still.
_STILL_DIFFER = {"p7_19"}


@pytest.mark.parametrize("seed", range(8))
def test_random_programs_kept_give_the_events_written_out(seed):
    differ = _differ(seed, 25)
    names = {key.split("|")[0] for key in differ}
    assert names == {name for name in _STILL_DIFFER if name.startswith(f"p{seed}_")}, differ


def test_rounds_left_out_give_the_events_walked():
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, "0", "25"],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=ROOT,
    )
    walked = json.loads(run.stdout)
    skipped = all_events(0, 25, KEPT)
    differ = [key for key in skipped if skipped[key] != walked[key]]
    assert not differ, differ


# ── Many rounds ─────────────────────────────────────────────────────────

# Loops that change a tone they do not play, the tone not driven before:
# each change is made at one time in every round (period 0).
_MANY = {
    "set": ["    for _ in range({rounds}):", "        set_phase(d0.tone, 0.3)"],
    "detuned_set": [
        "    shift_frequency(d0.tone, 1e5)",
        "    for _ in range({rounds}):",
        "        set_phase(d0.tone, 0.3)",
    ],
    "shift": ["    for _ in range({rounds}):", "        shift_phase(d0.tone, 0.3)"],
}


def _many(name: str, rounds: int):
    source = "\n".join(
        [
            "def k(q0, q1):",
            "    d0, d1 = get_drive_line(q0), get_drive_line(q1)",
            *(line.format(rounds=rounds) for line in _MANY[name]),
            "        drive(d1, square(24, 0.05))",
            "    drive(d0, square(16, 0.2))",
        ]
    )
    scope = dict(_SCOPE)
    exec(compile(source + "\n", f"<{name} {rounds}>", "exec"), scope)  # noqa: S102
    return scope["k"]


def _lowered(fn, policy: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pulse.compile(
            pulse.kernel(unroll_threshold=KEPT)(fn), quantum_system=QS, schedule=policy
        ).lower(*QS.qudits[:2])


def _last_drive(fn, policy: str, threshold: int) -> tuple[int, float]:
    """The start and phase of the drive on line 0 written out (version 1)."""
    (row,) = [json.loads(e) for e in events(fn, policy, threshold) if json.loads(e)[1] == 0]
    return row[2], row[5]


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("name", sorted(_MANY))
def test_1e8_rounds_of_a_change_of_a_tone_not_played_export_the_phase_written_out(name, policy):
    # Written out at 7 and 8 rounds, the drive after the loop moves on by a
    # step per round; kept, 1e8 rounds export it where those steps take it.
    (s7, p7), (s8, p8) = (_last_drive(_many(name, n), policy, WRITTEN) for n in (7, 8))
    assert _last_drive(_many(name, 7), policy, KEPT) == (s7, p7)
    rounds = 10**8
    exported = _lowered(_many(name, rounds), policy).export_to_controller(version=2)
    assert len(exported["events"]) == 2
    (play,) = [e for e in exported["events"] if e.get("line") == 0]
    assert play["start_cycles"] == s7 + (rounds - 7) * (s8 - s7)
    phase = play["tones"][0]["phase_rad"]
    expected = p7 + (rounds - 7) * math.remainder(p8 - p7, 2 * math.pi)
    assert abs(math.remainder(phase - expected, 2 * math.pi)) < 1e-6


def _retuned(q0, q1):
    d0, r0 = get_drive_line(q0), get_readout_line(q0)
    for _ in range(10**8):
        shift_frequency(d0.tone, -2e6)
        readout(r0, square(24, 0.05))
    drive(d0, square(16, 0.2))


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_1e8_rounds_that_retune_a_tone_not_played_are_refused_before_they_are_written_out(
    policy,
):
    # Each round retunes the tone the readouts do not play: the rounds do
    # not repeat, and the export refuses to write out 1e8 of them before it
    # walks them.
    with pytest.raises(ValueError, match="format /2 writes out a loop"):
        _lowered(_retuned, policy).export_to_controller(version=2)


def _export_growth(name: str, rounds: int) -> int:
    """How far export_to_controller(version=2) of `rounds` rounds of `name`
    raises the process's peak memory, in kB."""
    lowered = _lowered(_many(name, rounds), "asap")
    scale = 1024 if sys.platform == "darwin" else 1
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // scale
    lowered.export_to_controller(version=2)
    growth = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // scale - before
    from tests.export_v2.plugin import install_child

    if install_child():
        lowered.export_to_controller(version=2)
    return growth


@pytest.mark.parametrize("name", sorted(_MANY))
def test_the_export_of_a_change_of_a_tone_not_played_holds_no_memory_per_round(name):
    # In a process of its own, so that its peak memory is this export's. A
    # walk of every round held about 95 bytes a round: 190 MB at 2e6.
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, "growth", name, str(2 * 10**6)],
        env=dict(os.environ, PYTHONPATH=path),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=ROOT,
    )
    assert int(run.stdout) < 20_000, run.stdout


if __name__ == "__main__":
    if sys.argv[1] == "growth":
        print(_export_growth(sys.argv[2], int(sys.argv[3])))
    else:
        print(json.dumps(all_events(int(sys.argv[1]), int(sys.argv[2]), KEPT)))
