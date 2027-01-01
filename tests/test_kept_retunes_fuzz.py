# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random kept loops that shift tones' frequencies every round, the first
rounds' shifts held back to drives before the loop: the export that moves
the tones on in closed form (version=2) ends every tone at the frequency and
phase of the export that walks the rounds out (version=1), and of the same
kernel with its loops written out (up to 1000 rounds in all); at 1e7 rounds
and more it has as many events as at fewer, unless format /2 writes the
rounds out (a loop that drives a tone it shifts, or whose lines move at
periods of their own). Half the
programs wait on a tone's line before each shift of it. Some rounds open and
close with a change of one tone, shift a tone twice, set a frequency or
phase, drive another line at a changed tone, measure and branch, state their
period, call a kernel, or sit in an outer loop that retunes too."""

from __future__ import annotations

import contextlib
import math
import random
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES

from tests._handles import ladder_target

pytestmark = pytest.mark.level2

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
SEEDS = 48
_NO_TONE_CHANGES = [
    pulse.Capability.PLAY,
    pulse.Capability.READOUT,
    pulse.Capability.WAIT,
    pulse.Capability.SYNC,
    pulse.Capability.BRANCH,
    pulse.Capability.LOOP,
]
# A stated period that a retune cannot repeat at is refused with this.
_CANNOT_KEEP = "cannot keep the period a loop states"
_SHIFTS = (1000.0, -250.0, 3.5e4, 0.5)


def _program(seed: int, waits: bool = False) -> dict:
    """The program of *seed*; with *waits*, each shift of a tone follows a
    wait on its line in the body."""
    rng = random.Random(seed)
    tones = rng.choice([1, 1, 2, 3])
    body = [("wait", tones, rng.randrange(1, 40))]
    shifted = rng.sample(range(tones), rng.randrange(1, tones + 1))
    for i in range(tones):
        if i in shifted:
            body.append(("shift_frequency", i, rng.choice(_SHIFTS)))
        if rng.random() < 0.25:
            body.append(("shift_phase", i, rng.choice([0.3, -1.1])))
        if rng.random() < 0.2:
            body.append(("wait", i, rng.randrange(1, 9)))
        if rng.random() < 0.15:
            body.append(("drive", i, rng.choice([4, 12])))
    rng.shuffle(body)
    if waits:
        lengths = random.Random(-1 - seed)
        body = [
            op
            for kind, i, value in body
            for op in ([("wait", i, lengths.randrange(1, 9))] if kind == "shift_frequency" else [])
            + [(kind, i, value)]
        ]
    # Each tone: its first shift, before or after its drive, and the length
    # of that drive (how long the loop's first shifts are held).
    before = [
        (rng.choice([1e5, -3e6, 0.0]), rng.random() < 0.5, rng.randrange(4, 400))
        for _ in range(tones)
    ]
    nested = rng.choice([0, 0, 0, 2, 3])
    rounds = rng.choice([3, 4, 5, 7, 40, 300, 1000])
    supports = rng.choice([None, _NO_TONE_CHANGES])
    # More forms, drawn apart so that the draws above stay each seed's.
    more = random.Random(7919 * seed + 1)
    if more.random() < 0.2:
        # A round that opens and closes with a change of one tone.
        i, shift = more.randrange(tones), more.choice(_SHIFTS)
        body = [
            ("shift_frequency", i, shift),
            ("wait", i, more.randrange(1, 60)),
            ("drive", i, more.choice([4, 12])),
            ("shift_frequency", i, -shift),
        ] + [op for op in body if op[1] != i]
    if more.random() < 0.2:
        # A second shift of a tone the round shifts.
        i = more.choice(shifted)
        body.insert(more.randrange(len(body) + 1), ("shift_frequency", i, more.choice(_SHIFTS)))
    if more.random() < 0.25:
        i = more.randrange(tones)
        body.insert(
            more.randrange(len(body) + 1),
            more.choice([("set_frequency", i, 5.0e9 + 1.0e8 * i + 2.0e5), ("set_phase", i, 0.4)]),
        )
    if more.random() < 0.2:
        # A drive on the spare line at a tone the loop changes.
        body.insert(more.randrange(len(body) + 1), ("drive_with", tones, more.randrange(tones)))
    if more.random() < 0.2:
        # A measured branch in the loop that drives a tone.
        body.insert(more.randrange(len(body) + 1), ("measured", more.randrange(tones), 8))
    measured = any(kind == "measured" for kind, _, _ in body)
    outer = []
    if nested and more.random() < 0.5:
        # A retune in the outer loop, of a tone the inner loop retunes too
        # or of another; before or after the inner loop.
        outer.append((more.random() < 0.5, more.randrange(tones), more.choice(_SHIFTS)))
    return {
        "tones": tones,
        "before": before,
        "body": body,
        "nested": nested,
        "outer": outer,
        "rounds": rounds,
        # A stated period, never written out (compared with /1 alone); or
        # the body as a kernel each round calls.
        "stated": more.random() < 0.15,
        "called": more.random() < 0.15,
        # A measured branch takes every capability (the list has no
        # measurement feedback).
        "supports": None if measured else supports,
        # A limit of drives at once walks the program's segments too.
        "limited": rng.random() < 0.3,
    }


def _body_lines(program: dict, pad: str) -> list[str]:
    lines = []
    for kind, i, value in program["body"]:
        if kind == "wait":
            lines.append(f"{pad}wait(d[{i}], {value})")
        elif kind == "drive":
            lines.append(f"{pad}drive(d[{i}], square({value}, 0.1))")
        elif kind == "drive_with":
            lines.append(f"{pad}drive(d[{i}], square(8, 0.1), tone=d[{value}].tone)")
        elif kind == "measured":
            lines.append(f"{pad}if readout(r, square(20, 0.05)):")
            lines.append(f"{pad}    drive(d[{i}], square({value}, 0.1))")
        else:
            lines.append(f"{pad}{kind}(d[{i}].tone, {value!r})")
    return lines


def _period(program: dict) -> int:
    """A stated period that holds the body on any schedule."""
    lengths = {"wait": None, "drive": None, "drive_with": 8, "measured": 28}
    total = sum(
        (value if lengths[kind] is None else lengths[kind])
        for kind, _, value in program["body"]
        if kind in lengths
    )
    return 2 * total + 64


def _source(program: dict, rounds: int) -> str:
    tones = program["tones"]
    lines = [
        "import cudaq_pulse as pulse",
        "from cudaq_pulse.ops import (drive, get_drive_line, get_readout_line, readout,",
        "    set_frequency, set_phase, shift_frequency, shift_phase, square, sync, wait)",
    ]
    called = program.get("called")
    if called:
        lines += ["@pulse.kernel", "def step(d, r):", *_body_lines(program, "    ")]
    lines += [
        "def kern(qs):",
        f"    d = [get_drive_line(qs[i]) for i in range({tones + 1})]",
        f"    r = get_readout_line(qs[{tones}])",
    ]
    for i, (shift, after, length) in enumerate(program["before"]):
        first = f"    shift_frequency(d[{i}].tone, {shift!r})"
        held = f"    drive(d[{i}], square({length}, 0.05))"
        lines += [held, first] if after else [first, held]
    pad = "    "
    outer = program.get("outer", [])
    if program["nested"]:
        lines.append(f"    for _ in range({program['nested']}):")
        pad = "        "
        lines += [f"{pad}shift_frequency(d[{i}].tone, {v!r})" for first, i, v in outer if first]
    lines.append(f"{pad}for _ in range({rounds}):")
    if program.get("stated"):
        lines.append(f"{pad}    pulse.round_period({_period(program)})")
    if called:
        lines.append(f"{pad}    step(d, r)")
    else:
        lines += _body_lines(program, pad + "    ")
    if program["nested"]:
        lines.append(f"{pad}drive(d[{tones}], square(4, 0.1))")
        lines += [f"{pad}shift_frequency(d[{i}].tone, {v!r})" for first, i, v in outer if not first]
    lines.append("    sync(*d)")
    for i in range(tones):
        lines.append(f"    shift_phase(d[{i}].tone, 0.5)")
        lines.append(f"    wait(d[{i}], {5 + 3 * i})")
        lines.append(f"    drive(d[{i}], square(4, 0.1))")
    return "\n".join(lines) + "\n"


def _lowered(program: dict, rounds: int, policy: str, unroll: int = 0):
    scope: dict = {}
    exec(_source(program, rounds), scope)  # noqa: S102
    tones = program["tones"]
    target = ladder_target(tones + 1, clock_ghz=1.0)
    lines = list(range(tones + 1))
    return pulse.compile(
        pulse.kernel(scope["kern"], unroll_threshold=unroll),
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=lines, readout_lines=[tones], supports=program["supports"]
                )
            ],
            max_concurrent_drives=tones + 1 if program["limited"] else None,
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    ).lower(target.qudits[: tones + 1])


def _drive_events(events, out):
    """The drives of format /2's *events*, loops' bodies included."""
    for e in events:
        if e["kind"] == "loop":
            _drive_events(e["body"], out)
        elif e["kind"] == "play":
            out.append(e)
    return out


def _events(events) -> int:
    return sum(1 + (_events(e["body"]) if e["kind"] == "loop" else 0) for e in events)


def _finals(lowered, tones: int, version: int) -> list:
    """The frequency and phase of each tone's last drive."""
    if version == 1:
        drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
        return [
            (e.get("frequency_hz", e.get("frequency")), e["phase_rad"]) for e in drives[-tones:]
        ]
    drives = _drive_events(lowered.export_to_controller(version=2)["events"], [])
    driven = [d["tones"][0] for d in drives[-tones:]]
    return [(t.get("frequency_hz", t.get("frequency")), t["phase_rad"]) for t in driven]


def _assert_same(got: list, want: list, where: str) -> None:
    assert len(got) == len(want), where
    for (f1, p1), (f2, p2) in zip(got, want, strict=True):
        # A phase or frequency that a measurement decides is known in
        # neither (None in both).
        assert (f1 is None, p1 is None) == (f2 is None, p2 is None), where
        if f1 is not None:
            assert f1 == pytest.approx(f2, rel=1e-12, abs=1e-6), where
        if p1 is None:
            continue
        off = math.remainder(p1 - p2, 2 * math.pi)
        assert abs(off) <= 1e-6 + 1e-12 * max(abs(p1), abs(p2)), f"{where}: phase off by {off}"


def _programs(seeds: int = SEEDS, waits_too: bool = True):
    """Each seed's program, then (with *waits_too*) each seed's with a wait
    before every shift."""
    for waits in (False, True) if waits_too else (False,):
        for seed in range(seeds):
            yield f"seed {seed}{', waits' if waits else ''}", _program(seed, waits)


def _lowered_or_refused(program: dict, rounds: int, policy: str):
    """*program* lowered, or None where a stated period it cannot keep is
    refused as such."""
    try:
        return _lowered(program, rounds, policy)
    except pulse.CompilationError as error:
        if program["stated"] and _CANNOT_KEEP in str(error):
            return None
        raise


@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_move_on_in_closed_form_as_the_walked_rounds_do(policy):
    # Version=2's closed form ends every tone at the frequency and phase of
    # version=1's walk of every round. Every program runs; the failures are
    # listed together, by form.
    failures = []
    for name, program in _programs():
        tones, rounds = program["tones"], program["rounds"]
        where = f"{name}, {policy}:\n{_source(program, rounds)}"
        try:
            kept = _lowered_or_refused(program, rounds, policy)
            if kept is not None:
                _assert_same(_finals(kept, tones, 2), _finals(kept, tones, 1), where)
        except Exception as error:  # noqa: BLE001
            first = str(error).splitlines()[0][:160] if str(error) else type(error).__name__
            failures.append(f"{name} [{_forms(program)}]: {type(error).__name__}: {first}")
    assert not failures, f"{len(failures)} failed:\n" + "\n".join(failures)


@pytest.mark.xfail(
    strict=True,
    reason="some tone changes in kept loops are placed otherwise than written out",
)
@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_move_on_as_the_unrolled_loop_does(policy):
    # A kept loop ends each tone at the frequency and phase of its unrolled
    # copy: no change is made before its tone's last drive ends, rolled or
    # not. A loop of a stated period is never written out.
    failures = []
    for name, program in _programs():
        tones, rounds = program["tones"], program["rounds"]
        if rounds * (program["nested"] or 1) > 1000 or program["stated"]:
            continue
        where = f"{name}, {policy}:\n{_source(program, rounds)}"
        try:
            kept = _finals(_lowered(program, rounds, policy), tones, 1)
            unrolled = _lowered(program, rounds, policy, unroll=100_000)
            _assert_same(kept, _finals(unrolled, tones, 1), where + "(unrolled)")
        except Exception as error:  # noqa: BLE001
            first = str(error).splitlines()[0][:160] if str(error) else type(error).__name__
            failures.append(f"{name} [{_forms(program)}]: {type(error).__name__}: {first}")
    assert not failures, f"{len(failures)} failed:\n" + "\n".join(failures)


def _forms(program: dict) -> str:
    """The forms *program* has, to sort the failures by."""
    kinds = {kind for kind, _, _ in program["body"]}
    forms = [k for k in ("set_frequency", "set_phase", "drive_with", "measured") if k in kinds]
    shifts = [i for kind, i, _ in program["body"] if kind == "shift_frequency"]
    forms += ["twice"] if len(shifts) != len(set(shifts)) else []
    forms += [k for k in ("stated", "called", "outer", "nested") if program.get(k)]
    return ",".join(forms) or "plain"


def _scaled(program: dict) -> dict:
    """*program* with its shifts scaled to at most 1 kHz a round per tone,
    so that 1e8 rounds stay in every controller's band."""
    per_round = [0.0] * program["tones"]
    for kind, i, value in program["body"]:
        if kind == "shift_frequency":
            per_round[i] += abs(value)
    most = max(per_round, default=0.0)
    if most <= 1000.0:
        return program
    scale = 1000.0 / most
    body = [
        (kind, i, value * scale if kind == "shift_frequency" else value)
        for kind, i, value in program["body"]
    ]
    return {**program, "body": body}


@contextlib.contextmanager
def _memory_capped(gigabytes: int):
    """Address space capped at *gigabytes* more than now (Linux), so that an
    export that grows with the rounds fails with MemoryError rather than
    taking the machine's memory."""
    if not sys.platform.startswith("linux"):
        yield
        return
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    with open("/proc/self/statm") as statm:
        now = int(statm.read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (now + (gigabytes << 30), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def _drives_a_shifted_tone(program: dict) -> bool:
    """Whether a loop of *program* drives a tone whose frequency it moves:
    format /2 gives a drive in a loop one frequency, so those rounds are
    written out."""
    shifted = {i for kind, i, _ in program["body"] if kind.endswith("_frequency")}
    shifted |= {i for _, i, _ in program["outer"]}
    driven = {i for kind, i, _ in program["body"] if kind in ("drive", "measured")}
    driven |= {value for kind, _, value in program["body"] if kind == "drive_with"}
    return bool(shifted & driven)


def _without_shifts(program: dict) -> dict:
    """*program* with no frequency shift in its loops."""
    body = [op for op in program["body"] if op[0] != "shift_frequency"]
    return {**program, "body": body, "outer": []}


# More records than a first rolled walk of a loop that does not grow with
# the rounds holds, and fewer than the rounds compared.
_FEW_RECORDS = 5000


def _walk_holds_few(lowered) -> bool:
    """Whether the first rolled walk of *lowered* (the one format /2 and
    the check of a controller without run-time tones make) holds no more
    than _FEW_RECORDS records."""
    module = lowered._concrete()
    kept = module.rolled_first_limit()
    module.rolled_first_limit(_FEW_RECORDS)
    try:
        module.unknown_tone(lowered.classical != ())
    except OverflowError:
        return False
    finally:
        module.rolled_first_limit(kept)
    return True


def _grows(program: dict, policy: str) -> bool:
    """Whether the walk behind *program*'s format /2 grows with the rounds:
    at 2e4 rounds it holds more than _FEW_RECORDS records (a loop written
    out round by round). No export is made, so none is kept as a fixture."""
    return not _walk_holds_few(_lowered(program, 20_000, policy))


@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_export_as_many_events_at_1e7_rounds(policy):
    # Every program, its shifts scaled into the band: format /2 exports as
    # many events at 1e7 and 1e8 + 1 rounds as at 1e4, the tones moved on
    # in closed form. Only two kinds grow with the rounds, and are only
    # walked at 2e4 rounds: a loop that drives a tone it shifts (a
    # drive in a loop has one frequency), and one whose lines move at
    # periods of their own (the walk writes its groups out), which grows
    # without its shifts too. Nothing else grows (MemoryError under a cap).
    bounded, grows, failures = 0, 0, []
    for name, program in _programs(SEEDS // 2):
        program = _scaled(program)
        tones = program["tones"]
        counts, finals = {}, {}
        try:
            with _memory_capped(4):
                if _grows(program, policy):
                    if not _drives_a_shifted_tone(program) and not _grows(
                        _without_shifts(program), policy
                    ):
                        failures.append(f"{name} [{_forms(program)}]: grows with the rounds")
                    grows += 1
                    continue
                for rounds in (10_000, 10_000_000, 100_000_001):
                    lowered = _lowered(program, rounds, policy)
                    counts[rounds] = _events(lowered.export_to_controller(version=2)["events"])
                    finals[rounds] = _finals(lowered, tones, 2)
                    del lowered
        except MemoryError:
            failures.append(f"{name} [{_forms(program)}]: grows with the rounds (MemoryError)")
            continue
        except (pulse.CompilationError, ValueError, RuntimeError) as error:
            if not (program["stated"] and _CANNOT_KEEP in str(error)):
                first = str(error).splitlines()[0][:160] if str(error) else ""
                failures.append(f"{name} [{_forms(program)}]: {type(error).__name__}: {first}")
            continue
        bounded += 1
        if not counts[10_000] == counts[10_000_000] == counts[100_000_001]:
            failures.append(f"{name} [{_forms(program)}]: events {counts}")
            continue
        if any(kind in ("set_frequency", "measured") for kind, _, _ in program["body"]):
            continue
        per_round = [0.0] * tones
        for kind, i, value in program["body"]:
            if kind == "shift_frequency":
                per_round[i] += value
        outer = program["nested"] or 1
        for rounds in (10_000_000, 100_000_001):
            more = outer * (rounds - 10_000)
            for i, ((f, phase), (f0, _)) in enumerate(
                zip(finals[rounds], finals[10_000], strict=True)
            ):
                if phase is None or f != pytest.approx(
                    f0 + per_round[i] * more, rel=1e-12, abs=1e-3
                ):
                    failures.append(
                        f"{name} [{_forms(program)}]: tone {i} at {rounds}: {f}, {phase}"
                    )
    print(f"{policy}: {bounded} bounded, {grows} written out, {len(failures)} failed")
    assert bounded
    assert not failures, f"{len(failures)} failed:\n" + "\n".join(failures)
