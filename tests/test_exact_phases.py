# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The phases a controller export lists, against a reference in Python integers.

The export counts a tone's phase in whole numbers: each phase value given to
the tone as a count of 2**-128 turn, rounded once where it enters, and
frequency times time as an exact fraction of a turn; it rounds the sum once
where it lists a phase, in (-pi, pi]. ``_Ring`` below is that arithmetic in
Python integers, and ``_reference`` runs a scheduled module's text with it,
every round of a kept loop, so a listed phase can be checked bit for bit.
"""

from __future__ import annotations

import collections
import math
import random
import re
import struct
from fractions import Fraction

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import unroll
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests.test_split_loops import walks_split

_PI = Fraction(
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
)
_TURN = 1 << 128


class _Ring:
    """The export's arithmetic for a clock whose cycle lasts a / b seconds: a
    phase is (p, q), p / (b * 2**64) + q / 2**128 of a turn; p counts
    frequency times time, q the phase values."""

    def __init__(self, clock_ghz: str):
        cycle = 1 / (Fraction(clock_ghz) * 10**9)
        self.a, self.b = cycle.numerator, cycle.denominator
        self.time_turn = self.b << 64

    @staticmethod
    def value(radians: float) -> int:
        return round(Fraction(radians) / (2 * _PI) * _TURN) % _TURN

    def rate(self, hertz: float, from_hertz: float) -> int:
        """p gained per cycle by a tone at *hertz* counted from *from_hertz*."""
        return round((Fraction(hertz) - Fraction(from_hertz)) * (1 << 64)) * self.a % self.time_turn

    def radians(self, p: int, q: int) -> float:
        # The time part in 2**-128 turn (whole ones), then one rounding.
        turns = (q + (p % self.time_turn << 64) // self.b) % _TURN
        if turns > _TURN // 2:
            turns -= _TURN
        return float(Fraction(turns, _TURN) * 2 * _PI)


class _Tone:
    def __init__(self, ring: _Ring, hertz: float):
        self.ring, self.f, self.f0 = ring, hertz, hertz
        self.p = self.q = self.cycles = 0

    def advance(self, cycles: int) -> None:
        if cycles > self.cycles:
            self.p += self.ring.rate(self.f, self.f0) * (cycles - self.cycles)
            self.cycles = cycles

    def drive(self, start: int, duration: int) -> float:
        phase = self.ring.radians(
            self.p + self.ring.rate(self.f, self.f0) * (start - self.cycles), self.q
        )
        # The tone is held at the drive's end from there on.
        self.p += self.ring.rate(self.f, self.f0) * (start + duration - self.cycles)
        self.cycles = start + duration
        return phase

    def change(self, kind: str, value: float, start: int) -> None:
        self.advance(start)
        if kind == "shift_phase":
            self.q += self.ring.value(value)
        elif kind == "set_phase":
            self.p, self.q = 0, self.ring.value(value)
        elif kind == "shift_frequency":
            self.f = self.f + value
        else:
            self.f = value


_CONST = re.compile(r"^\s*(%\S+) = arith\.constant (\S+) : f64")
_INDEX = re.compile(r"^\s*(%\S+) = arith\.constant (-?\d+) : index")
_ALLOC = re.compile(r"^\s*(%\S+) = pulse\.qudit_alloc \{qudit = (\d+)")
_LINE = re.compile(
    r"^\s*(%\S+), (%\S+) = pulse\.get_drive_line (%\S+) \{frequency_hz = (\S+) : f64"
)
_DRIVE = re.compile(r"^\s*(%\S+), (%\S+) = pulse\.drive (%\S+), (%\S+), (%\S+) <\{(.*)\}>")
_CHANGE = re.compile(
    r"^\s*(%\S+) = pulse\.(shift_phase|set_phase|shift_frequency|set_frequency) (%\S+), (%\S+)"
    r"(?: <\{(.*?)\}>)?"
)
_FOR = re.compile(
    r"^\s*(?:(%\S+?)(?::\d+)? = )?scf\.for \S+ = (%\S+) to (%\S+) step (%\S+)"
    r"(?: iter_args\((.*?)\))?"
)
_YIELD = re.compile(r"^\s*scf\.yield\s*(.*?) :")
_START = re.compile(r"start_cycles = (\d+)")
_DURATION = re.compile(r"duration_cycles = (\d+)")
_PERIODS = re.compile(r"period_cycles = array<i64: ([-0-9, ]+)>")
_OFFSET = re.compile(r"(frame_phase_offset|phase_offset) = (\S+) : f64")


def _number(text: str) -> float:
    if text.startswith("0x"):
        return struct.unpack(">d", bytes.fromhex(text[2:].rjust(16, "0")))[0]
    return float(text)


def _reference(mlir: str, ring: _Ring) -> list[tuple[int, int, float]]:
    """(start, qudit, phase) of every drive of a scheduled module without
    branches or calls, in the order it runs (each round of a kept loop),
    from the module's text: a change takes effect at its start, or where the
    tone's latest drive ends if that is later."""
    lines = mlir.splitlines()
    consts: dict[str, float] = {}
    index: dict[str, int] = {}
    qudit: dict[str, int] = {}
    root: dict[str, str] = {}
    tones: dict[str, tuple[_Tone, int]] = {}
    drives: list[tuple[int, int, float]] = []

    def time(attrs: str | None, iteration: list[int]) -> int | None:
        start = _START.search(attrs or "")
        if not start:
            return None
        periods = _PERIODS.search(attrs or "")
        steps = [int(p) for p in periods[1].split(",")] if periods else []
        return int(start[1]) + sum(k * p for k, p in zip(iteration, steps, strict=False))

    def run(i: int, end: int, iteration: list[int]) -> list[str]:
        while i < end:
            text = lines[i]
            if m := _CONST.match(text):
                consts[m[1]] = _number(m[2])
            elif m := _INDEX.match(text):
                index[m[1]] = int(m[2])
            elif m := _ALLOC.match(text):
                qudit[m[1]] = int(m[2])
            elif m := _LINE.match(text):
                root[m[2]] = m[2]
                tones[m[2]] = (_Tone(ring, _number(m[4])), qudit[m[3]])
            elif m := _DRIVE.match(text):
                root[m[2]] = root[m[5]]
                tone, q = tones[root[m[5]]]
                for name, value in _OFFSET.findall(text):
                    assert name == "frame_phase_offset", "a drive's own offset is not modelled"
                    tone.q += ring.value(_number(value))
                start = time(m[6], iteration)
                assert start is not None
                drives.append((start, q, tone.drive(start, int(_DURATION.search(m[6])[1]))))
            elif m := _CHANGE.match(text):
                root[m[1]] = root[m[3]]
                tone, _ = tones[root[m[3]]]
                start = time(m[5], iteration)
                tone.change(m[2], consts[m[4]], tone.cycles if start is None else start)
            elif m := _FOR.match(text):
                depth, j = 1, i + 1
                while depth:
                    if "scf." in lines[j] or lines[j].strip() == "}":
                        depth += lines[j].count("{") - lines[j].count("}")
                    j += 1
                trips = (index[m[3]] - index[m[2]] + index[m[4]] - 1) // index[m[4]]
                pairs = [p.split(" = ") for p in m[5].split(", ")] if m[5] else []
                for arg, init in pairs:
                    if init in root:
                        root[arg] = root[init]
                yielded: list[str] = []
                for k in range(trips):
                    yielded = run(i + 1, j - 1, [*iteration, k])
                    for (arg, _), y in zip(pairs, yielded, strict=False):
                        if y in root:
                            root[arg] = root[y]
                if m[1]:
                    names = yielded if trips else [init for _, init in pairs]
                    for n, y in enumerate(names):
                        if y in root:
                            root[f"{m[1]}#{n}"] = root[y]
                            if len(names) == 1:
                                root[m[1]] = root[y]
                i = j - 1
            elif m := _YIELD.match(text):
                return [y.strip() for y in m[1].split(",")] if m[1].strip() else []
            i += 1
        return []

    assert "scf.if" not in mlir and "pulse.call" not in mlir
    run(0, len(lines), [])
    return drives


def _system(clock_ghz: str) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name="exact-phases",
        clock_ghz=float(clock_ghz),
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(2)
        },
    )


def _drives(program) -> list[tuple[int, int, float]]:
    return [
        (e["start_cycles"], e["qudit"], e["phase_rad"])
        for e in program["events"]
        if e["kind"] == "drive"
    ]


def _by_qudit(drives: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    return sorted(drives, key=lambda drive: drive[1])


def _train(rounds: int, clock_ghz: str = "2.0"):
    """A tone detuned by 3 MHz, then a kept loop: a drive and a shift of
    0.37 rad each round."""

    @pulse.kernel
    def train(q):
        d = get_drive_line(q)
        shift_frequency(d.tone, 3.0e6)
        for _ in range(rounds):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.37)

    qs = _system(clock_ghz)
    return pulse.compile(train, quantum_system=qs, unroll_threshold=0).lower(qs.qudits[0])


@pytest.mark.parametrize("clock_ghz", ["2.0", "2.4"])
def test_a_long_kept_loop_lists_each_round_at_its_exact_phase(clock_ghz):
    # Round k plays at 3 MHz times 16 k cycles and k shifts of 0.37 rad,
    # rounded once: the closed form of the round, not a running sum.
    rounds = 1000
    ring = _Ring(clock_ghz)
    f0 = 5.0e9
    rate, step = ring.rate(f0 + 3.0e6, f0), ring.value(0.37)
    drives = _drives(_train(rounds, clock_ghz).export_to_controller(version=1))
    assert len(drives) == rounds
    for k, (start, _, phase) in enumerate(drives):
        assert start == 16 * k
        assert phase == ring.radians(rate * start, step * k), k
        assert -math.pi < phase <= math.pi


def test_the_rolled_export_steps_by_the_exact_step_rounded_once():
    ring = _Ring("2.0")
    rate, step = ring.rate(5.0e9 + 3.0e6, 5.0e9), ring.value(0.37)
    rolled = _train(1000).export_to_controller(version=2)
    (loop,) = [e for e in rolled["events"] if e["kind"] == "loop"]
    (drive,) = [e for e in loop["body"] if e["kind"] == "play"]
    assert loop["trips"] == 1000
    (tone,) = drive["tones"]
    assert tone["phase_rad"] == ring.radians(0, 0)
    assert tone["phase_step_rad"] == [ring.radians(rate * 16, step)]


def _unroll_bound(k: int, step: float) -> float:
    # The backend program page's bound, modulo a turn, between the flat
    # export and a reader's double sum at round k of a step.
    return 3e-16 * k * abs(step) + 9e-16


def test_unrolling_the_rolled_export_is_within_the_stated_bound():
    # unroll() adds the steps in double: the first round is the listed
    # phase itself, a later one is within the schema's bound of the exact
    # phase (3e-16 rad times the round times the step, and the last bits).
    lowered = _train(1000)
    flat = _drives(lowered.export_to_controller(version=1))
    written = _drives(unroll(lowered.export_to_controller(version=2)))
    assert [d[:2] for d in written] == [d[:2] for d in flat]
    (loop,) = [e for e in lowered.export_to_controller(version=2)["events"] if e["kind"] == "loop"]
    (drive,) = [e for e in loop["body"] if e["kind"] == "play"]
    step = abs(drive["tones"][0]["phase_step_rad"][0])
    assert written[0][2] == flat[0][2]
    for k, (a, b) in enumerate(zip(flat, written, strict=True)):
        apart = abs(math.remainder(a[2] - b[2], 2.0 * math.pi))
        assert apart <= _unroll_bound(k, step), (k, a[2], b[2])
        assert -math.pi <= b[2] <= math.pi


def test_a_million_rounds_kept_lead_to_the_exact_phase_after_the_loop():
    # The rolled export does not list the rounds: the drive after the loop
    # carries the phase of a million rounds of 3 MHz times 16 cycles and a
    # million shifts of 0.37 rad, counted exactly and rounded once.
    rounds = 10**6

    @pulse.kernel
    def train(q):
        d = get_drive_line(q)
        shift_frequency(d.tone, 3.0e6)
        for _ in range(rounds):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.37)
        drive(d, square(16, 0.1))

    qs = _system("2.0")
    lowered = pulse.compile(train, quantum_system=qs, unroll_threshold=0).lower(qs.qudits[0])
    ring = _Ring("2.0")
    rate, step = ring.rate(5.0e9 + 3.0e6, 5.0e9), ring.value(0.37)
    events = lowered.export_to_controller(version=2)["events"]
    (loop,) = [e for e in events if e["kind"] == "loop"]
    assert loop["trips"] == rounds
    (after,) = [e for e in events if e["kind"] == "play"]
    assert after["start_cycles"] == 16 * rounds
    (tone,) = after["tones"]
    assert tone["phase_rad"] == ring.radians(rate * 16 * rounds, step * rounds)
    assert -math.pi < tone["phase_rad"] <= math.pi


def _written(lines: list[str], clock_ghz: str = "2.0"):
    """A kernel of two qudits (lines d and e) with *lines* as its body, and
    its drives listed and worked out by the reference."""
    source = "\n".join(
        ["def k(a, b):", "    d = get_drive_line(a)", "    e = get_drive_line(b)"]
        + ["    " + s for s in lines]
    )
    scope: dict = {}
    exec(compile(source, "<written>", "exec"), vars(pulse).copy(), scope)  # noqa: S102
    qs = _system(clock_ghz)
    lowered = pulse.compile(pulse.kernel(scope["k"]), quantum_system=qs).lower(*qs.qudits[:2])
    listed = _drives(lowered.export_to_controller(version=1))
    assert listed == _reference(lowered.mlir(), _Ring(clock_ghz))
    return [phase for _, _, phase in listed]


def test_half_turns_of_a_detuned_tone_list_pi_and_zero():
    # 1 MHz for 1000 cycles of 0.5 ns is exactly half a turn: the drives
    # 1000 cycles apart are at 0, pi, 0 and pi (half a turn lists as pi,
    # never -pi), however the reads one stride on are added up.
    phases = _written(
        ["shift_frequency(d.tone, 1.0e6)"] + ["drive(d, gaussian(1000, 0.1, 250.0))"] * 4
    )
    assert phases == [0.0, math.pi, 0.0, math.pi]


def test_forty_phase_values_are_each_counted():
    # More values than a walk keeps worked out at once: each one is counted.
    lines = []
    for k in range(1, 41):
        lines += [f"shift_phase(d.tone, {k / 97!r})", "drive(d, gaussian(16, 0.1, 4.0))"]
    assert len(_written(lines)) == 40


def test_two_tones_at_one_frequency_counted_from_two():
    # Both lines retuned to one frequency: each tone gains phase at its own
    # detuning from its qudit, read after read in turn.
    lines = ["set_frequency(d.tone, 5.001e9)", "set_frequency(e.tone, 5.001e9)"]
    lines += ["drive(d, gaussian(16, 0.1, 4.0))", "drive(e, gaussian(24, 0.1, 4.0))"] * 4
    assert len(_written(lines)) == 8


@pulse.kernel
def _arms_apart_by_half_a_turn(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    shift_frequency(d.tone, 1.0e6)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        drive(d, gaussian(2000, 0.1, 500.0))
    else:
        shift_frequency(d.tone, 1.0e6)
        drive(d, gaussian(1000, 0.1, 250.0))
        shift_frequency(d.tone, -1.0e6)
    drive(d, gaussian(16, 0.1, 4.0))


def test_arms_whose_tones_agree_only_at_their_own_last_drive_leave_the_phase_unknown():
    # Each arm leaves the tone a whole number of turns on at the end of its
    # last drive (2000 cycles at 1 MHz; 1000 at 2 MHz), but those ends are
    # 1000 cycles apart: at 1 MHz the arms are half a turn apart after them.
    qs = _system("2.0")
    lowered = pulse.compile(_arms_apart_by_half_a_turn, quantum_system=qs, schedule="asap").lower(
        qs.qudits[0]
    )
    *_, last = _drives(lowered.export_to_controller(version=1))
    assert last[0] == 2100
    assert last[2] is None


def test_ten_shifts_of_a_tenth_list_one():
    # The exact sum of ten doubles 0.1 rounds to 1.0; a running sum in double
    # gives 0.9999999999999999. The phase is the ten values counted in
    # 2**-128 turn and rounded once.
    assert float(sum(Fraction(0.1) for _ in range(10))) == 1.0

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        for _ in range(10):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.1)
        drive(d, square(16, 0.1))

    qs = _system("2.0")
    for threshold in (0, 1000):
        lowered = pulse.compile(k, quantum_system=qs, unroll_threshold=threshold).lower(
            qs.qudits[0]
        )
        assert _drives(lowered.export_to_controller(version=1))[-1][2] == 1.0


def test_a_phase_near_zero_on_a_clock_of_four_and_a_half_ghz_is_exact():
    # A cycle of 1 / 4.5e9 s, and a tone retuned to 0.37 Hz, so that its
    # detuning from 5 GHz has bits in every place: 21 cycles on, the time
    # part is one whose division by 4.5e9 needs the last correction step of
    # the grid's division (TurnGrid::divide). A shift of 2 pi / 3 brings the
    # drive there to about 1e-8 rad, where the last 2**-64 of a turn shows.
    phases = _written(
        [
            "set_frequency(d.tone, 0.37)",
            "drive(d, square(21, 0.1))",
            "shift_phase(d.tone, 2.0943951023931953)",
            "drive(d, square(16, 0.1))",
        ],
        "4.5",
    )
    assert 0.0 < abs(phases[1]) < 1e-6


def _flat_and_unrolled(body, rounds, before=()):
    lines = "\n".join(f"    {line}" for line in before)
    loop = "\n".join(f"        {line}" for line in body)
    source = (
        f"def k(q):\n    d = get_drive_line(q)\n{lines}\n    for _ in range({rounds}):\n{loop}\n"
    )
    scope: dict = {}
    exec(compile(source, "<kept>", "exec"), vars(pulse).copy(), scope)  # noqa: S102
    qs = _system("2.0")
    lowered = pulse.compile(pulse.kernel(scope["k"]), quantum_system=qs, unroll_threshold=0).lower(
        qs.qudits[0]
    )
    flat = _drives(lowered.export_to_controller(version=1))
    written = _drives(unroll(lowered.export_to_controller(version=2)))
    assert [d[:2] for d in written] == [d[:2] for d in flat]
    return [phase for *_, phase in flat], [phase for *_, phase in written]


def test_unrolling_half_turns_lists_pi_and_zero_as_the_flat_export():
    # Rounds 1000 cycles apart at 1 MHz are half a turn apart: the rolled
    # export's step is pi, and unroll() adds 3 pi for the fourth round, which
    # math.remainder takes to -pi; the sum was taken there from beyond
    # (-pi, pi], so it lists pi, as the flat export does.
    flat, written = _flat_and_unrolled(
        ["drive(d, gaussian(1000, 0.1, 250.0))"], 6, ["shift_frequency(d.tone, 1.0e6)"]
    )
    assert flat == [0.0, math.pi] * 3
    assert written == flat


def test_unrolling_lists_the_double_nearest_minus_pi_as_the_flat_export():
    # Two shifts of -1.5707963267948966 are a little more than -pi: the
    # export lists the third round at -3.141592653589793, inside (-pi, pi],
    # and unroll()'s sum in double is that double itself; it keeps it.
    flat, written = _flat_and_unrolled(
        ["drive(d, square(16, 0.1))", "shift_phase(d.tone, -1.5707963267948966)"], 4
    )
    assert flat[2] == written[2] == -3.141592653589793
    for k, (a, b) in enumerate(zip(flat, written, strict=True)):
        assert abs(math.remainder(a - b, 2.0 * math.pi)) <= _unroll_bound(k, math.pi / 2)
        assert -math.pi <= b <= math.pi


def test_unrolling_six_quarter_turns_back_lists_pi_modulo_a_turn():
    # After six shifts of -1.5707963267948966 the export lists the seventh
    # round at -3.1415926535897927, a little more than -pi; unroll()'s sum
    # in double reaches -pi from beyond (-pi, pi] and lists pi. The two are
    # one phase modulo a turn, within the stated bound.
    flat, written = _flat_and_unrolled(
        ["drive(d, square(16, 0.1))", "shift_phase(d.tone, -1.5707963267948966)"], 8
    )
    assert flat[6] == -3.1415926535897927
    assert written[6] == math.pi
    assert abs(math.remainder(flat[6] - written[6], 2.0 * math.pi)) <= _unroll_bound(6, math.pi / 2)


def test_unrolling_one_round_on_is_within_the_bound_against_the_flat_export():
    # At the first step the reader's sum in double is two units in the last
    # place from the exact phase the flat export lists rounded once.
    flat, written = _flat_and_unrolled(
        ["drive(d, square(16, 0.1))", "shift_phase(d.tone, -1.3357857662776085)"],
        4,
        ["shift_phase(d.tone, -2.919917656527905)"],
    )
    assert flat[0] == written[0]
    assert (flat[1], written[1]) == (2.0274818843740734, 2.0274818843740725)
    for k, (a, b) in enumerate(zip(flat, written, strict=True)):
        apart = abs(math.remainder(a - b, 2.0 * math.pi))
        assert apart <= _unroll_bound(k, 1.3357857662776085), (k, a, b)


def test_unrolling_keeps_a_phase_just_inside_minus_pi_that_does_not_step():
    # -3.141592653589793 is a little more than -pi: the export lists it as
    # it is, in every round, and unroll() moves no phase whose step is 0.
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        shift_phase(d.tone, -3.141592653589793)
        for _ in range(4):
            drive(d, square(16, 0.1))

    qs = _system("2.0")
    lowered = pulse.compile(k, quantum_system=qs, unroll_threshold=0).lower(qs.qudits[0])
    flat = _drives(lowered.export_to_controller(version=1))
    assert [phase for *_, phase in flat] == [-3.141592653589793] * 4
    assert _drives(unroll(lowered.export_to_controller(version=2))) == flat


# A generator: kept loops (two deep, 2 to 6 rounds) on two lines with the four
# tone changes, waits and syncs, on three clocks; asap; no branch or call, so
# one controller lists every drive and the module's text says every time.
_SHIFTS = (0.37, 0.1, 1.5707963267948966, -2.5, 0.001, 3.0)
_SETS = (0.21, -0.5, 0.0)
_DETUNINGS = (1.234567e6, 3.0e6, -7.5e5, 333333.3333333333)
_FREQUENCIES = (5.001e9, 4.9987e9)
_LENGTHS = (8, 16, 24, 40)


def _block(rng: random.Random, depth: int, budget: int) -> list[str]:
    out: list[str] = []
    for _ in range(rng.randint(1, budget)):
        r, line = rng.random(), rng.choice("de")
        if r < 0.38:
            out.append(f"drive({line}, gaussian({(n := rng.choice(_LENGTHS))}, 0.1, {n / 4}))")
        elif r < 0.46:
            out.append(f"wait({line}, {rng.choice(_LENGTHS)})")
        elif r < 0.50:
            out.append("sync(d, e)")
        elif r < 0.68:
            out.append(f"shift_phase({line}.tone, {rng.choice(_SHIFTS)!r})")
        elif r < 0.73:
            out.append(f"set_phase({line}.tone, {rng.choice(_SETS)!r})")
        elif r < 0.80:
            out.append(f"shift_frequency({line}.tone, {rng.choice(_DETUNINGS)!r})")
        elif r < 0.83:
            out.append(f"set_frequency({line}.tone, {rng.choice(_FREQUENCIES)!r})")
        elif depth < 2:
            body = _block(rng, depth + 1, 4)
            body.append(f"drive({line}, square(16, 0.1))")
            out.append(f"for _ in range({rng.randint(2, 6)}):")
            out.extend("    " + s for s in body)
        else:
            out.append(f"drive({line}, square(16, 0.1))")
    return out


def _generated(seed: int):
    rng = random.Random(seed)
    clock = rng.choice(("2.0", "2.4", "1.0"))
    body = _block(rng, 0, 7)
    if not any(s.startswith("for") for s in body):
        body += [
            "for _ in range(3):",
            "    shift_phase(d.tone, 0.37)",
            "    drive(d, square(16, 0.1))",
        ]
    body += ["drive(d, square(16, 0.1))", "drive(e, square(16, 0.1))"]
    source = "\n".join(
        ["def k(a, b):", "    d = get_drive_line(a)", "    e = get_drive_line(b)"]
        + ["    " + s for s in body]
    )
    scope: dict = {}
    exec(compile(source, f"<generated {seed}>", "exec"), vars(pulse).copy(), scope)  # noqa: S102
    qs = _system(clock)
    kept, flat = (
        pulse.compile(pulse.kernel(scope["k"]), quantum_system=qs, unroll_threshold=t).lower(
            *qs.qudits[:2]
        )
        for t in (0, 10**9)
    )
    return _Ring(clock), source, kept, flat


def _check(seed: int) -> int:
    ring, source, kept, flat = _generated(seed)
    listed = 0
    for lowered in (kept, flat):
        drives = _drives(lowered.export_to_controller(version=1))
        reference = _reference(lowered.mlir(), ring)
        if walks_split(lowered):
            # Each qudit's drives in the order they run: an export lists the
            # rounds of a loop whose lines repeat at different periods one
            # group of lines at a time (tests/test_split_loops.py).
            assert _by_qudit(drives) == _by_qudit(reference), (seed, source)
        else:
            assert drives == reference, (seed, source)
        assert all(-math.pi < phase <= math.pi for _, _, phase in drives), seed
        listed += len(drives)
    written = sorted(_drives(unroll(kept.export_to_controller(version=2))))
    exact = sorted(_drives(kept.export_to_controller(version=1)))
    assert [d[:2] for d in written] == [d[:2] for d in exact], seed
    # A frequency change in a kept loop can take effect in a later round than
    # the rounds the rolled export walks show; the rolled export then lists
    # such a loop as main does (not exactly): compare the others.
    if not re.search(r"for _ in range.*\n(    .*\n)*?\s+(shift|set)_frequency", source + "\n"):
        for a, b in zip(exact, written, strict=True):
            assert abs(math.remainder(a[2] - b[2], 2.0 * math.pi)) <= 1e-12, (seed, a, b)
    return listed


def test_generated_kept_loops_list_the_reference_phases():
    assert sum(_check(seed) for seed in range(40)) > 400


@pytest.mark.level2
def test_generated_kept_loops_list_the_reference_phases_for_a_thousand_kernels():
    assert sum(_check(seed) for seed in range(40, 1040)) > 10000


def _simulated(seed: int) -> int:
    # The simulator's walk of the drives (drive_frames) still adds phases
    # in double: it lists each drive at the export's phase up to its
    # rounding, modulo one turn.
    _, source, kept, flat = _generated(seed)
    listed = 0
    for lowered in (kept, flat):
        # The walk lists (drive, iterations, start, frequency, phase); a drive
        # is found by its start and frequency (two lines can share both).
        exported = [
            (e["start_cycles"], e["frequency_hz"], e["phase_rad"])
            for e in lowered.export_to_controller(version=1)["events"]
            if e["kind"] == "drive"
        ]
        simulated: dict = {}
        for f in lowered._concrete().drive_frames([])[0]:
            simulated.setdefault((f[2], f[3]), []).append(f[4])
        assert sorted((k, len(v)) for k, v in simulated.items()) == sorted(
            collections.Counter(e[:2] for e in exported).items()
        ), (seed, source)
        for start, frequency, phase in exported:
            apart = min(
                abs(math.remainder(phase - p, 2.0 * math.pi)) for p in simulated[(start, frequency)]
            )
            assert apart <= 1e-12, (seed, start, phase)
        listed += len(exported)
    return listed


def test_the_simulator_walk_lists_the_exported_phases_up_to_rounding():
    assert sum(_simulated(seed) for seed in range(40)) > 400


@pulse.kernel
def _shifts_in_either_order(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    shift_phase(d.tone, 0.37)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        shift_phase(d.tone, 0.1)
        shift_phase(d.tone, 0.2)
    else:
        shift_phase(d.tone, 0.2)
        shift_phase(d.tone, 0.1)
    drive(d, square(16, 0.1))


def test_arms_that_shift_alike_leave_the_phase_known():
    # In double, (0.37 + 0.1) + 0.2 and (0.37 + 0.2) + 0.1 differ in the
    # last bit; counted in turns the two arms leave the same phase, so the
    # drive after the branch has it.
    ring = _Ring("2.0")
    qs = _system("2.0")
    lowered = pulse.compile(_shifts_in_either_order, quantum_system=qs).lower(qs.qudits[0])
    want = ring.radians(0, ring.value(0.37) + ring.value(0.1) + ring.value(0.2))
    for version in (1, 2):
        events = lowered.export_to_controller(version=version)["events"]
        # The rolled export (version 2) names a drive "play".
        (drive,) = [e for e in events if e["kind"] in ("drive", "play")]
        phase = drive["tones"][0]["phase_rad"] if version == 2 else drive["phase_rad"]
        assert phase == want, version


@pytest.mark.parametrize("sign", [1, -1])
def test_quarter_turns_undone_one_by_one_come_back_to_zero(sign):
    # Two quarter turns in a row fold into the next drive; in double they
    # make a half turn exactly, but counted in 2**-128 turn a half turn is
    # one count off two quarter turns. Undone one quarter at a time, the
    # tone comes back to exactly 0, not +-2 pi * 2**-128.
    quarter = repr(sign * math.pi / 2)
    phases = _written(
        [
            f"shift_phase(d.tone, {quarter})",
            "drive(d, square(16, 0.1))",
            f"shift_phase(d.tone, {quarter})",
            "drive(d, square(16, 0.1))",
            f"shift_phase(d.tone, -({quarter}))",
            f"shift_phase(d.tone, -({quarter}))",
            "drive(d, square(16, 0.1))",
            f"shift_phase(d.tone, {quarter})",
            "drive(d, square(16, 0.1))",
        ]
    )
    quarter_turn = sign * math.pi / 2
    assert len(phases) == 4
    assert phases[0] == phases[3] == quarter_turn
    assert phases[2] == 0.0
