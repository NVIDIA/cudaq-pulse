# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lists of lines and tones in loops kept as one body compile as they
compile written out: the same schedule, or the same refusal, and never an
internal error.

Each shape here failed kept with an error of the library's own (the pass
pipeline's "consumed more than once", "packed: one loop value carried to
two different values", "argument 3 must be a tone"), or an assertion:

- a name that holds an old value of a line or a tone (read before an
  operation on the line moved it on) and that the body rebinds: it enters
  the loop with the line's value;
- a list place that holds an old value, which the body binds to another
  old value of the same line: no change, so not carried;
- a list subclass whose place the body binds to the line of another
  channel: the place is looked at as a list's is;
- a coupling line both arms of a measured if fetch, in a kept loop and
  used after the if: fetched again after it, as a drive line is;
- a place of a list in a list, or of a dict, that an arm of a measured if
  binds to the line or tone it holds: no change of the container.

Besides the shapes written here, programs are generated from fixed seeds:
lists (and a subclass of list) of lines and tones, their places rebound
in kept loops, nested loops, measured ifs in loop bodies, and a line
fetched in both arms of one. Each compiles kept, at the default threshold
and written out, to the same schedule or to a refusal.
"""

from __future__ import annotations

import random
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_phase,
    square,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
# Two qudits with a coupling line between them.
QS = pulse.quantum_system(
    name="kept_lists",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING)
        for i in range(2)
    },
    couplings=[
        Coupling(
            (0, 1),
            4.0e6,
            control=ExchangeControl(
                unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9e6, 4e6, 9e6)
            ),
        )
    ],
)


class Lines(list):
    """A list subclass, as a user may hold lines in."""


class Rev(list):
    """A list subclass that iterates its places in reverse."""

    def __iter__(self):
        return reversed(list(list.__iter__(self)))


class Ring(list):
    """A list subclass whose places are read and bound by an index taken
    modulo its length, and which takes no slice."""

    def __getitem__(self, i):
        return list.__getitem__(self, i % len(self))

    def __setitem__(self, i, v):
        list.__setitem__(self, i % len(self), v)


# Two pulses of different amplitudes per call: written out, the pulse that
# ends one round and the one that starts the next do not fuse into one.
@pulse.kernel
def _two(d):
    drive(d, square(16, 0.1))
    drive(d, square(8, 0.2))


@pulse.kernel
def _twt(d, t):
    drive(d, square(16, 0.3), tone=t)
    drive(d, square(8, 0.4), tone=t)


@pulse.kernel
def _read(r):
    readout(r, square(24, 0.05))
    readout(r, square(16, 0.07))


_READ = "readout(r, square(24, 0.05))"

SHAPES = {
    # A name on an old value of a tone, rebound by the body.
    "old_tone_rebound": """
def k(q, o):
    d = get_drive_line(q)
    t = d.tone
    _two(d)
    for _ in range(3):
        t = d.tone
        shift_phase(t, 0.3)
""",
    "old_tone_read_then_rebound": """
def k(q, o):
    d = get_drive_line(q)
    t = d.tone
    _two(d)
    for _ in range(2):
        t = set_phase(t, 0.1)
    _two(d)
""",
    "old_tone_left_in_a_loop_that_drives": """
def k(q, o):
    d = get_drive_line(q)
    t = d.tone
    _two(d)
    for _ in range(3):
        _two(d)
        t = d.tone
""",
    "old_tone_left_in_a_loop_that_fetches": """
def k(q, o):
    d = get_drive_line(q)
    t = d.tone
    _two(d)
    for _ in range(2):
        e = get_drive_line(o)
        _two(d)
""",
    "old_tone_with_an_inner_loop_and_a_readout": """
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    ms = [d, d]
    t = d.tone
    _two(d)
    for _ in range(3):
        t = ms[1].tone
        for _ in range(2):
            _twt(d, d.tone)
        _read(r)
""",
    # A list place on an old value, bound to another old value of its line.
    "old_line_place_to_old_line_place": """
def k(q, o):
    d = get_drive_line(q)
    ls = [d, d]
    _two(ls[0])
    for _ in range(2):
        ls[0] = ls[1]
    drive(get_drive_line(q), square(16, 0.45))
""",
    "old_tone_place_to_old_tone_place": """
def k(q, o):
    d = get_drive_line(q)
    us = [d.tone, d.tone]
    _twt(d, d.tone)
    for _ in range(3):
        us[1] = us[0]
    drive(get_drive_line(q), square(16, 0.45))
""",
    "tone_list_copied_in_an_inner_loop": """
def k(q, o):
    d = get_drive_line(q)
    us = [d.tone, d.tone]
    ts = [us[0], us[1]]
    for _ in range(2):
        shift_phase(d.tone, 0.3)
        for _ in range(2):
            ts[1] = us[1]
    _two(d)
""",
    # A list subclass's place bound to another channel's line or tone.
    "subclass_place_to_another_line": """
def k(q, o):
    d = get_drive_line(q)
    ls = Lines([d, d])
    d = get_drive_line(o)
    for _ in range(2):
        ls[0] = d
    _two(ls[0])
""",
    "subclass_place_to_another_tone": """
def k(q, o):
    d = get_drive_line(q)
    ts = Lines([d.tone, d.tone])
    us = Lines([ts[0], ts[1]])
    t = d.tones[(1, 2)]
    for _ in range(3):
        us[0] = t
    _twt(d, us[0])
""",
    # A list subclass that iterates in reverse: its places are its own
    # in the kept loop, not the ones its iteration gives.
    "reversed_subclass_place_to_another_line": """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = Rev([d, e])
    for _ in range(3):
        _two(ls[0])
        ls[0] = ls[1]
    _two(ls[0])
    _two(ls[1])
""",
    "reversed_subclass_place_to_another_tone": """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ts = Rev([d.tone, e.tone])
    for _ in range(3):
        shift_phase(ts[0], 0.3)
        _twt(d, ts[0])
        ts[0] = ts[1]
    _twt(e, ts[0])
""",
    "reversed_subclass_place_rebound_on_its_tone": """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ts = Rev([d.tone, e.tone])
    for _ in range(3):
        ts[0] = shift_phase(ts[0], 0.3)
        _twt(d, ts[0])
    _twt(d, ts[0])
    _twt(e, ts[1])
""",
    "reversed_subclass_places_rebound_on_two_tones": """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ts = Rev([d.tone, e.tone, d.tones[(1, 2)]])
    for _ in range(3):
        ts[0] = shift_phase(ts[0], 0.3)
        ts[2] = shift_phase(ts[2], 0.1)
        _twt(d, ts[0])
    _twt(d, ts[0])
    _twt(e, ts[1])
    _twt(d, ts[2])
""",
    # A list subclass that takes no slice, put back after a trace.
    "subclass_without_slices_put_back": """
def k(q, o):
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = Ring([d, e])
    for _ in range(3):
        _two(ls[2])
        ls[2] = ls[3]
    _two(ls[0])
""",
    # A coupling line both arms of a measured if fetch, in a kept loop.
    "coupling_line_fetched_in_both_arms_in_a_loop": f"""
def k(q, o):
    r = get_readout_line(q)
    for _ in range(3):
        if {_READ}:
            c = get_coupling_line(q, o)
            _two(c)
        else:
            c = get_coupling_line(q, o)
        drive(c, square(16, 0.25))
    _two(get_coupling_line(o, q))
""",
    # An arm binds a place of a list in a list, or of a dict, to the line or
    # tone it holds, after an operation gave that line another value.
    "nested_place_bound_to_its_line_in_an_arm": f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    dd = {{"a": d, "b": d}}
    for _ in range(2):
        nn = [[d, dd["b"]], [d, dd["a"]]]
        _two(d)
    for _ in range(3):
        if {_READ}:
            nn[0][1] = dd["a"]
    _two(nn[0][1])
""",
    "dict_places_bound_to_their_line_and_tone_in_an_arm": f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    dd = {{"a": d, "b": e}}
    tt = {{"a": d.tone, "b": e.tone}}
    for _ in range(3):
        if {_READ}:
            _two(d)
            dd["a"] = d
            tt["a"] = shift_phase(d.tone, 0.3)
        else:
            dd["b"] = e
    _twt(dd["a"], tt["a"])
    _twt(dd["b"], tt["b"])
""",
}

_NAMESPACE = {
    "Lines": Lines,
    "Rev": Rev,
    "Ring": Ring,
    "_two": _two,
    "_twt": _twt,
    "_read": _read,
    "drive": drive,
    "get_coupling_line": get_coupling_line,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "readout": readout,
    "set_phase": set_phase,
    "shift_phase": shift_phase,
    "square": square,
}

# Kept, the default threshold, written out.
THRESHOLDS = (0, None, 10**6)


def events(source: str, threshold: int | None, policy: str = "asap") -> list | str:
    """The program's pulses in time order (with their phases and
    frequencies where it exports), or the text of its refusal. Any error
    but the library's refusal of the program fails the test."""
    namespace = dict(_NAMESPACE)
    exec(compile(source, "k", "exec"), namespace)
    fn = namespace["k"]
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    try:
        lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits)
    except pulse.PulseError as e:
        assert not isinstance(e, pulse.InternalError), e
        return str(e).splitlines()[0]
    if "get_coupling_line" in source:
        # A program that holds a coupling line is not exported.
        return sorted((e.start_cycles, e.line, e.kind, e.duration_cycles) for e in lowered.schedule)
    return sorted(
        (
            (
                e["start_cycles"],
                e["line"],
                e["kind"],
                e["duration_cycles"],
                e.get("phase_rad"),
                e.get("frequency_hz"),
            )
            for e in lowered.export_to_controller()["events"]
            # Pulses and readouts; a change of a tone is in the phase and
            # frequency of the pulses after it.
            if e["duration_cycles"]
        ),
        key=repr,
    )


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_lists_in_kept_loops_compile_as_written_out(name, policy):
    kept, default, written = (events(SHAPES[name], t, policy) for t in THRESHOLDS)
    assert not isinstance(written, str), written
    assert kept == default == written


# The generated programs: their source, from the seed of each.
_LINE_FETCHES = ("get_drive_line(q)", "get_drive_line(o)", "get_coupling_line(q, o)")
_TONES_OF = (".tone", ".tones[(1, 2)]")


def program(rng: random.Random) -> str:
    """The source of one kernel ``k(q, o)``: drive and coupling lines,
    lists (some of them ``Lines``) of lines and of tones, their places
    rebound, tones changed, in nested loops and the arms of measured ifs,
    before, in and after a loop."""
    lines = {"d"}
    tones: set[str] = set()
    lists: set[str] = set()
    tone_lists: set[str] = set()
    subclass = rng.random() < 0.3

    def listed(items: str) -> str:
        return f"Lines([{items}])" if subclass and rng.random() < 0.6 else f"[{items}]"

    def a_line() -> str:
        return rng.choice([*sorted(lines), *(f"{n}[{rng.randrange(2)}]" for n in sorted(lists))])

    def a_tone() -> str:
        return rng.choice(
            [
                *sorted(tones),
                *(f"{n}[{rng.randrange(2)}]" for n in sorted(tone_lists)),
                f"{rng.choice(sorted(lines))}.tone",
            ]
        )

    def statement(ind: str, depth: int, in_if: bool) -> list[str]:
        k = rng.random()
        if k < 0.08:
            n = rng.choice("dec")
            lines.add(n)
            return [f"{ind}{n} = {rng.choice(_LINE_FETCHES)}"]
        if k < 0.13:
            n, v = rng.choice("dec"), a_line()
            lines.add(n)
            return [f"{ind}{n} = {v}"]
        if k < 0.20:
            n, v = rng.choice(("ls", "ms")), listed(f"{a_line()}, {a_line()}")
            lists.add(n)
            return [f"{ind}{n} = {v}"]
        if k < 0.30 and lists:
            return [f"{ind}{rng.choice(sorted(lists))}[{rng.randrange(2)}] = {a_line()}"]
        if k < 0.34 and lists:
            n = rng.choice(sorted(lists))
            return [f"{ind}{n}[0], {n}[1] = {n}[1], {n}[0]"]
        if k < 0.40:
            n, v = rng.choice(("ts", "us")), listed(f"{a_tone()}, {a_tone()}")
            tone_lists.add(n)
            return [f"{ind}{n} = {v}"]
        if k < 0.47 and tone_lists:
            return [f"{ind}{rng.choice(sorted(tone_lists))}[{rng.randrange(2)}] = {a_tone()}"]
        if k < 0.52:
            n = rng.choice("tu")
            v = a_tone() if rng.random() < 0.6 else f"{a_line()}{rng.choice(_TONES_OF)}"
            tones.add(n)
            return [f"{ind}{n} = {v}"]
        if k < 0.58:
            t, op = a_tone(), rng.choice(("shift_phase(", "set_phase("))
            if t.isidentifier() and rng.random() < 0.4:
                return [f"{ind}{t} = {op}{t}, 0.3)"]
            return [f"{ind}{op}{t}, 0.3)"]
        if k < 0.64:
            return [f"{ind}_two({a_line()})"]
        if k < 0.68:
            return [f"{ind}_twt({a_line()}, {a_tone()})"]
        if k < 0.72 and not in_if:
            # One line fetched in both arms of a measured if.
            n, fetch = rng.choice("dec"), rng.choice(_LINE_FETCHES)
            lines.add(n)
            arm = f"{ind}    {n} = {fetch}"
            return [f"{ind}if {_READ}:", arm, f"{ind}else:", arm]
        if k < 0.80 and not in_if and depth < 3:
            out = [f"{ind}if {_READ}:"]
            for _ in range(rng.randint(1, 2)):
                out += statement(ind + "    ", depth, True)
            if rng.random() < 0.5:
                out.append(f"{ind}else:")
                for _ in range(rng.randint(1, 2)):
                    out += statement(ind + "    ", depth, True)
            return out
        if k < 0.90 and depth < 3:
            out = [f"{ind}for _ in range({rng.choice((2, 3))}):"]
            for _ in range(rng.randint(1, 4)):
                out += statement(ind + "    ", depth + 1, in_if)
            return out
        if k < 0.93:
            return [f"{ind}_read(r)"]
        return [f"{ind}_two({a_line()})"]

    out = ["def k(q, o):", "    r = get_readout_line(q)", "    d = get_drive_line(q)"]
    for _ in range(rng.randint(0, 3)):
        out += statement("    ", 0, False)
    out.append(f"    for _ in range({rng.choice((2, 3))}):")
    for _ in range(rng.randint(1, 5)):
        out += statement("        ", 1, False)
    for _ in range(rng.randint(0, 3)):
        out += statement("    ", 0, False)
    for n in sorted(lines | lists):
        if rng.random() < 0.5:
            out.append(f"    _two({n if n in lines else n + '[0]'})")
    for n in sorted(tones | tone_lists):
        if rng.random() < 0.5:
            out.append(f"    shift_phase({n if n in tones else n + '[1]'}, 0.2)")
    out.append("    drive(get_drive_line(q), square(16, 0.45))")
    return "\n".join(out) + "\n"


# Programs generated, from seeds 0 on.
GENERATED = 6_000


def test_generated_programs_hold_what_they_are_made_to():
    source = "".join(program(random.Random(seed)) for seed in range(200))
    for text in ("Lines([", "ts = [", "ls[0], ls[1] = ls[1], ls[0]", "get_coupling_line(q, o)"):
        assert text in source
    assert re.search(r"\n        if readout\(r, square\(24, 0.05\)\):\n", source)
    assert re.search(r"\n            for _ in range", source)


@pytest.mark.level2
def test_generated_programs_compile_kept_as_written_out():
    differ = []
    refused = compiled = 0
    for seed in range(GENERATED):
        source = program(random.Random(seed))
        kept, default, written = (events(source, t) for t in THRESHOLDS)
        if isinstance(written, str):
            refused += 1
            # Written out refused: kept, it is refused too.
            if not (isinstance(kept, str) and isinstance(default, str)):
                differ.append(seed)
            continue
        compiled += 1
        # Kept, a program may be refused where it compiles written out (a
        # loop whose rounds differ, past the rounds written out); where it
        # compiles, it compiles to the same.
        if any(not isinstance(one, str) and one != written for one in (kept, default)):
            differ.append(seed)
    assert not differ, f"{len(differ)} of {GENERATED} differ kept and written out: {differ[:20]}"
    assert compiled > GENERATED // 2 and refused
