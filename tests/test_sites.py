# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites in program order (cudaq_pulse._sites): where each qudit that can be
moved sits while a kernel is traced, and the rules a move is held to.

No move statement exists yet. A test statement stands in for it: ``move``
below, which the tracer is taught here to run as the statement will run, by
calling ``_sites.moved(tracer, line, qudits, to, duration)`` and taking the
move's time as a wait on a stand-in line. ``where()`` records where the
qudits are at that point (``_sites.now``). The quantum system's sites are
given through ``_sites.system_sites``, the one place that reads them.
"""

from __future__ import annotations

import linecache
import math
import random
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import _sites
from cudaq_pulse.controller import ControllerLimitError, DriveLine
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.quantum_systems import PhysicalQudit

# Eight qudits that can be moved (0..7, starting at sites 0..7); 16 sites
# at y = 0 and 16 at y = 40 um; qudit 8's drive line stands in for the move
# line, qudit 9 is a spare.
POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(8)}
QS = pulse.quantum_system(
    name="sited",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(10)
    },
    clock_ghz=1.0,
)
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(10)],
    readout_lines=list(range(10)),
)


class StandInMoveLine:
    """A move line's rules as plain data: 1 us per um of the longest path,
    and qudits moved together keep their order along x and along y."""

    name = "mover"

    def __init__(self, ns_per_um: float = 1000.0, keeps_order: bool = True) -> None:
        self.ns_per_um = ns_per_um
        self.keeps_order = keeps_order
        self.asked: list[tuple[dict[int, int], dict[int, int]]] = []

    def shortest_ns(self, positions, at, moving):
        self.asked.append((dict(at), dict(moving)))
        if self.keeps_order:
            qs = sorted(moving)
            for i, a in enumerate(qs):
                for b in qs[i + 1 :]:
                    for axis, word in ((0, "x"), (1, "y")):
                        before = positions[at[a]][axis] - positions[at[b]][axis]
                        after = positions[moving[a]][axis] - positions[moving[b]][axis]
                        if before * after < 0 or (before != 0) != (after != 0):
                            raise ControllerLimitError(
                                [f"mover: qudits {a} and {b} would cross or merge along {word}"]
                            )
        longest = max(math.dist(positions[at[q]], positions[s]) for q, s in moving.items())
        return self.ns_per_um * longest


LINE = StandInMoveLine()
READ_OFF = _sites.system_sites
SIXTEEN = np.int64(16)
NAN = math.nan
INF = math.inf
ALL = [QS.qudits[i] for i in range(8)]
MOVED: list[tuple[int, ...]] = []
MOVES: list[tuple[tuple[int, ...], float]] = []
SEEN: list[tuple[dict[int, int], ...]] = []
PATH_STATES: list[int] = []


def move(line, *qudits, to, duration=None):
    """The test statement (see the module docstring); never runs on the host."""
    raise AssertionError("move() runs only in a kernel")


def where():
    """Records where the qudits are at this point of the trace."""
    raise AssertionError("where() runs only in a kernel")


def path_states():
    """Records how many path states the trace follows at this point."""
    raise AssertionError("path_states() runs only in a kernel")


@pytest.fixture(autouse=True)
def statements(monkeypatch):
    monkeypatch.setattr(_sites, "system_sites", lambda system: (POSITIONS, START))
    plain = _emitter.PulseIREmitter._dispatch_call

    def dispatch(self, callable_val, call_args, kwargs):
        if callable_val is move:
            line, *qudits = call_args
            given = dict(kwargs or {})
            line_used = given.get("rules", LINE)
            indices, from_sites, ns = _sites.moved(
                self, line_used, qudits, given["to"], given.get("duration")
            )
            MOVED.append(indices)
            MOVES.append((from_sites, ns))
            self._push_pulse_results("wait", [line, round(ns * self.b.clock_ghz)])
            return
        if callable_val is where:
            SEEN.append(_sites.now(self))
            self.stack.append(None)
            return
        if callable_val is path_states:
            PATH_STATES.append(len(_sites.sites(self).paths(self)))
            self.stack.append(None)
            return
        plain(self, callable_val, call_args, kwargs)

    monkeypatch.setattr(_emitter.PulseIREmitter, "_dispatch_call", dispatch)
    LINE.__init__()
    MOVED.clear()
    MOVES.clear()
    SEEN.clear()
    PATH_STATES.clear()


def lowered(kernel, **options):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=BOX, **options).lower(
        q[0], q[1], q[2], q[3], q[8]
    )


def ops(low, kind):
    return low.mlir().count(kind)


def refused(kernel, error=pulse.CompilationError, **options):
    with pytest.raises(error) as caught:
        lowered(kernel, **options)
    notes = "".join(getattr(caught.value, "__notes__", ()))
    return str(caught.value), notes


def at(*pairs):
    found = dict(START)
    found.update(pairs)
    return found


# ── A move ─────────────────────────────────────────────────────────────────


@pulse.kernel
def there_and_back(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    move(mover, a, b, to=(16, 17))
    where()
    move(mover, a, b, to=(0, 1), duration=50_000)
    where()


@pytest.mark.level0
def test_a_move_puts_qudits_where_it_says_and_takes_the_lines_shortest_duration():
    low = lowered(there_and_back)
    assert SEEN == [(at((0, 16), (1, 17)),), (at(),)]
    # 40 um at 1 us per um, then the given 50 us.
    assert MOVES == [((0, 1), 40_000.0), ((16, 17), 50_000.0)]
    assert low.duration == 90 * pulse.us
    assert LINE.asked[0] == (at(), {0: 16, 1: 17})


@pulse.kernel
def onto_another(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    move(mover, a, to=(1,))


@pulse.kernel
def swap_in_one_move(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, b, to=(1, 0), duration=10_000)


def test_a_site_holds_one_qudit():
    message, notes = refused(onto_another)
    assert "qudit 0 to site 1, where qudit 1 sits" in message
    assert "move(mover, a, to=(1,))" in notes
    # Qudits that leave in the same move free their sites (the line's own
    # rule then refuses the crossing).
    message, _ = refused(swap_in_one_move, ControllerLimitError)
    assert "would cross or merge along x" in message


@pulse.kernel
def too_fast(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(16,), duration=39_999)


@pulse.kernel
def fast_enough(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(16,), duration=40_000)


@pytest.mark.level0
def test_a_move_shorter_than_its_line_allows_is_a_controller_limit():
    message, notes = refused(too_fast, ControllerLimitError)
    assert "lasts 39999 ns and the line needs at least 40000 ns" in message
    assert "duration=39_999" in notes
    assert lowered(fast_enough).duration == 40 * pulse.us


@pulse.kernel
def to_a_float(a, b, c, d, mover_q, s: float):
    move(get_drive_line(mover_q), a, to=(s,))


@pulse.kernel
def twice_in_one(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, a, to=(16, 17))


@pulse.kernel
def too_few_sites(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, b, to=(16,))


@pulse.kernel
def off_the_system(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(32,))


@pulse.kernel
def no_site(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), mover_q, to=(16,))


def test_what_a_move_statement_refuses():
    q = QS.qudits
    # A float in to= is a number the trace knows (the kernel is compiled for
    # each value), but no site's index.
    with pytest.raises(pulse.CompilationError, match="is the index of a site"):
        pulse.compile(to_a_float, quantum_system=QS, control_system=BOX).lower(
            q[0], q[1], q[2], q[3], q[8], 16.0
        )
    assert "lists qudit 0 twice" in refused(twice_in_one)[0]
    assert "takes 2 sites in to=, got 1" in refused(too_few_sites)[0]
    assert "site 32, which the quantum system does not have" in refused(off_the_system)[0]
    assert "qudit 8 has no site" in refused(no_site)[0]


# ── Kept loops ─────────────────────────────────────────────────────────────


@pulse.kernel
def kept_cycle(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    line = get_drive_line(a)
    for _ in range(1000):
        drive(line, square(100, 0.1))
        sync(line, mover)
        move(mover, a, b, to=(16, 17))
        move(mover, a, b, to=(0, 1))
        sync(mover, line)
    where()


@pulse.kernel
def one_way(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for i in range(3):
        move(mover, a, to=(16 + i,))
    where()


@pulse.kernel
def one_way_written_out(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    move(mover, a, to=(16,))
    move(mover, a, to=(17,))
    move(mover, a, to=(18,))
    where()


@pulse.kernel
def ends_elsewhere(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(3):
        move(mover, a, to=(16,), duration=50_000)
        move(mover, a, to=(17,), duration=50_000)
    where()


@pulse.kernel
def ends_elsewhere_written_out(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    move(mover, a, to=(16,), duration=50_000)
    move(mover, a, to=(17,), duration=50_000)
    move(mover, a, to=(16,), duration=50_000)
    move(mover, a, to=(17,), duration=50_000)
    move(mover, a, to=(16,), duration=50_000)
    move(mover, a, to=(17,), duration=50_000)
    where()


@pytest.mark.level0
def test_a_kept_loop_stays_kept_only_when_its_rounds_end_where_they_begin():
    low = lowered(kept_cycle)
    assert ops(low, "scf.for") == 1
    assert SEEN == [(at(),)]
    assert MOVES == [((0, 1), 40_000.0), ((16, 17), 40_000.0)]
    for kept, out in ((one_way, one_way_written_out), (ends_elsewhere, ends_elsewhere_written_out)):
        MOVES.clear()
        SEEN.clear()
        rolled = lowered(kept)
        rounds = (list(MOVES), list(SEEN))
        MOVES.clear()
        SEEN.clear()
        written = lowered(out)
        assert ops(rolled, "scf.for") == 0
        assert (list(MOVES), list(SEEN)) == rounds
        rolled_text = rolled.mlir().replace(kept.__name__, "k")
        assert rolled_text == written.mlir().replace(out.__name__, "k")
        assert rolled.duration == written.duration


def moves_and_back(mover, a):
    move(mover, a, to=(16,))
    move(mover, a, to=(0,))


@pulse.kernel
def helper_in_a_loop(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(100):
        moves_and_back(mover, a)
        for _ in range(10):
            move(mover, b, to=(17,))
            move(mover, b, to=(1,))


def leaves(mover, a):
    move(mover, a, to=(16,))


@pulse.kernel
def helper_that_leaves(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(2):
        leaves(mover, a)
        move(mover, b, to=(17,))
        for _ in range(4):
            move(mover, c, to=(18,))
    where()


def test_kept_loops_and_the_kernels_they_call():
    assert ops(lowered(helper_in_a_loop), "scf.for") == 2
    low = lowered(helper_that_leaves)
    # The outer loop ends elsewhere and is written out; its inner loop ends
    # where it began from its second round on, but not its first.
    assert ops(low, "scf.for") == 0
    assert SEEN == [(at((0, 16), (1, 17), (2, 18)),)]


# ── Measured ifs: sites per path ───────────────────────────────────────────


@pulse.kernel
def refill_then_clash(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    where()
    move(mover, b, to=(16,))


@pulse.kernel
def refill_then_elsewhere(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        drive(get_drive_line(b), square(40, 0.1))
    where()
    move(mover, b, to=(17,))
    where()


@pytest.mark.level0
def test_after_a_measured_if_each_rule_is_checked_on_every_path():
    message, notes = refused(refill_then_clash)
    assert "qudit 1 to site 16, where qudit 0 sits on path 2 of 2" in message
    assert "move(mover, b, to=(16,))" in notes
    assert SEEN == [(at(), at((0, 16)))]
    SEEN.clear()
    lowered(refill_then_elsewhere)
    assert SEEN == [(at(), at((0, 16))), (at((1, 17)), at((0, 16), (1, 17)))]
    # The line is asked once per path; the sites a qudit leaves are one
    # site when every path agrees.
    assert MOVES[-1] == ((1,), 40_000.0)


@pulse.kernel
def from_where_it_depends(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(17,))
        move(mover, b, to=(18,))
    where()
    move(mover, a, to=(20,))
    where()


@pulse.kernel
def both_arms_alike(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(17,))
        move(mover, a, to=(16,))
    where()


def test_paths_that_differ_and_paths_that_meet():
    lowered(from_where_it_depends)
    assert SEEN == [
        (at((0, 16)), at((0, 17), (1, 18))),
        (at((0, 20)), at((0, 20), (1, 18))),
    ]
    # From site 16 the move is 24 um, from site 17 18 um: it takes the longer.
    assert MOVES[-1] == ((_sites.ANY_SITE,), 24_000.0)
    SEEN.clear()
    lowered(both_arms_alike)
    # The arms meet at the return: CPython gives the then arm its own copy
    # of the code after the if, which runs where that arm ends.
    assert SEEN[-1] == (at((0, 16)),)


@pulse.kernel
def refill_each_round(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
    where()


@pulse.kernel
def there_and_back_on_one_path(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


def test_a_kept_loop_around_a_measured_if():
    # A round may leave the qudit moved: the first round is written out,
    # and the rounds after it begin on the sites it ends on.
    low = lowered(refill_each_round)
    assert ops(low, "scf.for") == 1
    assert SEEN == [(at(), at((0, 16)))]
    SEEN.clear()
    assert ops(lowered(refill_each_round, unroll_threshold=100), "scf.for") == 0
    assert SEEN == [(at(), at((0, 16)))]
    SEEN.clear()
    assert ops(lowered(there_and_back_on_one_path), "scf.for") == 1
    assert SEEN == [(at(),)]


@pulse.kernel
def many_paths(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for k in range(7):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, ALL[k], to=(16 + k,))
        sync(mover, r)


def test_the_count_of_path_states_is_bounded():
    message, _ = refused(many_paths)
    assert f"more than {_sites.MOST_PATHS} paths" in message


# ── The prototype's cases that are order rules ─────────────────────────────


@pulse.kernel
def cross_over(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, b, to=(17, 16))


def test_the_lines_rules_are_the_lines():
    message, _ = refused(cross_over, ControllerLimitError)
    assert "qudits 0 and 1 would cross or merge along x" in message
    assert LINE.asked == [(at(), {0: 17, 1: 16})]


# ── Generated programs against a replay of every path ──────────────────────

NAMES = ("a", "b", "c", "d")
TARGETS = (0, 1, 2, 3, 4, 16, 17, 18)


def _program(rng, depth=0):
    body = []
    for _ in range(rng.randint(1, 3)):
        kind = rng.random()
        if kind < 0.55 or depth >= 2:
            body.append(("move", rng.randrange(4), rng.choice(TARGETS)))
        elif kind < 0.8:
            then = _program(rng, depth + 1)
            body.append(("if", then, _program(rng, depth + 1) if rng.random() < 0.5 else []))
        else:
            body.append(("for", rng.randint(1, 3), _program(rng, depth + 1)))
    return body


def _source(body, indent):
    pad = "    " * indent
    lines = []
    for item in body:
        if item[0] == "move":
            lines.append(f"{pad}move(mover, {NAMES[item[1]]}, to=({item[2]},))")
        elif item[0] == "if":
            lines.append(f"{pad}m = readout(r, square(200, 0.05))")
            lines.append(f"{pad}sync(r, mover)")
            lines.append(f"{pad}if m:")
            lines.extend(_source(item[1], indent + 1))
            if item[2]:
                lines.append(f"{pad}else:")
                lines.extend(_source(item[2], indent + 1))
            lines.append(f"{pad}sync(mover, r)")
        else:
            lines.append(f"{pad}for _ in range({item[1]}):")
            lines.extend(_source(item[2], indent + 1))
    return lines


class _ClashError(Exception):
    pass


def _replay(body, states):
    """Every path state after *body*, each statement run on each state."""
    for item in body:
        if item[0] == "move":
            q, s = item[1], item[2]
            after = set()
            for state in states:
                if any(state[o] == s for o in range(8) if o != q):
                    raise _ClashError
                after.add(state[:q] + (s,) + state[q + 1 :])
            states = after
        elif item[0] == "if":
            states = _replay(item[1], states) | _replay(item[2], states)
        else:
            for _ in range(item[1]):
                states = _replay(item[2], states)
    return states


@pytest.mark.parametrize(
    "seed",
    # 235 and 946: an else arm that moves after a then arm that moves nothing away.
    [*range(40), 235, 946]
    + [pytest.param(s, marks=pytest.mark.level2) for s in range(40, 1000) if s not in (235, 946)],
)
def test_generated_programs_against_a_replay_of_every_path(seed):
    rng = random.Random(seed)
    body = _program(rng)
    source = "\n".join(
        [
            "def generated(a, b, c, d, mover_q):",
            "    mover = get_drive_line(mover_q)",
            "    r = get_readout_line(a)",
            *_source(body, 1),
            "    where()",
        ]
    )
    name = f"<generated sites program {seed}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    namespace = dict(globals())
    exec(compile(source, name, "exec"), namespace)
    kernel = pulse.kernel(namespace["generated"])
    try:
        expected = _replay(body, {tuple(range(8))})
    except _ClashError:
        with pytest.raises(pulse.CompilationError, match="a site holds one qudit"):
            lowered(kernel)
        return
    lowered(kernel)
    seen = [tuple(state[q] for q in range(8)) for state in SEEN[-1]]
    assert sorted(seen) == sorted(expected), source


# ── Generated programs, second form: tail ifs, elif, helpers; results tested again ──
#
# Form "loops": moves, kept and written-out loops, measured ifs with or
# without else, elif, ifs at the end of a body (no statement after them, so
# CPython copies the return into both arms), helpers inlined from two places.
# Form "again": no loops; ifs on a result an earlier if tested, checked
# against a replay that follows each path's outcomes, with the sites, the
# from-sites and the duration of every move, and the sites after every
# statement.


def _program_two(rng, form, depth=0, results=None):
    body = []
    for _ in range(rng.randint(1, 3)):
        kind = rng.random()
        if kind < 0.45 or depth >= 2:
            body.append(("move", rng.randrange(4), rng.choice(TARGETS)))
            continue
        sub = lambda: _program_two(rng, form, depth + 1)  # noqa: E731
        if form == "again" and results and depth == 0 and kind < 0.65:
            else_arm = sub() if rng.random() < 0.5 else []
            body.append(("again", rng.choice(results), sub(), else_arm))
        elif kind < 0.7:
            k = rng.randrange(10**6)
            if depth == 0 and results is not None:
                results.append(k)
            else_arm = sub() if rng.random() < 0.5 else []
            body.append(("if", k, sub(), else_arm, rng.random() < 0.3))
        elif kind < 0.8:
            body.append(("elif", rng.randrange(10**6), rng.randrange(10**6), sub(), sub(), sub()))
        elif form == "loops" and kind < 0.9:
            body.append(("for", rng.randint(1, 3), sub()))
        elif form == "loops":
            body.append(("call", sub()))
        else:
            body.append(("move", rng.randrange(4), rng.choice(TARGETS)))
    return body


def _source_two(body, indent, helpers, check):
    pad = "    " * indent
    lines = []

    def arm(items):
        return _source_two(items, indent + 1, helpers, False) or [pad + "    pass"]

    for item in body:
        kind = item[0]
        if kind == "move":
            lines.append(f"{pad}move(mover, {NAMES[item[1]]}, to=({item[2]},))")
        elif kind in ("if", "again"):
            if kind == "if":
                lines.append(f"{pad}m{item[1]} = readout(r, square(200, 0.05))")
                lines.append(f"{pad}sync(r, mover)")
            lines.append(f"{pad}if m{item[1]}:")
            lines.extend(arm(item[2]))
            if item[3]:
                lines.append(f"{pad}else:")
                lines.extend(arm(item[3]))
            if kind == "again" or not item[4]:
                lines.append(f"{pad}sync(mover, r)")
        elif kind == "elif":
            lines.append(f"{pad}m{item[1]} = readout(r, square(200, 0.05))")
            lines.append(f"{pad}m{item[2]} = readout(r, square(200, 0.05))")
            lines.append(f"{pad}sync(r, mover)")
            lines.append(f"{pad}if m{item[1]}:")
            lines.extend(arm(item[3]))
            lines.append(f"{pad}elif m{item[2]}:")
            lines.extend(arm(item[4]))
            lines.append(f"{pad}else:")
            lines.extend(arm(item[5]))
            lines.append(f"{pad}sync(mover, r)")
        elif kind == "for":
            lines.append(f"{pad}for _ in range({item[1]}):")
            lines.extend(arm(item[2]))
        else:
            inner = _source_two(item[1], 1, helpers, False) or ["    pass"]
            name = f"helper_{len(helpers)}"
            helpers.extend([f"def {name}(mover, r, a, b, c, d):", *inner])
            lines.append(f"{pad}{name}(mover, r, a, b, c, d)")
            lines.append(f"{pad}{name}(mover, r, a, b, c, d)")
        if check:
            lines.append(f"{pad}where()")
    return lines


def _replay_two(body, states, moves, seen, check, track):
    """Every path state after *body*: (sites, outcomes) with the outcome of
    each result tested; the from-sites and duration of each move, in the
    order the trace meets them; the sites after each statement."""

    def arm(items, kept):
        return _replay_two(items, kept, moves, seen, False, track)

    def known(group, k, outcome):
        if not track:
            # A loop's rounds and a helper's calls measure their results again.
            return group
        return {(s, o | {(k, outcome)}) for s, o in group if (k, not outcome) not in o}

    for item in body:
        kind = item[0]
        if kind == "move":
            q, target = item[1], item[2]
            after = set()
            leaves = set()
            longest = 0.0
            for sites, outcomes in states:
                if any(sites[o] == target for o in range(8) if o != q):
                    raise _ClashError
                leaves.add(sites[q])
                longest = max(longest, 1000.0 * math.dist(POSITIONS[sites[q]], POSITIONS[target]))
                after.add((sites[:q] + (target,) + sites[q + 1 :], outcomes))
            moves.append(((next(iter(leaves)) if len(leaves) == 1 else _sites.ANY_SITE,), longest))
            states = after
        elif kind in ("if", "again"):
            k = item[1]
            states = arm(item[2], known(states, k, True)) | arm(item[3], known(states, k, False))
        elif kind == "elif":
            _, k1, k2, first, second, last = item
            states = (
                arm(first, known(states, k1, True))
                | arm(second, known(known(states, k1, False), k2, True))
                | arm(last, known(known(states, k1, False), k2, False))
            )
        elif kind == "for":
            for _ in range(item[1]):
                states = arm(item[2], states)
        else:
            states = arm(item[1], arm(item[1], states))
        if check:
            seen.append(sorted({sites for sites, _ in states}))
    return states


def _generated_two(seed, form):
    rng = random.Random(seed)
    body = _program_two(rng, form, results=[] if form == "again" else None)
    helpers: list[str] = []
    lines = _source_two(body, 1, helpers, form == "again")
    source = "\n".join(
        [
            *helpers,
            "def generated(a, b, c, d, mover_q):",
            "    mover = get_drive_line(mover_q)",
            "    r = get_readout_line(a)",
            *lines,
            "    where()",
        ]
    )
    name = f"<generated sites program {form} {seed}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    namespace = dict(globals())
    exec(compile(source, name, "exec"), namespace)
    kernel = pulse.kernel(namespace["generated"])
    moves: list[tuple[tuple[int, ...], float]] = []
    seen: list[list[tuple[int, ...]]] = []
    try:
        states = _replay_two(
            body, {(tuple(range(8)), frozenset())}, moves, seen, True, form == "again"
        )
    except _ClashError:
        with pytest.raises(pulse.CompilationError, match="a site holds one qudit"):
            lowered(kernel)
        return
    lowered(kernel)
    final = sorted({sites for sites, _ in states})
    found = [sorted(tuple(at[q] for q in range(8)) for at in where) for where in SEEN]
    assert found[-1] == final, source
    if form == "again":
        # No loop: each statement is traced once, in order.
        assert found[:-1] == seen, source
        assert MOVES == moves, source


@pytest.mark.parametrize(
    "seed",
    [*range(30), *(pytest.param(s, marks=pytest.mark.level2) for s in range(30, 600))],
)
@pytest.mark.parametrize("form", ["loops", "again"])
def test_generated_programs_of_the_second_form(seed, form):
    _generated_two(seed, form)


# ── Generated programs, third form: loops of 1 to 6 and 1e8 rounds ─────────
#
# Loops kept, peeled and written out, against a replay that runs a loop's
# rounds on the set of path states until the sets repeat, so a loop of
# 1e8 rounds is replayed by the cycle its sets fall into. Form "sites":
# moves, measured ifs and loops. Form "outcomes": the replay also follows
# each path's outcomes, and results are tested again after loops and in
# arms. A refusal for more paths than MOST_PATHS, for a long loop whose
# sites still change, or for too many cycles is accepted; so is a clash
# refused where the replay finds none and path states the replay lacks
# (both conservative) in form "outcomes"; a clash accepted or a path state
# missing is not.

_ROUNDS = (1, 2, 3, 4, 5, 6, 100_000_000)
_ACCEPTED_REFUSALS = ("still begin on other sites", "(MOST_PATHS)", "2**60")


def _rounds(states, rounds, one_round):
    """The states after *rounds* rounds of *one_round*, by the cycle the
    sets of states fall into."""
    seen = [states]
    index = {states: 0}
    while len(seen) - 1 < rounds:
        after = frozenset(one_round(seen[-1]))
        if after in index:
            start = index[after]
            return seen[start + (rounds - start) % (len(seen) - start)]
        index[after] = len(seen)
        seen.append(after)
    return seen[rounds]


def _program_three(rng, form, defined, depth=0):
    body = []
    for _ in range(rng.randint(1, 3)):
        kind = rng.random()
        if form == "sites":
            if kind < 0.5 or depth >= 2:
                body.append(("move", rng.randrange(4), rng.choice(TARGETS)))
            elif kind < 0.75:
                else_arm = (
                    _program_three(rng, form, defined, depth + 1) if rng.random() < 0.5 else []
                )
                body.append(("if", 0, _program_three(rng, form, defined, depth + 1), else_arm))
            else:
                body.append(
                    ("for", rng.choice(_ROUNDS), _program_three(rng, form, defined, depth + 1))
                )
        elif kind < 0.45 or depth >= 2:
            q = rng.randrange(4)
            body.append(("move", q, rng.choice((q, q, 16, 17, 18, 19))))
        elif kind < 0.65:
            k = rng.randrange(3)
            arms = [_program_three(rng, form, defined | {k}, depth + 1) for _ in range(2)]
            body.append(("if", k, arms[0], arms[1] if rng.random() < 0.6 else []))
            defined.add(k)
        elif kind < 0.8 and defined:
            k = rng.choice(sorted(defined))
            arms = [_program_three(rng, form, set(defined), depth + 1) for _ in range(2)]
            body.append(("again", k, arms[0], arms[1] if rng.random() < 0.6 else []))
        else:
            inner = set(defined)
            body.append(("for", rng.choice(_ROUNDS), _program_three(rng, form, inner, depth + 1)))
            defined |= inner
    return body


def _source_three(body, indent):
    pad = "    " * indent
    lines = []
    for item in body:
        if item[0] == "move":
            lines.append(f"{pad}move(mover, {NAMES[item[1]]}, to=({item[2]},))")
        elif item[0] in ("if", "again"):
            if item[0] == "if":
                lines.append(f"{pad}m{item[1]} = readout(r, square(200, 0.05))")
                lines.append(f"{pad}sync(r, mover)")
            lines.append(f"{pad}if m{item[1]}:")
            lines.extend(_source_three(item[2], indent + 1) or [pad + "    pass"])
            if item[3]:
                lines.append(f"{pad}else:")
                lines.extend(_source_three(item[3], indent + 1))
            lines.append(f"{pad}sync(mover, r)")
        else:
            lines.append(f"{pad}for _ in range({item[1]}):")
            lines.extend(_source_three(item[2], indent + 1))
    return lines


def _replay_three(body, states):
    """Every path state after *body*: (sites, outcomes of the results
    tested), each statement run on each state."""

    def known(group, k, outcome):
        kept = set()
        for sites, outcomes in group:
            told = dict(outcomes)
            if k not in told:
                kept.add((sites, outcomes | {(k, outcome)}))
            elif told[k] == outcome:
                kept.add((sites, outcomes))
        return frozenset(kept)

    for item in body:
        kind = item[0]
        if kind == "move":
            q, target = item[1], item[2]
            after = set()
            for sites, outcomes in states:
                if any(sites[o] == target for o in range(8) if o != q):
                    raise _ClashError
                after.add((sites[:q] + (target,) + sites[q + 1 :], outcomes))
            states = frozenset(after)
        elif kind in ("if", "again"):
            k = item[1]
            if kind == "if":
                # Measured afresh: what was known of an earlier result of
                # this name says nothing of this one.
                states = frozenset((s, frozenset(x for x in o if x[0] != k)) for s, o in states)
            states = _replay_three(item[2], known(states, k, True)) | _replay_three(
                item[3], known(states, k, False)
            )
        else:
            states = _rounds(states, item[1], lambda group, b=item[2]: _replay_three(b, group))
    return frozenset(states)


def _generated_three(seed, form):
    rng = random.Random(seed)
    body = _program_three(rng, form, set())
    source = "\n".join(
        [
            "def generated(a, b, c, d, mover_q):",
            "    mover = get_drive_line(mover_q)",
            "    r = get_readout_line(a)",
            *_source_three(body, 1),
            "    where()",
        ]
    )
    name = f"<generated sites program {form} {seed}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    namespace = dict(globals())
    exec(compile(source, name, "exec"), namespace)
    kernel = pulse.kernel(namespace["generated"])
    try:
        expected = {s for s, _ in _replay_three(body, frozenset({(tuple(range(8)), frozenset())}))}
        clash = False
    except _ClashError:
        clash = True
    try:
        lowered(kernel)
    except pulse.CompilationError as error:
        message = str(error)
        conservative = form == "outcomes" and "a site holds one qudit" in message
        assert clash or conservative or any(cause in message for cause in _ACCEPTED_REFUSALS), (
            message,
            source,
        )
        return
    assert not clash, source
    seen = {tuple(at[q] for q in range(8)) for at in SEEN[-1]}
    assert expected <= seen, (sorted(expected - seen), source)
    if form == "sites":
        assert seen == expected, source


@pytest.mark.parametrize(
    "seed",
    [
        *(pytest.param(s, marks=pytest.mark.level0) for s in range(2)),
        *(pytest.param(s, marks=pytest.mark.level1) for s in range(2, 4)),
        *(pytest.param(s, marks=pytest.mark.level2) for s in range(4, 1000)),
    ],
)
@pytest.mark.parametrize("form", ["sites", "outcomes"])
def test_generated_programs_with_loops_of_many_rounds(seed, form):
    _generated_three(seed, form)


# ── After a parked then arm (an else arm that moves nothing) ───────────────


@pulse.kernel
def parked_then_if(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        drive(get_drive_line(b), square(40, 0.1))
    sync(mover, r)
    m2 = readout(r, square(200, 0.05))
    sync(r, mover)
    if m2:
        move(mover, a, to=(0,))
    sync(mover, r)
    where()
    move(mover, c, to=(16,))


def ends_with_an_if(mover, r, a):
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))


@pulse.kernel
def kernel_ends_with_an_if(mover, r, a):
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))


@pulse.kernel
def helper_ends_with_an_if(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    ends_with_an_if(mover, r, a)
    sync(mover, r)
    move(mover, c, to=(16,))


@pulse.kernel
def callee_ends_with_an_if(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    kernel_ends_with_an_if(mover, r, a)
    sync(mover, r)
    move(mover, c, to=(16,))


@pytest.mark.level0
def test_the_paths_of_a_parked_then_arm_reach_the_next_if():
    message, notes = refused(parked_then_if)
    assert "qudit 2 to site 16, where qudit 0 sits on path" in message
    assert "move(mover, c, to=(16,))" in notes
    assert SEEN[-1] == (at(), at((0, 16)))
    # A helper or kernel whose if ends it: CPython copies the return into
    # both arms, so the else arm moves nothing.
    for kernel in (helper_ends_with_an_if, callee_ends_with_an_if):
        message, _ = refused(kernel)
        assert "qudit 2 to site 16, where qudit 0 sits on path" in message


# ── A loop left at a measured break ────────────────────────────────────────


@pulse.kernel
def break_then_clash(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        move(mover, a, to=(16,))
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            break
        move(mover, a, to=(0,))
    where()
    move(mover, b, to=(16,))


@pulse.kernel
def break_then_elsewhere(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        move(mover, a, to=(16,))
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            break
        move(mover, a, to=(0,))
    move(mover, b, to=(17,))
    where()


@pytest.mark.level0
def test_a_loop_left_at_a_break_is_left_where_the_break_is():
    message, notes = refused(break_then_clash, loop_exit="run_out")
    assert "qudit 1 to site 16, where qudit 0 sits on path 2 of 2" in message
    assert "move(mover, b, to=(16,))" in notes
    assert SEEN[-1] == (at(), at((0, 16)))
    SEEN.clear()
    low = lowered(break_then_elsewhere, loop_exit="run_out")
    assert ops(low, "scf.for") == 1
    assert SEEN == [(at((1, 17)), at((0, 16), (1, 17)))]


# ── A result tested twice ──────────────────────────────────────────────────


@pulse.kernel
def result_tested_twice(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    if m:
        move(mover, a, to=(0,))
    where()
    move(mover, b, to=(16,))


@pulse.kernel
def refill_then_use(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, b, to=(17,))
    sync(mover, r)
    if m:
        move(mover, a, to=(20,))
    else:
        move(mover, b, to=(21,))
    sync(mover, r)
    where()
    move(mover, d, to=(19,))


@pulse.kernel
def one_or_the_other(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    if not m:
        move(mover, b, to=(16,))
    sync(mover, r)
    where()
    move(mover, d, to=(19,))


@pytest.mark.level0
def test_an_if_on_a_result_tested_before_takes_the_arm_that_result_chose():
    lowered(result_tested_twice)
    assert SEEN == [(at(),)]
    SEEN.clear()
    lowered(refill_then_use)
    assert SEEN == [(at((1, 21)), at((0, 20)))]
    SEEN.clear()
    lowered(one_or_the_other)
    assert SEEN == [(at((1, 16)), at((0, 16)))]


# ── Kept loops around measured ifs ─────────────────────────────────────────


@pulse.kernel
def kept_with_an_else_that_moves_nothing(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    for _ in range(50):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        else:
            drive(get_drive_line(b), square(40, 0.1))
        sync(mover, r)
    where()


@pulse.kernel
def kept_reset_by_its_own_result(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(50):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


def test_a_kept_loop_whose_rounds_end_on_the_paths_they_begin_on_stays_kept():
    low = lowered(kept_with_an_else_that_moves_nothing)
    assert ops(low, "scf.for") == 1
    assert ops(low, "scf.if") == 2
    assert SEEN[-1] == (at(), at((0, 16)))
    SEEN.clear()
    low = lowered(kept_reset_by_its_own_result)
    assert ops(low, "scf.for") == 1
    assert SEEN == [(at(),)]


# ── What a move refuses (further) ──────────────────────────────────────────


@pulse.kernel
def two_to_one_site(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, b, to=(16, 16))


@pulse.kernel
def to_a_bool(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(True,))


@pulse.kernel
def to_a_string(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=("16",))


@pulse.kernel
def to_a_numpy_int(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(SIXTEEN,))
    where()


@pulse.kernel
def lasts_nan(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(16,), duration=NAN)


@pulse.kernel
def lasts_forever(a, b, c, d, mover_q):
    move(get_drive_line(mover_q), a, to=(16,), duration=INF)


@pulse.kernel
def moves_a_bound_qudit(q: pulse.Qudit, mover_q: pulse.Qudit):
    move(get_drive_line(mover_q), q, to=(16,))


def test_a_move_refuses_two_qudits_to_one_site_and_sites_or_durations_that_are_no_numbers():
    assert "takes qudits 0, 1 to site 16; a site holds one qudit" in refused(two_to_one_site)[0]
    assert "a destination site is the index of a site" in refused(to_a_bool)[0]
    assert "a destination site is the index of a site" in refused(to_a_string)[0]
    lowered(to_a_numpy_int)
    assert SEEN == [(at((0, 16)),)]
    assert MOVED == [(0,)]
    for kernel in (lasts_nan, lasts_forever):
        assert "give a finite number of ns" in refused(kernel)[0]
    q = QS.qudits
    with pytest.raises(pulse.CompilationError, match="a qudit each call of the kernel binds"):
        pulse.compile(moves_a_bound_qudit, quantum_system=QS, control_system=BOX).lower(q[0], q[8])


class AnswersBadly(StandInMoveLine):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def shortest_ns(self, positions, at, moving):
        return self.answer


ANSWERS = [AnswersBadly(answer) for answer in (None, math.nan, -1.0, True)]


@pulse.kernel
def asks_bad_lines(a, b, c, d, mover_q, k: int):
    move(get_drive_line(mover_q), a, to=(16,), rules=ANSWERS[k])


def test_the_lines_answer_is_a_duration():
    q = QS.qudits
    for k in range(len(ANSWERS)):
        with pytest.raises(pulse.CompilationError, match=r"shortest_ns\(\) answered"):
            pulse.compile(asks_bad_lines, quantum_system=QS, control_system=BOX).lower(
                q[0], q[1], q[2], q[3], q[8], k
            )


# ── Path states: merged, named, bounded ────────────────────────────────────


@pulse.kernel
def paths_that_meet_after_a_move(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(17,))
    where()
    move(mover, a, to=(20,))
    where()
    move(mover, a, b, to=(21, 19))


@pulse.kernel
def too_short_on_one_path(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(31,))
    sync(mover, r)
    move(mover, a, to=(8,), duration=50_000)


def test_paths_that_meet_are_one_and_each_rule_names_its_path():
    message, _ = refused(paths_that_meet_after_a_move, ControllerLimitError)
    assert SEEN == [(at((0, 16)), at((0, 17))), (at((0, 20)),)]
    # One question to the line for the one set of sites the paths meet at.
    assert len(LINE.asked) == 5
    assert LINE.asked[-1][0] == at((0, 20))
    assert "would cross or merge along y" in message
    assert "on path" not in message
    message, _ = refused(too_short_on_one_path, ControllerLimitError)
    assert "needs at least 58000 ns for it on path 2 of 2 after measured ifs" in message
    LINE.__init__()
    message, _ = refused(refill_then_clash_crossing, ControllerLimitError)
    assert "would cross or merge along y on path 2 of 2 after measured ifs" in message


@pulse.kernel
def refill_then_clash_crossing(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, b, to=(18,))
    sync(mover, r)
    move(mover, a, b, to=(16, 17))


@pulse.kernel
def paths_at_the_limit(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for k in range(6):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, ALL[k + 1], to=(16 + k,))
        sync(mover, r)
    where()


@pulse.kernel
def paths_past_the_limit(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m0 = readout(r, square(200, 0.05))
    sync(r, mover)
    if m0:
        for k in range(6):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            if m:
                move(mover, ALL[k + 1], to=(16 + k,))
            sync(mover, r)
    else:
        move(mover, a, to=(30,))
    sync(mover, r)
    where()


def test_the_limit_of_path_states_is_exact_and_names_the_if():
    lowered(paths_at_the_limit)
    assert len(SEEN[-1]) == _sites.MOST_PATHS
    message, _ = refused(paths_past_the_limit)
    assert re.search(r"the measured if at line \d+", message)
    assert f"more than {_sites.MOST_PATHS} paths" in message


def test_the_sites_are_read_off_the_quantum_system():
    system = pulse.quantum_system(
        name="three_of_two",
        qudits={
            0: PhysicalQudit(0, None, 0.0, 0.0, site=1),
            1: PhysicalQudit(1, None, 0.0, 0.0, site=0),
            2: PhysicalQudit(2, None, 0.0, 0.0),
        },
        sites=[(0.0, 0.0), (6.0, 0.0)],
    )
    assert READ_OFF(system) == (((0.0, 0.0), (6.0, 0.0)), {0: 1, 1: 0})
    assert READ_OFF(QS) == ((), {})


class NotSites(list):
    """A list that has an ``arm_end``: the tracer calls back only its own sites."""

    def arm_end(self, *args):
        raise AssertionError("called with the tracer's internals")


NOTED = NotSites()


@pulse.kernel
def changes_a_list_in_an_arm(a, b, c, d, mover_q):
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    if m:
        NOTED.append(1)


def test_only_the_traces_sites_are_called_back():
    message, _ = refused(changes_a_list_in_an_arm)
    assert "may only change list entries" in message


def there_and_back_if_measured(mover, r, a):
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
        move(mover, a, to=(0,))
    sync(mover, r)


@pulse.kernel
def seven_ifs_that_end_alike(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    there_and_back_if_measured(mover, r, a)
    where()
    move(mover, d, to=(19,))


@pulse.kernel
def parked_then_tested_again(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        drive(get_drive_line(b), square(40, 0.1))
    sync(mover, r)
    if m:
        move(mover, b, to=(0,))
    sync(mover, r)
    where()
    move(mover, d, to=(19,))


@pulse.kernel
def kept_on_narrower_paths(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    n = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    if n:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(0,))
    sync(mover, r)
    for _ in range(50):
        if m:
            move(mover, a, to=(16,))
        else:
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


def test_path_states_keep_only_the_outcomes_that_decide_the_sites():
    # Seven ifs whose arms end alike: one path state, not 2**7.
    lowered(seven_ifs_that_end_alike)
    assert SEEN == [(at(),)]
    SEEN.clear()
    # The else arm moved nothing: on m, qudit 0 is at 16, so site 0 is free.
    lowered(parked_then_tested_again)
    assert SEEN == [(at(), at((0, 16), (1, 0)))]
    SEEN.clear()
    # The rounds end on paths of other results than the first began on, at
    # the same sites: the loop is traced again from both, and kept.
    low = lowered(kept_on_narrower_paths)
    assert ops(low, "scf.for") == 1
    assert SEEN[-1] == (at(), at((0, 16)))


# ── Loops traced again, rounds written out first, results carried out ────


def nested_kept(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(2):
            for _ in range(2):
                for _ in range(2):
                    for _ in range(2):
                        m = readout(r, square(200, 0.05))
                        sync(r, mover)
                        if m:
                            move(mover, a, to=(16,))
                        sync(mover, r)
                        for _ in range(rounds):
                            m = readout(r, square(200, 0.05))
                            sync(r, mover)
                            if m:
                                move(mover, a, to=(16,))
                            else:
                                drive(get_drive_line(b), square(40, 0.1))
                            sync(mover, r)
                        move(mover, a, to=(0,))
        where()

    return kernel


def test_a_loop_traced_again_in_each_attempt_at_the_loops_around_it_widens_afresh():
    # Each attempt at an outer loop traces the inner one again; its
    # widenings are counted per trace, so four loops around it keep it.
    for rounds in (50, 100_000_000):
        SEEN.clear()
        low = lowered(nested_kept(rounds))
        assert (ops(low, "scf.for"), ops(low, "scf.if")) == (5, 2)
        assert SEEN == [(at(),)]


def settles_after_one_round(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        where()

    return kernel


def settles_after_three_rounds(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(rounds):
            m1 = readout(r, square(200, 0.05))
            m2 = readout(r, square(200, 0.05))
            m3 = readout(r, square(200, 0.05))
            sync(r, mover)
            # 25 for d, 21 for c, 17 for b: the third if in round 1, the
            # second in round 2, the first in round 3.
            if m1:
                move(mover, a, to=(16,))
                move(mover, b, to=(17,))
            if m2:
                move(mover, b, to=(20,))
                move(mover, c, to=(21,))
            if m3:
                move(mover, c, to=(24,))
                move(mover, d, to=(25,))
            sync(mover, r)
        where()

    return kernel


def test_a_loop_whose_sites_settle_after_its_first_round_keeps_the_rest():
    for rounds in (1, 2, 3, 100_000_000):
        SEEN.clear()
        low = lowered(settles_after_one_round(rounds))
        assert SEEN == [(at(), at((0, 16)))], rounds
    # One round written out, the rest one loop.
    assert (ops(low, "scf.for"), ops(low, "scf.if")) == (1, 2)
    # The same moves and sites as the rounds written out: the first round
    # (traced once in the attempt, then written out), then the kept body.
    MOVES.clear()
    SEEN.clear()
    kept = lowered(settles_after_one_round(6))
    rounds_kept = (list(MOVES), list(SEEN))
    assert ops(kept, "scf.for") == 1
    MOVES.clear()
    SEEN.clear()
    written = lowered(settles_after_one_round(6), unroll_threshold=1000)
    assert ops(written, "scf.for") == 0
    assert rounds_kept[0][2:4] == MOVES[:2] == [((0,), 40_000.0), ((0,), 0.0)]
    assert rounds_kept[0][-2:] == MOVES[-2:] == [((_sites.ANY_SITE,), 40_000.0)] * 2
    assert set(MOVES[2:]) == set(rounds_kept[0][4:])
    assert SEEN == rounds_kept[1]


def three_results_settle_after_three_rounds(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(rounds):
            m0 = readout(r, square(200, 0.05))
            m1 = readout(r, square(200, 0.05))
            m2 = readout(r, square(200, 0.05))
            sync(r, mover)
            if m0:
                move(mover, c, to=(18,))
            if m1:
                move(mover, d, to=(23,))
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(20,))
            if m2:
                move(mover, d, to=(19,))
                move(mover, c, to=(22,))
            sync(mover, r)
        where()

    return kernel


def test_a_loop_whose_sites_still_change_past_the_rounds_peeled(monkeypatch):
    # Sites that still change after the rounds peeled (two here): a short
    # loop is written out to its end, a long one is refused by its line.
    monkeypatch.setattr(_sites, "_MOST_PEELED", 2)
    monkeypatch.setattr(_sites, "_MOST_WRITTEN_OUT", 4)
    kernel = three_results_settle_after_three_rounds
    for rounds in (3, 4):
        SEEN.clear()
        lowered(kernel(rounds), unroll_threshold=1000)
        by_hand = list(SEEN)
        SEEN.clear()
        low = lowered(kernel(rounds))
        assert ops(low, "scf.for") == 0
        assert SEEN == by_hand, rounds
    for rounds in (5, 100_000_000):
        message, _ = refused(kernel(rounds))
        line = kernel.__code__.co_firstlineno + 5
        assert (
            f"the rounds of the loop at line {line} still begin on other sites after its "
            "first 2 rounds" in message
        )
        assert "unroll_threshold" in message
        assert "at most 4 rounds is written out" in message
    # A third round alone is written out.
    lowered(settles_after_three_rounds(3))
    assert at((0, 16), (1, 17), (2, 21), (3, 25)) in SEEN[-1]


def test_a_loop_whose_sites_settle_after_three_rounds_keeps_the_rest():
    # Written out on aa9199b6b at 4 and 5 rounds; three rounds peeled keep
    # the rest as one loop at every count, on the same sites.
    for rounds in (4, 5, 100_000_000):
        SEEN.clear()
        low = lowered(three_results_settle_after_three_rounds(rounds))
        assert (ops(low, "scf.for"), ops(low, "scf.if")) == (1, 12), rounds
        kept = list(SEEN)
        if rounds < 10:
            SEEN.clear()
            written = lowered(
                three_results_settle_after_three_rounds(rounds), unroll_threshold=1000
            )
            assert ops(written, "scf.for") == 0
            assert SEEN == kept, rounds
    assert len(kept[0]) == 11


def carried_result(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        # The last round's result: qudit 0 is at 16 exactly when it is 1.
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    return kernel


@pulse.kernel
def carried_result_written_out(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(0,))
    sync(mover, r)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(0,))
    sync(mover, r)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(0,))
    sync(mover, r)
    if m:
        move(mover, a, to=(0,))
    sync(mover, r)
    where()
    move(mover, b, to=(16,))


def carried_under_two_names(rounds, tested):
    @pulse.kernel
    def on_m(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        last = m
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            last = m  # noqa: F841 (a second name for the result carried out)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    @pulse.kernel
    def on_last(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        last = m
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            last = m
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        if last:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    return on_m if tested == "m" else on_last


def test_a_result_a_kept_loop_carries_out_keeps_its_outcomes():
    lowered(carried_result_written_out)
    assert SEEN == [(at(),)]
    for rounds in (1, 2, 3, 100_000_000):
        SEEN.clear()
        low = lowered(carried_result(rounds))
        assert SEEN == [(at(),)], rounds
    assert ops(low, "scf.for") == 1
    # Two names carry the one result out: each keeps its outcomes.
    for tested in ("m", "last"):
        for rounds in (1, 2, 3, 100_000_000):
            SEEN.clear()
            low = lowered(carried_under_two_names(rounds, tested))
            assert SEEN == [(at(),)], (tested, rounds)
        assert ops(low, "scf.for") == 1


@pulse.kernel
def left_after_an_if(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    for _ in range(10):
        m2 = readout(r, square(200, 0.05))
        sync(r, mover)
        if m2:
            break
        drive(get_drive_line(c), square(40, 0.1))
        sync(get_drive_line(c), mover)
    path_states()


def clash_a_round_later(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        x = readout(r, square(200, 0.05))
        sync(r, mover)
        if x:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            v = readout(r, square(200, 0.05))
            sync(r, mover)
            if v:
                if x:
                    move(mover, a, to=(0,))
                else:
                    move(mover, a, to=(16,))
            else:
                if x:
                    # Qudit 0 is at site 0 when x is 1 after a round on v.
                    move(mover, b, to=(0,))
                    move(mover, b, to=(1,))
            sync(mover, r)

    return kernel


def test_outcomes_that_one_path_state_says_with_fewer_results_and_young_ones():
    # Left at the break or not: the path states with outcomes are said by
    # those without them, two in all.
    lowered(left_after_an_if, loop_exit="run_out")
    assert PATH_STATES[-1] == 2
    # A round's results say nothing of the next round's: round 1 on v
    # with x moves qudit 0 to site 0, where round 2 without v moves qudit 1.
    lowered(clash_a_round_later(1))
    for options in ({}, {"unroll_threshold": 1000}):
        message, _ = refused(clash_a_round_later(10), **options)
        assert "qudit 1 to site 0, where qudit 0 sits" in message
