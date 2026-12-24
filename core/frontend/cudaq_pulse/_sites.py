# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites: where each qudit that can be moved sits, in program order.

A quantum system may give places its qudits can sit at (``sites``, each a
position) and each qudit the site it starts at. A move statement carries
qudits to other sites over a line that can move them; this module follows
where they are while the kernel is traced, as a reader of the kernel follows
it, and refuses what cannot run:

- one site holds at most one qudit: a move to a site that a qudit which does
  not move in the same statement sits at is refused, as is a move of two
  qudits to one site;
- the line states its own rules: ``line.shortest_ns(positions, at, moving)``
  answers the shortest duration of a move or raises the line's own
  ``ControllerLimitError``, and a move given a shorter duration is refused;
- a loop kept as one body is kept only when every round starts where the
  first one does: a body that leaves the qudits elsewhere changes state a
  later round reads. Its first rounds (at most two) are written out, and
  the rounds after them are kept as one body when they start where those
  end; a loop whose rounds still start elsewhere is refused, naming it,
  unless it is short enough to be written out round after round;
- the arms of a measured if may leave qudits at different sites: the
  statements after the if then see one of several *path states*, and each
  rule is checked for every distinct one of them. A path state holds the
  sites and the outcomes of the measured ifs that lead to it, so that an if
  on a result an earlier if tested takes, on each path, the arm that result
  chose; more than ``MOST_PATHS`` path states are refused;
- a loop left when the program runs (a measured ``break``) is left with the
  qudits where they are at the ``break``: the statements after the loop see
  those path states too.

Nothing here is imported until the first move of a trace. The trace keeps
its sites in ``_Lines.sites``, shared by the kernels it inlines; a loop or an
arm being traced learns of a change through the record of the host state it
changed (``PulseIREmitter._mutated``), and calls back here only for this
class (``Sites.arm_end`` at the end of an arm, ``Sites.loop_end`` at the end
of a round of a loop kept as one body, ``Sites.left`` after a loop left at a
``break``).
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._errors import CompilationError, _hide
from .kernel._watched import Watched

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .kernel._emitter import PulseIREmitter

# The most path states the statements after measured ifs may see.
MOST_PATHS = 64

# A from-site that depends on the path the program took.
ANY_SITE = -1

# The widenings of one loop's first round before the loop is written out
# (Sites.loop_end).
_MOST_WIDENINGS = 3

# The rounds of a loop written out before the rest is kept as one body
# (``peel``): past them, a loop whose rounds still begin on other sets of
# sites is written out to its end when it has at most ``_MOST_WRITTEN_OUT``
# rounds, and refused when it has more.
_MOST_PEELED = 3
_MOST_WRITTEN_OUT = 1024

# A range's own iterators, and the iterator of a loop of many rounds whose
# next rounds are watched against the trace's limit (kernel/_watched.py),
# which runs as the range's.
_RANGE_ITERATORS: tuple[type, ...] = (
    type(iter(range(0))),
    type(iter(range(1 << 64))),
    Watched,
)

# A path state is ``(sites, outcomes)``: ``sites`` a tuple of sites in the
# order of ``Sites.qudits``; ``outcomes`` the results of measured ifs that
# lead to it, a sorted tuple of ``(vid of the tested value, outcome)``.
# A result that does not decide the sites is left out (``_merged``).


def system_sites(
    system: Any,
) -> tuple[Sequence[Sequence[float]], Mapping[int, int]]:
    """The positions of *system*'s sites (index -> (x, y) or (x, y, z), in
    um) and the site each of its qudits starts at, by qudit index (qudits
    without a site are left out). The one place that reads them off the
    system: ``QuantumSystem.sites`` and ``PhysicalQudit.site``."""
    positions = getattr(system, "sites", None) or ()
    if not positions:
        return (), {}
    # A QuantumSystem's qudits are its handles; its carriers, by index, are
    # physical_qudits.
    qudits = system.physical_qudits
    return positions, {index: q.site for index, q in qudits.items() if q.site is not None}


def _system_of(tracer: PulseIREmitter) -> Any:
    # compile() hands the trace its quantum system's tone table, a method of
    # the system; a trace without a system has none.
    tones = getattr(tracer.b, "line_tones", None)
    return getattr(tones, "__self__", None)


def _outcomes_here(builder: Any) -> tuple[tuple[int, bool], ...]:
    """The outcome each open arm of a measured if stands for: ``(vid of the
    value the if tests, True in its then arm)``, outermost first."""
    return tuple(
        (region["if"][0].vid, "else" not in region) for region in builder._regions if "if" in region
    )


def _within(paths: Iterable[Any], outcomes: Sequence[tuple[int, bool]]) -> list[Any]:
    """The path states of *paths* on which *outcomes* hold, each with them."""
    if not outcomes:
        return list(paths)
    found = []
    for sites, known in paths:
        held = dict(known)
        for vid, outcome in outcomes:
            was = held.setdefault(vid, outcome)
            if was is not outcome:
                break
        else:
            found.append((sites, tuple(sorted(held.items()))))
    return found


def _fewest(group: set[frozenset[tuple[int, bool]]]) -> list[tuple[tuple[int, bool], ...]]:
    """The outcomes that lead to one set of sites, as few as say the same:
    one that holds wherever a narrower one does takes its place, and two
    that differ only in one result's outcome are one without it."""
    changed = True
    while changed:
        changed = False
        for a in list(group):
            if any(b < a for b in group):
                group.discard(a)
                changed = True
        items = sorted(group, key=sorted)
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                only = a - b
                if len(only) == 1 and len(b - a) == 1:
                    ((vid, outcome),) = only
                    if (vid, not outcome) in b:
                        group -= {a, b}
                        group.add(a - only)
                        changed = True
                        break
            if changed:
                break
    return [tuple(sorted(known)) for known in group]


def _merged(paths: Iterable[Any], line: str | None = None) -> tuple[Any, ...]:
    """*paths* as distinct path states, sorted, refused past MOST_PATHS."""
    groups: dict[tuple[int, ...], set[frozenset[tuple[int, bool]]]] = {}
    for sites, known in paths:
        groups.setdefault(sites, set()).add(frozenset(known))
    found = []
    for sites, group in groups.items():
        if len(group) == 1:
            found.append((sites, tuple(sorted(next(iter(group))))))
        else:
            found.extend((sites, known) for known in _fewest(group))
    if len(found) > MOST_PATHS:
        at = f" (the measured if at line {line})" if line else ""
        raise CompilationError(
            f"the measured ifs{at} leave the qudits that can be moved on more than "
            f"{MOST_PATHS} paths (MOST_PATHS), each a set of sites the results of the ifs "
            "lead to, which a trace follows one by one; move the qudits to the same sites "
            "on every path, as after an if whose arms end alike, before the next measured if",
            code="limit_exceeded",
        )
    found.sort()
    return tuple(found)


def _distinct(paths: Iterable[Any]) -> list[tuple[int, ...]]:
    """The distinct sets of sites of *paths*, in their order."""
    return list(dict.fromkeys(sites for sites, _ in paths))


def _line(view: Any, index: int) -> str | None:
    line = getattr(view, "base", view).location(index)[1]
    return None if line is None else str(line)


class Sites(list):  # type: ignore[type-arg]
    """The sites of one trace: a list of one item, the trace's state, so that
    a rolled loop or an arm that is undone puts it back as it puts back any
    list it changed.

    The state is ``(paths, parked)``: ``paths`` the path states the program
    may be in; ``parked``, for each measured if whose else arm is being
    traced, what its then arm ended in, as ``(regions around the if, region
    of the else arm, path states, the else arm's outcome, line of the if)``.
    Equal states are one object (``_one``), so that an unchanged state is
    the same item.
    """

    __slots__ = ("positions", "qudits", "place", "_states", "_widened", "unsettled", "ended")

    positions: Sequence[Sequence[float]]
    qudits: tuple[int, ...]
    place: dict[int, int]
    _states: dict[Any, Any]
    _widened: dict[int, int]
    # Set by loop_end when it answers False because a round ends on other
    # sets of sites than it began on (the loop's first rounds are written
    # out, ``peel``).
    unsettled: bool
    # Set by loop_end when it answers True: (first value id of the round,
    # path states at the round's end with the outcomes of its own results),
    # for the outcomes of results the loop carries out (``carried``).
    ended: Any

    def state(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        return self[0]  # type: ignore[no-any-return]

    def _one(self, paths: Any, parked: Any = ()) -> Any:
        key = (paths, parked)
        return self._states.setdefault(key, key)

    # ── Path states ──────────────────────────────────────────────────────

    def paths(self, tracer: PulseIREmitter) -> tuple[Any, ...]:
        """The path states here: with the then arms of the ifs whose else arm
        has ended taken in, and only those the open arms of measured ifs
        stand for."""
        builder = tracer.b
        paths, parked = self[0]
        if parked:
            paths, parked = self._settled(builder.scope, paths, parked)
        outcomes = _outcomes_here(builder)
        if outcomes:
            paths = _merged(_within(paths, outcomes))
        state = self._one(paths, parked)
        if state is not self[0]:
            self._set(tracer, state)
        return paths  # type: ignore[no-any-return]

    def _settled(self, scope: Any, paths: Any, parked: Any) -> tuple[Any, Any]:
        """*paths* and *parked* with each parked then arm whose else arm is
        not open in *scope* taken in, innermost first: the else arm left
        the sites as they were (it would have taken the then arm in
        itself), on the paths of its outcome."""
        kept = []
        for entry in reversed(parked):
            around, arm, then_paths, outcome, line = entry
            if scope[: len(around) + 1] == (*around, arm):
                kept.append(entry)
            else:
                paths = _merged((*_within(paths, (outcome,)), *then_paths), line)
        kept.reverse()
        return paths, tuple(kept)

    def _set(self, tracer: PulseIREmitter, state: Any) -> None:
        """Make *state* the trace's, noted as a change for the loop or arm
        being traced: dropped again when the state comes back to what it
        was when that loop or arm began."""
        mutated = tracer._mutated
        if mutated is not None:
            entry = mutated.get(id(self))
            if entry is None:
                mutated[id(self)] = (self, [self[0]])
            elif entry[1] is not None and entry[1][0] is state:
                del mutated[id(self)]
        self[0] = state

    # ── The end of a measured if's arm ─────────────────────────────────────

    def arm_end(
        self,
        tracer: PulseIREmitter,
        copy: list[Any],
        copies: list[tuple[Any, Any]],
        view: Any,
        branch: int,
        join: int,
        start: int,
    ) -> None:
        """An arm of the measured if at *branch* of *view* that changed the
        sites from what they were when it began (*copy*) has ended. A then
        arm is parked for the else arm, which begins with the state the
        then arm began with (*copies*, which the if puts back); an else arm
        takes the parked then arm in: the statements after the if see the
        path states of both arms, each with the outcome of its arm."""
        paths = self.paths(tracer)
        builder = tracer.b
        scope = builder.scope
        parked = self[0][1]
        # The state the arm began with, with the ifs before it taken in.
        began_paths, began_parked = self._settled(scope, *copy[0])
        outcomes = _outcomes_here(builder)
        around = outcomes[:-1]
        vid = outcomes[-1][0]
        line = _line(view, branch)
        if "else" in builder._regions[-1]:
            # The else arm: the then arm's end is parked, or the then arm left
            # the sites as they were when it began.
            then_paths = None
            rest = parked
            for entry in parked:
                if entry[0] == scope[:-1] and entry[1] == scope[-1]:
                    then_paths = entry[2]
                    rest = tuple(e for e in parked if e is not entry)
                    break
            if then_paths is None:
                then_paths = _within(began_paths, (*around, (vid, True)))
            self._set(tracer, self._one(_merged((*paths, *then_paths), line), rest))
            return
        from .kernel._bytecode_normalize import JUMP

        target = view.instrs[branch][1]
        other = branch + 1 if start == target else target
        if other == join or view.instrs[other] == (JUMP, join):
            # No else arm: the program goes on from either arm's end.
            else_paths = _within(began_paths, (*around, (vid, False)))
            self._set(tracer, self._one(_merged((*paths, *else_paths), line), parked))
            return
        # The region the else arm opens next is the builder's next one.
        entry = (scope[:-1], builder._next_scope, paths, (vid, False), line)
        copies.append((self, [self._one(began_paths, (*began_parked, entry))]))

    # ── The end of a round of a loop kept as one body ─────────────────────

    def loop_end(self, tracer: PulseIREmitter, copy: list[Any], first: int) -> bool | None:
        """A round of a loop traced as one body, which began with *copy*, has
        ended; *first* is the first value id of the round. True when every
        round begins with path states the first round began with (the loop
        is kept, and its rounds leave the sites as the first one found
        them); False when the rounds end elsewhere (it is written out; when
        they end on other sets of sites, its first rounds are, ``peel``);
        None to trace the round again from wider path states put in *copy*:
        the rounds end at the sites they began at, but on other results.
        The outcomes of results the round measures are not known in the
        next round: they are left out, and after the loop only those of
        the results it carries out are known (``carried``)."""
        scope = tracer.b.scope
        entry = self._one(*self._settled(scope, *copy[0]))
        ended, parked = self._settled(scope, *self[0])
        paths = _merged((sites, tuple(o for o in known if o[0] < first)) for sites, known in ended)
        self.unsettled = False
        self.ended = None
        if self._one(paths, parked) is entry:
            return self._kept(entry, first, ended)
        if parked != entry[1]:
            self._widened.pop(first, None)
            return False
        if set(_distinct(paths)) != set(_distinct(entry[0])):
            self._widened.pop(first, None)
            self.unsettled = True
            return False
        wider = self._one(_merged((*entry[0], *paths)), parked)
        if wider is entry:
            # Every round ends on paths the first one began on.
            return self._kept(entry, first, ended)
        count = self._widened.get(first, 0)
        if count >= _MOST_WIDENINGS:
            self._widened.pop(first, None)
            return False
        self._widened[first] = count + 1
        copy[0] = wider
        return None

    def _kept(self, entry: Any, first: int, ended: Any) -> bool:
        # The final answer True: each trace of the loop (one per attempt at
        # a loop around it) widens afresh.
        self[0] = entry
        self._widened.pop(first, None)
        self.ended = (first, ended)
        return True

    def carried(
        self, tracer: PulseIREmitter, first: int, count: int, values: Any, results: Any
    ) -> None:
        """A loop kept as one body whose rounds began at *first* is closed:
        after its *count* rounds (at least one) the program is on the path
        states its last round ends on. The outcome of a result the round
        measures and the loop carries out (one of *values*, the loop's
        *results* after it) is that result's outcome; the others are left
        out."""
        ended = self.ended
        self.ended = None
        if ended is None or ended[0] != first or not count:
            return
        renamed: dict[int, list[int]] = {}
        for v, r in zip(values, results, strict=True):
            renamed.setdefault(v.vid, []).append(r.vid)
        paths = _merged(
            (
                sites,
                tuple(
                    sorted(
                        [(vid, o) for vid, o in known if vid < first]
                        + [(n, o) for vid, o in known if vid >= first for n in renamed.get(vid, ())]
                    )
                ),
            )
            for sites, known in ended[1]
        )
        state = self._one(paths, self[0][1])
        if state is not self[0]:
            self._set(tracer, state)

    # ── After a loop left when the program runs ───────────────────────────

    def left(self, tracer: PulseIREmitter, paths: Any) -> None:
        """A loop kept as one body and left at a measured ``break`` with
        *paths* there has ended: after it the program is on those paths or
        on the ones its rounds end on. The outcomes at the ``break`` are
        left out (the results a round measures are not known after it)."""
        now = self.paths(tracer)
        joined = _merged((*now, *((sites, ()) for sites, _ in paths)))
        self._set(tracer, self._one(joined, self[0][1]))


def peel(tracer: PulseIREmitter, loop: Any, prog: Any, for_idx: int, exit_idx: int) -> None:
    """The attempt at *loop* as one body failed: when only because its
    round ends on other sets of sites than it began on, its first round is
    written out, and the rest is tried as one body from where that round
    ends (``_Peeled``)."""
    held = getattr(tracer._lines, "sites", None)
    if held is None:
        return
    unsettled = held.unsettled
    held.unsettled = False
    held.ended = None
    if not unsettled:
        return
    it = loop.it
    if it.__class__ is _Peeled:
        it.unsettled = True
    elif it.__class__ in _RANGE_ITERATORS:
        loop.it = _Peeled(tracer, loop, prog, for_idx, exit_idx)


class _Peeled:
    """In place of the iterator of a loop whose rounds begin on other sets
    of sites from round to round: its first rounds are written out (up to
    ``_MOST_PEELED``), and before each next round the rest is tried as one
    body, from the sites the rounds written out end on. The rounds of a
    loop end on the sites they begin on once the sites stop changing; a
    loop whose sites still change is written out when it is short
    (``_MOST_WRITTEN_OUT``), and refused, naming its line, when not."""

    __slots__ = ("tracer", "loop", "prog", "for_idx", "exit_idx", "it", "rounds", "unsettled")

    def __init__(self, tracer: Any, loop: Any, prog: Any, for_idx: int, exit_idx: int) -> None:
        self.tracer = tracer
        self.loop = loop
        self.prog = prog
        self.for_idx = for_idx
        self.exit_idx = exit_idx
        self.it = loop.it
        self.rounds = 0
        self.unsettled = False

    def __iter__(self) -> _Peeled:
        return self

    def __length_hint__(self) -> int:
        return operator.length_hint(self.it)

    def __next__(self) -> Any:
        rounds = self.rounds
        if rounds:
            loop = self.loop
            tracer = self.tracer
            whole = loop.rng
            rest = whole[rounds:]
            loop.rng = rest
            if rest and not tracer._unrolls(loop, self.prog, self.for_idx, self.exit_idx):
                self.unsettled = False
                loop.rolled = None
                kept = tracer._roll(loop, self.prog, self.for_idx, self.exit_idx)
                loop.rolled = kept
                if kept:
                    raise StopIteration
                if self.unsettled and rounds >= _MOST_PEELED and len(rest) > 1:
                    if len(whole) > _MOST_WRITTEN_OUT:
                        self._refuse(rounds)
                    # A short loop: its other rounds are written out.
                    self.unsettled = False
            loop.rng = whole
            if not self.unsettled or loop.it is not self:
                # Written out round after round from here on.
                loop.it = self.it
                return next(self.it)
        self.rounds = rounds + 1
        return next(self.it)

    def _refuse(self, rounds: int) -> None:
        from .kernel._host_state import ChangesStateError, in_rolled_body

        if in_rolled_body():
            # In the attempt at a loop around it: that loop is written out,
            # and this one is met again in its rounds.
            raise ChangesStateError
        line = _line(self.prog, self.for_idx)
        at = f" at line {line}" if line else ""
        raise CompilationError(
            f"the rounds of the loop{at} still begin on other sites after its first "
            f"{rounds} rounds: a loop kept as one body begins each round on the sites the "
            "round before it began on. Make each round end on the sites it begins on, or "
            "give an unroll_threshold above the loop's rounds times its calls to write it "
            f"out round by round (a loop of at most {_MOST_WRITTEN_OUT} rounds is written "
            "out without one)",
            code="unsupported_construct",
        )


def loop_ended(
    mutated: dict[int, tuple[Any, Any]], known: set[int], tracer: PulseIREmitter, first: int
) -> Sites | bool | None:
    """Whether a round of a loop traced as one body that changed the
    containers in *mutated* (those in *known* aside) may be kept: when the
    only other one is the trace's sites, ``Sites.loop_end`` answers, and
    the sites stand for True (their ``carried`` is called when the loop
    is closed)."""
    held = None
    for key, (obj, copy) in mutated.items():
        if copy is None or key in known:
            continue
        if held is not None or obj.__class__ is not Sites:
            return False
        held = (obj, copy)
    assert held is not None
    sites = held[0]
    kept = sites.loop_end(tracer, held[1], first)
    return sites if kept else kept


def sites(tracer: PulseIREmitter) -> Sites:
    """The sites of *tracer*'s trace, made from its quantum system at the
    first use."""
    lines: Any = tracer._lines
    held = getattr(lines, "sites", None)
    if held is not None:
        return held  # type: ignore[no-any-return]
    system = _system_of(tracer)
    if system is None:
        raise CompilationError(
            "a move needs the sites of the kernel's quantum system; compile the "
            "kernel for a quantum system with sites",
            code="unsupported_construct",
        )
    positions, start = system_sites(system)
    if not positions:
        raise CompilationError(
            f"quantum system {getattr(system, 'name', '')!r} has no sites to move "
            "qudits between; give it sites=[...] and each qudit a site",
            code="unsupported_construct",
        )
    held = Sites()
    held.positions = positions
    held.qudits = tuple(sorted(start))
    held.place = {q: i for i, q in enumerate(held.qudits)}
    held._states = {}
    held._widened = {}
    held.unsettled = False
    held.ended = None
    held.append(held._one(((tuple(start[q] for q in held.qudits), ()),)))
    lines.sites = held
    return held


def now(tracer: PulseIREmitter) -> tuple[dict[int, int], ...]:
    """Where the qudits with a site are at this point of the trace: one
    ``{qudit: site}`` per distinct set of sites the path states hold (one
    without measured ifs that leave qudits at different sites; none in an
    arm no outcome reaches). A statement whose meaning depends on where
    qudits are (the reach of a zone line's drive) reads it here, at the
    point it is emitted. Like ``moved``, it raises ``CompilationError`` on
    a quantum system without sites."""
    held = sites(tracer)
    return tuple(
        dict(zip(held.qudits, path, strict=True)) for path in _distinct(held.paths(tracer))
    )


def _qudit_index(tracer: PulseIREmitter, value: Any) -> int:
    from ._device import Qudit
    from .kernel.ir_builder import IRValue

    if value.__class__ is Qudit:
        # A qudit of the system the kernel reads from a global or a list.
        return int(value.index)
    if value.__class__ is not IRValue or value.vtype != "qref":
        raise CompilationError(
            f"move() takes qudits after its line, not {type(value).__name__}",
            code="wrong_argument",
        )
    index = getattr(tracer.b, "_qref_to_qudit", {}).get(value.vid)
    if index is None:
        raise CompilationError(
            "move() needs the qudits of a compiling trace", code="unsupported_construct"
        )
    return int(index)


def _qudits_text(indices: Sequence[int]) -> str:
    # "qudit 0" or "qudits 0, 1", for the messages.
    return ("qudit " if len(indices) == 1 else "qudits ") + ", ".join(map(str, indices))


def _line_text(line: Any) -> str:
    # The move line as the messages name it.
    name = getattr(line, "name", None)
    return f"move line {name!r}" if name else "the move line"


def _sites_known(to: Any, indices: Sequence[int], line: Any = None) -> tuple[int, ...]:
    from .kernel.ir_builder import IRValue

    count = len(indices)

    try:
        given = tuple(to)
    except TypeError:
        given = (to,)
    found = []
    for s in given:
        if s.__class__ is not int:
            if s.__class__ is IRValue:
                raise CompilationError(
                    f"move() of {_qudits_text(indices)} on {_line_text(line)}: to= holds "
                    f"{s!r}; a destination site must be known when the kernel is traced "
                    "(an int), not decided when the program runs",
                    code="runtime_value",
                )
            if isinstance(s, bool) or not hasattr(type(s), "__index__"):
                raise CompilationError(
                    f"move() of {_qudits_text(indices)} on {_line_text(line)}: to= holds "
                    f"{s!r}; a destination site is the index of a site "
                    "of the quantum system (an int)",
                    code="wrong_argument",
                )
            s = operator.index(s)
        found.append(s)
    if len(found) != count:
        raise CompilationError(
            f"move() of {_qudits_text(indices)} on {_line_text(line)} "
            f"takes {count} sites in to=, got {len(found)}",
            code="wrong_argument",
        )
    return tuple(found)


def _on(paths: Any, label: Callable[[int], str]) -> Callable[[int], str]:
    # " on path k (...)" when there is more than one set of sites.
    if len(paths) == 1:
        return lambda k: ""
    return label


def moved(
    tracer: PulseIREmitter,
    line: Any,
    qudits: Sequence[Any],
    to: Any,
    duration: float | None,
) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    """The move of *qudits* to the sites *to* (one per qudit, in order) on
    the move line *line*, at this point of *tracer*'s trace.

    *line* is the controller's move line: its ``shortest_ns(positions, at,
    moving)`` gives the shortest duration of this move in ns, or raises a
    ``ControllerLimitError`` naming its own rule (``positions``: every site's
    position; ``at``: every qudit's site now; ``moving``: qudit -> its
    destination). *duration* is the duration given in ns, or None for the
    shortest. Returns the qudits' indices, in the order given; the sites
    they leave (``ANY_SITE`` where that depends on the path the program
    took); and the move's duration in ns. Makes *to* where the qudits are
    from here on.
    """
    held = sites(tracer)
    indices = tuple(_qudit_index(tracer, q) for q in qudits)
    if not indices:
        raise CompilationError("move() takes at least one qudit", code="wrong_argument")
    if len(set(indices)) != len(indices):
        twice = sorted({q for q in indices if indices.count(q) > 1})
        raise CompilationError(
            f"move() lists qudit {twice[0]} twice; a statement moves each qudit once",
            code="wrong_argument",
        )
    targets = _sites_known(to, indices, line)
    if duration is not None and (
        duration.__class__ is bool
        or not isinstance(duration, numbers.Real)
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise CompilationError(
            f"move(): duration= is {duration!r}; give a finite number of ns known when the "
            "kernel is traced, or leave it out for the line's shortest",
            code="wrong_argument",
        )
    count = len(held.positions)
    for q, s in zip(indices, targets, strict=True):
        if not 0 <= s < count:
            raise CompilationError(
                f"move(): qudit {q} to site {s}, which the quantum system does not "
                f"have (its sites are 0..{count - 1})",
                code="wrong_argument",
            )
        if q < 0:
            raise CompilationError(
                "move() of a qudit each call of the kernel binds: where it starts depends "
                "on the call; move qudits of the quantum system (static qudits)",
                code="unsupported_construct",
            )
        if q not in held.place:
            raise CompilationError(
                f"move(): qudit {q} has no site in the quantum system; give it one "
                "(PhysicalQudit(..., site=i)) to move it",
                code="wrong_argument",
            )
    if len(set(targets)) != len(targets):
        both = min(s for s in targets if targets.count(s) > 1)
        named = ", ".join(str(q) for q, s in zip(indices, targets, strict=True) if s == both)
        raise CompilationError(
            f"move() takes qudits {named} to site {both}; a site holds one qudit",
            code="wrong_argument",
        )
    from .controller import ControllerLimitError

    name = getattr(line, "name", None) or "the move line"
    paths = held.paths(tracer)
    distinct = _distinct(paths)
    where = _on(distinct, lambda k: f" on path {k + 1} of {len(distinct)} after measured ifs")
    moving = dict(zip(indices, targets, strict=True))
    place = held.place
    shortest = 0.0
    longest_on = 0
    leaves: list[set[int]] = [set() for _ in indices]
    after: dict[tuple[int, ...], tuple[int, ...]] = {}
    for k, path in enumerate(distinct):
        at = dict(zip(held.qudits, path, strict=True))
        taken = {s: q for q, s in at.items() if q not in moving}
        for q, s in moving.items():
            other = taken.get(s)
            if other is not None:
                raise CompilationError(
                    f"move() of qudit {q} to site {s}, where qudit {other} sits{where(k)}; "
                    "a site holds one qudit: move it away first, or in the same move",
                    code="wrong_argument",
                )
        try:
            need = line.shortest_ns(held.positions, at, dict(moving))
        except ControllerLimitError as e:
            if len(distinct) == 1:
                raise
            raise ControllerLimitError([f"{v}{where(k)}" for v in e.violations]) from None
        if (
            need.__class__ is bool
            or not isinstance(need, numbers.Real)
            or not math.isfinite(need)
            or need < 0
        ):
            raise CompilationError(
                f"{name}.shortest_ns() answered {need!r}; it answers a duration in ns",
                code="wrong_argument",
            )
        if float(need) > shortest:
            shortest = float(need)
            longest_on = k
        for i, q in enumerate(indices):
            leaves[i].add(at[q])
        sites_after = list(path)
        for q, s in moving.items():
            sites_after[place[q]] = s
        after[path] = tuple(sites_after)
    if duration is None:
        duration = shortest
    elif duration + 1e-9 < shortest:
        raise ControllerLimitError(
            [
                f"a move of {_qudits_text(indices)} on {name} lasts {duration:g} ns and "
                f"the line needs at least "
                f"{shortest:g} ns for it{where(longest_on)}; give duration= at least that, "
                "or leave it out"
            ]
        )
    from_sites = tuple(next(iter(s)) if len(s) == 1 else ANY_SITE for s in leaves)
    state = held._one(_merged((after[s], known) for s, known in paths), held[0][1])
    if state is not held[0]:
        held._set(tracer, state)
    return indices, from_sites, float(duration)


__all__ = ["ANY_SITE", "MOST_PATHS", "Sites", "moved", "now", "sites", "system_sites"]
