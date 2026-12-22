# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The controller checks of a program whose long rolled loops the native
walk summarized (``ControllerWalk::summarizeLoop``): the events of one
iteration stand for those of every later one, so each check works on a
loop's body once and counts its copies. A check finds what it finds with
every iteration played, in the same order; past ``LAZY_AFTER`` violations
they are built when read. So is a schedule of more than ``LAZY_AFTER``
events (``Schedule``). Only a check that met such a loop, or such a
schedule, loads this."""

from __future__ import annotations

import bisect
import heapq
import math
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, overload

from ._errors import UnsupportedError, _hide
from .controller import (
    _PLAYED,
    _UNKNOWN_WINDOW,
    WaveformMemoryScope,
    _checks_pulse_lengths,
    _early_windows,
    _exclusive,
    _holder,
    _lease,
    _native_clock,
    _peak_amplitude,
    _pulse_length,
    _returns_on,
    _sample_rates,
    _samples_per_own_cycle,
    _windows_known,
    shape_key,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from fractions import Fraction

    from ._clocks import ClockPlan, ControllerClock
    from ._system import Controller, ControlSystem
    from .compiler import ScheduledKernel

# Up to this many violations are a list, as without summarized loops.
LAZY_AFTER = 10_000
# The copies of loops a check plays one by one, at most: those whose events
# interleave in time with others on one line, or whose feedback depends on a
# readout before the loop.
_MAX_PLAYED = 1 << 20


class UnsyncedError(Exception):
    """A check pairs events of lines that a loop's copies move by different
    periods: the caller walks the program again with only loops of one
    period summarized."""


class _Rep:
    """Copies of the events of ``body``: copy j starts j * ``period``
    cycles after the first, which the events of ``body`` are; or, with
    ``lines``, j times the period of its event's line, ``at`` the line of
    each event of the first copy."""

    __slots__ = ("begin", "end", "copies", "period", "depth", "body", "orig", "lines", "at")

    def __init__(
        self,
        begin: int,
        end: int,
        copies: int,
        period: int,
        depth: int,
        lines: dict[int, int] | None = None,
    ) -> None:
        self.begin, self.end, self.copies = begin, end, copies
        self.period, self.depth = period, depth
        self.lines = lines
        self.at: dict[int, int] = {}
        self.body: list[Any] = []
        self.orig = self

    def keeping(self, body: list[Any]) -> _Rep:
        kept = _Rep(self.begin, self.end, self.copies, self.period, self.depth, self.lines)
        kept.body, kept.orig, kept.at = body, self.orig, self.at
        return kept


def _period(rep: _Rep, lines: Iterable[int]) -> int:
    """The period of *rep*'s copies on *lines*, which they must share."""
    if rep.lines is None:
        return rep.period
    found = {rep.lines[line] for line in lines if line in rep.lines}
    if len(found) > 1:
        raise UnsyncedError
    return found.pop() if found else 0


class _Shift:
    """The cycles a copy starts after the first where the lines of a loop
    move by periods of their own: ``base``, and for the time of the event
    of each index in ``by``, that many more."""

    __slots__ = ("base", "by")

    def __init__(self, base: int, by: dict[int, int]) -> None:
        self.base, self.by = base, by


# The cycles a copy starts after the first: one for every event, or a _Shift.
_Moved = int | _Shift


def _at(piece: int | tuple[int, int], shift: _Moved) -> int:
    """A time of a violation, *piece* (or (time, the index of the event
    whose copy it moves with)), in a copy *shift* after the first."""
    if isinstance(piece, int):
        return piece + (shift if isinstance(shift, int) else shift.base)
    value, key = piece
    if isinstance(shift, int):
        return value + shift
    return value + shift.base + shift.by.get(key, 0)


def _moved(shift: _Moved, offset: int, j: int, period: int | dict[int, int]) -> _Moved:
    """*shift* moved to copy *j* of copies *offset* + j * *period* cycles
    after the first, or by event index *period*."""
    if isinstance(period, int):
        if isinstance(shift, int):
            return shift + offset + j * period
        return _Shift(shift.base + offset + j * period, shift.by)
    base, by = (shift, {}) if isinstance(shift, int) else (shift.base, shift.by)
    moved = dict(by)
    for key, step in period.items():
        moved[key] = moved.get(key, 0) + j * step
    return _Shift(base + offset, moved)


class _Text:
    """A violation: its pieces joined, an int piece shifted by the cycles
    its copy starts after the first; a piece (time, index) by those the
    copy of the event of that index starts after its first."""

    __slots__ = ("pieces",)

    def __init__(self, *pieces: str | int | tuple[int, int]) -> None:
        self.pieces = pieces

    def render(self, shift: _Moved) -> str:
        return "".join(p if isinstance(p, str) else str(_at(p, shift)) for p in self.pieces)


class _Copies:
    """The violations ``parts`` of copies ``first`` to ``count`` - 1 of a
    loop, copy j shifted by ``offset`` + j * ``period`` cycles, or with
    ``period`` by event index, each event's time by j times its own."""

    __slots__ = ("parts", "first", "count", "period", "offset", "inner", "size")

    def __init__(
        self,
        parts: list[Any],
        first: int,
        count: int,
        period: int | dict[int, int],
        offset: int = 0,
    ) -> None:
        self.parts, self.first, self.count = parts, first, count
        self.period, self.offset = period, offset
        self.inner = _length(parts)
        self.size = (count - first) * self.inner


def _length(parts: Sequence[Any]) -> int:
    return sum(p.size if type(p) is _Copies else 1 for p in parts)


def _render(part: Any, shift: _Moved) -> str:
    return part if type(part) is str else part.render(shift)


def _each(parts: Sequence[Any], shift: _Moved) -> Iterator[str]:
    for part in parts:
        if type(part) is _Copies:
            if not part.size:
                continue
            for j in range(part.first, part.count):
                yield from _each(part.parts, _moved(shift, part.offset, j, part.period))
        else:
            yield _render(part, shift)


class Violations(Sequence[str]):
    """The limits a program exceeds, each built when read: the checks of a
    rolled loop's body stand for every iteration it plays. ``len()`` is
    exact; indexing, slicing and iterating give what a list of every
    violation would."""

    __slots__ = ("_parts", "_size")

    def __init__(self, parts: list[Any]) -> None:
        self._parts = parts
        self._size = _length(parts)

    def __len__(self) -> int:
        return self._size

    @overload
    def __getitem__(self, index: int) -> str: ...
    @overload
    def __getitem__(self, index: slice) -> list[str]: ...
    def __getitem__(self, index: int | slice) -> str | list[str]:
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(self._size))]
        k = operator.index(index)
        if k < 0:
            k += self._size
        if not 0 <= k < self._size:
            raise IndexError("violation index out of range")
        parts: Sequence[Any] = self._parts
        shift: _Moved = 0
        while True:
            for part in parts:
                if type(part) is _Copies:
                    if k < part.size:
                        j, k = divmod(k, part.inner)
                        shift = _moved(shift, part.offset, part.first + j, part.period)
                        parts = part.parts
                        break
                    k -= part.size
                elif k == 0:
                    return _render(part, shift)
                else:
                    k -= 1

    def __iter__(self) -> Iterator[str]:
        return _each(self._parts, 0)

    def __repr__(self) -> str:
        return f"<{self._size} controller violations>"


class _Block:
    """Nodes of ``PulseModule.event_tree()``: ops, and loops as (trips,
    their body's block), with where each starts among the events listed."""

    __slots__ = ("items", "offsets", "size")

    def __init__(self, nodes: Sequence[Any]) -> None:
        self.items: list[Any] = []
        self.offsets: list[int] = []
        self.size = 0
        for node in nodes:
            if len(node) == 2:
                body = _Block(node[1])
                size = node[0] * body.size
                if not size:
                    continue
                node = (node[0], body)
            else:
                size = 1
            self.items.append(node)
            self.offsets.append(self.size)
            self.size += size


class Schedule(Sequence[Any]):
    """``ScheduledKernel.schedule`` past ``LAZY_AFTER`` events: each event built when
    read from its op and the iteration of each loop around it, whose start
    is the op's first plus each iteration's shift. ``len()`` is exact;
    indexing, slicing and iterating give what a list of every event would."""

    __slots__ = ("_event", "_root")

    def __init__(self, nodes: Sequence[Any], event: Callable[..., Any]) -> None:
        self._root = _Block(nodes)
        self._event = event

    def __len__(self) -> int:
        return self._root.size

    @overload
    def __getitem__(self, index: int) -> Any: ...
    @overload
    def __getitem__(self, index: slice) -> list[Any]: ...
    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(self._root.size))]
        k = operator.index(index)
        if k < 0:
            k += self._root.size
        if not 0 <= k < self._root.size:
            raise IndexError("schedule index out of range")
        block, at = self._root, []
        while True:
            j = bisect.bisect_right(block.offsets, k) - 1
            item = block.items[j]
            k -= block.offsets[j]
            if len(item) == 2:
                trips, block = item
                i, k = divmod(k, block.size)
                at.append(i)
            else:
                return self._made(item, at)

    def __iter__(self) -> Iterator[Any]:
        return self._each(self._root, [])

    def _each(self, block: _Block, at: list[int]) -> Iterator[Any]:
        for item in block.items:
            if len(item) == 2:
                trips, body = item
                at.append(0)
                for i in range(trips):
                    at[-1] = i
                    yield from self._each(body, at)
                at.pop()
            else:
                yield self._made(item, at)

    def _made(self, op: tuple[Any, ...], at: Sequence[int]) -> Any:
        kind, line, qudit, start, duration, shifts = op
        if start is not None:
            start += sum(i * s for i, s in zip(at, shifts, strict=True) if s is not None)
        return self._event(kind, line, qudit, start, duration)

    def latest_end(self, timed_only: bool = False) -> int | None:
        """The latest end of an event, or ``None`` when some event has no
        start or duration yet; with *timed_only*, the latest end of those
        that have both."""
        end = 0
        work: list[tuple[_Block, tuple[int, ...]]] = [(self._root, ())]
        while work:
            block, trips = work.pop()
            for item in block.items:
                if len(item) == 2:
                    work.append((item[1], (*trips, item[0])))
                    continue
                _, _, _, start, duration, shifts = item
                if start is None or duration is None:
                    if timed_only:
                        continue
                    return None
                # Each loop's iterations shift the op alike: the latest takes
                # each loop's last iteration that moves it later.
                late = sum(
                    (t - 1) * s
                    for t, s in zip(trips, shifts, strict=True)
                    if s is not None and s > 0
                )
                end = max(end, start + late + duration)
        return end

    def __repr__(self) -> str:
        return f"<{self._root.size} scheduled events>"


def schedule_of(tree: Sequence[Any], event: Callable[..., Any]) -> Schedule:
    """The schedule ``PulseModule.event_tree()`` gave as a tree: its nodes
    alone, or its nodes with the functions its calls run and the qudit of
    each line."""
    if len(tree) == 1:
        return Schedule(tree[0], event)
    # Read only for a module with calls: a program without calls defines
    # no class for them.
    from ._call_schedule import CallSchedule

    return CallSchedule(tree[0], event, tree[1], tree[2])


def _tree(
    events: Sequence[Mapping[str, Any]],
    repeats: Sequence[Sequence[int]],
    periods: Sequence[Sequence[int]] = (),
) -> tuple[list[Any], list[tuple[_Rep, ...]]]:
    """The indices of *events* with their repeats as nested nodes, and the
    repeats each event lies in, outermost first; *periods* the (repeat,
    line, period) of repeats whose lines have periods of their own."""
    count = len(events)
    lines: dict[int, dict[int, int]] = {}
    for index, line, period in periods:
        lines.setdefault(index, {})[line] = period
    reps = sorted(
        (
            _Rep(r[0], r[1], r[2], r[3], r[4], lines.get(k, {}) if r[3] < 0 else None)
            for k, r in enumerate(repeats)
            if r[1] > r[0]
        ),
        key=lambda r: (r.begin, -r.end),
    )
    for rep in reps:
        if rep.lines is not None:
            # A classical call's submit or answer, i events into the body, is
            # on a line of its own, kCallLine - i (ControllerEventWalk).
            for i in range(rep.begin, rep.end):
                event = events[i]
                call = event["kind"] in ("submit", "answer")
                rep.at[i] = -(1 << 62) - (i - rep.begin) if call else event["line"]
    chains: list[tuple[_Rep, ...]] = [()] * count
    at = 0

    def build(lo: int, hi: int, chain: tuple[_Rep, ...]) -> list[Any]:
        nonlocal at
        nodes: list[Any] = []
        i = lo
        while i < hi:
            if at < len(reps) and reps[at].begin == i and reps[at].end <= hi:
                rep = reps[at]
                at += 1
                rep.body = build(rep.begin, rep.end, chain + (rep,))
                nodes.append(rep)
                i = rep.end
            else:
                chains[i] = chain
                nodes.append(i)
                i += 1
        return nodes

    return build(0, count, ()), chains


def _keep(nodes: list[Any], keep: Callable[[int], bool]) -> list[Any]:
    kept: list[Any] = []
    for node in nodes:
        if type(node) is int:
            if keep(node):
                kept.append(node)
        else:
            body = _keep(node.body, keep)
            if body:
                kept.append(node.keeping(body))
    return kept


def _split(nodes: list[Any], key: Callable[[int], Any]) -> dict[Any, list[Any]]:
    """``_keep`` of *nodes* for each value *key* gives an event other than
    ``None``, keeping the events it gives that value, in one pass."""
    split: dict[Any, list[Any]] = {}
    for node in nodes:
        if type(node) is int:
            found = key(node)
            if found is not None:
                split.setdefault(found, []).append(node)
        else:
            for found, body in _split(node.body, key).items():
                split.setdefault(found, []).append(node.keeping(body))
    return split


def _count(nodes: list[Any]) -> int:
    return sum(1 if type(n) is int else n.copies * _count(n.body) for n in nodes)


def _events_of(nodes: list[Any]) -> Iterator[int]:
    for node in nodes:
        if type(node) is int:
            yield node
        else:
            yield from _events_of(node.body)


def _each_event(
    nodes: list[Any], make: Callable[[int], Any], lines: Iterable[int] | None = None
) -> list[Any]:
    """The violation *make* gives for each event of *nodes* (or ``None``),
    in program order; their events are on *lines*, else each on its own."""
    parts: list[Any] = []
    for node in nodes:
        if type(node) is int:
            part = make(node)
            if part is not None:
                parts.append(part)
        else:
            made: list[int] = []

            def making(i: int, made: list[int] = made) -> Any:
                part = make(i)
                if part is not None:
                    made.append(i)
                return part

            body = _each_event(node.body, making, lines)
            if body:
                if lines is not None:
                    on: Iterable[int] = lines
                else:
                    on = {node.at[i] for i in made} if node.lines is not None else ()
                parts.append(_Copies(body, 0, node.copies, _period_of(node, on, made)))
    return parts


def _period_of(rep: _Rep, lines: Iterable[int], made: Iterable[int]) -> int | dict[int, int]:
    """The period of *rep*'s copies on *lines*, else (lines of different
    periods) that of the line of each event of *made*, the indices of the
    events whose violations it repeats, which tag their times."""
    try:
        return _period(rep, lines)
    except UnsyncedError:
        assert rep.lines is not None
        return {i: rep.lines.get(rep.at[i], 0) for i in made}


class _Budget:
    def __init__(self) -> None:
        self.left = _MAX_PLAYED

    def spend(self, copies: int) -> None:
        self.left -= copies
        if self.left < 0:
            raise ValueError(
                f"the controller check plays more than {_MAX_PLAYED} copies of rolled loops "
                "one by one, whose events interleave with others on one line or depend on a "
                "readout before the loop; give the loops fewer iterations"
            )


def joined(first: Sequence[str], then: Sequence[str]) -> Sequence[str]:
    """The violations *first*, then *then*: a list when both are, else
    built when read."""
    if type(first) is list and type(then) is list:
        return [*first, *then]
    return Violations(
        [
            *(first._parts if isinstance(first, Violations) else first),
            *(then._parts if isinstance(then, Violations) else then),
        ]
    )


def walked_copies(
    events: Sequence[Mapping[str, Any]],
    repeats: Sequence[Sequence[int]],
    periods: Sequence[Sequence[int]] = (),
    unsynced: bool = False,
) -> int:
    """The copies of rolled loops a walk of every iteration plays: of each
    loop of *repeats*, its copies times those of the loops around it. With
    *unsynced*, of the loops whose lines move by periods of their own
    alone, which a walk that summarizes only loops of one period plays."""
    tree, _ = _tree(events, repeats, periods)

    def count(nodes: list[Any], times: int) -> int:
        total = 0
        for node in nodes:
            if type(node) is not int:
                if unsynced and node.lines is None:
                    # Summarized by that walk: its body is listed once.
                    total += count(node.body, times)
                    continue
                inner = times * int(node.copies)
                total += inner + count(node.body, inner)
        return total

    return count(tree, 1)


def refuse_past_budget(copies: int) -> None:
    """Stop a check that would walk *copies* of rolled loops one by one when
    they are more than a check plays (``_MAX_PLAYED``): walking them takes
    time and memory in proportion to them."""
    if copies > _MAX_PLAYED:
        raise UnsupportedError(
            f"the controller check would play {copies} copies of rolled loops one by one, more "
            f"than the {_MAX_PLAYED} it plays: their events interleave with others on one line "
            "or depend on a readout before the loop, so they cannot be counted from one copy; "
            "give the loops fewer iterations"
        )


# An event of a check: (index, shift in cycles, the copies it is in).
_At = tuple[int, int, tuple[Any, ...]]


class _Pairs:
    """Each event of a line with the latest earlier one it can follow on
    one path (``controller._pairs``), a loop's copies alike."""

    def __init__(
        self,
        events: Sequence[Mapping[str, Any]],
        pair: Callable[..., Any],
        budget: _Budget,
        lines: Iterable[int],
    ) -> None:
        self.events, self.pair, self.budget = events, pair, budget
        self.lines = tuple(lines)
        self.windows: dict[int, tuple[int, int]] = {}

    def period(self, rep: _Rep) -> int:
        return _period(rep, self.lines)

    def window(self, node: Any) -> tuple[int, int]:
        """The first and last start of *node* (all its copies)."""
        if type(node) is int:
            start = self.events[node]["start_cycles"]
            return start, start
        found = self.windows.get(id(node))
        if found is None:
            lo, hi = self.body_window(node)
            found = self.windows[id(node)] = (lo, hi + (node.copies - 1) * self.period(node))
        return found

    def body_window(self, rep: _Rep) -> tuple[int, int]:
        spans = [self.window(child) for child in rep.body]
        return min(s[0] for s in spans), max(s[1] for s in spans)

    def ordered(self, items: list[tuple[Any, int, tuple[Any, ...]]]) -> list[Any]:
        """*items* in start order, a repeat a block of copies that each come
        whole; one that does not is played copy by copy."""
        while True:
            spans = [self.window(node) for node, _, _ in items]
            order = sorted(range(len(items)), key=lambda k: (spans[k][0] + items[k][1], k))
            bad = None
            for k in order:
                node = items[k][0]
                if type(node) is not int:
                    lo, hi = self.body_window(node)
                    if hi - lo > self.period(node):
                        bad = k
                        break
            if bad is None:
                for a, b in zip(order, order[1:], strict=False):
                    hi = spans[a][1] + items[a][1]
                    lo = spans[b][0] + items[b][1]
                    if hi > lo or (hi == lo and a > b):
                        bad = a if type(items[a][0]) is not int else b
                        break
            if bad is None:
                return [items[k] for k in order]
            node, dt, path = items[bad]
            self.budget.spend(node.copies)
            items = (
                items[:bad]
                + [
                    (child, dt + j * self.period(node), path + ((id(node.orig), j),))
                    for j in range(node.copies)
                    for child in node.body
                ]
                + items[bad + 1 :]
            )

    def apart(self, a: _At, b: _At) -> bool:
        """Whether events *a* and *b* lie in different arms of one branch
        execution: never in two copies of one loop, which share the arms of
        the branches around it and run those in it apart."""
        for x, y in zip(a[2], b[2], strict=False):
            if x != y:
                if (x if type(x) is int else x[0]) == (y if type(y) is int else y[0]):
                    return False
                break
        return _exclusive(self.events[a[0]], self.events[b[0]])

    def walk(
        self, items: list[tuple[Any, int, tuple[Any, ...]]], seen: list[_At]
    ) -> tuple[list[Any], _At | None]:
        """The pairs of *items* after the events *seen* (in start order,
        which *items* are appended to), and the last of them. An event's
        mate is the latest one seen that is not in another arm of a branch
        execution it is in, a loop in an arm too."""
        events = self.events
        parts: list[Any] = []
        last = seen[-1] if seen else None
        for node, dt, path in self.ordered(items):
            if type(node) is int:
                event = events[node]
                at = (node, dt, path)
                for mate in reversed(seen):
                    if not self.apart(mate, at):
                        part = self.pair(events[mate[0]], mate[1], event, dt)
                        if part is not None:
                            parts.append(part)
                        break
                last = at
                seen.append(at)
                continue
            rid, depth = id(node.orig), len(path)
            inner = path + (rid,)
            first, last = self.walk([(child, dt, inner) for child in node.body], seen)
            parts.extend(first)
            assert last is not None
            if node.copies > 1:
                period = self.period(node)
                # A copy follows the last event of the copy before it.
                again, end = self.walk(
                    [(child, 0, inner) for child in node.body],
                    [(last[0], last[1] - dt - period, _copied(last[2], depth, (rid, -1)))],
                )
                if again:
                    parts.append(_Copies(again, 1, node.copies, period, dt))
                assert end is not None
                last = (
                    end[0],
                    dt + (node.copies - 1) * period + end[1],
                    _copied(end[2], depth, (rid, node.copies - 1)),
                )
                seen.append(last)
        return parts, last


# A readout that holds a detector: (minus when it frees it, its place in
# start order, the readout, and for one before a loop that is held against
# several of its copies, the cycles it starts after its event: its times
# do not move with the copies).
_Lease = tuple[int, int, _At, int | None]
# Events to check: an event, or copies ``first`` to ``first + count`` - 1 of
# loops in step, as (node, shift in cycles, the copies it is in, first,
# count, its place in the program: of its parents and itself, the index of
# its first event and, of a loop, the copy).
_Item = tuple[Any, int, tuple[Any, ...], int, int, tuple[int, ...]]
# The places of the leases a copy is given: an earlier readout, then those
# of the copy before, then its own.
_EARLIER, _BEFORE = -(1 << 60), -(1 << 40)


class _Walk(_Pairs):
    """``_Pairs`` that notes the two events it pairs next (``at``),
    which ``_run_time_spacing.rolled``'s spacing reads."""

    at: tuple[Any, Any] = ((), ())

    def apart(self, a: _At, b: _At) -> bool:
        if super().apart(a, b):
            return True
        self.at = (a, b)
        return False


class _Group:
    """Loops of one period that run beside each other, in step: copy c of
    the group is copy ``base`` + c of each of ``members``, which are (loop,
    shift in cycles, the copies it is in, base, its place in the program).
    ``lo`` and ``hi`` are the first and last start of the group's copy 0."""

    __slots__ = ("members", "period", "lo", "hi")

    def __init__(self, members: list[tuple[_Rep, int, tuple[Any, ...], int, tuple[int, ...]]]):
        self.members = members
        self.period = 0
        self.lo = self.hi = 0


class _Held(_Pairs):
    """Each readout of a detector that starts while an earlier one holds it
    on a path they share, with the one that frees it last
    (``controller._busy``), a loop's copies alike: readouts held *hold*
    cycles past their end. ``pair`` gives the violation of a readout and the
    one that holds the detector (event, shift; the cycles that one starts
    after its event when its times do not move with the copies; and the
    index of the readout, which its times carry)."""

    def __init__(
        self,
        events: Sequence[Mapping[str, Any]],
        pair: Callable[..., Any],
        budget: _Budget,
        lines: Iterable[int],
        hold: int,
    ) -> None:
        super().__init__(events, pair, budget, lines)
        self.hold = hold
        self.count = 0

    def group(
        self, members: list[tuple[_Rep, int, tuple[Any, ...], int, tuple[int, ...]]]
    ) -> _Group:
        group = _Group(members)
        loop = members[0][0]
        group.period = period = self.period(loop)
        spans = []
        for node, dt, _, base, _ in members:
            lo, hi = self.body_window(node)
            spans.append((lo + dt + base * period, hi + dt + base * period))
        group.lo, group.hi = min(lo for lo, _ in spans), max(hi for _, hi in spans)
        return group

    def items(
        self, nodes: Sequence[Any], dt: int, path: tuple[Any, ...], where: tuple[int, ...]
    ) -> list[_Item]:
        """*nodes*, each whole, *dt* cycles after their first copy, in the
        copies *path*, at *where* in the program."""
        return [
            (n, dt, path, 0, 1, (*where, n))
            if type(n) is int
            else (
                self.group([(n, dt, path, 0, (*where, n.begin))]),
                0,
                path,
                0,
                n.copies,
                (*where, n.begin, 0),
            )
            for n in nodes
        ]

    def span(self, item: _Item) -> tuple[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]]:
        """The first and last start of *item*, each with its place in the
        program, which orders events that start together."""
        node, dt, _, first, count, where = item
        if type(node) is int:
            start = self.events[node]["start_cycles"] + dt
            return (start, where), (start, where)
        period = node.period
        if len(node.members) > 1:
            # Loops in step are around the events between them in the
            # program: one that starts with theirs is ordered in the copy.
            low = min(member[4] for member in node.members)
            high = max(member[4] for member in node.members)
            return (
                (node.lo + first * period, (*low, first)),
                (node.hi + (first + count - 1) * period, (*high, first + count)),
            )
        return (node.lo + first * period, where), (node.hi + (first + count - 1) * period, where)

    def copy(self, item: _Item, c: int) -> list[_Item]:
        """The body of copy *c* of the loops of *item*."""
        group = item[0]
        found: list[_Item] = []
        for node, dt, path, base, where in group.members:
            at = base + c
            inner = (*path, (id(node.orig), at))
            found.extend(self.items(node.body, dt + at * group.period, inner, (*where, at)))
        return found

    def body(self, item: _Item) -> list[_Item]:
        """The body of the loops of *item* where copy 0 is: it stands for
        copy c, c periods on."""
        group = item[0]
        found: list[_Item] = []
        for node, dt, path, base, where in group.members:
            inner = (*path, id(node.orig))
            found.extend(self.items(node.body, dt + base * group.period, inner, (*where, base)))
        return found

    def arranged(self, items: list[_Item]) -> list[_Item]:
        """*items* in start order, a loop a block of copies that each come
        whole. Copies that do not are played one by one. A loop that an
        event starts in is cut there, into the copies before it and those
        after it; loops of one period that run beside each other become
        one loop of both, in step."""
        # By first start: (first start and place, last, the item).
        ahead = [(*self.span(item), item) for item in items]
        heapq.heapify(ahead)
        ordered: list[_Item] = []
        while ahead:
            _, last, item = heapq.heappop(ahead)
            node, _, _, first, count, _ = item
            pieces: list[_Item] | None = None
            if type(node) is not int and count > 1 and node.hi - node.lo > node.period:
                self.budget.spend(count)
                pieces = [i for c in range(first, first + count) for i in self.copy(item, c)]
            elif ahead and last > ahead[0][0]:
                other = ahead[0][2]
                pieces = self.joined(item, other)
                if pieces is not None:
                    heapq.heappop(ahead)
                elif type(other[0]) is int:
                    pieces = self.cut(item, ahead[0][0][0])
                    if len(pieces) == 1 and pieces[0][3:5] == (first, count):
                        # Nothing cut: its first copy is opened, so that
                        # there is less to order each time.
                        pieces = self.opened(item)
                elif other[0].period > node.period:
                    # Loops that are not in step: the one of the longer
                    # period gives its first copy, which the other may run
                    # in step with what is in.
                    heapq.heappop(ahead)
                    pieces = [item, *self.opened(other, last[0])]
                else:
                    pieces = self.opened(item, self.span(other)[1][0])
            if pieces is None:
                ordered.append(item)
            else:
                for piece in pieces:
                    heapq.heappush(ahead, (*self.span(piece), piece))
        return ordered

    def joined(self, item: _Item, other: _Item) -> list[_Item] | None:
        """The loops of *item* and those of *other*, which start beside
        them, as one loop of both in step, with the copies of either that
        the other does not run beside; ``None`` when they are not loops of
        one period, or when the copies of one do not each come whole
        beside those of the other."""
        node, _, path, first, count, where = item
        beside, _, _, start, copies, place = other
        if type(beside) is int or beside.period != node.period:
            return None
        period = node.period
        # The copy that starts last before the others' first, or with it.
        begins = beside.lo + start * period
        mine = max((begins - node.lo) // period, first)
        both = min(first + count - mine, copies)
        if both <= 0:
            return None
        members = [(n, dt, at, base + mine, w) for n, dt, at, base, w in node.members]
        members += [(n, dt, at, base + start, w) for n, dt, at, base, w in beside.members]
        group = self.group(members)
        if group.hi - group.lo >= period:
            return None
        pieces: list[_Item] = [(group, 0, path, 0, both, (*where[:-1], mine))]
        if mine > first:
            pieces.append((node, 0, path, first, mine - first, (*where[:-1], first)))
        if first + count > mine + both:
            pieces.append(
                (
                    node,
                    0,
                    path,
                    mine + both,
                    first + count - mine - both,
                    (*where[:-1], mine + both),
                )
            )
        if copies > both:
            pieces.append(
                (beside, 0, path, start + both, copies - both, (*place[:-1], start + both))
            )
        return pieces

    def opened(self, item: _Item, until: int | None = None) -> list[_Item]:
        """The body of the first copy that *item* has of its loops, and
        the copies after it. Beside loops they are not in step with, whose
        last event starts at *until*, each copy that starts before then is
        opened in its turn: more of them than are played stop the check
        here."""
        node, dt, path, first, count, where = item
        if until is not None:
            beside = min(count, (until - node.lo) // node.period - first + 1)
            if beside > self.budget.left:
                self.budget.spend(beside)
        self.budget.spend(1)
        pieces = self.copy(item, first)
        if count > 1:
            pieces.append((node, dt, path, first + 1, count - 1, (*where[:-1], first + 1)))
        return pieces

    def cut(self, item: _Item, start: int) -> list[_Item]:
        """The loops of *item* around an event that starts in them at
        *start*: the copies before it, the body of each copy that it
        starts in, and the copies after."""
        node, dt, path, first, count, where = item
        period = node.period
        end = first + count
        # The copies that start their last event before the event starts,
        # and those that start their first after it, of the copies it has:
        # a copy's last event can start a whole period after its first, with
        # the next copy, so the copy before the first that is left may
        # count as not before, and one past the last as not after. A copy
        # between is opened: the order of its events and this one is theirs
        # to find.
        before = max((start - node.hi - 1) // period + 1, first)
        after = min((start - node.lo) // period + 1, end)
        pieces: list[_Item] = []
        if before > first:
            pieces.append((node, dt, path, first, before - first, (*where[:-1], first)))
        if after > before:
            self.budget.spend(after - before)
            for c in range(before, after):
                pieces.extend(self.copy(item, c))
        if end > after:
            pieces.append((node, dt, path, after, end - after, (*where[:-1], after)))
        return pieces

    def keep(self, leases: list[_Lease], lease: _Lease) -> None:
        """*lease* among *leases*, the longest held first. A readout
        without conditions is on every path: what it outlasts is never
        looked at again, so it is the last kept."""
        events = self.events
        if leases and lease > leases[-1] and not events[leases[-1][2][0]]["conditions"]:
            return
        if events[lease[2][0]]["conditions"]:
            bisect.insort(leases, lease)
        else:
            del leases[bisect.bisect_left(leases, lease) :]
            leases.append(lease)

    def reach(self, leases: list[_Lease], group: _Group, after: int) -> list[_Lease]:
        """Those of *leases* that free the detector later than *after* and
        that a readout of the loops of *group* can share a path with, the
        longest held first: of one loop, whose readouts share their paths
        with the same readouts outside it, the first of them alone."""
        body = [
            (i, 0, (*path, id(node.orig)))
            for node, _, path, _, _ in group.members
            for i in _events_of(node.body)
        ]
        found: list[_Lease] = []
        for lease in leases:
            if -lease[0] <= after:
                break
            if not all(self.apart(lease[2], at) for at in body):
                found.append(lease)
                if len(group.members) == 1:
                    break
        return found

    def held(self, items: list[_Item], leases: list[_Lease]) -> tuple[list[Any], list[_Lease]]:
        """The violations of *items* after the readouts of *leases*, which
        *items* are added to, and the leases of *items*: of a loop, those
        of its last copy."""
        events = self.events
        parts: list[Any] = []
        made: list[_Lease] = []
        for item in self.arranged(items):
            node, dt, path = item[0], item[1], item[2]
            if type(node) is not int:
                found, last = self.loop(item, leases)
                parts.extend(found)
                made.extend(last)
                continue
            event = events[node]
            at = (node, dt, path)
            start = event["start_cycles"] + dt
            conditional = bool(event["conditions"])
            for held, _, mate, fixed in leases:
                if -held <= start:
                    break
                if not conditional or not self.apart(mate, at):
                    parts.append(self.pair(events[mate[0]], mate[1], event, dt, fixed, node))
                    break
            lease: _Lease = (-(event["end_cycles"] + dt + self.hold), self.count, at, None)
            self.count += 1
            self.keep(leases, lease)
            made.append(lease)
        return parts, made

    def loop(self, item: _Item, leases: list[_Lease]) -> tuple[list[Any], list[_Lease]]:
        """``held`` of the copies that *item* has of its loops. The first
        is held against *leases*. Each later one follows the readouts of
        the copy before it, so one copy stands for them all; while earlier
        readouts of *leases* still hold the detector, the copies are taken
        in runs through which each of those meets the same readouts of a
        copy in the same order."""
        group, _, _, first, count, _ = item
        period = group.period
        end = first + count
        single = len(group.members) == 1

        def moved(lease: _Lease, by: int, c: int | None, place: int) -> _Lease:
            # The lease *by* cycles on, in copy *c* of the group: the copy
            # before the one that stands for all when *c* is ``None``.
            index, shift, at = lease[2]
            depth, rid, base = next(
                (len(path), id(node.orig), base)
                for node, _, path, base, _ in group.members
                if len(at) > len(path)
                and at[: len(path)] == path
                and id(node.orig)
                in (at[len(path)], at[len(path)][0] if type(at[len(path)]) is tuple else None)
            )
            copy = (rid, -1 if c is None else base + c)
            return (lease[0] - by, place, (index, shift + by, _copied(at, depth, copy)), None)

        def lasting(made: list[_Lease]) -> list[_Lease]:
            # The readouts of one loop share their paths with the same
            # readouts outside a copy: the longest held stands for them.
            return [min(made)] if single and made else made

        earlier = self.reach(leases, group, group.lo + (first + 1) * period) if count > 1 else []
        parts, made = self.held(self.copy(item, first), leases)
        if count == 1:
            return parts, made
        seeds = [
            moved(lease, -(first + 1) * period, None, _BEFORE + k)
            for k, lease in enumerate(lasting(made))
        ]
        body = self.body(item)
        flat = all(type(child[0]) is int for child in body)
        inside = [i for node, _, _, _, _ in group.members for i in _events_of(node.body)]
        c = first + 1
        while c < end:
            # The earlier readouts that hold the detector into copy c. One
            # loop's copy before shares every path of this one: what it
            # outlasts is never looked at again.
            least = max(group.lo, -seeds[0][0] - 1) if single and seeds else group.lo
            still = [lease for lease in earlier if -lease[0] - c * period > least]
            if not still:
                break
            given: list[_Lease] = []
            for k, lease in enumerate(still):
                index, shift, at = lease[2]
                stays = shift if lease[3] is None else lease[3]
                mate: _Lease = (
                    lease[0] + c * period,
                    _EARLIER + k,
                    (index, shift - c * period, at),
                    stays,
                )
                self.keep(given, mate)
            for seed in seeds:
                self.keep(given, seed)
            again, made = self.held(body, given)
            run = end
            if period > 0:
                # The first copy in which one of them frees the detector
                # before a readout it frees it after now does: of this copy
                # or of the copy before, which every readout that it still
                # outlasts follows.
                frees = [-seed[0] for seed in seeds] + [-lease[0] for lease in made]
                longest = max(frees)
                for lease in still:
                    free = -lease[0]
                    if flat:
                        for other in frees:
                            if free - c * period >= other:
                                run = min(run, (free - other) // period + 1)
                    elif free - c * period >= longest:
                        # It outlasts every readout of the copy, loops in it
                        # too, as long as it outlasts the longest held.
                        run = min(run, (free - longest) // period + 1)
                    else:
                        run = c + 1
            if again:
                parts.append(_Copies(again, c, run, dict.fromkeys(inside, period), 0))
            seeds = [
                moved(lease, -period, None, _BEFORE + k) for k, lease in enumerate(lasting(made))
            ]
            c = run
        if c < end:
            given = []
            for seed in seeds:
                self.keep(given, seed)
            again, made = self.held(body, given)
            if again:
                parts.append(_Copies(again, c, end, period, 0))
        final = []
        for lease in lasting(made):
            final.append(moved(lease, (end - 1) * period, end - 1, self.count))
            self.count += 1
            self.keep(leases, final[-1])
        return parts, final


def _copied(path: tuple[Any, ...], depth: int, copy: tuple[int, int]) -> tuple[Any, ...]:
    """*path* with its loop at *depth* in copy *copy* (its id, copy)."""
    return (*path[:depth], copy, *path[depth + 1 :])


def _rolled_loops(
    nodes: list[Any], events: Sequence[Mapping[str, Any]]
) -> list[tuple[int, int, int]]:
    """``controller._rolled_loops`` of the events of *nodes*, every copy."""
    loops: list[list[int]] = []
    previous = -1

    def scan(nodes: list[Any]) -> None:
        nonlocal previous
        for node in nodes:
            if type(node) is int:
                e = events[node]
                iteration = e["iteration"]
                if not iteration:
                    previous = -1
                    continue
                if previous < 0 or iteration[0] < previous:
                    loops.append([0, e["start_cycles"], 0])
                loop = loops[-1]
                loop[0] = max(loop[0], iteration[0] + 1)
                loop[2] += any(iteration)
                previous = iteration[0]
                continue
            scan(node.body)
            rest = node.copies - 1
            if rest:
                loop = loops[-1]
                loop[2] += rest * _count(node.body)
                if node.depth == 0:
                    previous += rest
                    loop[0] = max(loop[0], previous + 1)

    scan(nodes)
    return [(trips, start, extra) for trips, start, extra in loops if extra]


def violations(
    lowered: ScheduledKernel,
    events: Sequence[Mapping[str, Any]],
    repeats: Sequence[Sequence[int]],
    limits: Controller,
    lines: Sequence[Mapping[str, Any]],
    unresolved: list[str] | None,
    sample_rate: tuple[float, float] | None = None,
    periods: Sequence[Sequence[int]] = (),
    own: ControllerClock | None = None,
    off: Sequence[tuple[int, int, int]] = (),
    natives: Sequence[int] | None = None,
) -> list[str] | Violations:
    """``controller._violations`` of the events of a summarizing walk
    (``parts``)."""
    return finished(
        parts(
            lowered,
            events,
            repeats,
            limits,
            lines,
            unresolved,
            sample_rate,
            periods,
            own,
            off,
            natives,
        )
    )


def finished(found: list[Any]) -> list[str] | Violations:
    """The violations of *found*, parts of ``parts``: a list, or past
    ``LAZY_AFTER`` built when read."""
    if _length(found) <= LAZY_AFTER:
        return list(_each(found, 0))
    return Violations(found)


class _Labeled:
    """A violation of one controller of several: ``label``, then ``part``."""

    __slots__ = ("label", "part")

    def __init__(self, label: str, part: Any) -> None:
        self.label, self.part = label, part

    def render(self, shift: _Moved) -> str:
        return self.label + _render(self.part, shift)


def labeled(found: list[Any], label: str) -> list[Any]:
    """The parts *found* of ``parts``, each violation after *label*."""
    out: list[Any] = []
    for part in found:
        if type(part) is _Copies:
            out.append(
                _Copies(
                    labeled(part.parts, label), part.first, part.count, part.period, part.offset
                )
            )
        elif type(part) is str:
            out.append(label + part)
        else:
            out.append(_Labeled(label, part))
    return out


def _timeouts(
    lowered: ScheduledKernel, events: Sequence[Mapping[str, Any]], tree: list[Any]
) -> list[Any]:
    """The waits for an answer among *events* that have a timeout, for a
    controller that cannot stop waiting."""
    functions = {fn.name: fn for fn in lowered.classical}

    def timeout(i: int) -> _Text | None:
        event = events[i]
        if event["kind"] != "answer":
            return None
        fn = functions.get(event["function"])
        if event["wait"] != "timeout" and (fn is None or fn.latency_mode != "timeout"):
            return None
        return _Text(
            f"the wait for {event['function']} at ",
            (event["start_cycles"], i),
            " has a timeout; the controller cannot stop waiting for an answer, so take it "
            "with result() (no timeout)",
        )

    return _each_event(tree, timeout)


class Shared:
    """What ``parts`` of the controllers of one control system share, made
    once for all of them: the tree of the system's events with the loops
    each lies in; by controller, the pulses it plays (``owner`` gives the
    controller of an event that is played or a probe, else ``None``); and the waits
    with a timeout, the same for every controller that cannot stop
    waiting."""

    __slots__ = ("tree", "chains", "timed", "owner", "_timeouts")

    def __init__(
        self,
        events: Sequence[Mapping[str, Any]],
        repeats: Sequence[Sequence[int]],
        periods: Sequence[Sequence[int]],
        owner: Callable[[int], int | None],
    ) -> None:
        self.tree, self.chains = _tree(events, repeats, periods)
        self.owner = owner
        # A probe is its controller's (``owner``) for the detectors its
        # windows hold; the checks of drives and readouts leave it out.
        self.timed: dict[int, list[Any]] = _split(
            self.tree, lambda i: None if events[i]["kind"] == "probe" else owner(i)
        )
        self._timeouts: list[Any] | None = None

    def timeouts(self, lowered: ScheduledKernel, events: Sequence[Mapping[str, Any]]) -> list[Any]:
        if self._timeouts is None:
            self._timeouts = _timeouts(lowered, events, self.tree)
        return self._timeouts


def parts(
    lowered: ScheduledKernel,
    events: Sequence[Mapping[str, Any]],
    repeats: Sequence[Sequence[int]],
    limits: Controller,
    lines: Sequence[Mapping[str, Any]],
    unresolved: list[str] | None,
    sample_rate: tuple[float, float] | None = None,
    periods: Sequence[Sequence[int]] = (),
    own: ControllerClock | None = None,
    off: Sequence[tuple[int, int, int]] = (),
    natives: Sequence[int] | None = None,
    whole: Shared | None = None,
    index: int | None = None,
) -> list[Any]:
    """``controller._violations`` of the events of a summarizing walk, as
    violations and the copies of a loop's (``finished`` lists them), with
    *sample_rate* (made, plays) when a line plays samples made for another
    rate (``controller._sample_rate_violations``), and *periods* the line
    periods of its unsynced loops; in the cycles of *own*, when the walk
    counted them, with *off* its events off the grid, and *natives* by event
    the runtime qudit whose own frequency its tone plays, or -1.
    ``UnsyncedError`` when a check pairs events of lines of different
    periods. With *whole*, for controller *index* of a control system:
    the pulses it plays among *events*, which are the whole system's."""
    mine: Callable[[int], bool] | None = None
    if whole is None:
        tree, chains = _tree(events, repeats, periods)
        timed = _keep(
            tree, lambda i: events[i]["kind"] in _PLAYED and events[i]["end_cycles"] is not None
        )
    else:
        assert index is not None
        tree, chains = whole.tree, whole.chains
        timed = whole.timed.get(index, [])
        owner = whole.owner

        def mine(i: int) -> bool:
            return owner(i) == index

    budget = _Budget()
    found: list[Any] = []
    if off:
        assert own is not None
        found.extend(_off_grid(tree, events, lines, own, off))
    most = limits.max_pulses
    if most is not None:
        total = _count(timed)
        if limits._runs_loops:
            held = sum(1 for i in timed if type(i) is int and not any(events[i]["iteration"]))
            if held > most:
                found.append(
                    f"{held} drives and readouts, a rolled loop's body counted once; the "
                    f"controller holds at most {most}"
                )
        elif total > most:
            text = f"{total} drives and readouts; the controller plays at most {most}"
            loops = _rolled_loops(timed, events)
            if loops:
                grown = "; ".join(
                    f"the loop of {trips} iterations from cycle {start} plays {extra} more"
                    for trips, start, extra in loops
                )
                text += (
                    ". It does not support 'loop', so rolled loops are unrolled for it: " + grown
                )
            found.append(text)
    issue, gap = limits.instruction_cycles, limits.instruction_cycles + limits.min_idle_cycles
    num, den = _samples_per_own_cycle(limits, lowered.quantum_system.clock_ghz)
    on_lines = sorted({events[i]["line"] for i in _events_of(timed)})
    shared = limits.waveform_memory is WaveformMemoryScope.SHARED
    stored: dict[Any, int] = {}
    stored_each = 0
    unknown_stored = 0

    def spacing(
        previous: Mapping[str, Any], dp: int, event: Mapping[str, Any], de: int
    ) -> _Text | None:
        distance = event["start_cycles"] + de - previous["start_cycles"] - dp
        if distance == issue or distance >= gap:
            return None
        return _Text(
            f"line {event['line']}: {event['kind']} at ",
            event["start_cycles"] + de,
            f" starts {distance} cycles after the {previous['kind']} at ",
            previous["start_cycles"] + dp,
            f"; the controller needs exactly {issue} or at least {gap}",
        )

    if lowered.classical and limits.min_idle_cycles > 1:
        # A wait whose length a run gives can start two operations of a
        # line further apart than the lowest lengths do.
        from ._run_time_spacing import rolled

        found.extend(
            rolled(lowered, events, chains, timed, on_lines, lines, own, budget, issue, gap)
        )
    for line in on_lines:
        items = _keep(timed, lambda i: events[i]["line"] == line)  # noqa: B023
        found.extend(
            _Pairs(events, spacing, budget, (line,)).walk([(n, 0, ()) for n in items], [])[0]
        )
        templates = list(_events_of(items))
        if limits.max_frequencies_per_line is not None:
            tones = {
                events[i]["frequency_hz"]
                for i in templates
                if events[i].get("frequency_hz") is not None
            }
            if len(tones) > limits.max_frequencies_per_line:
                found.append(
                    f"line {line}: {len(tones)} tone frequencies; the controller holds "
                    f"{limits.max_frequencies_per_line} per line"
                )
            elif unresolved is not None:
                unknown = _keep(items, lambda i: events[i].get("frequency_hz") is None)
                if natives is None:
                    count = _count(unknown)
                else:
                    count = len({natives[i] for i in _events_of(unknown) if natives[i] >= 0})
                    count += _count(_keep(unknown, lambda i: natives[i] < 0))
                if len(tones) + count > limits.max_frequencies_per_line:
                    unresolved.append(f"line {line}: tone frequencies")
        if limits.max_amplitude is not None:
            found.extend(_amplitudes(lines[line], items, events, limits.max_amplitude, unresolved))
        if _checks_pulse_lengths(limits):
            found.extend(_pulse_lengths(lines[line], items, events, limits))
        if limits.waveform_memory_samples is not None:
            shapes = stored if shared else {}
            unknown_samples = 0
            each = 0
            for i in templates:
                e = events[i]
                key = shape_key(e.get("waveform"))
                samples = -(-e["duration_cycles"] * num // den)
                if key is not None:
                    shapes[(key, e["duration_cycles"])] = samples
                else:
                    copies = _count(_keep(items, lambda k: k == i))  # noqa: B023
                    if unresolved is not None:
                        unknown_samples += copies * samples
                    else:
                        each += copies * samples
            used = sum(shapes.values()) + each
            if not shared and used > limits.waveform_memory_samples:
                found.append(
                    f"line {line}: its waveforms take {used} samples; the controller's "
                    f"waveform memory holds {limits.waveform_memory_samples}"
                )
            elif not shared and unresolved is not None:
                if used + unknown_samples > limits.waveform_memory_samples:
                    unresolved.append(f"line {line}: waveform memory")
            stored_each += each
            unknown_stored += unknown_samples
    if shared and limits.waveform_memory_samples is not None:
        used = sum(stored.values()) + stored_each
        if used > limits.waveform_memory_samples:
            found.append(
                f"its waveforms take {used} samples; the controller's shared waveform "
                f"memory holds {limits.waveform_memory_samples}"
            )
        elif unresolved is not None and used + unknown_stored > limits.waveform_memory_samples:
            unresolved.append("waveform memory")
    if lowered._module.holds_probes():
        # A later copy of a probe starts later: its first copy's windows
        # are the earliest.
        found.extend(_early_windows(events, unresolved, mine))
    if limits.detectors:
        detectors = limits.detectors
        hold = limits.detector_recovery_cycles

        def acquired(
            previous: Mapping[str, Any],
            dp: int,
            event: Mapping[str, Any],
            de: int,
            fixed: int | None,
            key: int,
        ) -> _Text:
            # The times of the readout move with its copy (they carry its
            # index); those of a readout before its loop, at *fixed*, do not.
            there = fixed is None
            at = dp if fixed is None else fixed
            free = previous["end_cycles"] + at + hold
            start = previous["start_cycles"] + at
            return _Text(
                f"detector {detectors[event['qudit']]}: {_holder(event)} of qudit "
                f"{event['qudit']} at ",
                (event["start_cycles"] + de, key),
                " starts before the detector is free at ",
                (free, key) if there else free,
                f" ({_holder(previous)} of qudit {previous['qudit']} at ",
                (start, key) if there else start,
                ")",
            )

        held_by: Sequence[Mapping[str, Any]] = events
        readouts = _keep(
            timed, lambda i: events[i]["kind"] == "readout" and events[i]["qudit"] in detectors
        )
        if lowered._module.holds_probes():
            # The windows of a probe hold the detector, not the probe: each
            # probe with windows has their cycles in its place; one whose
            # windows are not known waits for the call's values, or is
            # refused.
            late = None
            if _returns_on(limits):
                from ._acquire_offsets import lease_cycles

                ghz = lowered.quantum_system.clock_ghz if own is None else own.clock_ghz
                late = lease_cycles(limits, None, ghz, lowered)
            if late:
                held_by = [
                    (_lease(e, late.get(e["qudit"], 0)) or e) if e["kind"] == "probe" else e
                    for e in events
                ]
            else:
                held_by = [(_lease(e) or e) if e["kind"] == "probe" else e for e in events]

            def placed_at_run_time(i: int) -> _Text | None:
                e = events[i]
                if (
                    e["kind"] != "probe"
                    or held_by[i] is not e
                    or e["qudit"] not in detectors
                    or not e.get("acquisitions")
                    or e["end_cycles"] is None
                    or _windows_known(e)
                    or (mine is not None and not mine(i))
                ):
                    return None
                return _Text(
                    f"detector {detectors[e['qudit']]}: the acquisition window of qudit "
                    f"{e['qudit']} anchored at ",
                    (e["start_cycles"], i),
                    _UNKNOWN_WINDOW,
                )

            if unresolved is not None:
                if any(placed_at_run_time(i) for i in range(len(events))):
                    unresolved.append("detectors")
            else:
                found.extend(_each_event(tree, placed_at_run_time))
            read = set(_events_of(readouts))
            readouts = _keep(
                tree,
                lambda i: (
                    i in read
                    or (
                        held_by[i] is not events[i]
                        and events[i]["qudit"] in detectors
                        and (mine is None or mine(i))
                    )
                ),
            )
        for detector in sorted({detectors[events[i]["qudit"]] for i in _events_of(readouts)}):
            items = _keep(readouts, lambda i: detectors[events[i]["qudit"]] == detector)  # noqa: B023
            joint = {events[i]["line"] for i in _events_of(items)}
            sweep = _Held(held_by, acquired, budget, joint, hold)
            found.extend(sweep.held(sweep.items(items, 0, (), ()), [])[0])
    if limits.feedback_latency_cycles:
        found.extend(
            _Feedback(events, chains, limits.feedback_latency_cycles, budget, mine).walk(timed, {})
        )
    if not limits.supports_timeouts:
        if whole is None:
            found.extend(_timeouts(lowered, events, tree))
        else:
            found.extend(whole.timeouts(lowered, events))
    if sample_rate is not None:
        from .controller import _has_samples

        made_ghz, plays_ghz = sample_rate

        def made_for(i: int) -> _Text | None:
            e = events[i]
            if e["kind"] not in _PLAYED or not _has_samples(e.get("waveform")):
                return None
            return _Text(
                f"line {e['line']}: the {e['kind']} at ",
                (e["start_cycles"], i),
                f" plays samples made for {made_ghz:g} GHz, and the controller's lines play "
                f"{plays_ghz:g} GHz",
            )

        found.extend(_each_event(tree, made_for))
    return found


class _OnProgramClock:
    """A violation stated in program cycles of an event whose copies are
    shifted in a controller's own cycles: ``make`` of its start, ``at``,
    shifted as the event of index ``key``."""

    __slots__ = ("make", "at", "num", "den", "key")

    def __init__(self, make: Callable[[int], str], at: int, ratio: Fraction, key: int) -> None:
        self.make, self.at, self.key = make, at, key
        self.num, self.den = ratio.numerator, ratio.denominator

    def render(self, shift: _Moved) -> str:
        # The periods are whole own cycles of whole timesteps, so a shift
        # is whole program cycles.
        return self.make(self.at + _at((0, self.key), shift) * self.den // self.num)


def _off_grid(
    tree: list[Any],
    events: Sequence[Mapping[str, Any]],
    lines: Sequence[Mapping[str, Any]],
    own: ControllerClock,
    off: Sequence[tuple[int, int, int]],
) -> list[Any]:
    """``_clocks.off_grid_messages`` of every copy of the events of *tree*
    that *off* has (index, start, duration) in program cycles."""
    from ._clocks import _off_grid as message

    at = {index: (start, duration) for index, start, duration in off}

    def make(i: int) -> _OnProgramClock | None:
        found = at.get(i)
        if found is None:
            return None
        start, duration = found
        line, kind = events[i]["line"], events[i]["kind"]
        return _OnProgramClock(
            lambda s: message(own, lines[line], kind, s, duration), start, own.ratio, i
        )

    return _each_event(tree, make)


def _amplitudes(
    line: Mapping[str, Any],
    items: list[Any],
    events: Sequence[Mapping[str, Any]],
    most: float,
    unresolved: list[str] | None,
) -> list[Any]:
    """``controller._over_amplitude`` of the events of *items*."""
    noted = unresolved is None

    def over(i: int) -> _Text | None:
        nonlocal noted
        event = events[i]
        tree = event.get("waveform")
        peak = _peak_amplitude(tree)
        if peak is None and tree is not None and not noted:
            assert unresolved is not None
            unresolved.append(f"line {line['line']}: amplitude")
            noted = True
        if peak is None or peak <= most:
            return None
        return _Text(
            f"line {line['line']} ({line['role']} of qudit {line['qudit']}): the "
            f"{event['kind']} at ",
            event["start_cycles"],
            f" peaks at amplitude {peak:.6g}; the controller plays at most {most:g} "
            "(Controller.max_amplitude)",
        )

    return _each_event(items, over, (line["line"],))


def _pulse_lengths(
    line: Mapping[str, Any],
    items: list[Any],
    events: Sequence[Mapping[str, Any]],
    limits: Controller,
) -> list[Any]:
    """``controller._pulse_length`` of the events of *items*."""

    def off_length(i: int) -> _Text | None:
        event = events[i]
        duration = event["end_cycles"] - event["start_cycles"]
        violation = _pulse_length(line, event["kind"], duration, limits)
        if violation is None:
            return None
        return _Text(violation[0], event["start_cycles"], violation[1])

    return _each_event(items, off_length, (line["line"],))


# The copies of a loop whose lines move by periods of their own that the
# feedback check plays one by one, at most, where an event in a loop inside
# it may start too early after a readout of its copy; past them the loops
# are walked in full.
_MAX_EARLY = 1 << 14


def _moves(period: int | dict[int, int] | None, key: int) -> int:
    """The cycles copies of *period* (``_Copies.period``) move a time of
    the event of index *key* by per copy."""
    if period is None:
        return 0
    return period if isinstance(period, int) else period.get(key, 0)


class _Feedback:
    """The events that start before the readouts they depend on are ready
    (``Controller.feedback_latency_cycles``). A copy of a loop depends
    on the copies of the readouts in it, or in the copy before it, as the
    first copy does; on a readout before the loop only a few first copies
    can be too early, and those are checked one by one.

    Where the lines of a loop move by periods of their own, an event and
    the readout of its copy on lines of different periods drift apart by
    the difference every copy, so it is too early in the copies before, or
    from, the copy where the drift crosses the latency: the loop's copies
    are checked in runs between those copies, each run as its first copy.
    Where that event is in a loop inside, whose first copies may then be
    too early, the copies of the outer loop where they may are checked one
    by one."""

    def __init__(
        self,
        events: Sequence[Mapping[str, Any]],
        chains: Sequence[tuple[_Rep, ...]],
        latency: int,
        budget: _Budget,
        mine: Callable[[int], bool] | None = None,
    ) -> None:
        self.events, self.chains, self.latency, self.budget = events, chains, latency, budget
        # Of a control system's events, whether one is the controller's own.
        self.mine = mine
        # The copy each run of copies of a loop is checked as, and the
        # period of the copies of each loop being walked (``walk``).
        self.at: dict[_Rep, int] = {}
        self.moving: dict[_Rep, int | dict[int, int]] = {}

    def apart(self, i: int, ref: int) -> tuple[list[_Rep], int, _Rep | None]:
        """The loops event *i* is in and readout *ref* is not, whose copy
        decides how far apart the two are, the cycles the readout's copy
        (the last of each loop it is in alone) starts after its first, and
        the loop whose copies move the two by different periods, if any.
        ``UnsyncedError`` for two such loops, or one inside a loop the
        readout is not in."""
        mine, theirs = self.chains[i], self.chains[ref]
        line, readout = self.events[i]["line"], self.events[ref]["line"]
        separate: list[_Rep] = []
        drift = None
        for rep in mine:
            if rep not in theirs and not rep.begin - (rep.end - rep.begin) <= ref < rep.begin:
                separate.append(rep)
                continue
            if rep.lines is not None and _period(rep, (line,)) != _period(rep, (readout,)):
                if drift is not None or separate:
                    raise UnsyncedError
                drift = rep
        later = sum(
            (rep.copies - 1) * _period(rep, (readout,)) for rep in theirs if rep not in mine
        )
        return separate, later, drift

    def period(self, rep: _Rep, i: int) -> int:
        """The period of *rep*'s copies of event *i*."""
        return _period(rep, (self.events[i]["line"],))

    def refs(self, i: int) -> Iterator[tuple[int, Mapping[str, Any]]]:
        for condition in self.events[i]["conditions"]:
            for ref in condition["readouts"]:
                readout = self.events[ref]
                if readout["end_cycles"] is not None and (self.mine is None or self.mine(ref)):
                    yield ref, readout

    def timing(
        self, i: int, ref: int, fixed: Mapping[_Rep, int | None]
    ) -> tuple[int, int, int, _Rep | None, int, bool] | None:
        """Event *i* and readout *ref* at the *fixed* copies of the loops
        they are in (a loop not yet in *fixed* at its first copy): the
        cycles the readout is ready after the event starts, the readout's
        end as a violation states it, the index of the event whose copies
        it moves with, the loop whose copies move the two apart and the
        cycles they do per copy, and whether the event is in a loop inside
        that one that the readout is not; ``None`` for copies of a loop
        that are never early."""
        separate, later, drift = self.apart(i, ref)
        key = i if drift is None else ref
        lead = back = 0
        for rep in separate:
            if rep not in fixed:
                continue
            j = fixed[rep]
            if j is None:
                return None
            lead += j * self.period(rep, i)
            back += j * (self.period(rep, i) if key == i else _moves(self.moving.get(rep), key))
        end = self.events[ref]["end_cycles"] + later
        room = end + self.latency - self.events[i]["start_cycles"] - lead
        if drift is None:
            return room, end - lead, key, None, 0, False
        step = _period(drift, (self.events[ref]["line"],)) - self.period(drift, i)
        j = fixed.get(drift)
        at = self.at.get(drift, 0) if j is None else j
        return room + at * step, end - back, key, drift, step, bool(separate)

    def walk(self, nodes: list[Any], fixed: dict[_Rep, int | None]) -> list[Any]:
        parts: list[Any] = []
        for node in nodes:
            if type(node) is int:
                parts.extend(self.late(node, fixed))
                continue
            rep = node.orig
            period = self.body_period(node, rep)
            head = min(rep.copies, self.head(node, rep, fixed))
            if head:
                self.budget.spend(head)
            for j in range(head):
                self.moving[rep] = period
                body = self.walk(node.body, {**fixed, rep: j})
                if body:
                    parts.append(_Copies(body, j, j + 1, period))
            if head < rep.copies:
                cuts, busy = self.cuts(node, rep, fixed, head)
                cuts = sorted({head, rep.copies, *cuts})
                for first, end in zip(cuts, cuts[1:], strict=False):
                    self.moving[rep] = period
                    if any(lo <= first < hi for lo, hi in busy):
                        if end - first > min(_MAX_EARLY, self.budget.left):
                            raise UnsyncedError
                        self.budget.spend(end - first)
                        for j in range(first, end):
                            body = self.walk(node.body, {**fixed, rep: j})
                            if body:
                                parts.append(_Copies(body, j, j + 1, period))
                        continue
                    self.at[rep] = first
                    body = self.walk(node.body, {**fixed, rep: None})
                    if body:
                        parts.append(_Copies(body, first, end, period))
                self.at.pop(rep, None)
            self.moving.pop(rep, None)
        return parts

    def body_period(self, node: _Rep, rep: _Rep) -> int | dict[int, int]:
        """The period of *rep*'s copies of the events of *node* that
        depend on readouts, or by event index, where they and the readouts
        of their copies move by different periods."""
        if rep.lines is None:
            return rep.period
        lines = set()
        for i in _events_of(node.body):
            if self.events[i]["conditions"]:
                lines.add(self.events[i]["line"])
                for ref, readout in self.refs(i):
                    if rep.begin - (rep.end - rep.begin) <= ref < rep.end:
                        lines.add(readout["line"])
        try:
            return _period(rep, lines)
        except UnsyncedError:
            size = rep.end - rep.begin
            return {
                k: rep.lines.get(rep.at[k if k >= rep.begin else k + size], 0)
                for k in range(rep.begin - size, rep.end)
            }

    def cuts(
        self, node: _Rep, rep: _Rep, fixed: Mapping[_Rep, int | None], head: int
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """The copies of *rep* after *head* where an event of *node* and a
        readout it depends on, moving apart, become or stop being early,
        and the runs of copies where an event in a loop inside may be."""
        if rep.lines is None:
            return [], []
        found: list[int] = []
        busy: list[tuple[int, int]] = []
        saved = self.at.pop(rep, None)
        for i in _events_of(node.body):
            for ref, _ in self.refs(i):
                timing = self.timing(i, ref, fixed)
                if timing is None or timing[3] is not rep:
                    continue
                room, _, _, _, step, inside = timing
                # Early at copy j: room + j * step > 0.
                if step > 0:
                    cut = -room // step + 1
                    early = (cut, rep.copies)
                else:
                    cut = -(-room // -step)
                    early = (0, cut)
                if head < cut < rep.copies:
                    found.append(cut)
                if inside:
                    busy.append(early)
        if saved is not None:
            self.at[rep] = saved
        return found, busy

    def head(self, node: _Rep, rep: _Rep, fixed: Mapping[_Rep, int | None]) -> int:
        """The first copies of *rep* that may start too early after a readout
        outside it."""
        copies = 0
        for i in _events_of(node.body):
            for ref, _ in self.refs(i):
                if rep not in self.apart(i, ref)[0]:
                    continue
                timing = self.timing(i, ref, fixed)
                if timing is not None and timing[0] > 0:
                    period = self.period(rep, i)
                    copies = max(
                        copies,
                        math.ceil(timing[0] / period) if period > 0 else rep.copies,
                    )
        return copies

    def late(self, i: int, fixed: Mapping[_Rep, int | None]) -> list[_Text]:
        event = self.events[i]
        found = []
        for ref, _ in self.refs(i):
            timing = self.timing(i, ref, fixed)
            if timing is None or timing[0] <= 0:
                continue
            _, end, key, _, _, _ = timing
            found.append(
                _Text(
                    f"line {event['line']}: the {event['kind']} at ",
                    (event["start_cycles"], i),
                    " depends on the readout ending at ",
                    (end, key),
                    f"; the controller needs {self.latency} cycles of feedback latency (start at ",
                    (end + self.latency, key),
                    " or later; schedule with rcp and "
                    "readout_latency_cycles >= feedback_latency_cycles)",
                )
            )
        return found


def loops_of(
    repeats: Sequence[Sequence[int]], periods: Sequence[Sequence[int]] | None
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """The loops a summarizing walk's *repeats* and line *periods* keep
    rolled, whatever clock it counts their periods in."""
    return (
        [(*r[:3], r[3] < 0, *r[4:]) for r in repeats],
        [tuple(p[:2]) for p in periods or ()],
    )


def summarized_check(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: ControlSystem | None,
    clocks: ClockPlan | None,
    slots: bool,
    lines: Sequence[Mapping[str, Any]],
    events: Sequence[dict[str, Any]],
    repeats: list[tuple[int, ...]],
    periods: list[tuple[int, int, int]] | None,
    off: Sequence[tuple[int, int, int]],
) -> tuple[Sequence[str], bool] | None:
    """``controller._compile_check`` of the events of a summarizing walk with
    *repeats* (and line *periods*); ``None`` when the loops must be walked
    with fewer summarized."""
    machine = lowered.options.machine
    natives = None
    if slots and limits is not None and limits.max_frequencies_per_line is not None:
        with lowered._lock:
            natives, again, moved = lowered._module.controller_native_tones(
                True, periods is not None
            )
        if loops_of(repeats, periods) != loops_of(again, moved):
            return None
    rates = (
        None if limits is None or limits is machine.controller else _sample_rates(lowered, limits)
    )
    pending: list[str] | None = [] if lowered.parameters or slots else None
    if system is not None:
        parts = system._summarized(
            lowered, lines, events, repeats, clocks, off, pending, natives, rates, periods or ()
        )
        if parts is None:
            return None
        found: Sequence[str] = finished(parts)
    else:
        assert limits is not None
        try:
            found = violations(
                lowered,
                events,
                repeats,
                limits,
                lines,
                pending,
                rates,
                periods or (),
                _native_clock(clocks),
                off,
                natives,
            )
        except UnsyncedError:
            return None
    if slots and limits is not None and limits.detectors:
        assert pending is not None
        # Acquirers are given per carrier, which each call binds.
        pending.append("detectors")
    return found, not pending
