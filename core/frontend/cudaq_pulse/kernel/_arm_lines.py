# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if is that arm's own: the
tracer drops it when the if ends (``_branch_journal``), and the program is
the one with the fetch in the arm, the if yielding nothing of it. Where the
kernel fetches the same line again after that if, the two fetches would
hold the qudit's line twice, which no schedule takes: the program becomes
the one of a kernel that fetches the line before the if. The arm's fetch
is given the place before the outermost if that closed around it, every if
from there down to the fetch yields the line, and the fetch after the if
takes the outermost if's results (``_materialized``). Nothing is traced
again: the kernel's own Python in the arm runs once, as in any if. The
records stay where the trace wrote them, so that every place the trace
keeps in the builder's records still holds; the builder gives them with
the fetch moved, the second fetch left out and the ifs' end records with
the line's yields (``_hook``, ``_state``). A rollback to a place before the
second fetch takes all of that back with it. A kernel that never fetches
the line again after the if runs none of it.

The other arm of the same if may fetch the line too, as its own; its fetch
names the values of the first (``_renamed``), so that, moved before the if,
the first fetch is the one fetch of both arms and the second is left out.
The fetch after the if, left out, is kept as any first fetch: made in an
arm of a later if and fetched again after that one, it takes the later
if's results in turn, and a fetch moved before an inner if moves before
the outer one.

A tone made where the kernel first takes it (a coupling line's,
``line.tone``; a drive line's of another transition, ``line.tones``) is
taken as a line is fetched: first taken in an arm and taken again after
the if, it is given the place before the outermost if that closed around
it, and every if from there down yields it (``first_take``), so that a
change of it in an arm holds after the if and in later rounds, as where
the kernel takes it before the if.

A qudit made inside the if (after the value it tests; a kernel makes its
qudits as its trace begins, so none is) has no line before it: a later
first fetch of its line outside that if is refused, saying to fetch the
line before the if; so is one this module cannot move (an arm's fetch
inside a loop or a block in the if, or a line of another kind). A kept
loop fetches its body's lines once, before it (``_emitter._roll``), a
coupling line first fetched in an arm or again after one too
(``_coupling``): a fetch inside the loop the arm's fetch was made in is
left to the loop, and a fetch again inside a loop opened since the if is
the body's own until the loop fetches the line before it, where it takes
the if's results. A fetch in the other arm of an if, of a line first
fetched in an if inside the first arm, takes the first one's values, as
one in the other arm of the same if does.

The tracer calls this only on a first fetch from the first if of the trace
on, when the builder makes ``_arm_lines`` a dict: a kernel without ifs runs
nothing of it. What is kept is the builder's ``_arm_lines``: line key to
the regions open at the arm's fetch (each one's mark, and whether it was in
its else arm), the fetch's entry in the tracer's log of acquisitions
(``_lines.log``) with its place there, where the records of the line's
fetches in arms begin, and what was kept before (a fetch traced and undone
leaves it); under None, a log of the channels of such lines that the
ifs dropped, with where the trace was and whether the then arm or the if
ended, and by key the place of its newest drop (``_branch_journal``). A
mark is the object the
builder puts in each if's and loop's region record as it opens it
(``packed_ir_builder``), so a checkpoint's copy of a region carries the
same mark, and a region rolled back and traced again keeps it. A loop body
traced and undone takes its acquisitions out of the log
(``_emitter._roll``): a fetch it recorded is gone with them. A builder
without regions (``ir_builder.PythonIRBuilder``) has no ``_arm_lines`` and
refuses nothing here."""

from __future__ import annotations

import weakref
from array import array
from typing import Any

from .._errors import CompilationError
from .ir_builder import LINEAR_TYPES, IRValue

_KINDS = {
    "get_drive_line": "drive line",
    "get_readout_line": "readout line",
    "get_coupling_line": "coupling line",
    "get_move_line": "move line",
}

# A tone taken first in an arm, by what takes it: what its word says.
_TAKES = {
    "line.tone": "tone of the coupling line",
    "line.tones": "tone of a transition of the drive line",
}
# The fetches and takes the tracer's log does not list unless asked.
_UNLISTED = frozenset({"get_coupling_line", *_TAKES})

# The records of a line's fetch, by opcode (``packed_ir_builder``,
# ``_coupling``, ``_moves``): how many of its values the record names,
# from its third word on.
_LINE_FETCHES = {0: 2, 1: 2, 44: 1, 52: 1}
# And of a tone made where first taken (``pulse.tone``, a coupling line's
# tone), whose one value is its second word.
_FETCHES = {**_LINE_FETCHES, 2: 1, 50: 1}
_VALUES_AT = {2: 1, 50: 1}
_IF_BEGIN, _ELSE, _IF_END = 31, 32, 33
_FOR_BEGIN, _FOR_END, _BLOCK_BEGIN, _BLOCK_END = 29, 30, 34, 35


def _open(regions: list[dict[str, Any]], mark: object) -> bool:
    return any(region.get("mark") is mark for region in regions)


def first_fetch(
    emitter: Any,
    key: tuple[Any, str],
    fetch: str,
    qudits: list[Any] | None = None,
    listed: bool = False,
) -> None:
    """Records the first fetch *fetch* of the line *key* (not held) in an
    arm, or has it take the line an earlier arm fetched (or refuses it), as
    the module docstring says. *qudits*: a coupling line's, which the log
    of acquisitions lists where *listed* (``_coupling``); any other fetch
    is the log's last entry. A tone taken in the other arm of the if an
    arm first took it in is that one, made before the if (``_shared``)."""
    b = emitter.b
    regions: list[dict[str, Any]] = getattr(b, "_regions", None) or []
    log: list[Any] | None = None if fetch in _UNLISTED and not listed else emitter._lines.log
    kept: Any = getattr(b, "_arm_lines", None)
    starts: tuple[int, ...] = ()
    shared = 0
    seen: Any = None
    if kept:
        seen = kept.get(key)
        while seen is not None:
            path, place, logged, earlier = seen[:4]
            # (In the log of every acquisition: a coupling line's first fetch
            # may be listed there where a later one is not, ``_coupling``.)
            acquired = emitter._lines.log
            undone = logged is not None and (
                place >= len(acquired) or acquired[place] is not logged
            )
            if undone:
                # A fetch traced and undone (a loop's body traced as it is)
                # leaves what was kept before it.
                seen = seen[4] if len(seen) > 4 else None
            else:
                arm = next((m for m, _ in reversed(path) if m.__class__ is list), None)
                loop = next((m for m, _ in reversed(path) if m.__class__ is not list), None)
                if arm is not None and _open(regions, arm):
                    # The other arm of the if the line was fetched in, whose
                    # record begins two words before its mark.
                    starts = earlier
                    shared = arm[0] - 2
                elif loop is None or not _open(regions, loop):
                    outer = _other_arm(path, regions)
                    if outer is None:
                        _again(emitter, key, fetch, qudits, seen, regions, log)
                        return
                    # The other arm of an if open here, in whose arm the
                    # line was fetched in an if: as above.
                    starts = earlier
                    shared = outer[0] - 2
                break
    for region in reversed(regions):
        if "if" in region:
            break
    else:
        return
    assert kept is not None
    if starts:
        root = _shared(b, starts[-1], shared) if fetch in _TAKES else None
        if root is not None:
            _after(emitter, key, ("shared", root, shared))
        else:
            _after(emitter, key, ("renamed", starts[-1], shared))
    path = tuple([(region["mark"], "else" in region) for region in regions])
    start = b._cur
    # What was kept before, for a trace that undoes this fetch.
    if log:
        kept[key] = (path, len(log) - 1, log[-1], (*starts, start), seen)
    else:
        kept[key] = (path, 0, None, (*starts, start), seen)
        if any(mark.__class__ is not list for mark, _ in path):
            # A coupling line is not in the log: a loop's body traced and
            # undone takes its fetch back through the rollback (``_undone``).
            couplings = b.__dict__.get("_arm_couplings")
            if couplings is None:
                couplings = b._arm_couplings = set()
            couplings.add(key)
            _hook(b)


def _shared(b: Any, first: int, shared: int) -> int | None:
    """Where the records begin of the take the values of the tone whose
    take's records begin at *first* come from, in an arm of the if whose
    record begins at *shared*, for its take in the other arm: that take is
    given the place before the if, so that both arms take the one tone, as
    where the kernel takes it before the if. Where *first* is a take left
    out, whose values are the results of an if before *shared*, its own
    place, made before; of an if inside the arm, the take they come from.
    None where *first* is no take's record."""
    state = _state(b)
    left = state.get(first)
    while left is not None and left[0] == "delete" and left[2][1] > shared:
        first = left[2][0]
        left = state.get(first)
    if _named(b, first) is None:
        return None
    if left is None or left[0] != "delete":
        _spliced(b, b._cur, [(first, "move", first + _length(b._buf, first), shared)])
    return first


def _left_shared(b: Any, start: int, root: int, shared: int, channel: Any) -> None:
    """The take whose records begin at *start*, in the other arm of the if
    whose record begins at *shared*, is left out: its values are those of
    the take at *root*, made before that if (``_shared``), whose
    results the ifs inside this arm yield as for a take left out for an
    if's results (``_materialized``)."""
    names = _named(b, root)
    own = _named(b, start)
    if names is None or own is None or len(names) != len(own):
        return
    buf = b._buf
    at = start + _VALUES_AT.get(buf[start] & 0xFF, 2)
    for place, new in enumerate(names):
        buf[at + place] = new
    for cell in channel.cells:
        value = cell.value
        if value.vid in own:
            value.vid = names[own.index(value.vid)]
    b._op_count -= 1
    _spliced(b, start, [(start, "delete", b._cur, (root, shared, root))])


class FetchedInBoth:
    """In place of a name both arms of an if bound to one line, each
    fetching it as its own, until the if ends: ``again`` fetches the line
    after the if (moving the arms' fetch before it, as any fetch again
    does) and gives its value there, the line's or its tone's as the name
    held."""

    __slots__ = ("chan",)

    def __init__(self, chan: Any) -> None:
        self.chan = chan

    def again(self, emitter: Any) -> Any:
        qudit, fetch = self.chan.held.key
        for name, q in reversed(emitter._lines.log):
            if name != fetch:
                continue
            # A coupling line's entry holds its qudits, which its key names
            # together (``_coupling._Acquired``); another line's, its qudit.
            found = "_".join(str(v.vid) for v in q) if isinstance(q, tuple) else q.vid
            if found == qudit:
                break
        else:
            raise AssertionError(f"no fetch of {self.chan.held.key} in the log")
        values = emitter._emit_pulse_call(fetch, [q])
        return values[self.chan.index]


def fetched_in_both(name: str, chan: Any, other: Any, merged: dict[str, Any]) -> bool:
    """Whether the arms of an if left *name* on one line, each fetching it
    as its own (*chan* and *other*, the channel cells of their values): if
    so, *merged* holds a ``FetchedInBoth`` for it until ``fetch_again``."""
    key = chan.held.key
    if chan.index != other.index or key != other.held.key or len(key) != 2:
        return False
    merged[name] = FetchedInBoth(chan)
    return True


def fetch_again(emitter: Any, merged: dict[str, Any]) -> None:
    """After an if dropped the channels its arms acquired, each name both
    arms fetched one line to (``fetched_in_both``) holds the line fetched
    again."""
    for name, v in merged.items():
        if v.__class__ is FetchedInBoth:
            merged[name] = v.again(emitter)


def kept_entry(emitter: Any, key: tuple[Any, str]) -> Any:
    """What is kept of the line *key* fetched in an arm, past what a trace
    undid (``first_fetch``); None where nothing is."""
    seen = emitter.b._arm_lines.get(key)
    acquired = emitter._lines.log
    while seen is not None and seen[2] is not None:
        if seen[1] < len(acquired) and acquired[seen[1]] is seen[2]:
            break
        seen = seen[4] if len(seen) > 4 else None
    return seen


def _other_arm(path: tuple[Any, ...], regions: list[dict[str, Any]]) -> list[int] | None:
    """The mark of the if open in *regions* in whose other arm the line
    of *path* was fetched, in ifs only; None if there is none."""
    depth = 0
    for (mark, other), region in zip(path, regions, strict=False):
        if region.get("mark") is not mark or ("else" in region) != other:
            break
        depth += 1
    if depth == len(path) or any(mark.__class__ is not list for mark, _ in path[depth:]):
        return None
    outer: list[int] = path[depth][0]
    return outer if _open(regions, outer) else None


class _ToneTaken(tuple):  # type: ignore[type-arg]
    """A tone first taken in an arm of an if, or again after one, in the
    tracer's log of acquisitions (``_Lines.log``): the key of its line and
    the tone's own part of its key. A loop around the if that is kept takes
    it before the loop, as a line is fetched there; its ``vid`` is the
    newest of the line's qudits."""

    __slots__ = ()

    @property
    def vid(self) -> int:
        named = self[0][0]
        if named.__class__ is str:
            return max(int(vid) for vid in named.split("_"))
        return int(named)


def first_take(emitter: Any, line_key: tuple[Any, ...], key: tuple[Any, ...], take: str) -> None:
    """The tone *key* of the line *line_key*, not held, is about to be made
    where the kernel takes it (*take*, one of ``_TAKES``): from the first if
    of the trace on, it is taken as a line is fetched (``first_fetch``), and
    listed among the acquisitions a kept loop makes before it where taken in
    an arm or again after one."""
    b = emitter.b
    regions = b._regions
    taken = _ToneTaken((line_key, key[-1]))
    listed = (bool(regions) and "if" in regions[-1]) or kept_entry(emitter, key) is not None
    if listed:
        emitter._lines.log.append((take, taken))
    first_fetch(emitter, key, take, [taken], listed)


def adopted(emitter: Any, held: Any, made: int) -> IRValue:
    """The tone of *held*, just made as value *made*. Where its take is
    left out for an if's results (``_materialized``) that names or places
    of a list hold, they are given the channel's value, shared, so that an
    operation on either rebinds both, as on a tone taken before the if."""
    cell = held.cells[0]
    value: IRValue = cell.value
    vid = value.vid
    if vid == made:
        return value
    local_vars = emitter.locals
    for name, other in list(local_vars.items()):
        if other.__class__ is IRValue and other.vid == vid and other is not value:
            local_vars[name] = value
            cell.shared = True
    slots = emitter._slots
    for key, (obj, place, other) in list(slots.items()):
        if other.vid == vid and other is not value and obj[place] is other:
            obj[place] = value
            del slots[key]
            slots[id(value)] = (obj, place, value)
            cell.shared = True
    if cell.shared:
        emitter._lines.shared = True
    return value


class Rejoin:
    """The names and list places that hold, after an if, a tone the arms
    first took (``first_take``), each arm's value on that arm's own
    channel: an old value stands for its channel's value at that arm's
    end, and names on one pair of values share one result. After the if
    the tone's channel is held again (``held_again``)."""

    def __init__(self, lines: Any, kept: dict[Any, Any]) -> None:
        self.lines = lines
        self.kept = kept
        # The name that carries each pair of values of no one channel.
        self.carriers: dict[tuple[int, int], str] = {}
        # (a, b, name) for a name, (a, b, (list, index)) for a list place.
        self.joined: list[tuple[IRValue, IRValue, Any]] = []
        # The pairs of values a list place joins: a second place on one
        # takes the first one's result.
        self.placed: set[tuple[int, int]] = set()

    def _pair(self, a: IRValue, b: IRValue) -> tuple[IRValue, IRValue] | None:
        ca, cb = a.chan, b.chan
        if a.vtype != "tone" or b.vtype != "tone" or ca is None or cb is None:
            return None
        key = ca.held.key
        if key != cb.held.key or key not in self.kept:
            return None
        return ca.value, cb.value

    def _twin(self, name: str, a: IRValue, b: IRValue, twins: list[Any]) -> bool:
        """Whether *name* takes the result of an earlier name on the pair
        (*a*, *b*): a linear value is yielded once."""
        carrier = self.carriers.get((id(a), id(b)))
        if carrier is not None:
            twins.append((name, carrier))
            return True
        self.carriers[(id(a), id(b))] = name
        return False

    def name(
        self,
        name: str,
        a: IRValue,
        b: IRValue,
        merged: dict[str, Any],
        twins: list[Any],
        results: list[Any],
    ) -> bool:
        """Whether the name *name* is joined here: it holds such a tone, or
        it holds the pair of linear values of no one channel an earlier
        name holds."""
        pair = self._pair(a, b)
        if pair is None:
            if a.vtype != b.vtype or a.vtype not in LINEAR_TYPES:
                return False
            if a.chan is b.chan and a.chan is not None:
                return False
            return self._twin(name, a, b, twins)
        a, b = pair
        self.joined.append((a, b, name))
        if a.vid == b.vid:
            merged[name] = a
        elif not self._twin(name, a, b, twins):
            self.lines.differ = True
            results.append((name, a, b))
        return True

    def place(self, obj: Any, i: int, a: Any, b: Any, listed: list[Any]) -> tuple[Any, Any]:
        """The pair the list place *obj*[*i*] joins: for such a tone, its
        channels' values, one value twice when the arms left one (set
        here) or when an earlier place joins the pair (*listed* to take its
        result); else *a* and *b*."""
        if a is b or a.__class__ is not IRValue or b.__class__ is not IRValue:
            return a, b
        pair = self._pair(a, b)
        if pair is None:
            return a, b
        a, b = pair
        self.joined.append((a, b, (obj, i)))
        if a.vid == b.vid:
            obj[i] = a
            return a, a
        if (id(a), id(b)) in self.placed:
            listed.append((obj, i, a, b, None))
            return a, a
        self.placed.add((id(a), id(b)))
        return pair

    def held_again(self, merged: dict[str, Any], results: list[Any]) -> None:
        """A name or a list place that holds on both paths the tone the arms
        first took (each arm's channel of it dropped as the if ended) holds
        the tone's channel again, shared: an operation through it and a
        later take of the tone then act on one value, as on a tone taken
        before the if."""
        lines = self.lines
        held = lines.held
        joined = [(a, b, name) for name, a, b in results] + self.joined
        for a, b, where in joined:
            if a.vtype != "tone" or a.chan is None or b.chan is None:
                continue
            key = a.chan.held.key
            if key != b.chan.held.key or key not in self.kept or key in held:
                continue
            value = merged.get(where) if where.__class__ is str else where[0][where[1]]
            if value.__class__ is not IRValue:
                continue
            lines.add(key, (value,))
            lines.share(held[key])


def taken_before(emitter: Any, take: str, taken: _ToneTaken) -> tuple[Any, ...]:
    """The tone *taken*, taken before a kept loop whose body first took it
    in an arm (``_emitter._roll``): its line is held there."""
    held = emitter._lines.held[taken[0]]
    if take == "line.tone":
        from ._coupling import line_tone

        return (line_tone(emitter, held.cells[0].value),)
    from ._emitter import _Tones

    return (_Tones(emitter, held)[taken[1]],)


def _refused(b: Any, fetch: str) -> CompilationError:
    took = _TAKES.get(fetch)
    if took is not None:
        return CompilationError(
            f"{fetch} takes the {took} again: the tone was first taken in an arm of an if, "
            f"which holds it for that arm only; take it before the if, with {fetch}, so that "
            "every use takes the same tone",
            code="unsupported_construct",
        )
    kind = _KINDS[fetch]
    # A call's fetch names the call and its qudits
    # (_definition_calls.traced_call).
    caller = getattr(b, "call_fetching", None)
    if caller is not None:
        name, places = caller
        which = "qudits" if len(places) > 1 else "qudit"
        said = f"{name} takes the {kind} of its {which} {' and '.join(places)}"
    elif fetch == "get_move_line":
        said = f"{fetch}() fetches the {kind} again"
    else:
        said = f"{fetch}() fetches the {kind} of this qudit again"
    return CompilationError(
        f"{said}: the line was first fetched in an arm of an if, which holds it for "
        f"that arm only; fetch it before the if, with {fetch}(), so that every use "
        f"takes the same line",
        code="unsupported_construct",
    )


def _again(
    emitter: Any,
    key: tuple[Any, str],
    fetch: str,
    qudits: list[Any] | None,
    seen: tuple[Any, ...],
    regions: list[dict[str, Any]],
    log: list[Any] | None,
) -> None:
    """The line *key*, fetched in an arm of an if that has closed (*seen*,
    what is kept of it), is fetched again: the fetch about to be written
    takes the results of that if, once the line is fetched before it
    (``_materialized``); refused where it cannot be."""
    b = emitter.b
    path = seen[0]
    depth = 0
    for (mark, other), region in zip(path, regions, strict=False):
        if region.get("mark") is not mark or ("else" in region) != other:
            break
        depth += 1
    if depth == len(path) or path[depth][0].__class__ is not list or _open(regions, path[depth][0]):
        raise _refused(b, fetch)
    if any("if" not in region for region in regions[depth:]):
        # A loop opened since: its body is traced to be undone, and the
        # loop is kept with the line fetched before it, which then takes
        # the if's results, or written out round by round
        # (``_emitter._roll``). Until then this fetch is the body's own.
        return
    outermost = path[depth][0]
    # A kernel's qudits are made as its trace begins, before any value an if
    # tests (bytecode_bridge._trace): one made after it is made in the if.
    if qudits is None:
        qudits = [emitter._lines.log[-1][1]]
    # The if's record is its header and the value it tests.
    tested = b._buf[outermost[0] - 1]
    if not all(q.vid < tested for q in qudits):
        raise _refused(b, fetch)
    current = tuple([(region["mark"], "else" in region) for region in regions])
    if log:
        kept = (current, len(log) - 1, log[-1])
    else:
        kept = (current, 0, None)
    # A later fetch again takes the results of an if open here or of one
    # opened later: the line's fetches before the outermost if open here
    # are none of theirs.
    floor = next((region["mark"][0] - 2 for region in regions if "if" in region), b._cur)
    _after(emitter, key, ("again", outermost[0] - 2, seen, fetch, kept, floor))


# The fetch being written, by id of the tracer's channels: the channels,
# the line's key, the builder (weakly), where the fetch's records begin and
# what is done once its channel is added.
_MOVING: dict[int, tuple[Any, ...]] = {}
# Per class of the tracer's channels, the one that acts on the fetch being
# written as its channel is added; and back.
_ADDING: dict[type, type] = {}
_BASE: dict[type, type] = {}


def _after(emitter: Any, key: tuple[Any, str], action: tuple[Any, ...]) -> None:
    """Has *action* done once the channel of the fetch about to be written
    is added (``_added``)."""
    lines = emitter._lines
    b = emitter.b
    # What a fetch refused after this was asked for it left, of a trace
    # that ended (``_added``).
    # A copy: other threads trace too.
    for gone, moving in _MOVING.copy().items():
        if moving[2]() is None:
            _MOVING.pop(gone, None)
    _MOVING[id(lines)] = (lines, key, weakref.ref(b), b._cur, action)
    cls: Any = lines.__class__
    if cls.add is _added:
        # A fetch refused after this was asked for it left its class here.
        return
    adding = _ADDING.get(cls)
    if adding is None:
        adding = type(cls.__name__, (cls,), {"__slots__": (), "add": _added})
        # Known as the base's before another thread can find it.
        _BASE[adding] = cls
        _ADDING[cls] = adding
    lines.__class__ = adding


def _added(lines: Any, key: tuple[Any, ...], values: tuple[Any, ...]) -> None:
    """The channel of the fetch just written is added; what ``_after`` asked
    for is done. What a fetch refused after it was asked (an error between,
    that a caller caught) does nothing: another line's, or one whose
    records are not where the trace is."""
    base: Any = _BASE[lines.__class__]
    lines.__class__ = base
    base.add(lines, key, values)
    moving = _MOVING.pop(id(lines), None)
    if moving is None or moving[1] != key:
        return
    _, _, builder, start, action = moving
    b = builder()
    if b is None or not start < b._cur:
        return
    if action[0] == "renamed":
        _renamed(b, start, action[1], action[2], lines.held[key])
    elif action[0] == "shared":
        _left_shared(b, start, action[1], action[2], lines.held[key])
    else:
        _, to, seen, fetch, kept, floor = action
        _materialized(b, key, start, to, seen, fetch, lines.held[key])
        carried = tuple([s for s in seen[3] if s >= floor])
        # The line, from here on, is the fetch just written, left out: its
        # values are the if's results. Fetched in an arm, it is that arm's,
        # as any other.
        b._arm_lines[key] = (*kept, (*carried, start), seen)


def _length(buf: Any, at: int) -> int:
    n = (buf[at] >> 8) & 0xFF
    return 2 + int(buf[at + 1]) if n == 0xFF else 1 + n


def _named(b: Any, start: int) -> list[int] | None:
    """The value ids the fetch whose record begins at *start* makes; None
    where that is no record of a line's fetch."""
    buf = b._buf
    op = buf[start] & 0xFF
    count = _FETCHES.get(op)
    first = start + _VALUES_AT.get(op, 2)
    if count is None or first + count > b._cur:
        return None
    return [int(word) for word in buf[first : first + count]]


def _renamed(b: Any, start: int, first: int, shared: int, channel: Any) -> None:
    """The fetch whose record begins at *start* makes the values of the
    one at *first*, a fetch of the same line in the other arm of the if
    whose record begins at *shared*: moved before the if, that one is the
    fetch of both. Where *first* is a fetch left out, whose values are the
    results of an if before *shared*, this one is left out too; of an if
    inside the other arm, this one makes the values the line had before
    that if."""
    state = _state(b)
    left = state.get(first)
    while left is not None and left[0] == "delete" and left[2][1] > shared:
        first = left[2][0]
        left = state.get(first)
    if left is not None and left[0] != "delete":
        left = None
    names = _named(b, first)
    own = _named(b, start)
    if names is None or own is None or len(names) != len(own):
        return
    buf = b._buf
    line_qudit = b._line_qudit
    at = start + _VALUES_AT.get(buf[start] & 0xFF, 2)
    for place, (old, new) in enumerate(zip(own, names, strict=True)):
        buf[at + place] = new
        if old in line_qudit:
            line_qudit[new] = line_qudit[old]
    for cell in channel.cells:
        value = cell.value
        if value.vid in own:
            value.vid = names[own.index(value.vid)]
    if left is not None and left[0] == "delete":
        # That one is a fetch left out, whose values are an if's results
        # (``_materialized``): so is this one.
        b._op_count -= 1
        _spliced(b, start, [(start, "delete", b._cur, left[2])])


class _If:
    """An if's records, from the trace: where it begins, where its else
    record and its end record are, where it ends, and the ifs, loops and
    blocks in each arm."""

    __slots__ = ("begin", "other", "end", "stop", "kids", "opaque", "spans")

    def __init__(self, begin: int) -> None:
        self.begin = begin
        self.other = -1
        self.end = -1
        self.stop = -1
        self.kids: list[tuple[int, _If]] = []
        self.opaque: list[tuple[int, int]] = []
        self.spans: list[tuple[int, int]] = []


def _scan(buf: Any, begin: int, limit: int) -> _If | None:
    """The if whose record begins at *begin*; None where its records do not
    end before *limit*."""
    node = _If(begin)
    at = begin + _length(buf, begin)
    arm = 0
    while at < limit:
        op = buf[at] & 0xFF
        if op == _IF_BEGIN:
            kid = _scan(buf, at, limit)
            if kid is None:
                return None
            node.kids.append((arm, kid))
            at = kid.stop
            continue
        if op in (_FOR_BEGIN, _BLOCK_BEGIN):
            # Opaque: nothing in it is moved.
            first = at
            depth = 0
            while at < limit:
                op = buf[at] & 0xFF
                if op in (_FOR_BEGIN, _BLOCK_BEGIN):
                    depth += 1
                elif op in (_FOR_END, _BLOCK_END):
                    depth -= 1
                at += _length(buf, at)
                if depth == 0:
                    break
            node.opaque.append((first, at))
            continue
        if op == _ELSE:
            node.other = at
            arm = 1
        elif op == _IF_END:
            node.end = at
            node.stop = at + _length(buf, at)
            return node
        at += _length(buf, at)
    return None


class _Yields:
    """What the ifs of one fetch again yield (``_materialized``): the
    builder, its buffer and edits so far, where the fetch again begins,
    the line's fetches in the if, its width and the channels the ifs
    dropped (newest first), and the edits made here."""

    __slots__ = ("b", "buf", "state", "start", "starts", "width", "drops", "edits")

    def __init__(
        self, b: Any, state: dict[int, Any], start: int, starts: list[int], width: int, drops: Any
    ) -> None:
        self.b = b
        self.buf = b._buf
        self.state = state
        self.start = start
        self.starts = starts
        self.width = width
        self.drops = drops
        self.edits: list[tuple[int, str, int, Any]] = []

    def dropped(self, lo: int, hi: int, then: bool) -> list[int] | None:
        # The channel an if dropped as its then arm ended (*then*), or as it
        # ended, where the trace was in [lo, hi], the newest: an if that
        # ends its enclosing if's then arm drops its own where that arm ends.
        for at, held, when in self.drops:
            if when is then and lo <= at <= hi:
                return [cell.value.vid for cell in held.cells]
        return None

    def after(self, node: _If) -> int:
        # Past the records that follow an if's end before anything else.
        buf = self.buf
        at = node.stop
        while at < self.start and buf[at] & 0xFF not in _STRUCTURE:
            at += _length(buf, at)
        return at

    def given(self, node: _If) -> dict[tuple[int, int], int]:
        """The results of *node*, by the values of its then and else arms,
        that its end record yields."""
        buf = self.buf
        record = buf[node.end : node.stop]
        payload = list(record[2:] if record[0] >> 8 & 0xFF == 0xFF else record[1:])
        n = payload[0] if payload else 0
        pairs = zip(
            payload[1 : 1 + n],
            payload[1 + n : 1 + 2 * n],
            payload[1 + 2 * n : 1 + 3 * n],
            strict=True,
        )
        given = {(int(t), int(o)): int(r) for t, o, r in pairs}
        added = self.state.get(node.end)
        if added is not None and added[0] == "yields":
            for then, other, out in added[2]:
                given.update(zip(zip(then, other, strict=True), out, strict=True))
        for at, kind, _, extra in self.edits:
            if at == node.end and kind == "yields":
                given.update(zip(zip(extra[0], extra[1], strict=True), extra[2], strict=True))
        return given

    def yielded(self, node: _If, before: list[int], results: list[int] | None = None) -> list[int]:
        """The line's values as *node* ends: *before*, its values as *node*
        begins, where no arm changed them (an arm that changes the line's
        tone alone leaves the line's own value), else the if's results,
        *results* or new ones, which its end record yields."""
        b = self.b
        width = self.width
        starts = self.starts
        arms: list[list[int]] = []
        for arm in (0, 1):
            if arm == 0:
                end = self.dropped(node.other, node.other, True)
            else:
                end = self.dropped(node.stop, self.after(node), False)
            if end is None:
                kid = next(
                    (
                        k
                        for a, k in reversed(node.kids)
                        if a == arm and any(k.begin < s < k.stop for s in starts)
                    ),
                    None,
                )
                if kid is not None:
                    # A fetch left out, first in the kid, has the line's
                    # values where it is: those as the kid begins.
                    inner = min(s for s in starts if kid.begin < s < kid.stop)
                    left = self.state.get(inner)
                    if left is not None and left[0] == "delete":
                        end = self.yielded(kid, _named(b, inner) or before)
                    else:
                        end = self.yielded(kid, before)
            arms.append(before if end is None else end)
        then, other = arms
        changed = [i for i in range(width) if then[i] != before[i] or other[i] != before[i]]
        out = list(before)
        given = self.given(node)
        if given:
            # A pair of values the if already yields (a name its arms bound
            # to the line or tone, ``_branch_journal.join_name``), changed
            # or not, is that result: the yield takes the values.
            for i in range(width):
                result = given.get((then[i], other[i]))
                if result is not None:
                    out[i] = result
                    if i in changed:
                        changed.remove(i)
        if changed:
            for i in changed:
                if results is None:
                    out[i] = b._next_id
                    b._next_id += 1
                else:
                    out[i] = results[i]
            # The if's end record yields them too: added to those of the
            # other lines (``_ended``).
            yields = (
                [then[i] for i in changed],
                [other[i] for i in changed],
                [out[i] for i in changed],
            )
            self.edits.append((node.end, "yields", node.stop, yields))
        return out


def _materialized(
    b: Any,
    key: tuple[Any, ...],
    start: int,
    to: int,
    seen: tuple[Any, ...],
    fetch: str,
    channel: Any,
) -> None:
    """The fetch just written at *start* of the line *key* takes the
    results of the if whose record begins at *to*: the arm's fetch is given
    the place before it (where it is not itself a fetch left out, whose
    values an earlier if's results are), each if down to that fetch yields
    the line, and the fetch at *start* is left out (the module
    docstring)."""
    buf = b._buf
    # Scanned once per if: each line fetched again after it takes its
    # results.
    scans = b.__dict__.get("_arm_scans")
    if scans is None:
        scans = b._arm_scans = {}
    tree = scans.get(to)
    if tree is None:
        tree = _scan(buf, to, start)
        if tree is None or tree.stop > start:
            raise _refused(b, fetch)
        tree.spans = _opaque(tree)
        scans[to] = tree
        b._arm_scanned = max(b.__dict__.get("_arm_scanned", 0), tree.stop)
    state = _state(b)
    starts = sorted(s for s in seen[3] if tree.begin < s < tree.stop)
    if not starts:
        raise _refused(b, fetch)
    first = starts[0]
    # A fetch left out names the fetch the line's values come from (the
    # root): moved before an if inside this one, the root is moved before
    # this one, and the arms that do not fetch the line yield its values;
    # else they yield the values of the first fetch here.
    root = first
    left = state.get(root)
    while left is not None and left[0] == "delete":
        root = left[2][2]
        left = state.get(root)
    placed = state.get(root)
    if placed is not None and placed[0] == "move":
        place = placed[2]
    else:
        place = root
    moved = tree.begin <= place < tree.stop
    source = root if moved else first
    values = _named(b, source)
    ours = [cell.value.vid for cell in channel.cells]
    if values is None or len(values) != len(ours):
        raise _refused(b, fetch)
    for s in starts:
        if any(a <= s < z for a, z in tree.spans):
            raise _refused(b, fetch)
    # The channels the ifs dropped, newest first, back to where this if
    # begins.
    drops: list[tuple[int, Any, bool]] = []
    dropped = b._arm_lines.get(None)
    if dropped is not None:
        log = dropped[0]
        at = dropped[1].get(key)
        while at is not None:
            where, _, held, then, at = log[at]
            if where < tree.begin:
                break
            drops.append((where, held, then))
    patch = _Yields(b, state, start, starts, len(values), drops)
    taken = patch.yielded(tree, values, ours)
    edits = patch.edits
    if taken != ours:
        # A value no arm changed is the one the line had before the if: the
        # fetch written here, left out, names it, as do its channel's uses.
        own = {old: new for old, new in zip(ours, taken, strict=True) if old != new}
        written = start + _VALUES_AT.get(buf[start] & 0xFF, 2)
        for place, old in enumerate(ours):
            if old in own:
                buf[written + place] = own[old]
        for cell in channel.cells:
            new = own.get(cell.value.vid)
            if new is not None:
                cell.value.vid = new
    if moved:
        edits.append((root, "move", root + _length(buf, root), to))
    left_out = (source, to, root)
    for s in starts[1:]:
        if state.get(s, ("",))[0] != "delete":
            b._op_count -= 1
        edits.append((s, "delete", s + _length(buf, s), left_out))
    # The fetch written here is the if's results.
    edits.append((start, "delete", b._cur, left_out))
    b._op_count -= 1
    _spliced(b, start, edits)
    for vid, value in zip(ours, values, strict=True):
        if value in b._line_qudit:
            b._line_qudit[vid] = b._line_qudit[value]


def _spliced(b: Any, start: int, edits: list[tuple[int, str, int, Any]]) -> None:
    """Has *b* give its records with *edits*, which a rollback to *start*
    or before takes back."""
    own = b.__dict__
    splices: list[tuple[int, int, str, int, Any]] | None = own.get("_splices")
    if splices is None:
        splices = b._splices = []
        b._splice_state = {}
    _hook(b)
    state = b._splice_state
    for at, kind, stop, extra in edits:
        splices.append((start, at, kind, stop, extra))
        _put(state, at, kind, stop, extra)


def _put(state: dict[int, tuple[str, int, Any]], at: int, kind: str, stop: int, extra: Any) -> None:
    if kind == "yields":
        # An if's end record: the yields of each line, in order.
        had = state.get(at)
        if had is not None:
            had[2].append(extra)
            return
        extra = [extra]
    state[at] = (kind, stop, extra)


def _ended(buf: Any, at: int, stop: int, yields: list[Any]) -> array[int]:
    """The end record of an if at *at* in *buf* with *yields* (each line's
    values from the then arm, from the else arm, and the if's results)
    added: [n, then(n), else(n), results(n)] as ``packed_ir_builder``
    writes it."""
    record = buf[at:stop]
    payload = list(record[2:] if record[0] >> 8 & 0xFF == 0xFF else record[1:])
    n = payload[0]
    then = payload[1 : 1 + n]
    other = payload[1 + n : 1 + 2 * n]
    results = payload[1 + 2 * n : 1 + 3 * n]
    for arm0, arm1, out in yields:
        then += arm0
        other += arm1
        results += out
    new = [len(then), *then, *other, *results]
    header = _IF_END | (min(len(new), 0xFF) << 8)
    return array("q", [header, len(new), *new] if len(new) >= 0xFF else [header, *new])


_STRUCTURE = frozenset(
    {_IF_BEGIN, _ELSE, _IF_END, _FOR_BEGIN, _FOR_END, _BLOCK_BEGIN, _BLOCK_END, *_LINE_FETCHES}
)


def _opaque(node: _If) -> list[tuple[int, int]]:
    spans = list(node.opaque)
    for _, kid in node.kids:
        spans += _opaque(kid)
    return spans


def _state(b: Any) -> dict[int, tuple[str, int, Any]]:
    """By where its records begin, what is done to a record of the trace:
    ("move", its end, where it goes), ("delete", its end, (where the fetch
    whose values the line has before the if whose results it takes begins,
    where that if begins, where the fetch the line's values come from
    begins)) or ("yields", its end, what an if's end record yields besides
    its own, line by line). Kept by
    ``_spliced`` and the rollback (``_hook``)."""
    state: dict[int, tuple[str, int, Any]] = b.__dict__.get("_splice_state") or {}
    return state


def _undone(b: Any, cursor: int) -> None:
    """What the trace from *cursor* on kept here is taken back: the edits of
    fetches written there, the channels ifs dropped there, and the coupling
    lines fetched there, which the tracer's log of acquisitions does not
    list."""
    own = b.__dict__
    splices = own.get("_splices")
    if splices and splices[-1][0] >= cursor:
        while splices and splices[-1][0] >= cursor:
            splices.pop()
        state = b._splice_state
        state.clear()
        for _, at, kind, stop, extra in splices:
            _put(state, at, kind, stop, extra)
    if own.get("_arm_scanned", 0) > cursor:
        # The ifs whose records the trace writes again.
        scans = b._arm_scans
        for to in [to for to, tree in scans.items() if tree.stop > cursor]:
            del scans[to]
        b._arm_scanned = max((tree.stop for tree in scans.values()), default=0)
    kept = b._arm_lines
    if not kept:
        return
    dropped = kept.get(None)
    if dropped is not None:
        log, heads = dropped
        # A then arm's drop is logged where its if's else record begins, an
        # if's own drop after its end record: one at the cursor is of an if
        # before it, since the trace from the cursor on begins no if there.
        while log and log[-1][0] > cursor:
            _, key, _, _, earlier = log.pop()
            if earlier is None:
                del heads[key]
            else:
                heads[key] = earlier
    for key in own.get("_arm_couplings") or ():
        entry = kept.get(key)
        while entry is not None and entry[3][-1] >= cursor:
            entry = entry[4]
        if entry is None:
            kept.pop(key, None)
        else:
            kept[key] = entry


def _hook(b: Any, buffer: bool = True) -> None:
    """Puts *b*'s rollback through ``_undone`` and, with *buffer*, its
    buffer through the edits. A rollback put over another names it
    (``wraps``): where none of those *b*'s rollback goes through is one of
    these, as after a tracer put its own rollback back
    (``_loop_bits._as_it_is``), one is put over them all."""
    own = b.__dict__
    held = weakref.ref(b)
    top = own.get("rollback")
    while top is not None and not hasattr(top, "drops_moved"):
        top = getattr(top, "wraps", None)
    if top is None:
        before = own.get("rollback")

        def rolled_back(checkpoint: tuple[Any, ...]) -> None:
            builder = held()
            assert builder is not None
            if before is None:
                type(builder).rollback(builder, checkpoint)
            else:
                before(checkpoint)
            _undone(builder, checkpoint[0])

        rolled_back.drops_moved = True  # type: ignore[attr-defined]
        rolled_back.wraps = before  # type: ignore[attr-defined]
        b.rollback = b._arm_rollback = rolled_back
    if buffer and "_splice_buffer" not in own:
        written = own.get("get_buffer")

        def get_buffer() -> array[int]:
            builder = held()
            assert builder is not None
            buf: array[int] = type(builder).get_buffer(builder) if written is None else written()
            if not builder.__dict__.get("_splices"):
                return buf
            out = array("q")
            for at, n, words in _runs(builder, len(buf)):
                out += buf[at : at + n] if words is None else words
            return out

        b.get_buffer = b._splice_buffer = get_buffer


def _runs(b: Any, end: int) -> list[tuple[int, int, Any]]:
    """The words of a buffer of *end* words as the builder gives them, as
    (where the trace wrote them, how many, the words that stand for them or
    None) in order."""
    state = _state(b)
    inserts: dict[int, list[tuple[int, int, Any]]] = {}
    skips: dict[int, int] = {}
    for at, (kind, stop, extra) in state.items():
        skips[at] = stop
        if kind == "move":
            inserts.setdefault(extra, []).append((at, stop - at, None))
        elif kind == "yields":
            words = _ended(b._buf, at, stop, extra)
            inserts.setdefault(at, []).append((at, len(words), words))
    for placed in inserts.values():
        placed.sort(key=lambda run: (run[2] is not None, run[0]))
    cuts = sorted({0, end, *inserts, *skips, *skips.values()})
    runs: list[tuple[int, int, Any]] = []
    skip_to = 0
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        runs += inserts.get(lo, ())
        skip = skips.get(lo)
        if skip is not None:
            skip_to = max(skip_to, skip)
        if lo >= skip_to and hi > lo:
            runs.append((lo, hi - lo, None))
    runs += inserts.get(end, ())
    return runs


def traced_word(builder: Any, word: int) -> int:
    """Where the trace wrote the word *word* of *builder*'s buffer, as the
    builder gives it: a trace of the same kernel again writes it there."""
    if not builder.__dict__.get("_splices"):
        return word
    given = 0
    for at, n, words in _runs(builder, builder._cur):
        if word < given + n:
            return at + (word - given if words is None else 0)
        given += n
    return word
