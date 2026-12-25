# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the arms around a test have settled.

Python, running a kernel for one combination of outcomes, takes each test
of a measurement result the way that outcome says, however often the kernel
tests it. The tracer traces both arms of an if on a result, so inside an
arm it knows that result, and the results that the truth of a condition
kept in a value forces: a test of one of them there is the jump Python
takes, and the arm no outcome reaches is not traced. What an arm knows is
called its facts.

They are read from the builder's record of the regions that are open: the
region of an if holds what the if tests ("if") and is in its else arm once
it has an "else". The facts of a region are found when a test inside it
first asks, and kept with it ("known": the id of each value an if around
tests, with the place of that if among the regions), so a test costs one
look-up however deep it is.

A loop traced as one body (a region without "if") is traced once, with the
values that enter the loop standing for the values of every round: a
result that enters on a name the body binds (anywhere in it, on any path)
stands for each round's value of that name, and a test of it outside the
loop says nothing of it inside. Every other result is one value in every
round, so what the arms around the loop know of it holds in the body too,
as it does with the loop written out (``_carried``). These are taken as
carried all the same: a result in a list, a set or a dict (in a tuple it
is not); a result that another name also holds (``z = m``, ``z = not m``,
``z = m and n``) where the body binds that other name (facts are kept by
the id of a result, and a test of that name in the body tests the same
id); and the truth that the condition kept in a value an if around the
loop tests forces (``c = m and n`` and ``if c:``: ``if m:`` in the body
stays an if).
Facts of the arms inside the body hold there: they are of one round.

The tracer asks only for a value that an if being traced tests, or that a
condition kept in a value tests once an if on that condition was traced
(the mark on its name, ``IRValue.name``): a test of any other value is an
if as it always was, and this module is not imported.
"""

from __future__ import annotations

import sys
from bisect import bisect_left
from typing import Any

from .._errors import CompilationError, _hide
from . import _bytecode_normalize as bc
from ._emitter import (
    _MISSING,
    PulseIREmitter,
    _Choice,
    _NotMeasurement,
    _NotRollableError,
    _UndefinedLocalError,
    _Unrolled,
)
from .ir_builder import IRValue, same_number

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def test_in_arm(
    emitter: Any, value: Any, prog: Any, index: int, cond: Any, jump_if_true: bool, lines: Any
) -> int:
    """Where tracing goes on after the conditional jump ``prog.instrs[
    index]`` on *cond*, a test of the marked *value* inside an arm: after
    the jump as Python takes it, where an arm around settles the test; else
    after the if it is traced as, with the mark off, which *value* then
    gets back."""
    outcome = settled(emitter.b, value, prog, index, lines)
    if outcome is not None:
        negated = cond.__class__ is _NotMeasurement
        target: int = prog.instrs[index][1]
        return target if (outcome is not negated) is jump_if_true else index + 1
    value.name = ""
    try:
        return emitter._runtime_branch(prog, index, cond, jump_if_true)  # type: ignore[no-any-return]
    finally:
        value.name = True


def settled(builder: Any, value: Any, prog: Any, index: int, lines: Any) -> bool | None:
    """The truth of *value*, a measurement result or the i1 of a condition
    that the conditional jump ``prog.instrs[index]`` inside an arm of an if
    tests, where an arm around the jump settles it; None where none does,
    and where the arms of the jump leave a value that is used as a value
    (``_leaves_value``): that test stays an if, so that the value is the
    choice it is anywhere else."""
    try:
        regions = builder._regions
    except AttributeError:
        held = _fact_in_ops(builder, value.vid)
    else:
        known = regions[-1].get("known")
        if known is None:
            known = _known(builder, regions)
        at = known.get(value.vid)
        if at is not None:
            held = "else" not in regions[at]
        elif None in known:
            held = _forced_fact(builder, regions, known, value.vid)
        else:
            return None
    if held is None or _leaves_value(prog, index):
        return None
    watch_entering(builder, lines)
    return held


def _known(builder: Any, regions: list[dict[Any, Any]]) -> dict[Any, Any]:
    """The facts of the innermost of *regions*, all open: ``{id: place}``
    of each value that an if around tests, up to the nearest loop traced as
    one body, and under None the places of the ifs on the i1 of a condition
    kept in a value; past that loop, those of the ifs around it on a value
    the loop does not carry (``_across``)."""
    last = len(regions) - 1
    at = last
    while at >= 0 and "known" not in regions[at] and "if" in regions[at]:
        at -= 1
    known: dict[Any, Any]
    if at < 0:
        known = {}
    else:
        known = regions[at].get("known")  # type: ignore[assignment]
        if known is None:
            known = _across(builder, regions, at)
    for place in range(at + 1, last + 1):
        tested = regions[place]["if"][0]
        known = dict(known)
        known[tested.vid] = place
        if tested.vtype == "i1" and getattr(builder, "_condition_trees", None) is not None:
            from ._kept import _tree_of

            if _tree_of(builder, tested) is not None:
                known[None] = (*known.get(None, ()), place)
        regions[place]["known"] = known
    return known


def _across(builder: Any, regions: list[dict[Any, Any]], at: int) -> dict[Any, Any]:
    """The facts that cross into the loop traced as one body whose region
    is ``regions[at]``: those of the regions around it, but for the values
    the loop may carry (``_carried``) and the truths a condition kept in a
    value forces. None cross a loop whose names and code are not known."""
    region = regions[at]
    entered = _entered(builder, at, False)
    known: dict[Any, Any] = {}
    if entered is not None and at > 0:
        around = regions[at - 1].get("known")
        if around is None:
            around = _known(builder, regions[:at])
        if around:
            carried = _carried(*entered)
            known = {
                vid: place
                for vid, place in around.items()
                if vid is not None and vid not in carried
            }
    region["known"] = known
    return known


def _entered(builder: Any, index: int, by_ops: bool) -> tuple[Any, ...] | None:
    """The names entering the loop traced as one body whose region is
    ``builder._regions[index]`` (or, *by_ops*, whose scf.for is
    ``builder.ops[index]``), and its code: from the Python stack entry of
    the tracer's ``_roll`` that traces it, the innermost one of that place
    where a loop is traced again; None where none is found."""
    entry: Any = sys._getframe(1)
    while entry is not None:
        if entry.f_code is _ROLL:
            at = entry.f_locals
            if "saved_locals" in at and at["self"].b is builder:
                mark = at["checkpoint"]
                if (mark[0] if by_ops else len(mark[4])) == index:
                    return (
                        at["saved_locals"],
                        at["unbound"],
                        at["prog"],
                        at["for_idx"],
                        at["exit_idx"],
                    )
        entry = entry.f_back
    return None


def _carried(
    entered: dict[str, Any], unbound: dict[str, Any] | None, prog: Any, for_idx: int, exit_idx: int
) -> set[int]:
    """The id of each result and i1 that may stand for each round's value
    in the body of the loop whose instructions are ``prog.instrs[for_idx +
    1 : exit_idx]``: those held by a name the body binds anywhere, and
    those held in a list, a set or a dict (``_shared_results_in``), of the
    names entering the loop (*entered*, *unbound*)."""
    stored = {arg for op, arg in prog.instrs[for_idx + 1 : exit_idx] if op in _STORES}
    found: list[int] = []
    for names in (entered, unbound or {}):
        for name, value in names.items():
            if name in stored:
                _results_in(value, found, 0)
            elif value.__class__ not in _ALONE:
                _shared_results_in(value, found, 0)
    return set(found)


def _shared_results_in(value: Any, found: list[int], depth: int) -> None:
    """Add to *found* the id of each measurement result and i1 that
    *value* holds in a list, a set or a dict, which another holder of it
    can change. A tuple cannot change: what it holds is looked into."""
    if depth >= 8:
        return
    if isinstance(value, (tuple, frozenset)):
        for item in value:
            if item.__class__ not in _ALONE:
                _shared_results_in(item, found, depth + 1)
    elif isinstance(value, (list, set, dict)):
        _results_in(value, found, depth)


def _forced_fact(builder: Any, regions: Any, known: dict[Any, Any], vid: int) -> bool | None:
    """The truth of the result of id *vid* that an if around, on the i1 of
    a condition kept in a value, forces; None if none does."""
    from ._kept import _forced

    for at in known[None]:
        region = regions[at]
        for cond, taken in _forced(builder, region["if"][0], "else" not in region):
            if cond.vid == vid:
                return bool(taken)
    return None


def facts(builder: Any) -> list[tuple[int, bool]]:
    """What the arms being traced settle, as (id, truth): each result or i1
    an if around tests, and each result that the truth of a condition kept
    in a value forces."""
    regions = getattr(builder, "_regions", None)
    if regions is None:
        return _facts_in_ops(builder)
    if not regions:
        return []
    known = regions[-1].get("known")
    if known is None:
        known = _known(builder, regions)
    found = [(vid, "else" not in regions[at]) for vid, at in known.items() if vid is not None]
    if None in known:
        from ._kept import _forced

        for at in known[None]:
            region = regions[at]
            forced = _forced(builder, region["if"][0], "else" not in region)
            found.extend((cond.vid, taken) for cond, taken in forced)
    return found


def _fact_in_ops(builder: Any, vid: int) -> bool | None:
    for tested, held in _facts_in_ops(builder):
        if tested == vid:
            return held
    return None


def _facts_in_ops(builder: Any) -> list[tuple[int, bool]]:
    """``facts`` for a builder that keeps its ops as objects and no record
    of the regions that are open: the ifs around, from the ops, past a loop
    traced as one body for the values it does not carry (``_across``)."""
    found = []
    depth = 0
    other = False
    carried: set[int] = set()
    ops = builder.ops
    for index in range(len(ops) - 1, -1, -1):
        op = ops[index]
        kind = op.kind
        if kind == "scf.if_end" or kind == "scf.for_end":
            depth += 1
        elif kind == "scf.else":
            if not depth:
                other = True
        elif kind == "scf.if":
            if depth:
                depth -= 1
            else:
                vid = op.operands[0].vid
                if vid not in carried:
                    found.append((vid, not other))
                other = False
        elif kind == "scf.for":
            if depth:
                depth -= 1
            else:
                entered = _entered(builder, index, True)
                if entered is None:
                    break
                carried |= _carried(*entered)
    return found


def _leaves_value(prog: Any, index: int) -> bool:
    """Whether the arms of the conditional jump ``prog.instrs[index]``
    leave a value that is then used as a value: `and` / `or` used for
    their value, and a conditional expression. One that is itself a
    condition, as in `if (a if m else b):`, is jumps alone and leaves
    none.

    `and` / `or` used for their value keep the tested value across the
    jump: a COPY comes before it. The arm below the jump of a conditional
    expression ends "value; jump over the other arm", where the arm of a
    statement ends in a statement and the arm of a condition in a test.
    Some Python versions write no jump over the other arm where what
    follows is short (the rest of a function's or a loop body's last
    statement): they copy it into both arms. The copy is told by its
    instructions, which are the same in both arms and of the same place in
    the source; the arm is what comes before it."""
    instrs = prog.instrs
    if instrs[index - 1][0] is bc.COPY:
        return True
    target = instrs[index][1]
    last = target - 1
    if last <= index:
        return False
    op, arg = instrs[last]
    if op is bc.JUMP and arg > last:
        return last - 1 > index and instrs[last - 1][0] not in _LEAVE_NO_VALUE
    positions = prog.positions
    place = positions[last]
    if place is None or place[0] is None:
        # No place in the source to tell a copy by: an arm that runs to
        # the function's end is taken to leave a value.
        return op is bc.RETURN
    # The end of the copy in the other arm: the same instruction, of the
    # same place.
    other = _copy_at(prog, last, place, target)
    if other < 0:
        return False
    while (
        last > index
        and other >= target
        and instrs[last] == instrs[other]
        and positions[last] == positions[other]
    ):
        last -= 1
        other -= 1
    return last > index and instrs[last][0] not in _LEAVE_NO_VALUE


def _copy_at(prog: Any, last: int, place: Any, target: int) -> int:
    """The first index from *target* on of the instruction
    ``prog.instrs[last]`` at the place *place* in the source; -1 if none.

    Looked up in an index of the function's instructions by instruction
    and place, made once per function: a scan to the function's end for
    each test costs the square of the function's length. A Region's
    instructions are the function's, but for the ends of the ifs being
    traced written in: an index is taken where the Region still holds the
    function's instruction, as a scan of the Region's would."""
    instrs = prog.instrs
    want = instrs[last]
    base = getattr(prog, "base", prog)
    hit = _COPIES.get(id(base))
    if hit is None or hit[0] is not base:
        if len(_COPIES) >= _COPIES_LIMIT:
            _COPIES.clear()
        index: dict[Any, list[int]] = {}
        for at, key in enumerate(zip(base.instrs, base.positions, strict=False)):
            try:
                index.setdefault(key, []).append(at)
            except TypeError:
                pass
        hit = (base, index)
        _COPIES[id(base)] = hit
    try:
        found = hit[1].get((want, place))
    except TypeError:
        found = None
    if found is None:
        # An instruction that is no key (an end written in, or one with an
        # argument that cannot be hashed): the scan.
        positions = prog.positions
        size = len(instrs)
        other = target
        while other < size and (instrs[other] != want or positions[other] != place):
            other += 1
        return other if other < size else -1
    for other in found[bisect_left(found, target) :]:
        if instrs[other] == want:
            return other
    return -1


# ``_copy_at``'s index per function: ``{id(code): (code, index)}``.
_COPIES: dict[int, tuple[Any, dict[Any, list[int]]]] = {}
_COPIES_LIMIT = 4096


# The instructions that end a statement or a test, and leave no value.
_LEAVE_NO_VALUE = frozenset(
    {
        bc.POP_TOP,
        bc.STORE_FAST,
        bc.JUMP,
        bc.JUMP_IF_FALSE,
        bc.JUMP_IF_TRUE,
        bc.JUMP_IF_NONE,
        bc.JUMP_IF_NOT_NONE,
        bc.STORE_DEREF,
        bc.STORE_SUBSCR,
        bc.DELETE_FAST,
        bc.DELETE_SUBSCR,
        bc.STORE_FAST_MAYBE,
        bc.RETURN,
        bc.RAISE,
        bc.UNSUPPORTED,
    }
)


def reduced(tree: Any, builder: Any) -> Any:
    """*tree*, the truth of a value per outcome of the results that chose
    it, with what the arms around the test settle put in."""
    for vid, taken in facts(builder):
        tree = _put_in(tree, vid, taken)
        if tree.__class__ is bool:
            break
    return tree


def _put_in(tree: Any, vid: int, taken: bool) -> Any:
    """*tree*, a truth per outcome, where the result or i1 of id *vid* is
    *taken*. By id, as a test in an arm is asked for (``settled``)."""
    if tree.__class__ is not _Choice:
        return tree
    if tree.cond.vid == vid:
        return _put_in(tree.then if taken else tree.other, vid, taken)
    then, other = _put_in(tree.then, vid, taken), _put_in(tree.other, vid, taken)
    if then is tree.then and other is tree.other:
        return tree
    if then is other or (then.__class__ is bool and other.__class__ is bool and then == other):
        return then
    return _Choice(tree.cond, then, other, tree.name, tree.line, tree.scope)


# ── Results that enter a loop traced as one body ─────────────────────
#
# The body of such a loop is traced once, with the values that enter the
# loop: a result that enters on a name the body rebinds stands, in the
# body, for each round's value of that name. Another holder of the same
# result (another name, a list, a value it chose) that the body reads
# means the result as it was before the loop, which one id cannot say
# too. In a trace in which no test was settled such a name enters the loop
# on a value of its own (``_loop_entries``), which is called for every
# loop after a readout and checks the names here first, where a test was
# settled. Once an arm that no outcome reaches was left untraced, the
# names that arm would have rebound still hold what they held, so a loop
# that follows may be entered by a result on two holders where it was not
# before: from then on such a loop is written out round by round, in
# which every holder has its own value.


class EnteringResultError(_NotRollableError):
    """A result enters a loop that is being traced as one body on a name
    the body rebinds, and the body reads another holder of it or rebinds
    another name of it: in the body the result stands for each round's
    value of the name, which is not what the other holder means. The loop
    is written out instead."""


_ROLL = PulseIREmitter._roll.__code__
_STORES = frozenset(
    {bc.STORE_FAST, bc.STORE_DEREF, bc.DELETE_FAST, bc.STORE_FAST_MAYBE, bc.LOAD_FAST_AND_CLEAR}
)
_LOADS = frozenset({bc.LOAD_FAST, bc.LOAD_DEREF, bc.LOAD_FAST_AND_CLEAR})


def watch_entering(builder: Any, lines: Any) -> None:
    """From here on in the trace that *builder* is of (*lines* are its
    lines), check the names entering each loop traced as one body
    (``entering_names``).

    The loops whose bodies are being traced now began unchecked: they are
    the frames of the tracer's ``_roll`` up this thread's stack, each
    holding the names that entered its loop and its instructions. Each is
    checked once, here. One that fails is written out: the error ends the
    trace of the innermost body, which is traced again round by round and
    comes here again, until the loop that failed is the one that ends."""
    late = getattr(builder, "entering_late", None)
    first = late is None
    if first:
        late = builder.entering_late = []
        lines.entering = entering_names
        if not builder._n_readouts:
            # No readout yet (a test of an answer's condition held in a
            # name, or of a number an answer chose, was settled): the
            # loops from here on are handed over all the same.
            from ._loop_bits import look_at_loops

            look_at_loops(builder)
    elif not late:
        return
    flow = getattr(builder, "_flow", None)
    if flow is not None and not any(loop for _, loop in flow):
        # No loop is being traced as one body.
        del late[:]
        return
    frame: Any = sys._getframe(1)
    traced = []
    while frame is not None:
        if frame.f_code is _ROLL:
            at = frame.f_locals
            # Not the call that only hands the loop to ``_loop_entries``.
            if "saved_locals" in at:
                traced.append(at)
        frame = frame.f_back
    if first:
        for at in traced:
            try:
                entering_names(
                    at["saved_locals"], at["unbound"], at["prog"], at["for_idx"], at["exit_idx"]
                )
            except EnteringResultError:
                # Told by the dict of its names, the frame's own; the dict
                # is kept, so that no later loop's has its id.
                late.append(at["saved_locals"])
    if late:
        still = {id(at["saved_locals"]) for at in traced}
        late[:] = [loop for loop in late if id(loop) in still]
        if late:
            raise EnteringResultError


def entering_names(
    entered: dict[str, Any], unbound: dict[str, Any] | None, prog: Any, for_idx: int, exit_idx: int
) -> None:
    """Raise ``EnteringResultError`` if a result enters the loop whose
    instructions are ``prog.instrs[for_idx + 1 : exit_idx]`` on a name the
    body stores to, while the body reads another name that holds it or
    stores to another name of it. *entered* and *unbound* are the names
    entering the loop."""
    stored = set()
    loaded = set()
    for op, arg in prog.instrs[for_idx + 1 : exit_idx]:
        if op in _STORES:
            stored.add(arg)
            if op is bc.LOAD_FAST_AND_CLEAR:
                loaded.add(arg)
        elif op in _LOADS:
            loaded.add(arg)
    assigned = bc.targets_in(prog.instrs[for_idx + 1 : exit_idx])
    stored |= assigned
    loaded |= assigned
    if not stored:
        return
    # id of a result -> the names of it that the body stores to.
    rebound: dict[int, set[str]] = {}
    read: list[tuple[str, list[int]]] = []
    for names in (entered, unbound or {}):
        for name, value in names.items():
            found: list[int] = []
            _results_in(value, found, 0)
            if not found:
                continue
            if name in loaded:
                read.append((name, found))
            if name in stored and value.__class__ in _RESULTS:
                rebound.setdefault(found[0], set()).add(name)
    for holders in rebound.values():
        if len(holders) > 1:
            # The body may rebind the two names to two values: one result
            # cannot be carried through the loop as both.
            raise EnteringResultError
    for name, found in read:
        for vid in found:
            its_names = rebound.get(vid)
            if its_names is not None and name not in its_names:
                raise EnteringResultError


_RESULTS = (IRValue, _NotMeasurement)
# Values that hold their results alone: no other holder of a value can
# change what one of them holds (a list or a dict can).
_ALONE = (IRValue, _NotMeasurement, _Choice)


def _results_in(value: Any, found: list[int], depth: int) -> None:
    """Add to *found* the id of each measurement result and i1 that
    *value* is, tests or holds."""
    cls = value.__class__
    if cls is _NotMeasurement:
        value = value.value
        cls = value.__class__
    if cls is IRValue:
        if value.vtype == "measurement" or value.vtype == "i1":
            found.append(value.vid)
    elif cls is _Choice:
        _results_in(value.cond, found, depth)
        _results_in(value.then, found, depth)
        _results_in(value.other, found, depth)
    elif depth < 8:
        if isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                _results_in(item, found, depth + 1)
        elif isinstance(value, dict):
            for item in value.values():
                _results_in(item, found, depth + 1)


# ── Names both arms bind, after an arm that was left untraced ────────


def left_by_both(
    emitter: Any, name: str, a: Any, b: Any, where: tuple[Any, ...], entered: dict[str, Any]
) -> Any:
    """What an if does with *a* and *b*, which its arms leave on *name*
    and which it does not choose between (the error for that is being
    handled): ``_MISSING``, after noting why the name has no value
    (*where*), for a read of it (``PulseIREmitter._undefined``): the name
    is then as one that only one arm binds (``apart``). In a trace that
    left an arm untraced, *a* where the two are one value.

    Both arms bind such a name where the statement that binds it follows
    the if and is traced in each arm: the arms meet later than at that
    statement, because another path from the if goes on to the loop's next
    round or ends the function, and that path was the arm no outcome
    reaches. Each arm then made its own object: an instance, an array, a
    list, an iterator. Tuples of the same items (each the same object, an
    equal number or string of one class, or such tuples) are one value, as
    a tuple cannot change.

    The error is raised again where a generator expression made before the
    if is still to be read (*entered* holds the names bound then): it was
    run when it was made, with the values its names had then, and the name
    it read would be given another value here without a refusal."""
    if emitter._lines.entering is None:
        # No arm of the trace was left untraced: two values, whatever they
        # hold.
        return apart(emitter, name, where, entered)
    for value in entered.values():
        if value.__class__ is _Unrolled:
            raise  # noqa: PLE0704
    try:
        if _one(a, b):
            return a
    except RecursionError:
        pass
    return _apart(emitter, name, where)


def apart(emitter: Any, name: str, where: tuple[Any, ...], entered: dict[str, Any]) -> Any:
    """What an if does with *a* and *b* (in *where*), which its arms leave
    on *name* and which it cannot choose between (the error for that is
    being handled): ``_MISSING``, after noting why the name has no value,
    for a read of it (``PulseIREmitter._undefined``). A name nothing reads
    after the if is no error; a read of it raises that one.

    The error is raised at once where a generator expression made before
    the if is still to be read (*entered* holds the names bound then)."""
    if name == "return":
        # What the arms return (_returned_arms.RETURNED), read as the
        # function returns.
        raise  # noqa: PLE0704
    for value in entered.values():
        if value.__class__ is _Unrolled:
            raise  # noqa: PLE0704
    # A loop kept as one body looks at the names it leaves (_round_joins).
    emitter._lines.differ = True
    return _apart(emitter, name, where)


def _apart(emitter: Any, name: str, where: tuple[Any, ...]) -> Any:
    # As a name only one arm binds, with a place whose line is asked for
    # the text of that refusal: asking raises this one.
    apart = (_Apart(emitter, name, where), where[1])
    try:
        emitter._one_arm[name] = apart
    except AttributeError:
        emitter._one_arm = {name: apart}
    return _MISSING


def too_many_values(emitter: Any, name: str, error: CompilationError) -> None:
    """The choice an if would leave on *name* has too many values
    (*error*, raised again if it is another): the name is left without a
    value, and a read of it raises *error* (``PulseIREmitter._undefined``)."""
    if error.code != "limit_exceeded" or error.__class__ is not CompilationError:
        raise error
    try:
        emitter._one_arm[name] = (_TooMany(name, error), 0)
    except AttributeError:
        emitter._one_arm = {name: (_TooMany(name, error), 0)}


class _TooMany:
    """In place of the function a name bound in one arm only is noted with:
    the error for a choice of too many values, raised where the name is
    read."""

    __slots__ = ("name", "error")

    def __init__(self, name: str, error: CompilationError) -> None:
        self.name = name
        self.error = error

    def location(self, index: int) -> Any:
        e = self.error
        error = _UndefinedLocalError(self.name, str(e))
        error.__dict__.update(e.__dict__)
        raise error from None


class _Apart:
    """In place of the function a name bound in one arm only is noted with
    (``PulseIREmitter._undefined``): the reason a name that both arms bound
    apart has no value, raised where the name is read."""

    __slots__ = ("emitter", "name", "where")

    def __init__(self, emitter: Any, name: str, where: tuple[Any, ...]) -> None:
        self.emitter = emitter
        self.name = name
        self.where = where

    def location(self, index: int) -> Any:
        prog, at, a, b, first, value = self.where
        try:
            self.emitter._check_choosable(self.name, a, b, prog, at, first, value)
        except CompilationError as e:
            # As a read of a name with no value, which a loop being traced
            # again with the name unbound learns from (``_roll``).
            error = _UndefinedLocalError(self.name, str(e))
            error.__dict__.update(e.__dict__)
            raise error from None
        return prog.location(index)


def _one(a: Any, b: Any) -> bool:
    if a is b:
        return True
    cls = a.__class__
    if cls is not b.__class__:
        return False
    if cls is tuple:
        return len(a) == len(b) and all(map(_one, a, b))
    return cls in (int, float, complex, str, bytes) and bool(same_number(a, b))
