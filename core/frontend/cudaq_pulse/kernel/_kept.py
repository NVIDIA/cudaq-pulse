# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conditions on measurement results kept in a value, and what an arm of an
if leaves that results chose: the i1 an if tests for a kept condition and
the truth it keeps with it, what that truth forces in the arms of the if,
a value an arm leaves that was made inside it, a number kept on the stack
across the test of ``and`` / ``or``, and the truth of a number that
conditions on answers chose.

Loaded when a kernel first tests a condition kept in a value, keeps a
number across such a test or leaves such a value in an arm: a kernel whose
ifs choose between plain values does not import it.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from ._emitter import (
    _Choice,
    _choice_map,
    _describe,
    _in_arm,
    _NotMeasurement,
)
from .ir_builder import (
    AnswerValue,
    CompilationError,
    IRValue,
    UndecidableComparison,
    contains_answer,
    same_number,
)

if TYPE_CHECKING:
    from ._bytecode_normalize import DecodedCode
    from ._emitter import PulseIREmitter

from .._errors import _hide
from ._conditions import (
    _bit_select,
    _held,
    _made_in_if,
    _truth_arm,
    _watch_choices,
    bit_select,
    chosen_condition,
    is_condition,
    negated,
    truth_choice,
    truth_value,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def _forced(builder: Any, tested: IRValue, held: bool) -> Any:
    """The results that the i1 *tested* forces where it holds (*held*) or
    does not, as (result, truth): for the i1 of a condition kept in a
    value, each result of its truth that only one outcome of leaves the
    truth as it is (`m0 and m1` holds only where both are set). Nothing for
    the i1 of a condition on answers."""
    kept = _tree_of(builder, tested)
    if kept is None:
        return ()
    tree, forced = kept[0], kept[1]
    made: list[tuple[IRValue, bool]] | None = forced.get(held)
    if made is None:
        made = []
        forced[held] = made
        seen: set[int] = set()

        def results(value: Any) -> Any:
            if value.__class__ is _Choice:
                if value.cond.vid not in seen:
                    seen.add(value.cond.vid)
                    yield value.cond
                yield from results(value.then)
                yield from results(value.other)

        for cond in results(tree):
            for taken in (True, False):
                # Where the result is *taken* the truth is never *held*.
                if _in_arm(tree, cond, taken) is (not held):
                    made.append((cond, not taken))
                    break
    return made


def kept_test(choice: _Choice, decided: _Choice, emitter: PulseIREmitter) -> Any:
    """What a conditional jump branches on for *choice*, a condition kept
    in a value, *decided* being its truth per outcome of the results it
    tests: a bool or one result (or ``not`` of one) where the arms around
    the jump settle the others, else its i1, a select of true and false per
    result. The if on the i1 is one if, whose arms are traced once."""
    builder = emitter.b
    left: Any = decided
    from ._settled import reduced, watch_entering

    if getattr(builder, "_regions", True):
        # Inside an arm, or with a builder that keeps no record of them.
        left = reduced(decided, builder)
    # The condition is tested on its results here, in a loop traced as one
    # body: a result that enters the loop on a name the body rebinds would
    # stand for each round's value (as for a number, ``number_test``).
    watch_entering(builder, emitter._lines)
    if left.__class__ is bool:
        return left
    if left.then.__class__ is bool and left.other.__class__ is bool:
        return left.cond if left.then else _NotMeasurement(left.cond)
    return tree_bit(choice if left is decided else left, left)


def tree_bit(choice: _Choice, tree: _Choice) -> IRValue:
    """The i1 an if tests for *choice*, a condition kept in a value or the
    truth of a number per outcome: a select of true and false per result or
    answer. Its truth per outcome is *tree*, which the builder noted for
    this thread keeps with the i1: for the tests inside the arms of the if
    (``_forced``) and for what leaves an arm the i1 was made in
    (``_leaving``)."""
    builder = _held.builder
    then, other = _bit(builder, choice.then), _bit(builder, choice.other)
    vid = _bit_select(builder, choice.cond.vid, then, other)
    trees = getattr(builder, "_condition_trees", None)
    if trees is None:
        trees = builder._condition_trees = {}
    # With the i1 itself: a loop body that is traced again gives its ids to
    # other values.
    bit = IRValue(vid, "i1")
    trees[vid] = (tree, {}, bit)
    # A test, inside an arm of the if, of a result the condition tests asks
    # what that arm settles (``_bit``; IRValue.name).
    if choice.cond.__class__ is IRValue:
        choice.cond.name = True
    return bit


def _tree_of(builder: Any, bit: IRValue) -> Any:
    """What ``tree_bit`` kept for the i1 *bit*: (its truth per outcome, the
    results it forces, the i1); None for any other i1, also one of the
    same id that is another value."""
    trees = getattr(builder, "_condition_trees", None)
    if trees is None:
        return None
    kept = trees.get(bit.vid)
    if kept is not None and kept[2] is not bit:
        return None
    return kept


def _as_condition(value: Any) -> Any:
    if value.__class__ is not _Choice:
        return value
    made = _Choice(
        value.cond,
        _as_condition(value.then),
        _as_condition(value.other),
        value.name,
        value.line,
        value.scope,
    )
    made.vtype = "condition"
    return made


def _bit(builder: Any, value: Any) -> int:
    """The id of the i1 an if tests where *value*, a condition kept in a
    value or the truth of one per outcome, is its condition: a select of
    true and false per measurement or answer."""
    if value.__class__ is bool:
        return int(builder.bit_constant(value))
    cond = value.cond
    if cond.__class__ is IRValue:
        # A result the condition tests: the truth of the condition may
        # force it in an arm of the if (IRValue.name).
        cond.name = True
    return _bit_select(builder, cond.vid, _bit(builder, value.then), _bit(builder, value.other))


def _answers_chose(choice: Any) -> bool:
    """Whether conditions on answers alone, and no measurement result,
    chose the values of *choice*."""
    if choice.__class__ is not _Choice:
        return True
    return (
        choice.cond.vtype == "i1" and _answers_chose(choice.then) and _answers_chose(choice.other)
    )


def answer_truth(choice: _Choice, value: Any) -> Any:
    """The truth of *value*, one of the values of *choice* that is known
    only when the program runs: an answer, arithmetic on answers or a
    condition on them. Where conditions on answers chose the values of
    *choice* it is a condition on answers, as the truth of *choice* then is
    (``answer_condition``); where a measurement result chose them, an if on
    *choice* would test a result and an answer in one, which is an error."""
    if not _answers_chose(choice):
        raise CompilationError(
            f"an if on {choice.origin} would test both a measurement result and "
            f"{value!r}, an answer known only when the program runs; branch on them "
            "in nested ifs, or with `and` and `or` in the if condition",
            code="runtime_value",
        )
    if value.__class__ is _NotMeasurement:
        return negated(value)
    if is_condition(value):
        return value
    return UndecidableComparison(value, "!=", 0)


def answer_condition(choice: _Choice, decided: Any) -> Any:
    """What an if on *choice* tests where *decided*, its truth for each of
    the conditions that chose it, is no bool and no single result: where
    conditions on answers alone chose it, the condition on answers
    ``c and then or not c and other`` of each choice; else an error."""
    if not _answers_chose(decided):
        raise CompilationError(
            f"an if on {choice.origin} would depend on more than one measurement; "
            "branch on the measurements instead",
            code="runtime_value",
        )

    def condition(value: Any) -> Any:
        if value.__class__ is not _Choice:
            return value
        answer = AnswerValue(value.cond.vid, "i1", value.scope)
        return bit_select(answer, condition(value.then), condition(value.other))

    return condition(decided)


def _bools(value: Any) -> bool:
    if value.__class__ is _Choice:
        return _bools(value.then) and _bools(value.other)
    return value.__class__ is bool


def chosen_number_raised(error: Exception) -> CompilationError | None:
    """The error for what Python raised (a division by zero, an operator a
    float does not have, a negative shift count) for one of the values of a
    number that measurement results chose; None if *error* was raised
    anywhere else."""
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code is _choice_map.__code__:
            break
        trace = trace.tb_next
    else:
        return None
    made = CompilationError(
        f"{error} in a number that measurement results chose: the number is computed for "
        "every outcome, also for one that no if uses it for",
        code="python_error",
        fix="choose a value Python computes it for, or compute it inside the arms of an if "
        "on the results",
    )
    for name in ("pulse_source", "pulse_callers"):
        if hasattr(error, name):
            setattr(made, name, getattr(error, name))
    return made


def _kept(
    emitter: PulseIREmitter,
    cond: IRValue,
    kept: Any,
    taken: bool,
    other: Any,
    jump_if_true: bool,
) -> tuple[Any, Any]:
    """What the two arms of the if on *cond* leave in a stack slot that held
    *kept* before it, where *kept* is not its own truth: the value of the
    arm that left it there (the arm *cond* holds in, if *taken*) and the
    value *other* of the other arm, in that order.

    *kept* is a number: one that measurement results chose, a plain one or
    an answer. It stays itself, narrowed to its arm. Where the other arm
    leaves a measurement result, ``not`` of one or a condition, that arm's
    value is the bool it is for each outcome, as a number is chosen: the
    slot then holds the number or True or False, as in Python, and an if
    on it tests its truth."""
    cls = kept.__class__
    if cls is AnswerValue and kept.dtype == "i1":
        return jump_if_true, other
    if cls is _Choice:
        value = _in_arm(kept, cond, taken)
        if value.__class__ is _Choice and value.scope != kept.scope:
            # A choice an arm of an earlier if left in *kept*: used where it is.
            narrowed = _Choice(
                value.cond, value.then, value.other, value.name, value.line, kept.scope
            )
            narrowed.vtype = value.vtype
            value = narrowed
    else:
        value = kept
    if other.__class__ is not bool and _truth_arm(other):
        scope = getattr(emitter.b, "scope", ())[:-1]  # around the if: this is its else arm
        other = _as_number(truth_value(other, scope, emitter.b))
    return value, other


def _truth_as_number(emitter: PulseIREmitter, value: Any) -> Any:
    """*value*, what an arm of an if left in a stack slot whose other arm
    left a number that measurement results chose: a measurement result,
    ``not`` of one or a condition as the choice of True and False it is
    among numbers; anything else as it is."""
    if value.__class__ is bool or not _truth_arm(value):
        return value
    scope = getattr(emitter.b, "scope", ())[:-1]  # around the if: this is its else arm
    return _as_number(truth_value(value, scope, emitter.b))


def _as_number(condition: Any) -> Any:
    """*condition*, a bool or a condition kept in a value, as the choice of
    True and False it is among numbers."""
    if condition.__class__ is not _Choice:
        return condition
    return _Choice(
        condition.cond,
        _as_number(condition.then),
        _as_number(condition.other),
        condition.name,
        condition.line,
        condition.scope,
    )


def _chosen_of_choices(
    emitter: PulseIREmitter,
    cond: IRValue,
    a: Any,
    b: Any,
    name: str,
    line: int | None,
    scope: tuple[int, ...],
    first: int,
) -> Any:
    """``chosen_value`` where an arm left a number or a condition that
    results chose."""
    if a.__class__ is _Choice:
        a = _leaving(a, first, emitter)
    if b.__class__ is _Choice:
        b = _leaving(b, first, emitter)
    if truth_choice(cond, a, b):
        chosen = chosen_condition(emitter.b, cond, a, b, name, line, scope)
        return _after_the_if(chosen, a, b, first, emitter)
    _watch_choices(emitter.b)
    if _gone(a) or _gone(b) or _made_in_if(a, first, scope) or _made_in_if(b, first, scope):
        return _left_inside(emitter, cond, a, b, name, line)
    if a.__class__ is _Choice or b.__class__ is _Choice:
        from ._chosen_numbers import check_arm_values

        check_arm_values(a, b, scope)
    return _one_per_outcome(emitter, cond, a, b, name, line, scope)


def _result_made_inside(a: Any, b: Any, first: int) -> bool:
    """``made_in_arm`` of *a* or of *b*, neither a choice."""
    if a.__class__ is _NotMeasurement:
        a = a.value
    if a.__class__ is IRValue and a.vid >= first:
        return True
    if b.__class__ is _NotMeasurement:
        b = b.value
    return b.__class__ is IRValue and b.vid >= first


def _left_inside(
    emitter: PulseIREmitter, cond: IRValue, a: Any, b: Any, name: str, line: int | None
) -> _Choice:
    """A number or a waveform made inside an arm does not exist after the
    if: the choice is kept, as any value a kernel never uses again, and an
    op or a test that is given it is refused."""
    from ._settled import watch_entering

    watch_entering(emitter.b, emitter._lines)
    return _Choice(cond, a, b, name, line, _GONE)


def _one_per_outcome(
    emitter: PulseIREmitter,
    cond: IRValue,
    a: Any,
    b: Any,
    name: str,
    line: int | None,
    scope: tuple[int, ...],
) -> Any:
    """The choice between *a* and *b*. Where the trace has an if on a
    number several results chose, whose arms are traced once for each leaf
    of its test, each arm's value is kept as what it is where *cond* holds,
    or does not, so that the values chosen through such an if stay one per
    outcome."""
    if getattr(emitter.b, "_splits", None) is not None:
        from ._chosen_numbers import outside

        a, b = _in_arm(a, cond, True), _in_arm(b, cond, False)
        if a is b or (
            a.__class__ is b.__class__ and a.__class__ in (int, float, bool) and same_number(a, b)
        ):
            # One value whatever *cond* is: it may be a choice an arm made.
            return outside(a, scope)
    return _Choice(cond, a, b, name, line, scope)


def _leaving(value: _Choice, first: int, emitter: PulseIREmitter) -> Any:
    """*value*, a choice that an arm of an if leaves, as it is after the
    if (*first* is the first id made inside the if). Where an if inside
    the arm, on the i1 of a condition on results, chose it, the i1 exists
    only in that arm: the choice is one on the results the condition
    tests, as they chose it."""
    then, other = value.then, value.other
    if then.__class__ is _Choice:
        then = _leaving(then, first, emitter)
    if other.__class__ is _Choice:
        other = _leaving(other, first, emitter)
    cond = value.cond
    if cond.vid >= first and cond.vtype == "i1":
        kept = _tree_of(emitter.b, cond)
        if kept is not None:
            from ._settled import watch_entering

            watch_entering(emitter.b, emitter._lines)
            made = _chosen_by(kept[0], then, other, value)
            return _leaving(made, first, emitter) if made.__class__ is _Choice else made
    if then is value.then and other is value.other:
        return value
    return _like(value, cond, then, other)


def _like(value: _Choice, cond: IRValue, then: Any, other: Any) -> _Choice:
    made = _Choice(cond, then, other, value.name, value.line, value.scope)
    made.vtype = value.vtype
    return made


def _chosen_by(tree: Any, a: Any, b: Any, like: _Choice) -> Any:
    """The choice between *a*, where the condition *tree* holds, and *b*,
    as a choice on the results and conditions *tree* tests; a choice like
    *like*."""
    if tree.__class__ is bool:
        return a if tree else b
    cond = tree.cond
    then = _chosen_by(tree.then, _in_arm(a, cond, True), _in_arm(b, cond, True), like)
    other = _chosen_by(tree.other, _in_arm(a, cond, False), _in_arm(b, cond, False), like)
    if then is other:
        return then
    cls = then.__class__
    if (
        cls is other.__class__
        and (cls is int or cls is float or cls is bool)
        and same_number(then, other)
    ):
        return then
    return _like(like, cond, then, other)


# The scope of a value an arm of an if left that was made inside the arm (a
# condition on a result read out there, a number chosen by one): no region,
# so a test of it or an op given it is refused anywhere (the tracer's
# ``_check_choice``), as a choice used outside its loop is.
_GONE = (-1,)


def made_in_arm(value: Any, first: int) -> bool:
    """Whether the result, ``not`` of one or condition kept in a value
    *value* tests a result or an i1 made inside a measurement-conditioned
    if, which does not exist after it. *first* is the first id made inside
    the if."""
    cls = value.__class__
    if cls is _NotMeasurement:
        value, cls = value.value, value.value.__class__
    if cls is IRValue:
        return bool(value.vid >= first)
    if cls is _Choice:
        return (
            value.cond.vid >= first
            or made_in_arm(value.then, first)
            or made_in_arm(value.other, first)
        )
    return False


def after_the_if(chosen: Any, a: Any, b: Any, first: int, emitter: PulseIREmitter) -> Any:
    """``_after_the_if`` for *a* and *b* that are no choices: nothing to do
    unless one is a result made inside the if."""
    if _result_made_inside(a, b, first):
        return _after_the_if(chosen, a, b, first, emitter)
    return chosen


def condition_of_bools(value: _Choice) -> Any:
    """*value*, a choice of no kind, as the condition its results make it
    where it is a choice of True and False alone (a comparison of a number
    that results chose); else None."""
    return _as_condition(value) if _bools(value) else None


def _after_the_if(chosen: Any, a: Any, b: Any, first: int, emitter: PulseIREmitter) -> Any:
    """*chosen*, the condition an if leaves where its arms left *a* and
    *b*, as it is after the if. One that tests a result or an i1 made
    inside an arm (*first* is the first id made inside the if) tests what
    does not exist there: it is kept, as any value a kernel never uses
    again, and marked so that a test of it is refused; so is one made from
    such a condition."""
    if chosen.__class__ is not _Choice or not (
        made_in_arm(a, first) or made_in_arm(b, first) or _gone(a) or _gone(b)
    ):
        return chosen
    from ._settled import watch_entering

    watch_entering(emitter.b, emitter._lines)
    chosen.scope = _GONE
    return chosen


# What a kept stack slot holds that is its own truth in the arm that left it
# there: a measurement result (or the i1 of a condition on answers), ``not``
# of one, a comparison of answers; and a condition kept in a value, whose
# ``vtype`` is this very string.
_TRUTHS = frozenset({IRValue, _NotMeasurement, UndecidableComparison})
_CONDITION = "condition"


def kept_slot(
    emitter: PulseIREmitter, cond: IRValue, kept: Any, a: Any, b: Any, jump_if_true: bool
) -> tuple[Any, Any]:
    """What the arms of the if on *cond* leave (*a*, *b*) in a stack slot
    that held *kept* before it. An arm that left the slot as it was is the
    short cut of an ``and`` (a jump if false) or an ``or``, or kept there
    what a chained comparison had put aside: where the slot holds a
    measurement result, ``not`` of one or a condition, that arm's value is
    the truth the jump found, false or true; any other value stays itself
    (``_kept``)."""
    if a is kept:
        cls = kept.__class__
        if (kept.vtype is _CONDITION) if cls is _Choice else (cls in _TRUTHS):
            return jump_if_true, b
        return _kept(emitter, cond, kept, True, b, jump_if_true)
    if b is kept:
        cls = kept.__class__
        if (kept.vtype is _CONDITION) if cls is _Choice else (cls in _TRUTHS):
            return a, jump_if_true
        b, a = _kept(emitter, cond, kept, False, a, jump_if_true)
        return a, b
    if b.__class__ is _Choice and b.vtype is None:
        # Ifs inside the arms chose both: where one left a number that
        # results chose, a truth is a bool among its values.
        return _truth_as_number(emitter, a), b
    if a.__class__ is _Choice and a.vtype is None:
        return a, _truth_as_number(emitter, b)
    return a, b


def truth_of(choice: _Choice, value: Any) -> Any:
    """The truth of *value*, one of the values of *choice* that is no
    bool, int or float, for an if on the choice
    (``_conditions.choice_condition``)."""
    if isinstance(value, IRValue):
        raise CompilationError(
            f"{choice.origin} is a pulse {value.vtype}, not a condition",
            code="runtime_value",
        )
    if contains_answer(value) or (value.__class__ is _NotMeasurement and value.value.vtype == "i1"):
        # A condition on answers: one more for an if on a value that
        # conditions on answers alone chose, an error with a result.
        return answer_truth(choice, value)
    return bool(value)


def tested(choice: _Choice, decided: Any, emitter: PulseIREmitter) -> Any:
    """What an if on *choice* branches on where *decided*, its truth per
    outcome, is no bool and no one result outside every arm: a condition
    kept in a value is tested as an i1 (``kept_test``), a number as one of
    its results, the arms of that if testing the others
    (``_chosen_numbers.number_test``)."""
    if choice.vtype == "condition":
        around = _tested_around(emitter.b, decided)
        if around is not None:
            return around
        if emitter._mutated is None:
            return tree_bit(choice, decided)
        return kept_test(choice, decided, emitter)
    from ._chosen_numbers import number_test

    # The frame of the tracer's loop, which asked.
    frame: Any = sys._getframe(1)
    while frame.f_code.co_name != "_loop":
        frame = frame.f_back
    return number_test(choice, decided, emitter, frame)


def _tested_around(builder: Any, tree: Any) -> Any:
    """The i1 of an if around this place, on a condition kept in a value,
    whose truth per outcome is *tree* (or ``not`` of the i1, where it is
    the opposite for every outcome): a test of the same condition inside
    an arm of that if is the jump Python takes there, whatever results the
    truth of the condition leaves open. None if no if around tests it, or
    with a builder that keeps no record of the open ifs."""
    regions = getattr(builder, "_regions", None)
    if not regions:
        return None
    known = regions[-1].get("known")
    if known is None:
        from ._settled import _known

        known = _known(builder, regions)
    for at in known.get(None, ()):
        bit = regions[at]["if"][0]
        kept = _tree_of(builder, bit)
        if kept is not None:
            same = _same_truth(kept[0], tree)
            if same:
                return bit if same > 0 else _NotMeasurement(bit)
    return None


def _same_truth(a: Any, b: Any) -> int:
    """1 where the truths per outcome *a* and *b* test the same results in
    the same order and agree for every outcome, -1 where they disagree for
    every outcome, else 0."""
    if a.__class__ is not _Choice or b.__class__ is not _Choice:
        if a.__class__ is bool and b.__class__ is bool:
            return 1 if a == b else -1
        return 0
    if a.cond.vid != b.cond.vid:
        return 0
    same = _same_truth(a.then, b.then)
    if same and _same_truth(a.other, b.other) == same:
        return same
    return 0


def not_choosable(
    name: str, a: Any, b: Any, prog: DecodedCode, index: int, cond: IRValue
) -> CompilationError:
    """The error for the values *a* and *b* the arms of the if on *cond* at
    ``prog.instrs[index]`` leave on *name* (on the stack, for ``""``),
    between which the if cannot choose (``_conditions.check_choosable``)."""
    line = prog.location(index)[1]
    measurement = cond.vtype == "measurement"
    on = "a measurement result" if measurement else "a runtime condition"
    if name == "return":
        # What the arms returned (_returned_arms.RETURNED).
        subject = "the value the function returns"
        where = f"the {'measurement' if measurement else 'runtime'}-conditioned if at line {line}"
        outside = "return numbers the arms set, after the if"
    elif name:
        subject = f"{name!r}"
        where = f"the {'measurement' if measurement else 'runtime'}-conditioned if at line {line}"
        outside = "use it inside each arm"
    else:
        subject = "the value of the conditional expression, `and` or `or`"
        where = f"that expression at line {line}"
        outside = "use an if statement with the op in each arm"
    if measurement and (is_condition(a) or is_condition(b)):
        return CompilationError(
            f"{subject} would depend on both a measurement result and a condition on "
            f"answers at line {line}, which one test cannot combine; branch on them in "
            "nested ifs, or with `and` and `or` in the if condition",
            code="runtime_value",
        )
    return CompilationError(
        f"{subject} would depend on {on}: the arms of {where} leave {_describe(a)} and "
        f"{_describe(b)} on it, and an if chooses only between two numbers or two "
        "waveforms, two lines or tones of one kind, or two conditions on answers; "
        f"compute it before the if, or {outside}",
        code="runtime_value",
    )


def made_inside_error(choice: _Choice) -> CompilationError:
    """The error for an op or a test given *choice*, a value an arm of an
    if left that was made inside the arm."""
    return CompilationError(
        f"{choice.origin} would depend on a measurement result through a value "
        "made inside an arm of that if, which does not exist after it; use it "
        "inside that arm, or make the value before the if",
        code="runtime_value",
    )


def _gone(value: Any) -> bool:
    return value.__class__ is _Choice and value.scope == _GONE
