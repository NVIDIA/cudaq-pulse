# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conditions known only when the program runs, as a kernel's Python
combines them: ``&``, ``|`` and ``^``, ``in``, ``any()`` and ``all()``, and
the bool a conditional expression, ``and`` or ``or`` chooses. The tracer
imports this module when a kernel first does one of these.
"""

from __future__ import annotations

import numbers
import operator
import sys
import threading
from typing import TYPE_CHECKING, Any, NoReturn

from .._errors import _hide
from ._bytecode_normalize import FOR_ITER, ITER_SLOTS, LOAD_CONST, POP_TOP
from ._emitter import (
    _CHOICE_COMPARE,
    _CHOICE_OPS,
    _MAX_CHOICE_VALUES,
    _REJOIN_MESSAGE,
    _TYPE_WORDS,
    _Choice,
    _choice_kind,
    _choice_leaves,
    _choice_map,
    _ChosenOperandError,
    _describe,
    _find_choice,
    _iterate,
    _NotMeasurement,
)
from .ir_builder import (
    COMPARISONS,
    AnswerValue,
    CompilationError,
    IRValue,
    ParameterExpression,
    Selection,
    SymbolicValueError,
    UndecidableComparison,
    arithmetic_text,
    contains_answer,
    expression_leaves,
    expression_nodes,
    is_symbolic,
    parameter_names,
    shared_text,
    written_together,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._bytecode_normalize import DecodedCode
    from ._emitter import PulseIREmitter

    _BOOL_OR_CHOICE: frozenset[Any]


# Whether the number or waveform *value* holds a value made inside a
# measurement-conditioned if, which does not exist after it. *first* is
# the first id made inside the if, *scope* the regions open around it.
def _made_in_if(value: Any, first: int, scope: tuple[int, ...]) -> bool:
    cls = value.__class__
    if cls is _Choice:
        return (
            value.cond.vid >= first
            or _made_in_if(value.then, first, scope)
            or _made_in_if(value.other, first, scope)
        )
    if cls is IRValue:
        return bool(value.vid >= first)
    if cls is AnswerValue:
        return bool(scope[: len(value.scope)] != value.scope)
    if cls is ParameterExpression:
        from .ir_builder import ARITHMETIC, expression_leaves

        return any(_made_in_if(leaf, first, scope) for leaf in expression_leaves(value, ARITHMETIC))
    return False


# Make *builder* raise ``_ChosenOperandError`` for an op given a choice,
# before the op has any effect (the tracer's ``_emit_chosen`` emits it
# then), unless each choice the op is given is between zeros of two signs.
# Until a trace makes its first choice the builder is left as it is, so
# other programs pay nothing for this.
def _watch_choices(builder: Any) -> None:
    if getattr(builder, "_unwatched_emit", None) is not None:
        return
    emit = builder.emit

    def watched(
        kind: str,
        operands: tuple[Any, ...] = (),
        result_types: tuple[str, ...] = (),
        attrs: dict[str, Any] | None = None,
    ) -> tuple[IRValue, ...]:
        for v in operands:
            if v.__class__ is _Choice:
                return _one_zero_emit(emit, kind, operands, result_types, attrs)
        if attrs:
            for v in attrs.values():
                if v.__class__ is not float and v.__class__ is not int:
                    if _find_choice(v) is not None:
                        return _one_zero_emit(emit, kind, operands, result_types, attrs)
        return emit(kind, operands, result_types, attrs)  # type: ignore[no-any-return]

    builder._unwatched_emit = emit
    builder.emit = watched


# ``emit`` of the op *kind* given choices, each between zeros of two signs,
# with the zero of its first arm; else ``_ChosenOperandError``.
def _one_zero_emit(
    emit: Any,
    kind: str,
    operands: tuple[Any, ...],
    result_types: tuple[str, ...],
    attrs: dict[str, Any] | None,
) -> tuple[IRValue, ...]:
    operands = tuple(map(_one_zero, operands))
    if attrs:
        attrs = {key: _one_zero(v) for key, v in attrs.items()}
    if _chosen(operands, attrs):
        raise _ChosenOperandError
    return emit(kind, operands, result_types, attrs)  # type: ignore[no-any-return]


# Whether an op given *operands* and *attrs* is given a choice.
def _chosen(operands: tuple[Any, ...], attrs: dict[str, Any] | None) -> bool:
    for v in operands:
        if v.__class__ is _Choice:
            return True
    if attrs:
        for v in attrs.values():
            if v.__class__ is not float and v.__class__ is not int:
                if _find_choice(v) is not None:
                    return True
    return False


# *value* with each choice in it between zeros of two signs, 0.0 and -0.0,
# as the zero of its first arm. An op plays the same pulse with either, so
# an op given one needs no branch: the host's reads of the choice (what a
# call returns, a test of its sign) keep both.
def _one_zero(value: Any) -> Any:
    cls = value.__class__
    if cls is _Choice:
        leaves = list(_choice_leaves(value))
        first = leaves[0]
        if isinstance(first, float) and all(
            leaf.__class__ is first.__class__ and leaf == first for leaf in leaves
        ):
            return first
        return value
    if cls is ParameterExpression or cls is UndecidableComparison:
        made: dict[int, Any] = {}
        for node in expression_nodes(value):
            lhs, rhs = node.lhs, node.rhs
            lhs = made[id(lhs)] if id(lhs) in made else _one_zero(lhs)
            rhs = made[id(rhs)] if id(rhs) in made else _one_zero(rhs)
            if lhs is node.lhs and rhs is node.rhs:
                made[id(node)] = node
            elif node.__class__ is ParameterExpression:
                made[id(node)] = ParameterExpression(node.op, lhs, rhs, dtype=node.dtype)
            else:
                made[id(node)] = _CHOICE_COMPARE[node.op](lhs, rhs)
        return made[id(value)]
    if cls is list or cls is tuple:
        items = [_one_zero(item) for item in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        return cls(items)
    return value


def negated(value: _NotMeasurement) -> Any:
    """``not`` of a condition on answers as the comparison it is; a
    measurement's stays itself."""
    inner = value.value
    if answer_bit(inner):
        # The IR value carries no regions to check its uses against, so () checks none.
        return UndecidableComparison(AnswerValue(inner.vid, "i1", ()), "==", False)
    return value


def held(emitter: PulseIREmitter, value: _NotMeasurement) -> IRValue:
    """``not value``: what *value*, ``not`` of it, negated. Where that is
    the bit of the truth of a condition on answers, the bit is a value from
    here on, one that names can hold, and the loops that follow are looked
    at for a name of it that their bodies rebind (``_loop_bits.hold``)."""
    bit: IRValue = value.value
    if bit.vtype == "i1":
        from ._loop_bits import hold

        hold(emitter.b, bit)
    return bit


def answer_bit(value: Any) -> bool:
    """Whether *value* is the ``i1`` a condition on answers is tested as."""
    return value.__class__ is IRValue and value.vtype == "i1"


def constant_bool(value: Any) -> Any:
    """*value* if it is a bool (Python's or NumPy's) or the int 0 or 1, which
    ``&``, ``|`` and ``^`` treat as one; else None."""
    cls = value.__class__
    if cls is bool or (cls is int and (value == 0 or value == 1)):
        return value
    if cls.__name__ == "bool" and cls.__module__ == "numpy":
        return bool(value)
    return None


def measured(value: Any) -> bool:
    """Whether the bool *value* is computed from a measurement result."""
    cls = value.__class__
    if cls is IRValue:
        return bool(value.vtype == "measurement")
    if cls is _NotMeasurement:
        return measured(value.value)
    if cls is UndecidableComparison:
        # Kept on the comparison: one built from others asks only them, so a
        # condition of n operations is asked n times, not n * n.
        try:
            return value.measured  # type: ignore[no-any-return]
        except AttributeError:
            pass
        for node in expression_nodes(value, COMPARISONS, _unasked):
            node.measured = measured(node.lhs) or measured(node.rhs)
        return value.measured  # type: ignore[no-any-return]
    return False


def _unasked(value: Any) -> bool:
    return not hasattr(value, "measured")


def is_result(value: Any) -> bool:
    """Whether *value* is a measurement result: the ``!pulse.measurement``
    a readout gives, whose bit is ``is_set`` of it."""
    return value.__class__ is IRValue and value.vtype == "measurement"


def is_condition(value: Any) -> bool:
    """Whether *value* is a bool known only when the program runs that is
    computed from answers or float arguments: a comparison, an answer bit,
    or ``not`` of one."""
    cls = value.__class__
    if cls is UndecidableComparison:
        return not measured(value)
    if cls is AnswerValue:
        return bool(value.dtype == "i1")
    return cls is _NotMeasurement and answer_bit(value.value)


# Conditions on measurement results kept in a value. Each is a choice of
# bools (vtype "condition"): on a measurement, whether it is set, and on the
# i1 of a condition on answers, whether it holds. An if on one that a single
# measurement or answer does not decide tests its i1, a select of true and
# false per condition, which lowering turns into the ifs on the measurements.


_held = threading.local()


def note_builder(builder: Any) -> None:
    """Note *builder* as the one an if on a choice on this thread tests in."""
    _held.builder = builder


def truth_value(value: Any, scope: tuple[int, ...], builder: Any = None) -> Any:
    """*value*, a bool, a measurement result, ``not`` of one, a condition
    kept in a value or (given *builder*) a condition on answers, as the
    condition it is; None if it is none of these."""
    cls = value.__class__
    if cls is bool:
        return value
    if cls is _Choice:
        if value.vtype == "condition":
            return value
        # A choice of True and False alone (a comparison of a number that
        # results chose) is the condition its results make it.
        if value.vtype is None:
            from ._kept import condition_of_bools

            return condition_of_bools(value)
        return None
    held = True
    if cls is _NotMeasurement and not answer_bit(value.value):
        value, held, cls = value.value, False, value.value.__class__
    if cls is IRValue and value.vtype == "measurement":
        return _leaf(value, held, scope)
    if builder is not None and is_condition(value):
        from ._classical import condition

        if cls is _NotMeasurement:
            value = negated(value)
        return _leaf(condition(builder, value), True, scope)
    if (
        builder is not None
        and cls is UndecidableComparison
        and value.op in ("==", "!=")
        and is_result(value.lhs)
        and is_result(value.rhs)
    ):
        # Two measurement results compared: one i1 of their two is_set bits,
        # tested once (``_classical.condition``).
        from ._classical import condition

        return _leaf(condition(builder, value), held, scope)
    return None


def _leaf(cond: IRValue, held: bool, scope: tuple[int, ...]) -> _Choice:
    leaf = _Choice(cond, held, not held, "", None, scope)
    leaf.vtype = "condition"
    return leaf


def _truth_arm(value: Any) -> bool:
    return is_condition(value) or truth_value(value, ()) is not None


# Reject the values *a* and *b* the arms of the if on *cond* at
# ``prog.instrs[index]`` leave on *name* (on the stack, for ``""``: the
# value of a conditional expression, ``and`` or ``or``), unless the if
# can choose between them: two numbers or two waveforms that exist after
# it. The tracer's ``_check_choosable``, whose place it takes at a
# process's first use; *self* is the tracer.
def check_choosable(
    self: Any,
    name: str,
    a: Any,
    b: Any,
    prog: DecodedCode,
    index: int,
    first: int,
    cond: IRValue,
) -> None:
    if truth_choice(cond, a, b):
        # A condition on measurement results, chosen as one. One on a
        # result made inside an arm is kept, and refused where it is
        # tested (``chosen_value``, the tracer's ``_check_choice``).
        return
    if not (cond.vtype == "measurement" and (is_condition(a) or is_condition(b))):
        kind = _choice_kind(a)
        if kind is not None and kind == _choice_kind(b):
            # One made inside an arm, which does not exist after the if, is
            # kept and refused where it is used, like such a condition.
            return
    from ._kept import not_choosable

    raise not_choosable(name, a, b, prog, index, cond)


# What an if on *choice* branches on: a bool when every value it may
# take has the same truth, else the condition that chose it: a measurement
# result or ``not`` of one. Where one alone does not decide, what the arms
# around the jump have settled is put in first; then a condition kept in a
# value is tested as an i1 (``_kept.kept_test``), and a number as one of
# its results, the arms of that if testing the others
# (``_chosen_numbers.number_test``). Called by the tracer's loop at the
# conditional jump, under the name ``_emitter._choice_condition``.
def choice_condition(choice: _Choice, emitter: PulseIREmitter) -> Any:

    def truth(value: Any) -> Any:
        cls = value.__class__
        if cls is bool or cls is int or cls is float:
            return bool(value)
        # A pulse value, an answer, or any other value Python has a truth of.
        from ._kept import truth_of

        return truth_of(choice, value)

    decided = _choice_map(truth, choice)
    if decided.__class__ is bool:
        return decided
    if (
        decided.then.__class__ is bool
        and decided.other.__class__ is bool
        and emitter._mutated is None
    ):
        # One result decides it, outside every arm and every loop traced as
        # one body: the if tests that result.
        return decided.cond if decided.then else _NotMeasurement(decided.cond)
    from ._kept import tested

    return tested(choice, decided, emitter)


# ``PackedIRBuilder.select``: the id of *value*, a selection, as a *dtype*
# ("i64", "f64" or "waveform") in *builder*: one select between its two
# values, each made once where it is first needed.
def select(builder: Any, value: Any, dtype: str, specializes: bool) -> int:
    # By identity: a selection has no hash that says what it selects.
    made = builder._numeric_vids
    key = (id(value), dtype)
    vid: int | None = made.get(key)
    if vid is not None:
        return vid
    then = _selected(builder, value.then, dtype, specializes)
    other = _selected(builder, value.other, dtype, specializes)
    vid = _put_select(builder, value.cond.vid, then, other)
    made[key] = vid
    # Not False from the first select on; and it holds each selection, so
    # that no other takes its id while the key is there.
    builder.selects = (value, builder.selects)
    return vid


def _selected(builder: Any, value: Any, dtype: str, specializes: bool) -> int:
    if isinstance(value, Selection):
        return select(builder, value, dtype, specializes)
    if dtype == "waveform":
        return int(value.vid)
    return int(builder._get_numeric_vid(value, dtype, specializes))


_STAND_INS = (
    "__and__",
    "__rand__",
    "__or__",
    "__ror__",
    "__xor__",
    "__rxor__",
    "__lshift__",
    "__rlshift__",
    "__rshift__",
    "__rrshift__",
    "__invert__",
    "__getattr__",
    "__getitem__",
    "__hash__",
    "__str__",
    "__format__",
    "__repr__",
)


# This module, for the tracer's if whose arms leave values, which
# reads what it asks of it off the class of its lines from then on
# (``JournalLines.conditions``): an import statement at each such if
# would cost more. Called at a process's first such if, before its first
# value that results choose is made: choices get their stand-ins.
def loaded() -> Any:
    from ._branch_journal import JournalLines

    stand_ins()
    module = sys.modules[__name__]
    JournalLines.conditions = module  # type: ignore[attr-defined]
    return module


# Give choices, before a process's first is made, a stand-in for each
# thing ``_chosen_numbers.add_operators`` gives them: their hash, text and
# format (a set, a dict and ``str()`` would take those of the tracer's
# value for a number's), their bitwise operators, shifts and ``~``, their
# attributes and items, and ``**`` with its bound. A stand-in loads that
# module, which puts what it stands for in its place, and calls it: a
# kernel compiles to the same program whether it is the process's first
# or not, and a process whose kernels only choose between values does not
# import the module. A thread checks a mark that goes in after the last
# of them, so one that finds the first in place before the rest puts them
# all in again (the same stand-ins) and never traces without one
# (`n.bit_length()` with no __getattr__). No lock: a process forked while
# another thread held one would keep it held.
def stand_ins() -> None:
    cls: Any = _Choice
    if "_stood_in" in cls.__dict__:
        return

    def late(name: str) -> Any:
        def method(self: Any, *args: Any) -> Any:
            from ._chosen_numbers import add_operators

            add_operators()
            return getattr(_Choice, name)(self, *args)

        return method

    for name in _STAND_INS:
        setattr(cls, name, late(name))

    def power(base: Any, exponent: Any) -> Any:
        from ._chosen_numbers import add_operators

        add_operators()
        return _CHOICE_OPS["pow"](base, exponent)

    _CHOICE_OPS["pow"] = power
    cls._stood_in = True


_BOOL_OR_CHOICE = frozenset({bool, _Choice})


def truth_choice(cond: IRValue, a: Any, b: Any) -> bool:
    """Whether an if on *cond*, a measurement result or a condition, whose
    arms leave *a* and *b* chooses a condition kept in a value: each a bool,
    a measurement result, ``not`` of one, a condition or a choice of True
    and False alone, one of them a result or a condition, and the choice
    depending on a measurement result."""
    if cond.vtype != "measurement" and cond.vtype != "i1":
        return False
    if not (_truth_arm(a) and _truth_arm(b)):
        return False
    # Two bools, or bools that results chose as numbers are chosen (the
    # truth of a comparison of such a number), stay what they are.
    if a.__class__ in _BOOL_OR_CHOICE and b.__class__ in _BOOL_OR_CHOICE:
        if (a.__class__ is bool or a.vtype is None) and (b.__class__ is bool or b.vtype is None):
            return False
    if cond.vtype == "measurement":
        return True
    return any(v.__class__ is not bool and not is_condition(v) for v in (a, b))


def chosen_condition(
    builder: Any, cond: IRValue, a: Any, b: Any, name: str, line: int | None, scope: tuple[int, ...]
) -> Any:
    """The condition an if on *cond* leaves where its arms left *a* and *b*."""
    then = truth_value(a, scope, builder)
    other = truth_value(b, scope, builder)
    if then is other or (then.__class__ is bool and other.__class__ is bool and then == other):
        return then
    _watch_choices(builder)
    chosen = _Choice(cond, then, other, name, line, scope)
    chosen.vtype = "condition"
    return chosen


def _bit_select(builder: Any, cond: int, then: int, other: int) -> int:
    """The id of an i1 that is *then* where *cond* (a measurement, whether
    it is set, or an i1) holds and *other* where not: a select the packed
    builder records once in each region."""
    key = ((cond, then, other), "bit")
    vid = builder._numeric_vids.get(key)
    if vid is not None:
        return int(vid)
    vid = _put_select(builder, cond, then, other)
    builder._numeric_vids[key] = vid
    builder.selects = True
    return vid


def _put_select(builder: Any, cond: int, then: int, other: int) -> int:
    """Write one select record; the id it defines."""
    from .packed_ir_builder import _SELECT, _header

    vid: int = builder._next_id
    builder._next_id += 1
    builder._put((_header(_SELECT, 4), vid, cond, then, other))
    return vid


def not_a_number(choice: _Choice, operation: str) -> NoReturn:
    """Raise for *operation* of *choice*, a condition kept in a value."""
    symbol = _SYMBOLS.get(operation) or _OPERATION_SYMBOLS.get(operation)
    symbol = f"`{symbol}`" if symbol else operation
    raise CompilationError(
        f"cannot trace {symbol} of {choice!r}: a condition on measurement results is known "
        "only when the program runs, and only an if tests it (`if x:`); it combines with "
        "and, or, not, &, |, ^, == and != of conditions, and is not a number",
        code="runtime_value",
    )


_OPERATION_SYMBOLS = {"div": "/"}


def compared(other: Any) -> Any:
    """*other* as what a condition kept in a value compares with: ``not``
    of a measurement result is its truth; a measurement result itself stays
    its level."""
    if other.__class__ is _NotMeasurement and not answer_bit(other.value):
        held = truth_value(other, ())
        return other if held is None else held
    return other


def not_compared(value: _NotMeasurement, symbol: str, other: Any) -> Any:
    """``value == other`` or ``value != other`` (*symbol*) for *value*,
    ``not`` of a measurement result or of a condition on answers: the
    result's truth compares as a condition kept in a value does."""
    held = compared(value)
    if held is value:
        return UndecidableComparison(negated(value), symbol, other)
    return held == other if symbol == "==" else held != other


def _truth_logic(symbol: str, lhs: Any, rhs: Any) -> Any:
    """``lhs & rhs``, ``lhs | rhs`` or ``lhs ^ rhs`` of conditions, one at
    least kept in a value; None for anything else, such as a measurement
    result itself: ``^`` of two results is ``_result_pair``'s, and any
    other use of one keeps the error ``bit_logic`` gives it."""
    if lhs.__class__ is IRValue or rhs.__class__ is IRValue:
        return None
    a, b = truth_value(lhs, ()), truth_value(rhs, ())
    if a is None or b is None or not (a.__class__ is _Choice or b.__class__ is _Choice):
        return None
    return _choice_map(_LOGIC[symbol], a, b)


_LOGIC = {"&": operator.and_, "|": operator.or_, "^": operator.ne}

# ``^`` of two measurement results, and the comparison it is: the two are
# one condition, each result's is_set bit compared with the other's. ``&``
# and ``|`` are left out: the export's run-time expressions have neither
# term, and the issue's condition needs no more than this.
_RESULT_LOGIC = {"^": "!="}


def _result_pair(symbol: str, lhs: Any, rhs: Any) -> Any:
    """``lhs ^ rhs`` of two measurement results, as the condition it is;
    None for anything else, which keeps the error it has."""
    op = _RESULT_LOGIC.get(symbol)
    if op is None or not (is_result(lhs) and is_result(rhs)):
        return None
    return UndecidableComparison(lhs, op, rhs)


def measurement_error(lhs: Any, symbol: str, rhs: Any) -> CompilationError:
    """The error for ``lhs symbol rhs``, which a measurement result takes part
    in: a test of it with a condition on answers needs nested ifs, and one
    with anything else is a test of the result itself."""
    (left, right), shared = written_together((lhs, rhs), _text)
    text = f"{left} {symbol} {right}{shared}"
    if _answered(lhs) or _answered(rhs):
        return CompilationError(
            f"cannot trace ({text}): it tests a measurement result and a condition on "
            "answers together, which one branch cannot; test them in nested ifs, "
            "`if result:` and in its arm an if on the condition",
            code="runtime_value",
        )
    return CompilationError(
        f"cannot trace ({text}): a measurement result is known only when the program "
        "runs, so it is not compared or combined while the kernel traces",
        code="runtime_value",
        fix=_BRANCH_ON_IT,
    )


_BRANCH_ON_IT = "branch on it directly with `if result:` or `if not result:`"


def measurement_operand_error(name: str) -> CompilationError:
    """The error for *name* (an operator or function) given a measurement result."""
    return CompilationError(
        f"cannot trace {name} of a measurement result: it is known only when the program runs",
        code="runtime_value",
        fix=_BRANCH_ON_IT,
    )


def operator_error(
    error: TypeError, fn: Any, operands: tuple[Any, Any] | None
) -> CompilationError | None:
    """The error for the unary or binary operator *fn* that raised *error*
    on a pulse value (the binary one's *operands* given), naming how to test
    a measurement result; None for any other operand."""
    symbol = _SYMBOLS.get(getattr(fn, "__name__", ""), "an operator")
    if operands is not None:
        lhs, rhs = operands
        if measured(lhs) or measured(rhs):
            return measurement_error(lhs, symbol, rhs)
        for operand in operands:
            if operand.__class__ is IRValue:
                if operand.vtype == "waveform":
                    reason = _waveform_operator(symbol.rstrip("="), lhs, rhs)
                else:
                    reason = f"{_describe(operand)} is not a number"
                return CompilationError(
                    f"cannot trace ({quoted(lhs)} {symbol} {quoted(rhs)}): {reason}",
                    code="runtime_value",
                )
        from ._chosen_numbers import operand_error

        return operand_error(error, symbol, operands)
    if "'IRValue'" not in str(error) and "'_NotMeasurement'" not in str(error):
        from ._chosen_numbers import operand_error

        return operand_error(error, symbol, None)
    return CompilationError(
        f"cannot trace `{symbol}` of a pulse value",
        code="runtime_value",
        fix=f"to test a measurement result, {_BRANCH_ON_IT}",
    )


_SYMBOLS = {
    "invert": "~",
    "neg": "-",
    "pos": "+",
    "add": "+",
    "sub": "-",
    "mul": "*",
    "truediv": "/",
    "floordiv": "//",
    "mod": "%",
    "pow": "**",
    "lshift": "<<",
    "rshift": ">>",
    "matmul": "@",
    "and_": "&",
    "or_": "|",
    "xor": "^",
    "iadd": "+=",
    "isub": "-=",
    "imul": "*=",
    "itruediv": "/=",
    "ifloordiv": "//=",
    "imod": "%=",
    "ipow": "**=",
    "ilshift": "<<=",
    "irshift": ">>=",
    "imatmul": "@=",
    "iand": "&=",
    "ior": "|=",
    "ixor": "^=",
}


# Why the operator *symbol* does not take a waveform (*lhs* or *rhs*).
def _waveform_operator(symbol: str, lhs: Any, rhs: Any) -> str:
    del lhs, rhs
    return (
        f"a waveform takes no `{symbol}` with that operand; a waveform takes + and - with a "
        "waveform, * with a waveform or a number, / by a number, and unary -"
    )


def _text(value: Any, names: list[str] | None = None) -> str:
    """*value* in an error, a measurement result as "measurement"; *names*
    as ``shared_text`` takes them."""
    cls = value.__class__
    if cls is IRValue:
        return "measurement" if value.vtype == "measurement" else _word(value)
    if cls is _NotMeasurement:
        return f"(not {_text(value.value, names)})"
    if cls is UndecidableComparison:
        return shared_text(value, _comparison_text, _text, COMPARISONS, names)
    if cls is AnswerValue or is_symbolic(value):
        return arithmetic_text(value, names)
    return repr(value)


# A pulse value that is no measurement result, in an expression an error
# quotes: what it is.
def _word(value: IRValue) -> str:
    return _TYPE_WORDS.get(value.vtype) or "pulse value"


def quoted(value: Any, depth: int = 0) -> str:
    """*value* as an error quotes it in an expression: a pulse value by what
    it is ("measurement", "drive line"), in a list or tuple too, and any
    other value as Python prints it."""
    cls = value.__class__
    if (cls is list or cls is tuple) and depth < 3:
        items = ", ".join(quoted(item, depth + 1) for item in value)
        if cls is list:
            return f"[{items}]"
        return f"({items},)" if len(value) == 1 else f"({items})"
    if cls is slice:
        parts = [value.start, value.stop] + ([] if value.step is None else [value.step])
        return ":".join("" if part is None else quoted(part, depth + 1) for part in parts)
    return _text(value)


def got(value: Any) -> str:
    """*value* after "got" in an error: a pulse value as the operand errors
    name one ("a measurement result"), any other as ``quoted`` gives it."""
    cls = value.__class__
    if cls is IRValue or cls is _NotMeasurement:
        return _describe(value)
    from ._undefined import Undefined

    if cls is Undefined:
        # A name nothing defines, given as the value: Python's NameError.
        raise value.error()
    return quoted(value)


def pulse_value(values: Any, depth: int = 0) -> Any:
    """The first pulse value, or condition on a measurement result, among
    *values* and the lists and tuples in them; None without one."""
    for value in values:
        cls = value.__class__
        if cls is IRValue or cls is _NotMeasurement:
            return value
        if cls is UndecidableComparison:
            if measured(value):
                return value
        elif (cls is list or cls is tuple) and depth < 3:
            found = pulse_value(value, depth + 1)
            if found is not None:
                return found
        elif cls is slice:
            found = pulse_value((value.start, value.stop, value.step), depth + 1)
            if found is not None:
                return found
    return None


def _comparison_text(node: Any, lhs: str, rhs: str, plain: Any) -> str:
    return f"({lhs} {node.op} {rhs})"


def _answered(value: Any) -> bool:
    """Whether *value* holds a condition on answers."""
    if value.__class__ is UndecidableComparison:
        return any(_answered(leaf) for leaf in expression_leaves(value, COMPARISONS))
    if value.__class__ is _NotMeasurement:
        return answer_bit(value.value)
    return contains_answer(value)


_LOGIC_WORDS = {"&": "and", "|": "or"}


def bit_logic(symbol: str, lhs: Any, rhs: Any) -> Any:
    """``lhs & rhs``, ``lhs | rhs`` or ``lhs ^ rhs``, as Python computes them
    on bools, where one is known only when the program runs: the value
    when the other operand decides it, else a condition traced as ``and``,
    ``or`` or ``!=``. Measurement results and numbers raise."""
    word = _LOGIC_WORDS.get(symbol)
    for a, b in ((lhs, rhs), (rhs, lhs)):
        constant = constant_bool(a)
        if constant is not None and is_condition(b):
            if word is None:
                return UndecidableComparison(b, "!=", constant)
            # True | b and False & b are the constant; True & b and False | b are b.
            return constant if constant == (word == "or") else b
    if not (is_condition(lhs) and is_condition(rhs)):
        kept = _truth_logic(symbol, lhs, rhs)
        if kept is not None:
            return kept
        pair = _result_pair(symbol, lhs, rhs)
        if pair is not None:
            return pair
        if measured(lhs) or measured(rhs):
            raise measurement_error(lhs, symbol, rhs)
        (left, right), shared = written_together((lhs, rhs), _text)
        for operand in (lhs, rhs):
            if operand.__class__ is IRValue:
                raise CompilationError(
                    f"cannot trace {left} {symbol} {right}{shared}: {_describe(operand)} is "
                    f"not a condition; `{symbol}` combines only conditions (comparisons and "
                    "answer bits) and True or False",
                    code="runtime_value",
                )
        raise CompilationError(
            f"cannot trace {left} {symbol} {right}{shared}: it is known only when the program "
            f"runs; `{symbol}` combines only conditions (comparisons and answer bits) and True or "
            "False; bitwise operations on numbers known only when the program runs are not "
            "supported",
            code="runtime_value",
        )
    if lhs.__class__ is _NotMeasurement:
        lhs = negated(lhs)
    if rhs.__class__ is _NotMeasurement:
        rhs = negated(rhs)
    return UndecidableComparison(lhs, word or "!=", rhs)


def bit_select(cond: AnswerValue, then: Any, other: Any) -> Any:
    """*then* where the answer bit *cond* is set, else *other*: bools, at
    least one known only when the program runs."""
    if then is True:
        return bit_logic("|", cond, other)
    if other is False:
        return bit_logic("&", cond, then)
    unset = UndecidableComparison(cond, "==", False)
    if then is False:
        return bit_logic("&", unset, other)
    if other is True:
        return bit_logic("|", unset, then)
    return bit_logic("|", bit_logic("&", cond, then), bit_logic("&", unset, other))


def runtime_value(value: Any) -> bool:
    """Whether *value* is known only when the program runs, so that a set or
    dict cannot look it up by its hash."""
    cls = value.__class__
    if cls is IRValue:
        return bool(value.vtype == "measurement")
    return cls is UndecidableComparison or cls is _NotMeasurement or is_symbolic(value)


# Past this many items, `answer in range(...)` of a float answer is too
# many comparisons; one of an integer answer is two whatever its length.
_MAX_MEMBERS = 64


def contains(left: Any, right: Any, error: CompilationError) -> Any:
    """``left in right`` for a tuple, list or range *right*, where comparing
    *left* with its items raised *error* because the outcome is known only
    when the program runs: an ``or`` of the comparisons, as ``in`` tests
    each item with ``is`` and ``==``."""
    cls = right.__class__
    if (
        isinstance(error, SymbolicValueError)
        or not (cls is tuple or cls is list or cls is range)
        or measured(left)
    ):
        raise error
    if left.__class__ is not AnswerValue:
        # A value measurement results chose, a number tested against items
        # that may hold one, or a condition.
        from ._chosen_numbers import member

        return member(left, right, error)
    if cls is range and left.dtype == "i64":
        start, stop, step = right.start, right.stop, right.step
        if not right:
            return False
        if step > 0:
            found: Any = UndecidableComparison(left >= start, "and", left < stop)
        else:
            found = UndecidableComparison(left <= start, "and", left > stop)
        if step != 1 and step != -1:
            offset = ParameterExpression("sub", left, start, dtype="i64")
            remainder = ParameterExpression("mod", offset, abs(step), dtype="i64")
            on_step = UndecidableComparison(remainder, "==", 0)
            found = UndecidableComparison(found, "and", on_step)
        return found
    if len(right) > _MAX_MEMBERS:
        raise CompilationError(
            f"cannot trace {left!r} in a {cls.__name__} of {len(right)}: it is known only "
            f"when the program runs, and `in` would compare it with each of more than "
            f"{_MAX_MEMBERS} items; compare it with <, <= and == instead",
            code="runtime_value",
        ) from error
    found = False
    for item in right:
        if item is left:
            return True
        if not isinstance(item, numbers.Real) and constant_bool(item) is None:
            continue  # an answer is a number, equal to no other kind of value
        term = left == item
        if term.__class__ is bool:
            if term:
                return True
            continue
        found = term if found is False else UndecidableComparison(found, "or", term)
    return found


def any_or_all(
    builder: Any, either: bool, items: Any, error: CompilationError, generated: bool
) -> Any:
    """``any(items)`` if *either*, else ``all(items)``, whose evaluation
    raised *error* because the truth of an item is known only when the
    program runs: for a list or tuple, an ``or`` (an ``and``) of the items'
    truth; *generated* items, a generator expression's, raise."""
    if items.__class__ is not list and items.__class__ is not tuple:
        # A float argument's value is known once the kernel compiles for it.
        if not generated or error.__class__ is SymbolicValueError:
            raise error
        name, word = ("any", "or") if either else ("all", "and")
        raise CompilationError(
            f"{name}() of a generator of conditions known only when the program runs is "
            f"not traced; give it a list, {name}([...]), or combine them with `{word}`",
            code="runtime_value",
        ) from error
    found: Any = not either
    for item in items:
        if item.__class__ is AnswerValue and item.dtype != "i1":
            item = UndecidableComparison(item, "!=", 0)
        elif not is_condition(item):
            kept = truth_value(item, ())
            if kept.__class__ is _Choice and (
                found.__class__ is bool or found.__class__ is _Choice
            ):
                if _joined_size(found, kept, either) > _MAX_CHOICE_VALUES:
                    # Keep the truth of the group so far, and if need be of
                    # this item, as one bit before joining them.
                    from ._kept import tree_bit

                    note_builder(builder)
                    if found.__class__ is _Choice:
                        found = _leaf(tree_bit(found, found), True, found.scope)
                    if _joined_size(found, kept, either) > _MAX_CHOICE_VALUES:
                        kept = _leaf(tree_bit(kept, kept), True, kept.scope)
                found = _choice_map(operator.or_ if either else operator.and_, found, kept)
                continue
            if measured(item) or item.__class__ is IRValue:
                raise error
            if bool(item) == either:
                return either
            continue
        found = bit_logic("|" if either else "&", found, item)
    return found


def _joined_size(found: Any, kept: _Choice, either: bool) -> int:
    """At most how many values ``found or kept`` (if *either*, else ``and``)
    has: a value of *found* that does not decide it becomes *kept*."""
    if found.__class__ is not _Choice:
        return 1 if found is either else kept.size
    return _joined_size(found.then, kept, either) + _joined_size(found.other, kept, either)


def bits_chosen(cond: IRValue, a: Any, b: Any) -> bool:
    """Whether an if on *cond* whose arms leave *a* and *b* chooses a bool
    known only when the program runs: *cond* is a condition on answers, and
    *a* and *b* are such conditions or bools, at least one a condition."""
    if cond.vtype != "i1":
        return False
    a_bit = is_condition(a)
    b_bit = is_condition(b)
    return (a_bit or b_bit) and (a_bit or a.__class__ is bool) and (b_bit or b.__class__ is bool)


def add_built(stack: list[Any], containers: list[tuple[Any, Any]]) -> None:
    """Add to *containers*, with a copy, each list, set or dict on *stack*
    not in them yet: what a comprehension around a branch builds."""
    known = {id(obj) for obj, _ in containers}
    for value in stack:
        if value.__class__ in (list, set, dict) and id(value) not in known:
            containers.append((value, value.copy()))


# The containers `in` looks a value up in by its hash.
_HASHED = frozenset({dict, set, frozenset, type({}.keys())})


def searched_operand(emitter: PulseIREmitter, left: Any, right: Any) -> Any:
    """What ``left in right`` tests for a *right* other than a sequence. For
    a set or dict, its items compared one by one when *left* is known only at
    run time, as such a value has no hash to look up. An iterator is read."""
    if right.__class__ is dict and emitter._dict_items is not None:
        emitter.b.dict_whole.add(id(right))
    if right.__class__ in _HASHED:
        if runtime_value(left):
            return tuple(right)
    elif hasattr(right.__class__, "__next__"):
        return _iterate(right, emitter)
    return right


def stack_choices(
    emitter: PulseIREmitter,
    cond: IRValue,
    then_stack: list[Any],
    saved_stack: list[Any],
    jump_if_true: bool,
    prog: DecodedCode,
    index: int,
    first: int,
    chosen: list[tuple[str | int, Any, Any]],
) -> None:
    """Add to *chosen* the stack slots the arms of the if on *cond* at
    ``prog.instrs[index]`` left different values in, as (slot, then
    value, else value), each checked to be a pair the if can choose.

    An arm that left a slot as it was before the if is the short cut of
    an ``and`` (a jump if false) or an ``or``, or kept there what a chained
    comparison had put aside. Where the slot holds a measurement result,
    ``not`` of one or a condition, the arm's value is the truth the jump
    found, false or true. Any other value, a number that measurement
    results chose, a plain number or an answer, stays itself (``_kept``)."""
    for slot, (a, b) in enumerate(zip(then_stack, emitter.stack, strict=False)):
        if a is not b:
            if slot < len(saved_stack):
                # A slot that held a value before the if: what `and`, `or`
                # or a chained comparison kept there.
                from ._kept import kept_slot

                a, b = kept_slot(emitter, cond, saved_stack[slot], a, b, jump_if_true)
            if not bits_chosen(cond, a, b):
                emitter._check_choosable("", a, b, prog, index, first, cond)
            chosen.append((slot, a, b))


def chosen_value(
    emitter: PulseIREmitter,
    cond: IRValue,
    a: Any,
    b: Any,
    name: str,
    line: int | None,
    scope: tuple[int, ...],
    first: int,
) -> Any:
    """What an if on *cond* leaves where its arms left *a* and *b*: for
    bools on answers, the condition ``cond and a or not cond and b``;
    else the choice between them. *first* is the first id made inside the
    if."""
    if bits_chosen(cond, a, b):
        return bit_select(AnswerValue(cond.vid, "i1", scope), _after(a, first), _after(b, first))
    if a.__class__ is _Choice or b.__class__ is _Choice:
        from ._kept import _chosen_of_choices

        return _chosen_of_choices(emitter, cond, a, b, name, line, scope, first)
    if truth_choice(cond, a, b):
        chosen = chosen_condition(emitter.b, cond, a, b, name, line, scope)
        if emitter.b._next_id != first:
            # The arms made values: a result among them may be tested.
            from ._kept import after_the_if

            return after_the_if(chosen, a, b, first, emitter)
        return chosen
    _watch_choices(emitter.b)
    if _made_in_if(a, first, scope) or _made_in_if(b, first, scope):
        from ._kept import _left_inside

        return _left_inside(emitter, cond, a, b, name, line)
    return _Choice(cond, a, b, name, line, scope)


def _after(value: Any, first: int) -> Any:
    """*value*, a bool or a condition on answers that an arm of an if left,
    as it is after the if (*first* is the first id made inside the if).
    ``not`` of a condition traced inside the if tests an ``i1`` that does
    not exist after it: the condition it was traced from is tested where it
    is used instead, and one traced from no condition is refused there."""
    if value.__class__ is not _NotMeasurement or value.value.vid < first:
        return value
    operand = value.operand
    if operand is not None and operand is not value.value:
        return UndecidableComparison(operand, "==", False)
    from ._kept import _GONE

    return UndecidableComparison(AnswerValue(value.value.vid, "i1", _GONE), "==", False)


def filtered(emitter: PulseIREmitter, containers: list[tuple[Any, Any]]) -> bool:
    """Whether the arm just traced added to what a comprehension or
    generator expression builds."""
    yielded = emitter.locals.get(".yielded")
    # A list put back from a slot log (no copy) keeps its length.
    return any(
        len(obj) != len(copy)
        for obj, copy in containers
        if copy is not None and (obj is yielded or any(obj is v for v in emitter.stack))
    )


def identity(left: Any, right: Any) -> Any:
    """``left is right``, which ``_identity_unknown`` holds depends on the
    program's run: ``left == right`` where both are bools, a condition on
    answers and True or False or another such condition, as Python has one
    True and one False; of a value measurement results chose, ``is`` of
    each value it takes; anything else raises."""
    if not (measured(left) or measured(right)) and _bool(left) and _bool(right):
        if left.__class__ is _NotMeasurement:
            left = negated(left)
        return UndecidableComparison(left, "==", right)
    if left.__class__ is _Choice or right.__class__ is _Choice:
        # A value measurement results chose: Python's `is` of each value.
        return _choice_map(operator.is_, left, right)
    raise identity_error(left, right)


def _bool(value: Any) -> bool:
    return value is True or value is False or is_condition(value)


def identity_error(left: Any, right: Any) -> CompilationError:
    """The error for ``left is right``, which ``_identity_unknown`` holds
    depends on the program's run; a kernel specializes on the float
    arguments of one that depends on nothing else."""
    if measured(left) or measured(right):
        return measurement_error(left, "is", right)
    (first, second), shared = written_together((left, right))
    message = (
        f"cannot decide {first} is {second}{shared} at trace time: it is known only when the "
        "program runs; compare values with == or !="
    )

    def run_time(value: Any) -> bool:
        if value.__class__ is UndecidableComparison:
            return any(run_time(leaf) for leaf in expression_leaves(value, COMPARISONS))
        return isinstance(value, (IRValue, _NotMeasurement)) or contains_answer(value)

    names = parameter_names(left) + parameter_names(right)
    if not names or run_time(left) or run_time(right):
        return CompilationError(message, code="runtime_value")
    return SymbolicValueError(message, tuple(dict.fromkeys(names)), "the identity test is")


def rejoin_error(view: DecodedCode, branch: int) -> CompilationError:
    """The error for the if at ``view.instrs[branch]``, one arm of which
    leaves where the other continues. Python 3.14 compiles ``any()`` and
    ``all()`` of a generator expression to a loop whose if leaves it, on
    the first true (false) item, to push True (False)."""
    instrs = view.instrs
    target = instrs[branch][1]
    if (
        branch > 0
        and instrs[branch - 1][0] is FOR_ITER
        and target.__class__ is int
        and (after := target + ITER_SLOTS) < len(instrs)
        and instrs[target][0] is POP_TOP
        and instrs[after][0] is LOAD_CONST
        and instrs[after][1].__class__ is bool
    ):
        name, word = ("any", "or") if instrs[after][1] else ("all", "and")
        return CompilationError(
            f"{name}() of a generator of conditions known only when the program runs is "
            f"not traced; give it a list, {name}([...]), or combine them with `{word}`",
            code="runtime_value",
        )
    return CompilationError(_REJOIN_MESSAGE, code="runtime_value")
