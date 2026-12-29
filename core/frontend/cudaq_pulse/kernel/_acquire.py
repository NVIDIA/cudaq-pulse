# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the tracer builds for ``acquire()`` and for the operators on
waveforms.

``acquire(probe, offset, weights, levels)`` is ``pulse.acquire``: a window
*offset* cycles after the probe starts, as long as the weights, whose
outcome is the level of the largest ``a I + b Q + c`` among *levels*. Two
real weights ``(weights_i, weights_q)`` are the one complex waveform
``weights_i + 1j * weights_q``, as an MLIR definition writes it.

The operators on waveforms (``IRValue``'s) are the waveform functions: ``w + v``, ``w - v``
and ``w * v`` of two waveforms are ``wf_add``, ``wf_sub`` and ``wf_mul``,
``x * w`` and ``w * x`` of a number (a complex one, a float argument or
arithmetic of both) ``wf_scale(w, x)``, ``w / x`` ``wf_scale(w, 1 / x)``
and ``-w`` ``wf_neg(w)``.
"""

from __future__ import annotations

import math
import numbers
import operator
import sys
from typing import Any

from .._errors import _hide
from .ir_builder import (
    ARITHMETIC,
    CompilationError,
    IRValue,
    ParameterExpression,
    arithmetic_text,
    expression_leaves,
    expression_nodes,
    is_symbolic,
)
from .packed_ir_builder import _WF_SCALE, _header

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# OpCodes
# pulse.scale by a complex factor: [result, waveform, real part, imaginary
# part], each part a number's value id.
# pulse.probe: [line, waveform, tone, result line, result tone, probe].
# pulse.acquire: [result, probe, weights, offset, n, n rows of 3 numbers].
# BEGIN GENERATED packed-schema
_WF_SCALE_COMPLEX = 56
_PROBE = 57
_ACQUIRE = 58
# END

# The default levels: a threshold at 0 on I, level 1 above it.
DEFAULT_LEVELS = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
# The most levels one acquisition discriminates.
MAX_LEVELS = 64


def _got(value: Any) -> str:
    from ._conditions import got

    return got(value) if value.__class__ is IRValue else repr(value)


def _number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, numbers.Number) or is_symbolic(value)


def traced_acquire(emitter: Any, call_args: list[Any]) -> tuple[IRValue, ...]:
    """Emit ``acquire(probe, offset, weights[, levels])``; its result is
    the measurement."""
    count = len(call_args)
    if count == 3:
        call_args = [*call_args, DEFAULT_LEVELS]
    elif count != 4:
        raise CompilationError(
            f"acquire() takes a probe, an offset, weights and optionally levels, got {count} "
            "arguments",
            code="wrong_argument",
            fix="call it as acquire(probe, offset, weights) or acquire(probe, offset, "
            "weights, levels)",
        )
    probe, offset, weights, levels = call_args
    if probe.__class__ is not IRValue or probe.vtype != "probe":
        raise CompilationError(
            f"acquire(): argument 1 must be a probe, got {_got(probe)}",
            code="wrong_argument",
            fix="pass what probe(readout_line, waveform) returns",
        )
    if offset.__class__ is bool or not (
        isinstance(offset, numbers.Integral) or (is_symbolic(offset) and offset.dtype != "f64")
    ):
        raise CompilationError(
            f"acquire(): the offset must be a whole number of cycles, got {_got(offset)}",
            code="wrong_argument",
            fix="pass an int, or an int argument of the kernel",
        )
    if weights.__class__ is tuple or weights.__class__ is list:
        if len(weights) != 2 or not all(
            w.__class__ is IRValue and w.vtype == "waveform" for w in weights
        ):
            raise CompilationError(
                "acquire(): weights given as a pair must be two waveforms, "
                f"(weights_i, weights_q), got {len(weights)} values",
                code="wrong_argument",
            )
        weights_i, weights_q = weights
        (quadrature,) = emitter._emit_pulse_call("wf_scale", [weights_q, 1j])
        (weights,) = emitter._emit_pulse_call("wf_add", [weights_i, quadrature])
    elif weights.__class__ is not IRValue or weights.vtype != "waveform":
        raise CompilationError(
            "acquire(): the weights must be a waveform or a pair of waveforms, "
            f"got {_got(weights)}",
            code="wrong_argument",
        )
    rows = _levels(levels)
    return emitter.b.emit(  # type: ignore[no-any-return]
        "pulse.acquire", (probe, weights), ("measurement",), {"offset": offset, "levels": rows}
    )


# *levels* as a tuple of rows of three numbers, or the error.
def _levels(levels: Any) -> tuple[tuple[Any, Any, Any], ...]:
    try:
        rows = tuple(tuple(row) for row in levels)
    except TypeError:
        rows = None
    if (
        rows is None
        or not 2 <= len(rows) <= MAX_LEVELS
        or not all(len(row) == 3 and all(_number(x) for x in row) for row in rows)
    ):
        raise CompilationError(
            f"acquire(): levels must be 2 to {MAX_LEVELS} rows of three numbers (a, b, c), "
            f"one per level, got {levels!r}",
            code="wrong_argument",
            fix="a threshold t on I is ((0.0, 0.0, t), (1.0, 0.0, 0.0))",
        )
    for row in rows:
        for x in row:
            if isinstance(x, numbers.Complex) and not isinstance(x, numbers.Real):
                raise CompilationError(
                    f"acquire(): levels are real numbers, got {x!r}", code="wrong_argument"
                )
    return rows


# The waveform function of each operator on two waveforms.
_PAIRED = {"+": "wf_add", "-": "wf_sub", "*": "wf_mul"}


def traced_operator(symbol: str, value: IRValue, other: Any) -> Any:
    """The operator *symbol* (``"unary -"`` the negation) of the pulse value
    *value* and *other*, the other operand, in the kernel being traced: on
    a waveform, the result of its waveform function; NotImplemented where
    there is none, so that Python refuses it as it refuses any operator on a
    pulse value."""
    wave = value.vtype == "waveform"
    if symbol == "unary -":
        if not wave or (emitter := _tracer()) is None:
            # Python's own refusal, as the tracer words it for a pulse value.
            from ._conditions import operator_error

            refused = TypeError("bad operand type for unary -: 'IRValue'")
            raise operator_error(refused, operator.neg, None) or CompilationError(str(refused))
        return emitter._emit_pulse_call("wf_neg", [value])[0]
    other_wave = other.__class__ is IRValue and other.vtype == "waveform"
    if wave and other_wave:
        call = (_PAIRED.get(symbol), [value, other])
    elif wave and _number(other) and symbol == "*":
        call = ("wf_scale", [value, other])
    elif wave and _number(other) and symbol == "/":
        if not is_symbolic(other) and other == 0:
            # A NumPy zero divides to inf where a Python one raises: both
            # are refused as the factor they would make.
            raise CompilationError(
                f"wf_scale scale must be finite, got 1 / {other!r}", code="wrong_argument"
            )
        call = ("wf_scale", [value, 1.0 / other])
    else:
        return NotImplemented
    emitter = _tracer()
    if call[0] is None or emitter is None:
        return NotImplemented
    return emitter._emit_pulse_call(*call)[0]


# The tracer whose loop runs the operator being evaluated, if any.
def _tracer() -> Any:
    from ._emitter import PulseIREmitter

    loop = PulseIREmitter._loop.__code__
    frame: Any = sys._getframe(2)
    while frame is not None and frame.f_code is not loop:
        frame = frame.f_back
    return None if frame is None else frame.f_locals["self"]


# A complex wf_scale factor as (real part, imaginary part), each a number or
# arithmetic of the kernel's arguments, None for an exact 0; None for a
# real factor. Arithmetic splits as complex arithmetic does: a complex
# number times a float argument is a factor of that argument per part.
def _scale_parts(scale: Any) -> tuple[Any, Any] | None:
    cls = scale.__class__
    if cls is complex:
        return (scale.real or None, scale.imag or None)
    if cls is not ParameterExpression:
        if isinstance(scale, numbers.Complex) and not isinstance(scale, numbers.Real):
            return (float(scale.real) or None, float(scale.imag) or None)
        return None
    if not any(
        isinstance(leaf, numbers.Complex) and not isinstance(leaf, numbers.Real)
        for leaf in expression_leaves(scale, ARITHMETIC)
    ):
        return None
    parts: dict[int, tuple[Any, Any]] = {}

    def of(value: Any) -> tuple[Any, Any]:
        if value.__class__ is ParameterExpression:
            return parts[id(value)]
        if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
            return (float(value.real) or None, float(value.imag) or None)
        return (value, None)

    for node in expression_nodes(scale, ARITHMETIC):
        op = node.op
        if op == "neg":
            re, im = of(node.lhs)
            parts[id(node)] = (_neg(re), _neg(im))
            continue
        if op not in ("add", "sub", "mul", "div"):
            re, im = of(node.lhs)
            if im is not None or (node.rhs is not None and of(node.rhs)[1] is not None):
                raise _complex_factor_error(scale)
            parts[id(node)] = (node, None)
            continue
        (ar, ai), (br, bi) = of(node.lhs), of(node.rhs)
        if op == "add":
            parts[id(node)] = (_sum(ar, br), _sum(ai, bi))
        elif op == "sub":
            parts[id(node)] = (_sum(ar, _neg(br)), _sum(ai, _neg(bi)))
        elif op == "mul":
            parts[id(node)] = (
                _sum(_product(ar, br), _neg(_product(ai, bi))),
                _sum(_product(ar, bi), _product(ai, br)),
            )
        elif bi is None and br is not None:
            parts[id(node)] = (None if ar is None else ar / br, None if ai is None else ai / br)
        else:
            raise _complex_factor_error(scale)
    return parts[id(scale)]


def _neg(value: Any) -> Any:
    return None if value is None else -value


def _sum(a: Any, b: Any) -> Any:
    if a is None:
        return b
    return a if b is None else a + b


def _product(a: Any, b: Any) -> Any:
    if a is None or b is None:
        return None
    if a.__class__ is float and a == 1.0:
        return b
    if b.__class__ is float and b == 1.0:
        return a
    return a * b


def _complex_factor_error(scale: Any) -> CompilationError:
    return CompilationError(
        f"a waveform's complex factor {arithmetic_text(scale)} must be + - * of complex "
        "numbers and float arguments, and / by a real one",
        code="wrong_argument",
    )


def _scaled(b: Any, result: int, waveform: int, scale: Any) -> None:
    """Write the packed record of ``wf_scale`` of the waveform *waveform* by
    *scale* into *result*: a real factor's, or a complex one's parts."""
    if scale.__class__ is float:
        if scale - scale != 0.0:
            raise CompilationError(
                f"wf_scale scale must be finite, got {scale!r}", code="wrong_argument"
            )
    elif not is_symbolic(scale) and isinstance(scale, numbers.Real) and not math.isfinite(scale):
        # A NumPy scalar or another real number, refused as a float is.
        raise CompilationError(
            f"wf_scale scale must be finite, got {scale!r}", code="wrong_argument"
        )
    parts = None if scale.__class__ is float else _scale_parts(scale)
    if parts is None:
        b._put((_header(_WF_SCALE, 3), result, waveform, b._get_numeric_vid(scale, "f64")))
        return
    for part in parts:
        if part.__class__ is float and part - part != 0.0:
            raise CompilationError(
                f"wf_scale scale must be finite, got {scale!r}", code="wrong_argument"
            )
    re, im = parts
    b._put(
        (
            _header(_WF_SCALE_COMPLEX, 4),
            result,
            waveform,
            b._get_numeric_vid(0.0 if re is None else re, "f64"),
            b._get_numeric_vid(0.0 if im is None else im, "f64"),
        )
    )


def packed_record(b: Any, kind: str, operands: Any, results: Any, attrs: Any) -> None:
    """Write the packed record of the ``pulse.wf_scale``, ``pulse.probe`` or
    ``pulse.acquire`` *kind* to the packed builder *b*."""
    if kind == "pulse.wf_scale":
        _scaled(b, results[0].vid, operands[0].vid, attrs["scale"])
        return
    if kind != "pulse.probe" and kind != "pulse.acquire":
        raise CompilationError(f"unsupported packed pulse op: {kind}")
    if kind == "pulse.probe":
        b._put(
            (
                _header(_PROBE, 6),
                *(operand.vid for operand in operands),
                *(value.vid for value in results),
            )
        )
        return
    measured = results[0].vid
    levels = attrs["levels"]
    words = [
        _header(_ACQUIRE, 5 + 3 * len(levels)),
        measured,
        operands[0].vid,
        operands[1].vid,
        b._get_numeric_vid(attrs["offset"], "i64"),
        len(levels),
    ]
    for row in levels:
        words += (b._get_numeric_vid(number, "f64") for number in row)
    b._put(words)
    if not b._regions:
        b.readouts[measured] = b._n_readouts
    b._n_readouts += 1
