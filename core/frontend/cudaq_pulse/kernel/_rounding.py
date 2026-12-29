# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The records of ``ceil(x)`` and ``max(a, b)`` of float values, the two
operations of the lengths ``area=`` solves at run time
(``ir_builder.rounded_up`` and ``ir_builder.larger``). The module writes
them with the arith operations it already has: no new operation and no
new export key."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from .ir_builder import CompilationError, ParameterExpression, parameter_names
from .packed_ir_builder import _BINARY_OP, _NUM_BINARY, _NUMERIC_TYPE, _header

# OpCodes
# 59 is kept for kernel calls' definitions.
# ceil of a float: [result, operand].
# the larger of two floats: [result, lhs, rhs].
# BEGIN GENERATED packed-schema
_NUM_CEIL = 60
_NUM_MAX = 61
# END


def division_dtype(value: ParameterExpression, expected_dtype: str) -> str:
    """The type the module divides a ``//`` or a ``%`` in: i64, the only one
    it has them for. In floats Python divides, so parameters are static."""
    if expected_dtype == "f64" and parameter_names(value):
        value._not_concrete("the operator //" if value.op == "floordiv" else "the operator %")
    return "i64"


def rounding_steps(b: Any, value: ParameterExpression) -> Generator[Any, int, int]:
    """The record of *value*, a ``ceil`` or a ``max``, in floats, its
    operands' ids asked of the builder's expression walk; else the error
    of an operation the module cannot write (``**`` among them)."""
    if value.op == "pow":
        if parameter_names(value):
            value._not_concrete("the operator **")
        raise CompilationError(
            "symbolic exponentiation is not supported; specialize that value before compilation",
            code="symbolic_parameter",
        )
    if value.op != "ceil" and value.op != "max":
        raise CompilationError(
            f"unsupported symbolic operation {value.op!r}",
            code="symbolic_parameter",
        )
    lhs = yield value.lhs, "f64"
    if value.op == "max":
        rhs = yield value.rhs, "f64"
    result: int = b._next_id
    b._next_id += 1
    if value.op == "ceil":
        b._put((_header(_NUM_CEIL, 2), result, lhs))
    else:
        b._put((_header(_NUM_MAX, 3), result, lhs, rhs))
    return result


def whole_timesteps(b: Any, cycles: int, grid: int) -> int:
    """The id of *cycles* rounded up to a whole number of timesteps of
    *grid* cycles, ``(cycles + grid - 1) // grid * grid``. Together the
    lines move in whole timesteps, so an answer between two of them waits
    until the next one (the controller is given the length so rounded), and
    the spacing check counts on it. Written on the length's value, so that
    what the length is computed from is not specialized for it."""
    i64 = _NUMERIC_TYPE["i64"]

    def binary(op: str, lhs: int, rhs: int) -> int:
        result: int = b._next_id
        b._next_id += 1
        b._put((_header(_NUM_BINARY, 5), result, i64, _BINARY_OP[op], lhs, rhs))
        return result

    step = b._get_numeric_vid(grid, "i64")
    later = binary("add", cycles, b._get_numeric_vid(grid - 1, "i64"))
    return binary("mul", binary("floordiv", later, step), step)
