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

from .ir_builder import CompilationError, ParameterExpression
from .packed_ir_builder import _header

# OpCodes
# 59 is kept for kernel calls' definitions.
# ceil of a float: [result, operand].
_NUM_CEIL = 60
# the larger of two floats: [result, lhs, rhs].
_NUM_MAX = 61


def rounding_steps(b: Any, value: ParameterExpression) -> Generator[Any, int, int]:
    """The record of *value*, a ``ceil`` or a ``max``, in floats, its
    operands' ids asked of the builder's expression walk; else the error
    of an operation the module cannot write (``**`` among them)."""
    if value.op == "pow":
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
