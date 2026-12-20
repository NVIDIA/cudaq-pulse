# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loop-unroll threshold of a compilation.

A ``for ... in range(n)`` loop whose variable the body never reads is
unrolled while tracing when n times the calls in its body (at least one) is
at most the threshold, and emitted once as a rolled ``scf.for`` when it is
larger. Either way the program, its schedule and its simulation are the
same; the threshold trades tracing, lowering and scheduling time against
the size of the module.
"""

from __future__ import annotations

from .._errors import InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

DEFAULT_UNROLL_THRESHOLD = 8

# The most operations a trace holds by default (compile's
# max_traced_operations): a loop that unrolls past it is refused by name
# rather than traced on. The largest programs the package compiles stay far
# below it: a loop of many rounds stays rolled, its body traced once.
MAX_TRACED_OPERATIONS = 100_000_000


def resolve_unroll_threshold(value: int | None = None) -> int:
    """The unroll threshold: *value* if given, else
    ``DEFAULT_UNROLL_THRESHOLD``. 0 never unrolls."""
    if value is None:
        return DEFAULT_UNROLL_THRESHOLD
    if type(value) is not int or value < 0:
        # The message is made only for a value refused: each compile passes here.
        message = (
            f"unroll_threshold must be a non-negative int (0 means never unroll), got {value!r}"
        )
        raise (InvalidTypeError if type(value) is not int else InvalidValueError)(message)
    return value


def resolve_max_traced_operations(value: int | None = None) -> int:
    """The most operations a trace holds: *value* if given, else
    ``MAX_TRACED_OPERATIONS``."""
    if value is None:
        return MAX_TRACED_OPERATIONS
    if type(value) is not int or value < 1:
        message = f"max_traced_operations must be a positive int, got {value!r}"
        raise (InvalidTypeError if type(value) is not int else InvalidValueError)(message)
    return value
