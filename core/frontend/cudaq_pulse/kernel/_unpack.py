# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unpacking into names a value that is not a tuple or list: a range, a zip,
a generator or another iterable known while tracing, and the error for one
that cannot be unpacked. The tracer imports this module when a kernel first
unpacks such a value, so a kernel that unpacks only tuples and lists never
loads it."""

from __future__ import annotations

from itertools import islice
from typing import Any

from .._errors import _hide
from ._emitter import _LINE_TYPES, PulseIREmitter, _describe, _iterate
from .ir_builder import CompilationError, IRValue, is_symbolic

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def unpack_iterable(value: Any, count: int, emitter: PulseIREmitter) -> list[Any]:
    """Take one extra item to detect too many, even from an endless iterator."""
    if isinstance(value, IRValue) or is_symbolic(value):
        raise CompilationError(_unpack_error(value, count), code="python_error")
    if hasattr(value.__class__, "__next__"):
        _iterate(value, emitter)
    try:
        items = list(islice(value, count + 1))
    except TypeError:
        raise CompilationError(_unpack_error(value, count), code="python_error") from None
    if len(items) > count:
        raise CompilationError(f"too many values to unpack (expected {count})", code="python_error")
    if len(items) < count:
        raise CompilationError(
            f"not enough values to unpack (expected {count}, got {len(items)})", code="python_error"
        )
    return items


def _unpack_error(value: Any, count: int) -> str:
    if value is None:
        return (
            f"cannot unpack None into {count} names: a call that returns nothing, such as "
            "drive() or wait(), gives None; call it on its own line, not as "
            "`a, b = drive(...)` (its arguments stay usable after it)"
        )
    if value.__class__ is IRValue and value.vtype in _LINE_TYPES:
        return (
            f"cannot unpack {_describe(value)} into {count} names: a line is one value, "
            f"not a pair; write `line = get_{value.vtype}(q)` and use line.tone for its tone"
        )
    return (
        f"cannot unpack {_describe(value)} into {count} names; "
        "only an iterable known while tracing can be unpacked"
    )
