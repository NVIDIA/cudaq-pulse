# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The options of a compilation that compile() gave its own
``max_traced_operations``. Loaded only then: a compilation at the default
holds its trace to ``MAX_TRACED_OPERATIONS``, the builder's own, and runs
none of this."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..compiler import CompileOptions
from ._unroll import MAX_TRACED_OPERATIONS, resolve_max_traced_operations


@dataclasses.dataclass(frozen=True)
class _TraceLimitOptions(CompileOptions):
    """Options whose trace holds at most ``max_traced_operations``, with or
    without unit warnings (``units``). Fields, so that every copy of the
    options (``dataclasses.replace``) keeps them and options with another
    limit are not equal; ``unit_warnings`` is set, so that ``build`` hands
    the builder to ``tracer``."""

    max_traced_operations: int = MAX_TRACED_OPERATIONS
    units: bool = False

    unit_warnings = True

    def tracer(self, builder: Any, target: Any) -> Any:
        hold(builder, self.max_traced_operations)
        return CompileOptions.tracer(self, builder, target) if self.units else None


def hold(builder: Any, most: int) -> None:
    """Hold *builder*'s trace to *most* operations, checked at its next
    write (``PackedIRBuilder._check_operations``)."""
    builder.max_operations = most
    builder._cap = 0


def limited(options: CompileOptions, most: Any) -> CompileOptions:
    """*options*, for a compilation whose trace holds at most *most*
    operations (compile's ``max_traced_operations``)."""
    most = resolve_max_traced_operations(most)
    if most == options.max_traced_operations:
        return options
    fields = {f.name: getattr(options, f.name) for f in dataclasses.fields(CompileOptions)}
    return _TraceLimitOptions(**fields, max_traced_operations=most, units=bool(options.units))
