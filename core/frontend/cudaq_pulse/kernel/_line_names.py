# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The names a kept loop's body left on one value of a line or tone, loaded
the first time two names hold one.

A line is one linear value. Every name bound to it (an alias, ``p = d``; a
second fetch, ``p = get_drive_line(q)``; a name rebound from another line)
is a view of the line's current value, as a name left on an old value of
the line is: the loop carries the line once, by one name, and after the
loop every other name names the line's value. Carried once for each name,
the line would have two values in the loop.
"""

from __future__ import annotations

from typing import Any

from .ir_builder import IRValue


def one_name_per_line(
    delta: dict[str, IRValue], by_value: dict[int, str], stale: list[tuple[str, Any]]
) -> None:
    """Leave in *delta* only the name *by_value* gives for each line or tone
    value; the others go to *stale*, with the value's channel, to name the
    channel's value after the loop."""
    for name, value in list(delta.items()):
        chan = value.chan
        if chan is not None and by_value[id(value)] != name:
            del delta[name]
            stale.append((name, chan))
