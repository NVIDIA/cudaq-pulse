# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schedule visualization (needs matplotlib, the ``[viz]`` extra)."""

import typing as _typing

from .._errors import _hide
from ._timeline import plot_schedule, save_schedule

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["plot_schedule", "save_schedule"]

# Type checkers do not see it, so that they report a missing name as missing.
if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        message = f"module {__name__!r} has no attribute {name!r}"
        if name == "timeline":
            message += "; draw a program with program.timeline() or viz.plot_schedule(program)"
        raise AttributeError(message)
