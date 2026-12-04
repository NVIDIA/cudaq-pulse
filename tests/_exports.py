# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flat controller export against the rolled export written out."""

from __future__ import annotations

import math
from typing import Any

# The flat export lists each phase exactly, rounded once. ``controller.unroll``
# adds a loop's steps to its first round's phase in double, as the schema says
# a reader of the rolled export may: that sum can differ from the exact phase
# in its last bits (the user guide's page on the backend program states the
# bound).
# The tests' loops are short, so this is far above that bound.
PHASE_BOUND = 1e-12


def written_out_differs(flat: Any, written_out: Any, key: str = "") -> list[str]:
    """Where *written_out* differs from *flat*: every value equal, a
    ``phase_rad`` up to PHASE_BOUND rad modulo a turn. An empty list is the
    same export."""
    if isinstance(flat, dict) and isinstance(written_out, dict):
        if flat.keys() != written_out.keys():
            return [f"{key}: keys {sorted(set(flat) ^ set(written_out))}"]
        return [d for k in flat for d in written_out_differs(flat[k], written_out[k], k)]
    if isinstance(flat, list) and isinstance(written_out, list):
        if len(flat) != len(written_out):
            return [f"{key}: {len(flat)} != {len(written_out)} items"]
        return [
            d
            for a, b in zip(flat, written_out, strict=True)
            for d in written_out_differs(a, b, key)
        ]
    if key == "phase_rad" and isinstance(flat, float) and isinstance(written_out, float):
        apart = abs(math.remainder(flat - written_out, 2.0 * math.pi))
        return [] if apart <= PHASE_BOUND else [f"phase_rad: {flat!r} != {written_out!r}"]
    return [] if flat == written_out else [f"{key}: {flat!r} != {written_out!r}"]
