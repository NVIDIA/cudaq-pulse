# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An index of intervals for the proof of idle replacement
(``_idle_windows._clear_of_the_qudit`` and ``_idle_fills``): which pairs of
a qudit's written pulses and busy operations can meet, where there are more
pairs than ``_idle_windows._INDEX_FROM``. A smaller program never loads it.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

from . import _idle_windows as _windows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._idle_windows import _Event


class _Spans:
    """Intervals [low, high) by their place in a list, to ask which of
    them can meet a given interval: those with ``low < top`` and
    ``high > bottom``, as places in the list's order. A superset is never
    wrong here: what is asked of the places found is the exact question."""

    __slots__ = ("lows", "highs", "tops", "places")

    def __init__(self, spans: list[tuple[int, int]]) -> None:
        order = sorted(range(len(spans)), key=lambda place: spans[place][0])
        self.places = order
        self.lows = [spans[place][0] for place in order]
        self.highs = [spans[place][1] for place in order]
        # The highest end among the intervals up to each one.
        tops = []
        top = None
        for high in self.highs:
            top = high if top is None or high > top else top
            tops.append(top)
        self.tops = tops

    def meeting(self, bottom: int, top: int) -> list[int]:
        right = bisect_left(self.lows, top)
        left = bisect_right(self.tops, bottom)
        highs, places = self.highs, self.places
        return sorted(places[at] for at in range(left, right) if highs[at] > bottom)


def _reach(event: _Event) -> tuple[int, int]:
    """From the start of the first execution of *event* to the end of its
    last, over every iteration of the loops around it: where ``_overlap``
    can find it."""
    first = event.start
    last = 0
    for (_, copy, trips), shift in zip(event.path, event.shifts, strict=True):
        first -= copy * shift
        if shift > 0:
            last += shift * (trips - 1)
    return first, first + last + event.end - event.start


def _first_clash(pulses: list[_Event], others: Sequence[_Event]) -> tuple[_Event, _Event] | None:
    """The first of *others*, and the first of *pulses* for it, that
    ``_overlap``: the pair that looking at every pair in that order finds
    first. Only the pulses that can reach an op are asked about it."""
    spans = _Spans([_reach(pulse) for pulse in pulses])
    for other in others:
        bottom, top = _reach(other)
        for place in spans.meeting(bottom, top):
            if _windows._overlap(pulses[place], other):
                return pulses[place], other
    return None
