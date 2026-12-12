# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement in loops: where ``_idle_windows.plan`` writes the
window of a loop's gap that runs on past its last round (``_last_round``),
what it writes after the last round of a loop whose window between the
rounds has no statement to be written at (``_after_unwritten``), and at
the end of the body of a loop inside other loops (``_in_outer_loops``). A
program without such a window never loads this module. The names of
``_idle_windows`` are read from it when these run, as they were when
these were its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _idle_windows as _windows

if TYPE_CHECKING:
    from ._idle_windows import Gap, IdleWindow, Plan, Site


def _last_round(
    listed: list[Gap],
    index: int,
    log: list[Site],
    taken: dict[int, Any],
    planned: Plan | None,
    gap: Gap,
    fills: set[tuple[int, int]],
    reasons: dict[tuple[int, int], str | None],
    forward: bool,
    passed: bool = False,
) -> int | str:
    """Write *gap* with its *fills*, which is what is left to write of
    *listed[index]*, a gap that runs across the end of a loop iteration:
    at the end of the loop's body, so what is written runs once more in
    the gap after the loop's last iteration. Returns how many times the
    window runs, or why the gap cannot be written.

    The gap after the last iteration is given in *taken*, by its place in
    *listed*, the cycles it loses, or what is left of it without them.
    When the gap has no point to be written at, nothing is written after
    the last iteration either. A gap there that is as long as the window
    is one more round of it, left alone: its fills get that reason in
    *reasons*. Of a longer one the first cycles, the iteration's, are
    listed on their own, and *taken* holds what is left of the gap
    with where the line is free before it and where its next sync meets
    (``_after_unwritten``; under a schedule that places as soon as
    possible, *forward*, what is written into the rest up to that sync
    starts where the line is free unless a wait holds it).

    In a loop inside a loop, the gap after the inner loop's last iteration
    runs across the end of an outer iteration itself, to an op the outer
    body writes before the inner loop: it is passed over, for the gap
    after the last iteration of every loop, and what is written is planned
    by ``_in_outer_loops``. Without *planned*, nothing is written and the
    first gap after the last iteration is the one checked, passed over or
    not; its place is returned."""
    whole = listed[index]
    site = whole.lo.site  # type: ignore[union-attr]
    # Only a line's first gap starts after no op, and these come later.
    for after in listed[index + 1 :]:
        if after.lo.site == site:  # type: ignore[union-attr]
            if not after.wraps() or planned is None:
                break
            passed = True
    else:
        return _windows._NO_POINT
    length = whole.end - whole.start
    if after.varies or after.branched() or (room := after.end - after.start) < length:
        return "left alone: there is less room for it after the loop's last round"
    # What plays on the qudit there must be what plays in every round.
    rounds = {(event.site, a - whole.start, b - whole.start) for event, a, b, _ in whole.inner}
    for event, a, b, _ in after.inner:
        if a < after.start + length:
            if (event.site, a - after.start, b - after.start) not in rounds:
                return "left alone: the qudit is not idle as long after the loop's last round"
    # The rest of that gap is written too, so that the last round's part
    # has no slack: it must have a place.
    rest: Any = length
    if room > length:
        rest = _windows._shortened(after, length)
        if _windows._tiles(rest, set(), log) is None:
            return _windows._NO_POINT
    place = listed.index(after, index + 1)
    if passed:
        if planned is None:
            taken[place] = length
            return place
        tiles = _windows._tiles(gap, fills, log)
        if tiles is not None:
            return _in_outer_loops(listed, index, log, taken, planned, gap, tiles)
    else:
        tiles = _windows._tiles(gap, fills, log)
    if tiles is None:
        if room == length:
            # Nothing is written after the last round either, and that
            # gap is as long as the window: one more round of it, left
            # alone like the others.
            reasons.update(dict.fromkeys(fills, _windows._NO_POINT))
            taken[place] = length
            return gap.rounds + after.rounds
        # The gap is longer: its first cycles, the round's, are listed on
        # their own, and what is left of it after them is planned as it
        # would be after a written round.
        free = at = rest.start
        edge = after.end
        if forward:
            # Where the line is free before the rest: the gap's start, or
            # its last sync up to there; and its next sync, which holds
            # what is written after it.
            free = after.start
            for _, a, _, what in after.inner:
                if what == "sync":
                    if free < a <= at:
                        free = a
                    elif at < a < edge:
                        edge = a
        taken[place] = (rest, free, edge)
        return _windows._NO_POINT
    runs = gap.rounds + after.rounds
    qudit = gap.qudit
    for where, at, items, region, filled in tiles:
        tile = planned.add(where, at, qudit, items, region, runs)  # type: ignore[union-attr]
        if planned.keeps_parts:  # type: ignore[union-attr]
            planned.keeps_parts(tile, gap, filled, True)  # type: ignore[union-attr]
    taken[place] = rest
    return runs


def _after_unwritten(
    planned: Plan,
    rows: list[IdleWindow],
    whole: Gap,
    rest: Gap,
    free: int,
    sync: int,
    rule: Any,
    log: list[Site],
    threshold: int,
    forward: bool,
    name: str,
    nothing: frozenset[tuple[int, int]],
    unfit: dict[tuple[int, int, int], str] | None = None,
) -> None:
    """Plan *whole*, the gap after the last round of a loop whose window
    between the rounds has no statement to be written at, so that nothing
    is written in that round's cycles after the loop either
    (``_last_round``). *rest* is what is left of the gap after them: it is
    planned as ``plan`` plans a gap that lost cycles, its tiles go to
    *planned* and its windows to *rows*. The other arguments are
    ``plan``'s, and *name* its name for the fill.

    Under a schedule that places as soon as possible the line is free
    from *free* on, before *rest*, so what is written into *rest* up to
    the line's next sync (*sync*) plays that much earlier than planned,
    unless a wait from there holds it. The plan is made without the wait,
    and notes it with the windows filled there (``Plan.hold``).

    The unwritten cycles are windows of their own, left alone, which the
    plan notes (``Plan.unwritten``) for ``listed`` to add when its
    windows become a program's: a plan that is only tried pays nothing
    for them.

    Such a gap does not run across the end of a loop iteration and its
    executions do not differ (``_last_round`` took it)."""
    qudit = whole.qudit
    parts = [part for part in rest.idle() if part[1] - part[0] >= threshold]
    reasons = {part: _windows.kept(rest, part, rule, log, forward) for part in parts}
    empty: set[tuple[int, int]] = set()
    if nothing:
        for part in parts:
            if reasons[part] is None and (qudit, part[1] - part[0]) in nothing:
                reasons[part] = (
                    f"left alone: {rule.fill.__name__}() plays no pulse in a window "
                    f"of {part[1] - part[0]} cycles"
                )
                empty.add(part)
    if unfit:
        for part in parts:
            if reasons[part] is None and (qudit, *part) in unfit:
                reasons[part] = unfit[qudit, part[0], part[1]]
    # No window is held back here for a plan of chosen windows: such a plan
    # fills between a loop's rounds only what the plan of every window
    # filled, which had a point, so _last_round() hands it no such gap.
    # (But for a stretch planned as a window of its own, whose plan is
    # then not the one compiled: see specialize().)
    fills = {part for part in parts if reasons[part] is None}
    # Written with or without a fill: _last_round() found its place.
    tiles = _windows._tiles(rest, fills, log)
    if tiles is None:
        reasons.update(dict.fromkeys(fills, _windows._NO_POINT))
    else:
        for where, site, items, region, filled in tiles:
            tile = planned.add(where, site, qudit, items, region, rest.rounds)
            if planned.keeps_parts:
                planned.keeps_parts(tile, rest, filled, False)
    # The unwritten cycles are listed when the plan's windows are the
    # program's (``listed``): before the windows of the rest, the first
    # of which they run on into unless it is filled or the fill was
    # tried in it.
    first = parts[0] if parts and parts[0][0] == rest.start else None
    joins = first is not None and reasons[first] is not None and first not in empty
    # The windows filled before the line's next sync, by their place
    # among the rest's; the wait that holds them starts the first tile.
    early = rest.start - free
    moved: list[int]
    if early and fills:
        # (None when the rest has no place to be written at: no part
        # of it is filled then.)
        moved = [
            place for place, part in enumerate(parts) if part[0] < sync and reasons[part] is None
        ]
        planned.waits = True
    else:
        moved = []
    noted = (
        len(rows),
        whole,
        rest.start,
        first is not None,
        joins,
        threshold,
        log,
        early,
        moved,
        tiles,
    )
    if planned.unwritten is None:
        planned.unwritten = []
    planned.unwritten.append(noted)
    for part in parts:
        cause = reasons[part]
        rows.append(
            _windows.IdleWindow(
                qudit,
                part[0],
                part[1],
                rest.rounds,
                _windows._before(rest, part, log),
                cause is None,
                cause or f"filled by {name}",
            )
        )


def _in_outer_loops(
    listed: list[Gap],
    index: int,
    log: list[Site],
    taken: dict[int, Any],
    planned: Plan,
    gap: Gap,
    tiles: list[tuple[str, int, list[tuple[str, int]], tuple[int, ...], list[tuple[int, int]]]],
) -> int | str:
    """Write *tiles*, those of *gap* (``_last_round``), at the end of the
    body of a loop inside other loops. What is written runs after the
    inner loop's last iteration in every iteration of the loop around it,
    in a gap that runs across the end of an outer iteration; what is left
    of that gap is written at the end of the outer body in its turn, so
    all of it runs after the outer loop's last iteration, and so on
    outwards. Each of those gaps is checked as ``_last_round`` checks one
    and given in *taken* the cycles it loses. Returns how many times the
    window runs, or why the gap cannot be written."""
    places: dict[int, int] = {}
    more = 0
    while True:
        place = _last_round(listed, index, log, places, None, gap, set(), {}, False, True)
        if isinstance(place, str):
            return place
        more += listed[place].rounds
        if not listed[place].wraps():
            break
        index = place
    taken.update(places)
    planned.passed = (listed, places, gap, planned.passed)
    runs = gap.rounds + more
    for where, at, items, region, filled in tiles:
        tile = planned.add(where, at, gap.qudit, items, region, runs)
        if planned.keeps_parts:
            planned.keeps_parts(tile, gap, filled, True)
    return runs
