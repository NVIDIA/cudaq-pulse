# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if is that arm's own: the
tracer drops it when the if ends (``_branch_journal``), and fetched again
after the if, the program would hold the qudit's line twice, which no
schedule takes. Each first fetch made in an arm is kept here with the if
it was made in, and a later first fetch of the same line outside that if
is refused, saying to fetch the line before the if. The other arm of the
same if may fetch it again. A kept loop fetches its body's lines once,
before it (``_emitter._roll``), so a fetch inside the loop the arm's fetch
was made in is left to the loop.

The tracer calls this only on a first fetch from the first if of the trace
on, when the builder makes ``_arm_lines`` a dict: a kernel without ifs runs
nothing of it, and the module loads with the first kernel that fetches a
line after an if opens. What is kept is the builder's ``_arm_lines``: line
key to the marks of the innermost if and loop open at the fetch, and the
fetch's entry in the tracer's log of acquisitions (``_lines.log``), with
its place there. A mark is the object the builder puts in each if's and
loop's region record as it opens it (``packed_ir_builder``), so a
checkpoint's copy of a region carries the same mark, and a region rolled
back and traced again keeps it. A loop body traced and
undone takes its acquisitions out of the log (``_emitter._roll``): a fetch
it recorded is gone with them, and the loop's fetches made again before it
are not refused for it. A coupling line is not in the log; a loop whose
body first fetches one is unrolled, and traced again fetches it again in
the arm before any later fetch. A builder without regions
(``bytecode_bridge.PythonIRBuilder``) has no ``_arm_lines`` and refuses
nothing here."""

from __future__ import annotations

from typing import Any

from .._errors import CompilationError

_KINDS = {
    "get_drive_line": "drive line",
    "get_readout_line": "readout line",
    "get_coupling_line": "coupling line",
    "get_move_line": "move line",
}


def _open(regions: list[dict[str, Any]], mark: object) -> bool:
    return any(region.get("mark") is mark for region in regions)


def first_fetch(emitter: Any, key: tuple[Any, str], fetch: str) -> None:
    """Records or refuses the first fetch *fetch* of the line *key* (not
    held), as the module docstring says."""
    b = emitter.b
    regions: list[dict[str, Any]] = getattr(b, "_regions", None) or []
    log: list[Any] | None = None if fetch == "get_coupling_line" else emitter._lines.log
    kept: dict[tuple[Any, str], tuple[object, object | None, int, Any]] | None = getattr(
        b, "_arm_lines", None
    )
    if kept:
        seen = kept.get(key)
        if seen is not None:
            arm, loop, place, logged = seen
            undone = logged is not None and (
                log is None or place >= len(log) or log[place] is not logged
            )
            if (
                not undone
                and not _open(regions, arm)
                and (loop is None or not _open(regions, loop))
            ):
                kind = _KINDS[fetch]
                # A call's fetch names the call and its qudits
                # (_definition_calls.traced_call).
                caller = getattr(b, "call_fetching", None)
                if caller is not None:
                    name, places = caller
                    which = "qudits" if len(places) > 1 else "qudit"
                    said = f"{name} takes the {kind} of its {which} {' and '.join(places)}"
                elif fetch == "get_move_line":
                    said = f"{fetch}() fetches the {kind} again"
                else:
                    said = f"{fetch}() fetches the {kind} of this qudit again"
                raise CompilationError(
                    f"{said}: the line was first fetched in an arm of an if, which holds it for "
                    f"that arm only; fetch it before the if, with {fetch}(), so that every use "
                    f"takes the same line",
                    code="unsupported_construct",
                )
    arm_region = next((region for region in reversed(regions) if "if" in region), None)
    if arm_region is None:
        return
    loop_region = next((region for region in reversed(regions) if "if" not in region), None)
    assert kept is not None
    loop = None if loop_region is None else loop_region["mark"]
    if log:
        kept[key] = (arm_region["mark"], loop, len(log) - 1, log[-1])
    else:
        kept[key] = (arm_region["mark"], loop, 0, None)
