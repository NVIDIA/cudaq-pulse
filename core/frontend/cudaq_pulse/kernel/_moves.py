# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``get_move_line`` and ``move`` in the tracer, imported where a kernel
first uses one: a kernel that uses neither pays nothing for them.

``get_move_line(line=None)`` takes a move line of the control system the
kernel is compiled for, once for the program, as ``get_drive_line`` takes a
qudit's line. ``move(line, *qudits, to=..., duration=None)`` carries the
qudits to the sites *to*: ``_sites.moved`` follows where every qudit sits in
program order (loops, measured ifs and all), asks the line for the shortest
duration of the move and refuses what cannot run; the op records the sites
the qudits leave and reach, so that nothing after the trace traces again.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

from .._errors import _hide
from .ir_builder import CompilationError, IRValue, Parameter, is_symbolic

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The records this module writes, as bindings.cpp numbers them: [move line
# index, result] and [line, result line, cycles, n, n qudits, n from-sites,
# n to-sites].
# OpCodes
# BEGIN GENERATED packed-schema
_ALLOC_MOVE = 52
_MOVE = 53
# END


def _extend_tracer() -> None:
    # wait() and sync() take a move line, once a trace has taken one.
    from . import _emitter

    _emitter.take_timed_line("move_line", "move line")


_extend_tracer()


class Keywords(dict):  # type: ignore[type-arg]
    """The keyword arguments of a call to ``move``, ``get_move_line`` or
    ``call``, passed last among its arguments (``_emitter._bind_positional``);
    every keyword of ``call``, ``tone`` and ``name`` too, is a value of its
    definition."""


class _Acquired:
    """A move line taken in a loop traced as one body, in the record of
    acquisitions (``_Lines.log``): when the loop is traced again, the line
    is taken before it, as a qudit's line is. Its ``vid`` is below every
    value's, as a qudit's that exists before the loop."""

    __slots__ = ("index",)
    vid = -1

    def __init__(self, index: int) -> None:
        self.index = index

    def __eq__(self, other: object) -> bool:
        return other.__class__ is _Acquired and other.index == self.index

    def __hash__(self) -> int:
        return hash((_Acquired, self.index))


def _got(value: Any) -> str:
    if value.__class__ is IRValue:
        return f"a {value.vtype.replace('qref', 'qudit').replace('_', ' ')}"
    return f"{type(value).__name__} {value!r}"


def traced(emitter: Any, fname: str, call_args: list[Any]) -> tuple[IRValue, ...]:
    """Emit ``get_move_line(...)`` or ``move(...)``: the line, or nothing."""
    keywords: dict[str, Any] = {}
    if call_args and call_args[-1].__class__ is Keywords:
        keywords = call_args[-1]
        call_args = call_args[:-1]
    if fname == "get_move_line":
        return _get_move_line(emitter, call_args, keywords)
    _move(emitter, call_args, keywords)
    return ()


def _get_move_line(emitter: Any, args: list[Any], keywords: dict[str, Any]) -> tuple[IRValue, ...]:
    from .._move_lines import find

    if len(args) == 1 and args[0].__class__ is _Acquired and not keywords:
        # Taken again before a loop that took it (``_Acquired``).
        index = args[0].index
    else:
        if args:
            raise CompilationError(
                "get_move_line() takes no qudit: a move line carries the qudits each move "
                "names; name a line among several with get_move_line(line=...)",
                code="wrong_argument",
            )
        name = keywords.pop("line", None)
        if keywords:
            raise CompilationError(
                f"get_move_line() takes line=, got {', '.join(sorted(keywords))}=",
                code="wrong_argument",
            )
        if name is not None and name.__class__ is not str:
            raise CompilationError(
                f"get_move_line(line=...) names a move line, got {_got(name)}",
                code="wrong_argument",
            )
        index, _ = find(getattr(emitter.b, "machine", None), name)
    lines = emitter._lines
    key = (index, "get_move_line")
    held = lines.held.get(key)
    if held is not None:
        lines.share(held)
        return (held.cells[0].value,)
    lines.log.append(("get_move_line", _Acquired(index)))
    if getattr(emitter.b, "_arm_lines", None) is not None:
        from ._arm_lines import first_fetch

        first_fetch(emitter, key, "get_move_line")
    emitter._acquired[0] += 1
    builder = emitter.b
    # Read by compile(): the scheduled program is checked for where its
    # qudits are over time. By move line (its index), the qudits moves on it
    # carry, for the messages that name them.
    vars(builder).setdefault("moves", {}).setdefault(index, set())
    if hasattr(builder, "_put"):
        vid = builder._next_id
        builder._next_id = vid + 1
        builder._op_count += 1
        line = IRValue(vid, "move_line")
        from .packed_ir_builder import _header

        builder._put((_header(_ALLOC_MOVE, 2), index, vid))
    else:
        (line,) = builder.emit("pulse.get_move_line", (), ("move_line",), {"line": index})
    lines.add(key, (line,))
    return (line,)


def _ns(duration: Any, clock_ghz: float) -> float | None:
    """*duration*, an int number of cycles or a time, in ns; None for none."""
    from .._units import Time

    if duration is None:
        return None
    if duration.__class__ is IRValue or isinstance(duration, Parameter) or is_symbolic(duration):
        raise CompilationError(
            "move(): duration= must be known when the kernel is traced: where the qudits are "
            "after it, and every check of it, depend on it",
            code="symbolic_parameter",
        )
    if duration.__class__ is Time:
        ns = float(duration)
        cycles = ns * clock_ghz
        if abs(cycles - round(cycles)) > 1e-6 * max(1.0, abs(cycles)):
            raise CompilationError(
                f"move(): duration={duration} is {cycles:g} cycles, not a whole number of them; "
                "give whole cycles, or leave it out for the line's shortest",
                code="invalid_duration",
            )
        return ns
    if isinstance(duration, numbers.Integral) and not isinstance(duration, bool):
        cycles = int(duration)
        if cycles < 1:
            raise CompilationError(
                f"move(): a move lasts at least one cycle, got duration={cycles}",
                code="invalid_duration",
            )
        return cycles / clock_ghz
    raise CompilationError(
        f"move(): duration= is an int number of cycles or a time (300 * pulse.us), got "
        f"{_got(duration)}",
        code="invalid_duration",
    )


def _move(emitter: Any, args: list[Any], keywords: dict[str, Any]) -> None:
    from .. import _sites
    from ._emitter import _current

    unknown = set(keywords) - {"to", "duration"}
    if unknown:
        raise CompilationError(
            f"move() takes to= and duration=, got {', '.join(sorted(unknown))}=",
            code="wrong_argument",
        )
    if not args or args[0].__class__ is not IRValue or args[0].vtype != "move_line":
        got = _got(args[0]) if args else "nothing"
        raise CompilationError(
            f"move(): its first argument is a move line from get_move_line(), got {got}",
            code="wrong_argument",
        )
    if "to" not in keywords:
        raise CompilationError(
            "move(): to= gives the site each qudit is carried to, as in "
            "move(line, q0, q1, to=(16, 17))",
            code="wrong_argument",
        )
    line_value = _current(args[0])
    chan = line_value.chan
    index = chan.held.key[0] if chan is not None else 0
    builder = emitter.b
    from .._move_lines import lines_of

    machine = getattr(builder, "machine", None)
    found = lines_of(machine)
    if not 0 <= index < len(found):
        raise CompilationError(
            "move(): its line is not a move line of the control system the kernel is compiled for",
            code="control_system",
        )
    line = found[index]
    clock_ghz = builder.clock_ghz
    qudits: list[Any] = []
    for value in args[1:]:
        if value.__class__ in (tuple, list):
            qudits.extend(value)
        else:
            qudits.append(value)
    given = _ns(keywords.get("duration"), clock_ghz)
    indices, from_sites, ns = _sites.moved(emitter, line, qudits, keywords["to"], given)
    targets = _sites._sites_known(keywords["to"], indices, line)
    vars(builder).setdefault("moves", {}).setdefault(index, set()).update(indices)
    cycles = max(1, math.ceil(ns * clock_ghz - 1e-9))
    count = len(indices)
    if hasattr(builder, "_put"):
        from .packed_ir_builder import _MAX_PAYLOAD, _header

        vid = builder._next_id
        builder._next_id = vid + 1
        builder._op_count += 1
        result = IRValue(vid, "move_line")
        payload = [line_value.vid, vid, cycles, count, *indices, *from_sites, *targets]
        if len(payload) >= _MAX_PAYLOAD:
            builder._put([_header(_MOVE, _MAX_PAYLOAD), len(payload), *payload])
        else:
            builder._put([_header(_MOVE, len(payload)), *payload])
    else:
        (result,) = builder.emit(
            "pulse.move",
            (line_value,),
            ("move_line",),
            {
                "qudits": list(indices),
                "from_sites": list(from_sites),
                "to_sites": list(targets),
                "cycles": cycles,
            },
        )
    emitter._lines.rebind_linear(emitter, "move", [line_value], (result,))
