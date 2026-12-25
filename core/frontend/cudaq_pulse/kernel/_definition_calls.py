# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``call(name, *qudits, **values)``: a kernel runs a calibration definition
of its quantum system by name.

The trace fetches the lines the definition plays on of each qudit (its drive
line and tone, its readout line and tone, the coupling lines of the qudits
it reaches), as ``get_drive_line`` and the others fetch them, and writes
one ``pulse.call`` of the definition's name: its values in the definition's
order, then those lines and tones, in the order the callee step takes them
(``cudaq-pulse/Transforms/Definitions.h``). What the call passes and takes
comes from that step, for the lines the control system has for each qudit
(the extension's ``definition_signature``). The call's results are the
lines' next versions, then the definition's measurements, which it returns.

A number the kernel gives a value is a value of the program named
``<qudits>.<definition>.<value>`` (``X2__D4.cz.amplitude``): an ``f64``
that sets no length is a float parameter of the module, which ``rebind``
changes; a length (an ``i64``, or an ``f64`` the definition waits or plays
for) is put in, and ``rebind`` compiles the kernel again with the new
number (``Recompile``). A float argument of the kernel keeps its name; one
the definition takes as a length is put in as such a number, under its own
name. Each name stands for one value of one definition on its qudits: a
second call that names another value so is refused.

``compile`` makes the callee of each definition the module calls
(``PulseModule.resolve_definitions``), as ``pulse.load`` makes it, and the
schedule places the calls and writes them out.

Loaded only by a kernel that calls a definition."""

from __future__ import annotations

import hashlib
import math
import sys
import threading
from contextvars import ContextVar
from typing import Any

from .ir_builder import (
    MAX_CYCLES,
    AnswerValue,
    CompilationError,
    IRValue,
    Parameter,
    Selection,
    contains_answer,
    is_symbolic,
    parameter_names,
)

# Per (definition, text, lines), what a call of it passes and takes: the
# latest few, so that a long session's recalibrations do not pile up.
_SIGNATURES: dict[tuple[str, str, tuple[tuple[bool, bool], ...]], tuple[Any, ...]] = {}
_SIGNATURES_KEPT = 64
# Held while _SIGNATURES or _CALLED changes: kernels compile from many
# threads, without a GIL on a free-threaded Python.
_LOCK = threading.Lock()

# The numbers a compile again for a rebind gives lengths a call names
# (Recompile.again), by name.
_LENGTHS: ContextVar[dict[str, int | float] | None] = ContextVar("call_lengths", default=None)

_WHERE = "call()"

# OpCodes
# A call of a definition by name: [name length, values, lines, measurements,
# readouts, value ids, (line, result) id pairs, measurement ids, name words].
# BEGIN GENERATED packed-schema
_CALL_DEFINITION = 59
# END


def _signature(name: str, text: str, lines: tuple[tuple[bool, bool], ...]) -> tuple[Any, ...]:
    """(values as (name, type, the length it sets: 0 none, 1 a wait's,
    2 a waveform's), (passes drive, passes
    readout) per qudit, the places of the qudits each coupling line reaches,
    readouts, the readout of each measurement returned) of *name*."""
    key = (name, text, lines)
    with _LOCK:
        found = _SIGNATURES.pop(key, None)
    if found is None:
        from .._native import _cudaq_pulse_native as native

        try:
            found = tuple(native.definition_signature(name, text, list(lines)))
        except (RuntimeError, ValueError) as error:
            raise CompilationError(f"{_WHERE}: {error}", code="wrong_argument") from None
        seen: set[str] = set()
        for value_name, _, _ in found[0]:
            if not value_name or value_name in seen:
                raise CompilationError(
                    f"{_WHERE}: the definition {name} names two of its values "
                    f"{value_name!r}, so a call cannot give each its own number; give each "
                    "value its own name (pulse.param_names)",
                    code="wrong_argument",
                )
            seen.add(value_name)
    with _LOCK:
        _SIGNATURES.pop(key, None)
        while len(_SIGNATURES) >= _SIGNATURES_KEPT:
            del _SIGNATURES[next(iter(_SIGNATURES))]
        _SIGNATURES[key] = found
    return found


def _written_lengths(text: str) -> dict[str, int]:
    """The length each int length of the definition *text* is written at,
    by name (its module's ``pulse.length_defaults``), which a call that
    leaves the length out gives it."""
    import re

    header = text[: text.find("\n")]
    found = re.search(r"pulse\.length_defaults = \{([^}]*)\}", header)
    if found is None:
        return {}
    entry = r'(?:"((?:[^"\\]|\\.)*)"|([A-Za-z_][\w$.]*)) = (-?\d+) : i64'
    return {
        quoted or bare: int(cycles) for quoted, bare, cycles in re.findall(entry, found.group(1))
    }


def _lines(emitter: Any, carriers: list[int], target: Any) -> tuple[tuple[bool, bool], ...]:
    """Per qudit, whether the control system has a drive line and a
    readout line for it; empty where it has both for every qudit. With
    qudits bound at each call, any qudit of the system may be bound: empty
    where it has both for every one."""
    machine = emitter.b.machine
    if machine is None:
        return ()
    from .._calibration_definitions import lines_of

    if any(c < 0 for c in carriers):
        every = tuple(range(len(target.qudits))) if target is not None else ()
        if all(d and r for d, r in lines_of(every, machine)):
            return ()
        raise CompilationError(
            f"{_WHERE}: the kernel's qudits are bound at each call, and the control system "
            "does not give every qudit a drive line and a readout line, so the lines the "
            "definition plays on are not known while the kernel compiles; compile the kernel "
            "for its qudits (no Qudit annotation)",
            code="wrong_argument",
        )
    lines = lines_of(tuple(carriers), machine)
    return tuple((bool(d), bool(r)) for d, r in lines)


def _labels(target: Any, carriers: list[int]) -> str | None:
    """The qudits' labels joined by ``__``: the locus a number of the call
    is named after (a qudit without a label by its index, ``q3``); None
    where a qudit is bound at each call."""
    if target is None or any(c < 0 for c in carriers):
        return None
    handles = target.qudits
    described = target._description.qudits
    labels = []
    for carrier in carriers:
        handle = handles[carrier]
        label = described[handle.index].label
        labels.append(label or f"q{handle.index}")
    return "__".join(labels)


def _line_of_call() -> str:
    """Where the call being traced is, as ``the call at line N``."""
    from ._emitter import tracing_frames

    stack = _callers(tracing_frames())
    if not stack:
        return "a call"
    prog, index = stack[0]
    return f"the call at line {prog.location(index)[1]}"


def kernel_calls_error(name: str, text: str, builder: Any) -> CompilationError:
    """The error of the kernel *name* whose calls cannot be written out,
    *text* (``the kernel calls x ...``), naming the lines that call the
    definition with numbers."""
    words = text.split(" ", 4)
    if len(words) > 3:
        definition = words[3].split(".")
        kept: dict[str, Any] = vars(builder).get("call_values", {})
        where = sorted(
            {held[1] for named, held in kept.items() if named.split(".")[1:-1] == definition}
        )
        if where:
            text = " ".join(words[:4]) + f" ({', '.join(where)})" + text[len(" ".join(words[:4])) :]
    return CompilationError(f"{name}(): {text}")


def _callers(stack: list[Any]) -> list[Any]:
    """*stack* without the frames of ``StoredGate.__call__``: a call of a
    stored gate is where the kernel calls the gate."""
    gate = sys.modules.get("cudaq_pulse._stored_gate")
    if gate is None:
        return stack
    code = gate.CALL_CODE
    return [frame for frame in stack if frame[0].code is not code]


def _argument_named(value: Any) -> str | None:
    """The name of the kernel's own argument that *value* is: a float the
    kernel was called with and compiled for (``_durations.Cycles``), the
    very object the kernel's trace was given. None for any other value,
    also for a number made from an argument or a name rebound to one."""
    from ._durations import Cycles
    from .bytecode_bridge import _trace

    if value.__class__ is not Cycles:
        return None
    trace = _trace.__code__
    caller: Any = sys._getframe(1)
    found = None
    while caller is not None:
        if caller.f_code is trace:
            # The outermost trace is the kernel's own.
            found = caller.f_locals
        caller = caller.f_back
    if found is None:
        return None
    for name, given in zip(found["params"], found["args"], strict=False):
        if given is value:
            return str(name)
    return None


def _number(
    value: Any, value_name: str, definition: str, kind: str, length: int, clock_ghz: float
) -> int | float:
    """The literal *value* of a call as an ``int`` or a finite ``float``;
    a length is a whole number of cycles up to ``MAX_CYCLES``, from 0 for
    a wait (*length* 1) and from 1 for a waveform (*length* 2), as ``load``
    takes them. A time
    (``40 * pulse.ns``) is taken for a length only, in cycles of the
    *clock_ghz* program clock; an ``i64`` takes a whole float, as a rebind
    gives it."""
    import operator

    from .._units import Time, in_cycles

    cls = value.__class__
    if cls is Time:
        if not length:
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is a plain number (it sets no "
                f"length), got the time {value}; pass it without a unit",
                code="wrong_argument",
            )
        numerator, denominator = in_cycles(value, clock_ghz)
        if denominator != 1:
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} sets a length, a whole number of "
                f"cycles, and the time {value} is {numerator / denominator:g} cycles of the "
                f"{clock_ghz:g} GHz program clock; round it with pulse.round_duration",
                code="wrong_argument",
            )
        value = numerator if kind == "i64" else float(numerator)
        cls = value.__class__
    if cls is bool or type(value).__name__ == "bool_" or isinstance(value, (str, bytes, complex)):
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} is a number, got "
            f"{type(value).__name__} {value!r}",
            code="wrong_argument",
        )
    number: int | float
    if kind == "i64":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        elif not hasattr(value, "__index__"):
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is an i64, a whole number, got "
                f"{type(value).__name__} {value!r}",
                code="wrong_argument",
            )
        number = operator.index(value)
    else:
        if not hasattr(value, "__float__"):
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is a number, got "
                f"{type(value).__name__} {value!r}",
                code="wrong_argument",
            )
        number = float(value)
        if not math.isfinite(number):
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is {number}; a value is a finite number",
                code="wrong_argument",
            )
    lowest = 1 if length == 2 else 0
    if length and not (lowest <= number <= MAX_CYCLES and float(number).is_integer()):
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} sets a length, a whole number of cycles "
            f"from {lowest} to {MAX_CYCLES}, got {number!r}",
            code="wrong_argument",
        )
    return number


def traced(emitter: Any, call_args: list[Any]) -> tuple[Any, ...]:
    """``call(name, *qudits, **values)`` as the tracer hands it over: its
    values, if any, last (``_moves.Keywords``); the definition's
    measurements."""
    from ._moves import Keywords

    kwargs: dict[str, Any] = {}
    if call_args and call_args[-1].__class__ is Keywords:
        kwargs = dict(call_args[-1])
        call_args = call_args[:-1]
    return tuple(traced_call(emitter, call_args, kwargs, results=True))


def _record_call(
    b: Any,
    name: str,
    values: list[int],
    lines: tuple[IRValue, ...],
    measurements: int,
    readouts: int,
) -> tuple[IRValue, ...]:
    """The builder's record of a ``pulse.call`` of the definition *name*:
    the value ids, then the lines and tones it takes; its results are a new
    version of each line and tone, then *measurements* measurements. The
    definition makes *readouts* readouts, numbered among the kernel's."""
    import struct

    vid = b._next_id
    count = len(lines)
    results = tuple(IRValue(vid + i, line.vtype) for i, line in enumerate(lines)) + tuple(
        IRValue(vid + count + k, "measurement") for k in range(measurements)
    )
    b._next_id = vid + len(results)
    b._op_count += 1
    raw = name.encode("utf-8")
    padded = raw + b"\0" * ((8 - len(raw) % 8) % 8)
    words = [struct.unpack("=q", padded[i : i + 8])[0] for i in range(0, len(padded), 8)]
    pairs: list[int] = []
    for line, result in zip(lines, results, strict=False):
        pairs += (line.vid, result.vid)
    b._record(
        _CALL_DEFINITION,
        [
            len(raw),
            len(values),
            count,
            measurements,
            readouts,
            *values,
            *pairs,
            *(r.vid for r in results[count:]),
            *words,
        ],
    )
    b.definition_calls = True
    return results


def traced_call(
    emitter: Any, call_args: list[Any], kwargs: dict[str, Any], results: bool = False
) -> Any:
    """Emit ``call(name, *qudits, **values)``; the measurements the
    definition returns: None, one, or a tuple (with *results*, always the
    tuple)."""
    from ._emitter import _current, _describe
    from ._qudit_handles import _target, qudit_ref

    if not call_args or call_args[0].__class__ is not str:
        got = _describe(call_args[0]) if call_args else "nothing"
        raise CompilationError(
            f'{_WHERE} takes the definition\'s name first, as in call("cz", a, b, ...), got {got}',
            code="wrong_argument",
        )
    name = call_args[0]
    qudits = list(call_args[1:])
    b = emitter.b
    if not hasattr(b, "_record"):
        raise CompilationError(
            f"{_WHERE} of {name}: this program is traced apart (lines of several sample "
            "rates, or a broadcast line), which does not run definitions yet",
            code="unsupported_construct",
        )
    target = _target(emitter)
    definitions = {} if target is None else target.mlir_definitions
    text = definitions.get(name)
    if text is None:
        system = "the quantum system" if target is None else f"quantum system {target.name!r}"
        known = ", ".join(sorted(definitions)) or "none"
        raise CompilationError(
            f"{_WHERE}: {system} has no definition {name!r} (its definitions: {known})",
            code="wrong_argument",
        )
    for place, qudit in enumerate(qudits):
        if qudit.__class__ is not IRValue or qudit.vtype != "qref":
            ref = qudit_ref(emitter, "call", qudit, place + 2)
            if ref is None:
                raise CompilationError(
                    f"{_WHERE}: argument {place + 2} of {name} must be a qudit, "
                    f"got {_describe(qudit)}",
                    code="wrong_argument",
                )
            qudits[place] = ref
    indices: dict[int, int] = b._qref_to_qudit
    carriers = [indices.get(q.vid, -1) for q in qudits]
    lines = _lines(emitter, carriers, target)
    # The qudit count first: lines are given per qudit of the definition.
    value_rows, held, coupling, readouts, returned = _signature(name, text, ())
    if len(qudits) != len(held):
        raise CompilationError(
            f"{_WHERE}: the definition {name} takes {len(held)} qudit"
            f"{'' if len(held) == 1 else 's'}, got {len(qudits)}",
            code="wrong_argument",
        )
    if len({q.vid for q in qudits}) != len(qudits):
        raise CompilationError(f"{_WHERE}: {name} got the same qudit twice", code="wrong_argument")
    if lines:
        value_rows, held, coupling, readouts, returned = _signature(name, text, lines)
    names = [row[0] for row in value_rows]
    unknown = [n for n in kwargs if n not in names]
    if unknown:
        raise CompilationError(
            f"{_WHERE}: the definition {name} takes no value {unknown[0]!r} "
            f"(its values: {', '.join(names) or 'none'})",
            code="wrong_argument",
        )
    missing = [n for n in names if n not in kwargs]
    if missing:
        # An int length left out is the one the definition is written at.
        written = _written_lengths(text)
        kwargs = {**kwargs, **{n: written[n] for n in missing if n in written}}
        missing = [n for n in missing if n not in written]
    if missing:
        raise CompilationError(
            f"{_WHERE}: the definition {name} needs the value {missing[0]!r} "
            f"(its values: {', '.join(names)})",
            code="wrong_argument",
        )
    locus = _labels(target, carriers)
    site = (name, tuple(carriers))
    values = [
        _value(b, site, locus, value_name, kind, length, kwargs[value_name])
        for value_name, kind, length in value_rows
    ]
    passed: list[IRValue] = []
    # From the first if on, a line a call fetches again after an arm that
    # first fetched it is refused naming the call (kernel/_arm_lines.py).
    naming = getattr(b, "_arm_lines", None) is not None
    for place, (qudit, (drive_line, readout_line)) in enumerate(zip(qudits, held, strict=True)):
        if naming:
            b.call_fetching = (name, (str(place + 1),))
        if drive_line:
            line, tone = emitter._emit_pulse_call("get_drive_line", [qudit])
            passed += (_current(line), _current(tone))
        if readout_line:
            line, tone = emitter._emit_pulse_call("get_readout_line", [qudit])
            passed += (_current(line), _current(tone))
    if coupling:
        from ._coupling import get_coupling_line

        for places in coupling:
            if naming:
                b.call_fetching = (name, tuple(str(p + 1) for p in places))
            (line,) = get_coupling_line(emitter, [qudits[p] for p in places])
            passed.append(_current(line))
    if naming:
        b.call_fetching = None
    made = _record_call(b, name, values, tuple(passed), len(returned), readouts)
    emitter._lines.rebind_linear(emitter, "call", passed, made[: len(passed)])
    measured = made[len(passed) :]
    if not b._regions:
        # Numbered among the kernel's readouts, as readout() numbers its own.
        first = b._n_readouts
        for result, readout in zip(measured, returned, strict=True):
            if readout >= 0:
                b.readouts[result.vid] = first + readout
    b._n_readouts += readouts
    if results:
        return measured
    if not measured:
        return None
    return measured[0] if len(measured) == 1 else measured


def _value(
    b: Any,
    site: tuple[str, tuple[int, ...]],
    locus: str | None,
    value_name: str,
    kind: str,
    length: int,
    value: Any,
) -> int:
    """The id of the value *value_name* a call of the definition at *site*
    (its name and its qudits) passes."""
    definition = site[0]
    if isinstance(value, (Selection, AnswerValue)) or (
        is_symbolic(value) and contains_answer(value)
    ):
        # Known only while the program runs: a call's values are numbers the
        # kernel compiles for, or its float arguments.
        what = (
            "sets a length, which the schedule fixes before the program runs"
            if length
            else "is a number of the program, known before it runs"
        )
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} {what}, and got a value the program "
            "computes while it runs (an answer of a classical call or a value a measurement "
            "chose); branch on it and give each arm's call its own number",
            code="runtime_value",
        )
    if is_symbolic(value) or value.__class__ is IRValue:
        if value.__class__ is IRValue:
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is a number, got a {value.vtype}",
                code="wrong_argument",
            )
        from ._durations import _has_time, cycles

        if _has_time(value):
            if not length:
                raise CompilationError(
                    f"{_WHERE}: {value_name} of {definition} is a plain number (it sets no "
                    "length), got a time; pass it without a unit",
                    code="wrong_argument",
                )
            # In cycles of the program clock, as a duration takes it.
            value = cycles("call", value_name, value, False, "", b.clock_ghz)
        if length and is_symbolic(value):
            # A length is known while the kernel compiles: the kernel is
            # compiled for the argument, which keeps its name
            # (``_argument_named`` below), quietly.
            names = parameter_names(value)
            b.structural.update(names)
            b.__dict__.setdefault("call_lengths", set()).update(names)
        return b._get_numeric_vid(value, kind)  # type: ignore[no-any-return]
    argument = _argument_named(value) if length else None
    number = _number(value, value_name, definition, kind, length, b.clock_ghz)
    owner: Any
    if argument is not None:
        # A float argument of the kernel the definition takes as a length:
        # put in, under the argument's name.
        named, owner = argument, ("argument", argument)
    elif locus is None:
        # Qudits bound at each call: no locus names it.
        return b._get_numeric_vid(number, kind)  # type: ignore[no-any-return]
    else:
        named, owner = f"{locus}.{definition}.{value_name}", (site, value_name)
    put_in = length or kind == "i64"
    if put_in and argument is None:
        # A rebind that set this length compiles the kernel again with its
        # number, held to what a call takes.
        given = _LENGTHS.get()
        if given is not None and named in given:
            number = _number(given[named], value_name, definition, kind, length, b.clock_ghz)
    kept: dict[str, tuple[int | float, str, Any, Any]] = b.__dict__.setdefault("call_values", {})
    where = _line_of_call()
    held = kept.get(named)
    if held is not None:
        if held[3] != owner:
            why = ""
            if held[3][0] != "argument" and owner[0] != "argument" and held[3][0][1] != owner[0][1]:
                # Other qudits whose labels, joined by "__", read alike.
                why = (
                    f" (the labels of qudits {', '.join(map(str, held[3][0][1]))} and of "
                    f"qudits {', '.join(map(str, owner[0][1]))} join to the same {locus!r})"
                )
            raise CompilationError(
                f"{_WHERE}: {named} names a value of {_owner(held[3])} in {held[1]} and of "
                f"{_owner(owner)} in {where}{why}; one name stands for one value: pass one "
                "of them as an argument of the kernel",
                code="wrong_argument",
            )
        if (held[0] != number or type(held[0]) is not type(number)) and held[1] == where:
            # One call, run again by a loop with another number.
            advice = (
                "a length a call sets is one number in a program: write the pulses of other "
                "lengths in the kernel, as drive(line, square(8 * (i + 1), 0.2))"
                if length
                else "an i64 value of a call is one number in a program: write one call for "
                "each number"
                if put_in
                else "multiply a float argument of the kernel by the loop variable instead, as "
                "amp=step * i with step: float an argument of the kernel"
            )
            raise CompilationError(
                f"{_WHERE}: {named} changes between the iterations of a loop in {where} "
                f"({held[0]!r}, then {number!r}); {advice}",
                code="wrong_argument",
            )
        if held[0] != number or type(held[0]) is not type(number):
            raise CompilationError(
                f"{_WHERE}: {named} is {held[0]!r} in {held[1]} and {number!r} in {where}; "
                "a value a call names has one number in a program: give both calls the same "
                "number, or pass it as an argument of the kernel",
                code="wrong_argument",
            )
    if put_in:
        if held is None:
            kept[named] = (number, where, None, owner)
        return b._get_numeric_vid(number, kind)  # type: ignore[no-any-return]
    if held is None:
        # A float parameter of the module after the kernel's own.
        parameters: dict[str, Parameter] = b.__dict__.setdefault("call_parameters", {})
        index = len(b.locate_structural) + len(parameters)
        held = kept[named] = (number, where, Parameter(named, index, "f64"), owner)
        parameters[named] = held[2]
    return b._get_parameter_base_vid(held[2], "f64")  # type: ignore[no-any-return]


def _owner(owner: Any) -> str:
    """What the owner of a value's name is, in words."""
    if owner[0] == "argument":
        return f"the kernel's argument {owner[1]}"
    (definition, carriers), value_name = owner
    qudits = ", ".join(str(c) for c in carriers)
    return f"{definition}'s {value_name} on qudits {qudits}"


def built(
    builder: Any,
    buf: Any,
    target: Any,
    parameters: tuple[str, ...],
    name: str,
    slots: int,
    freq: Any,
    readout_freqs: Any,
) -> tuple[Any, tuple[str, ...]]:
    """The module of a trace that calls definitions, and its float
    parameters: the kernel's, then the numbers its calls name. The
    schedule makes the callee of each definition it calls, for the lines
    the control system has of each qudit."""
    from .._native import _cudaq_pulse_native as native

    named = tuple(vars(builder).get("call_parameters", ()))
    every = (*parameters, *named)
    building = native.PulseModuleBuilder()
    building.allow_definition_calls()
    module = building.build_from_packed(
        buf,
        target.clock_ghz,
        builder.qudit_count,
        freq,
        list(every),
        ["f64"] * len(every),
        name=name,
        slot_count=slots,
        readout_freqs=readout_freqs,
    )
    lines: list[tuple[bool, bool]] = []
    machine = builder.machine
    if machine is not None and not slots:
        from .._calibration_definitions import lines_of

        lines = lines_of(tuple(range(builder.qudit_count)), machine)
    module.resolve_definitions(dict(target.mlir_definitions), lines)
    return module, every


def finished(
    lowered: Any,
    builder: Any,
    fn: Any,
    trace_args: Any,
    own: tuple[str, ...],
    target: Any,
    options: Any,
    max_duration_cycles: int | None,
) -> Any:
    """*lowered*, the program of a trace that calls definitions, as one
    that holds the numbers its calls name: a float one is a value of the
    program, which a call of the kernel gives after the kernel's own, and a
    length one is put in, which ``rebind`` compiles the kernel again for."""
    kept: dict[str, tuple[int | float, str, Any, Any]] = vars(builder).get("call_values", {})
    floats = tuple(float(kept[n][0]) for n in vars(builder).get("call_parameters", ()))
    lengths = {n: row[0] for n, row in kept.items() if row[2] is None}
    program = _as_called(lowered)
    role = program._role
    if role is not None:
        # Programs whose qudits are bound at each call are told apart by
        # the system's structure, which leaves out its definitions: these
        # run them.
        role.program_id = hashlib.blake2b(
            repr((role.program_id, target._definitions_key)).encode(), digest_size=16
        ).hexdigest()
        # The numbers the calls name are arguments of the module after the
        # kernel's own floats (a call on a static qudit names one): symbols
        # of the program as those are, before its slots.
        symbols = role.symbols
        held = {each[0] for each in symbols}
        named = [n for n in vars(builder).get("call_parameters", ()) if n not in held]
        if named:
            slots = tuple(each for each in symbols if each[1] == "slot")
            role.symbols = (
                *(each for each in symbols if each[1] != "slot"),
                *((n, "float", n, None) for n in named),
                *slots,
            )
    program._fixed = lengths
    program._reload = (
        Recompile(
            fn,
            trace_args,
            own,
            target,
            options,
            max_duration_cycles,
            {n: row[0] for n, row in kept.items() if row[3][0] != "argument"},
        )
        if lengths
        else None
    )
    program._defaults = floats
    program._own = len(own)
    if not own and floats and role is None:
        # No value of the kernel's own: a call of it is the program with the
        # numbers its calls name. One whose qudits are bound at each call
        # takes them when it is placed (``_bind_call``), with its carriers.
        return program._with_values(())
    return program


def _as_called(lowered: Any) -> Any:
    """*lowered* as the class of its program that holds the numbers its
    calls name, its other fields as they are."""
    from .._named_values import _copied
    from .._pickling import _KEPT

    cls = _called_class(type(lowered))
    program: Any = cls.__new__(cls)
    # Every field, the state a program kept for its lengths too (*lowered*
    # is not used again).
    for slot in (*_copied(type(lowered)), *_KEPT):
        try:
            setattr(program, slot, getattr(lowered, slot))
        except AttributeError:
            pass
    return program


# By class of program, its class that holds the numbers its calls name.
_CALLED: dict[type, Any] = {}


def _with_values(self: Any, values: Any) -> Any:
    # A call of the kernel gives its own values; the numbers the calls name
    # follow them.
    if len(values) == self._own:
        values = (*values, *self._defaults)
    base = next(c for c in type(self).__mro__[1:] if "_with_values" in c.__dict__)
    return base.__dict__["_with_values"](self, values)


def _bind_call(self: Any, values: Any, carriers: Any = (), target: Any = None) -> Any:
    # A call placed on its qudits gives the kernel's own values; the numbers
    # the calls name follow them, as in _with_values. Only a call of the
    # kernel places through here (_relocate): bind() takes every value.
    if len(values) == self._own:
        values = [*values, *self._defaults]
    base = next(c for c in type(self).__mro__[1:] if "_bind_call" in c.__dict__)
    return base.__dict__["_bind_call"](self, values, carriers, target)


def _called_name(base: type) -> str:
    return f"_Called_{base.__module__.replace('.', '_')}_{base.__qualname__}"


class _ClassOf:
    """Pickled in place of the class of programs of class *base* that hold
    the numbers their calls name (``program_reduce``): read back, it is that
    class, made in a new process the first time it is asked for. No module
    ``__getattr__`` finds the class by its name, which every ``from ...
    import`` of this module would call."""

    __slots__ = ("base",)

    def __init__(self, base: type) -> None:
        self.base = base

    def __reduce__(self) -> tuple[Any, ...]:
        return (_called_class, (self.base,))


def _called_class(base: Any) -> Any:
    """The class of programs of class *base* that hold the numbers their
    calls name: a class of this module, named after *base*, that pickles as
    a ``_ClassOf`` it."""
    cls = _CALLED.get(base)
    if cls is not None:
        return cls
    with _LOCK:
        cls = _CALLED.get(base)
        if cls is not None:
            return cls
        qualname = _called_name(base)
        namespace = {
            "__slots__": ("_fixed", "_reload", "_defaults", "_own"),
            "__module__": __name__,
            "__qualname__": qualname,
            "_with_values": _with_values,
            "_definition_calls": True,
            "_pickled_as": _ClassOf(base),
        }
        # A program whose qudits are bound at each call is placed by it.
        if hasattr(base, "_bind_call"):
            namespace["_bind_call"] = _bind_call
        cls = type(qualname, (base,), namespace)
        _CALLED[base] = cls
        globals()[qualname] = cls
    return cls


class Recompile:
    """What a ``rebind`` of a length a call names compiles the kernel again
    with (``_named_values.rebind`` calls ``again``). Pickled with the kernel
    by its module and name, which a new process imports."""

    __slots__ = ("fn", "trace_args", "own", "target", "options", "longest", "traced", "explicit")

    def __init__(
        self,
        fn: Any,
        trace_args: Any,
        own: tuple[str, ...],
        target: Any,
        options: Any,
        longest: int | None,
        traced: dict[str, int | float],
        explicit: dict[str, int | float] | None = None,
    ) -> None:
        self.fn = fn
        self.trace_args = list(trace_args)
        self.own = own
        self.target = target
        self.options = options
        self.longest = longest
        # The numbers the calls name as the kernel's trace gave them, and
        # those a rebind set itself, which a later trace keeps.
        self.traced = traced
        self.explicit = dict(explicit or {})

    def __reduce__(self) -> tuple[Any, ...]:
        from .._pickling import named

        fn: Any = self.fn
        module: str = fn.__module__
        qualname: str = fn.__qualname__
        try:
            found = named(module, qualname)
        except (ImportError, AttributeError):
            found = None
        if getattr(found, "__pulse_kernel_fn__", None) is not fn:
            # A kernel no import finds (one of __main__, or made in a
            # function): its program pickles, and a rebind of a length there
            # says to compile the kernel again.
            return (_unfound, (qualname,))
        return (
            _recompile,
            (
                module,
                qualname,
                self.trace_args,
                self.own,
                self.target,
                self.options,
                self.longest,
                self.traced,
                self.explicit,
            ),
        )

    @property
    def args(self) -> Any:
        """What ``rebind_definitions`` reads of a loaded program's record:
        a compiled kernel has none to swap."""
        raise refused_swap()

    def again(self, numbers: dict[str, int | float]) -> Any:
        """The program the kernel compiles to with *numbers* for the
        lengths its calls name, given every value of the program by name."""
        from ..compiler import build
        from ._durations import Cycles

        arguments = list(self.trace_args)
        code = self.fn.__code__
        # Its parameters as the kernel lists them: positional, then
        # keyword-only (``*qudits`` among them, _kernel.py).
        listed = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        for place, argument in enumerate(listed):
            # A float argument the kernel was compiled for, a length a call
            # takes: the new number.
            if argument in numbers and arguments[place].__class__ is Cycles:
                arguments[place] = Cycles(numbers[argument])
        # The numbers the calls name come from the new trace, as a fresh
        # compile gives them, except those a rebind set itself: an earlier
        # rebind's number stays set until a rebind gives that name another.
        explicit = {}
        for name, number in numbers.items():
            if name in self.explicit or (name in self.traced and number != self.traced[name]):
                explicit[name] = number
        token = _LENGTHS.set(explicit)
        try:
            lowered, builder = build(
                self.fn,
                arguments,
                self.own,
                self.target,
                self.options,
                max_duration_cycles=self.longest,
            )
        finally:
            _LENGTHS.reset(token)
        generic = lowered.generic
        names = generic.parameters
        own = set(self.own)
        traced = dict(zip(names[len(self.own) :], getattr(generic, "_defaults", ()), strict=False))
        given: list[float] = [
            numbers[n] if n in own else explicit.get(n, traced.get(n, numbers[n])) for n in names
        ]
        program = generic.bind(given) if names else generic
        again = getattr(generic, "_reload", None)
        if again is not None and again.__class__ is Recompile:
            again.explicit = explicit
        if builder.returned is not None:
            # What the kernel returns, described for the new program.
            from ._kernel import _return_spec

            _return_spec(builder, program, self.fn)
        return program


def _recompile(
    module: str,
    qualname: str,
    trace_args: Any,
    own: tuple[str, ...],
    target: Any,
    options: Any,
    longest: int | None,
    traced: dict[str, int | float],
    explicit: dict[str, int | float],
) -> Recompile:
    """A pickled ``Recompile``: the kernel *qualname* of *module* again."""
    from .._pickling import named

    found = named(module, qualname)
    fn = getattr(found, "__pulse_kernel_fn__", found)
    return Recompile(fn, trace_args, own, target, options, longest, traced, explicit)


class _Unfound:
    """The ``Recompile`` of a pickled program whose kernel no import finds."""

    __slots__ = ("qualname",)

    def __init__(self, qualname: str) -> None:
        self.qualname = qualname

    def __reduce__(self) -> tuple[Any, ...]:
        return (_unfound, (self.qualname,))

    def again(self, numbers: dict[str, int | float]) -> Any:
        from .._errors import UnsupportedError

        raise UnsupportedError(
            f"rebind(): a length a call names sets the program's schedule, and this program "
            f"was unpickled without its kernel {self.qualname}, which no import finds: "
            "compile the kernel again with the new number"
        )


def _unfound(qualname: str) -> _Unfound:
    return _Unfound(qualname)


def refused_swap() -> Exception:
    """``rebind_definitions`` of a compiled kernel that calls definitions."""
    from .._errors import UnsupportedError

    return UnsupportedError(
        "rebind_definitions() does not take a compiled kernel that calls definitions: "
        "its calls are written out when it is compiled; compile it for "
        "QuantumSystem.replace(mlir_definitions=...) with the new definitions"
    )
