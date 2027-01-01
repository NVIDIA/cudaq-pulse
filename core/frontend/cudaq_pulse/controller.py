# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A compiled kernel for a controller, and what a controller can play.

``ScheduledKernel.export_to_controller()`` (``export`` here) writes a scheduled kernel in
the form an out-of-tree controller backend lowers to its own instructions,
format ``FORMAT`` (``cudaq-pulse.controller/1``): the lines and the qudits
they belong to, and every drive, readout, wait, sync and classical call with
its exact start and end, its waveform (the shape and its parameters, and
optionally its samples), its tone's frequency and frame phase, the
measurement-conditioned branches it lies in, and the segments and calls of
``ScheduledKernel.export_to_emulator()``. The schedule is final: a backend places each
event at its ``start_cycles`` and does not schedule again.

Times count the controller's own clock cycles, at ``clock_ghz``. When the
controller's clock is not the program clock, the export also gives
``program_clock_ghz``, every time is converted to its cycles (exactly for
operations on its lines, which are on its grid, and rounded up for the
others) and every waveform's time parameters are scaled with them. With a
shared reference clock (``ControlSystem.reference_clock_ghz``) it also gives
``reference_clock_ghz``.

The number after the slash is the format's major version. Within one version,
new keys and new event kinds may be added, so a backend ignores keys it does
not know and refuses event kinds it does not know; a change that removes or
changes the meaning of a key gets a new version. ``export(version=2)`` gives
the structured format ``cudaq-pulse.controller/2``: loops whose iterations
repeat stay loops, each distinct waveform is listed once, and what follows
from the rest is left out; ``unroll`` turns it into format /1.

A ``Controller`` states what a controller can play. Given to ``compile()``
with the rest of its control system (``ControlSystem``), it makes
``compile()`` check every scheduled program against it and raise
``ControllerLimitError`` naming each violated limit, so that a program the
controller cannot play fails at compile time. ``check`` returns the
violations without raising.

What a controller computes, for the classical functions it runs itself,
its ``Processor`` states: the cycles each class of operation takes, how
many operations and bytes of state a function may hold, and how many calls
and bytes of requests and answers one shot may use. ``usage`` reports, for
every classical function of a program, what it holds on the processor that
runs it (its operations, read from its body, its state in bytes and its
compute time against its ``max_latency_ns``), each link's calls, slots and
bytes per shot, and the limits they exceed. ``Processor.usage`` does the
same for one function on its own: its cycles always, its time when the
processor has a clock. A processor runs a body with a fixed number of
scalars of state, loops of a trip count known when the program compiles,
no ``while``, recursion, allocation or exceptions.
"""

from __future__ import annotations

import copy
import math
import numbers
import operator
import os
import sys
import threading
import types
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, Protocol

from ._errors import (
    ExecutionError,
    InvalidTypeError,
    InvalidValueError,
    PulseError,
    UnsupportedError,
    _hide,
)
from .kernel.ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

try:
    # hashlib's own blake2b, without hashlib's import of OpenSSL (a millisecond).
    from _blake2 import blake2b as _blake2b
except ImportError:  # pragma: no cover - CPython builds without the _blake2 module
    from hashlib import blake2b as _blake2b

if TYPE_CHECKING:
    from fractions import Fraction

    import numpy as np
    import numpy.typing as npt

    from . import _clocks
    from ._classical_report import ClassicalCall
    from ._controller_cost import ControllerUsage as ControllerUsage
    from ._controller_cost import FunctionCost as FunctionCost
    from ._controller_cost import FunctionUsage as FunctionUsage
    from ._controller_cost import LimitExceeded as LimitExceeded
    from ._controller_cost import LinkUsage as LinkUsage
    from ._controller_cost import ProcessorUsage as ProcessorUsage
    from ._controller_cost import UsageReport as UsageReport
    from ._controller_cost import usage as usage
    from ._coupling_lines import CouplingLine as CouplingLine
    from ._device import QuantumSystem
    from ._move_lines import MoveLine as MoveLine
    from ._op_classes import ExpressionTerm as ExpressionTerm
    from ._op_classes import OpClass as OpClass
    from ._op_tables import OpCounts as OpCounts
    from ._op_tables import OpCycles as OpCycles
    from ._shot_time import Shot as Shot
    from ._system import Controller, ControlSystem, _Scanned
    from ._system import DriveLine as DriveLine
    from ._system import ReadoutLine as ReadoutLine
    from ._system import UpdateBus as UpdateBus
    from .compiler import ScheduledKernel

    # The real and the imaginary parts of a waveform's samples.
    _Samples = tuple[list[float], list[float]]

__all__ = [
    "FORMAT",
    "ControllerLimitError",
    "ControllerUsage",
    "CouplingLine",
    "DriveLine",
    "Event",
    "ExpressionTerm",
    "FunctionCost",
    "FunctionUsage",
    "LimitExceeded",
    "LinkUsage",
    "MoveLine",
    "OpClass",
    "OpCounts",
    "OpCycles",
    "ProcessorUsage",
    "ReadoutLine",
    "Shot",
    "UpdateBus",
    "UsageReport",
    "WaveformMemoryScope",
    "check",
    "evaluate_expression",
    "export",
    "sample_waveform",
    "shape_key",
    "shape_known",
    "usage",
    "unroll",
]

FORMAT = "cudaq-pulse.controller/1"
# The structured format, ``export_to_controller(version=2)``.
_STRUCTURED = "cudaq-pulse.controller/2"
# Every format this cudaq-pulse writes.
_FORMATS = (FORMAT, _STRUCTURED)
# The names format /2 gives a link's fields where they differ from the /1
# names; unroll() turns them back.
_LINK_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "fixed_ns": "send_ns",
        "bytes_per_ns": "bandwidth_bytes_per_ns",
        "feedback_ns": "answer_delay_ns",
    }
)


class Event(StrEnum):
    """The kind of an event of a format /2 program: what the controller
    does, named alike for every modality.

    ``PLAY`` plays a waveform on a line and ``READOUT`` plays one and
    acquires a measurement result; ``WAIT`` idles a line, ``SYNC`` aligns
    lines and ``LOOP`` repeats its body. ``CALL`` sends a request to a
    classical function over a link and ``ANSWER`` takes its answer. An event
    in a branch keeps its kind and lists its ``conditions``; a frame's
    phase and frequency are carried by the events that play on it, and
    ``FRAME_UPDATE`` is a phase or frequency change that no later event
    plays with on some path, at its place on the timeline. The export holds
    the plain strings, so ``Event.PLAY == "play"``.
    """

    PLAY = "play"
    READOUT = "readout"
    WAIT = "wait"
    SYNC = "sync"
    LOOP = "loop"
    CALL = "call"
    ANSWER = "answer"
    FRAME_UPDATE = "frame_update"


_EVENT_KINDS = frozenset(Event)
# The /2 kinds of /1 events whose /1 names differ.
_KINDS: Mapping[str, str] = MappingProxyType({"drive": "play", "submit": "call"})
_FLAT_KINDS: Mapping[str, str] = MappingProxyType({v: k for k, v in _KINDS.items()})


# The parameter names of each waveform op, in operand order.
_PARAMETERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "square": ("duration", "amplitude", "amplitude_imag"),
        "gaussian": ("duration", "amplitude", "sigma"),
        "gaussian_square": ("duration", "amplitude", "sigma", "risefall"),
        "drag": ("duration", "amplitude", "sigma", "beta"),
        "cosine": ("duration", "amplitude"),
        "tanh_ramp": ("duration", "amplitude", "sigma"),
        "custom": ("duration",),
        "scale": ("factor",),
    }
)
# The operands an overall amplitude multiplies, per waveform op.
_AMPLITUDES: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "square": (1, 2),
        "gaussian": (1,),
        "gaussian_square": (1,),
        "drag": (1,),
        "cosine": (1,),
        "tanh_ramp": (1,),
    }
)
# The names of those operands.
_AMPLITUDE_NAMES: Mapping[str, frozenset[str]] = MappingProxyType(
    {shape: frozenset(_PARAMETERS[shape][i] for i in at) for shape, at in _AMPLITUDES.items()}
)
_PLAYED = frozenset({"drive", "readout", "play"})
# The keys a format /2 waveform has beside its expression.
_IDS = ("id", "shape_id")


class ControllerLimitError(CompilationError):
    """A scheduled program exceeds a limit of the controller it is for.

    ``violations`` has every limit exceeded, as text: a tuple, or past
    10,000 of them in rolled loops a sequence that builds each one when
    read, with an exact ``len()``. ``exceeded`` has them as data, a tuple
    of dicts: one per limit, place and line (``where``, ``limit``,
    ``line``), with how many violations it has (``count``), the ``value``
    furthest past its ``bound`` in ``unit``, and the first ``cycle``; a
    rolled loop's entries stay as many whatever its rounds. For a control
    system with processors, ``usage`` is the program's ``UsageReport``:
    what each processor holds against its limits, and each limit exceeded
    with by how much (``usage.exceeded``); the message ends with its table.
    """

    def __init__(
        self,
        violations: Sequence[str],
        *,
        system: bool = False,
        usage: UsageReport | None = None,
    ) -> None:
        self.violations: Sequence[str] = tuple(violations) if _listed(violations) else violations
        self.usage = usage
        shown = "\n  ".join(self.violations[:10])
        more = len(self.violations) - 10
        tail = f"\n  ... and {more} more" if more > 0 else ""
        what = "does not fit the control system" if system else "exceeds the controller's limits"
        table = ""
        if usage is not None:
            from ._controller_cost import _format_usage

            table = "\n" + _format_usage(usage, exceeds=False)
        super().__init__(f"the program {what}:\n  {shown}{tail}{table}", code="controller_limit")

    @property
    def exceeded(self):  # type: () -> tuple[dict[str, Any], ...]
        """The limits exceeded as data (see the class): read from the texts
        of ``violations`` the first time it is asked for, and kept. Setting
        it keeps the entries set in its place."""
        entries = self.__dict__.get("_exceeded")
        if entries is None:
            from ._limits import exceeded

            entries = self._exceeded = exceeded(self.violations, self.usage)
        return entries

    @exceeded.setter
    def exceeded(self, entries):  # type: (tuple[dict[str, Any], ...]) -> None
        self._exceeded = entries


def _listed(violations: Sequence[str]) -> bool:
    """Whether *violations* are not the lazy ones of a summarized loop."""
    if isinstance(violations, (list, tuple)):
        return True
    from ._loops import Violations

    return not isinstance(violations, Violations)


def _limit_error(lowered: ScheduledKernel, violations: Sequence[str]) -> ControllerLimitError:
    """The error for the *violations* of *lowered*, with its usage report
    when its control system has processors and they were checked: always
    for one call, and at compile time without float or qudit parameters."""
    system = lowered.options.machine._system
    report = None
    if system is not None and system._placement:
        placed = lowered._role is not None and lowered._role.slots > 0
        if lowered._generic is not None or not (lowered.parameters or placed):
            from ._controller_cost import usage

            report = usage(lowered)
    # A control system without controllers has no controller to name: the
    # program does not fit the control system, as on one with several.
    whole = system is not None or lowered.options.machine.controller is None
    return ControllerLimitError(violations, system=whole, usage=report)


class WaveformMemoryScope(StrEnum):
    """Which lines one waveform memory of a controller serves
    (``Controller.waveform_memory``); the strings ``"per_line"`` and
    ``"shared"`` mean the same."""

    #: Each line has a memory of its own.
    PER_LINE = "per_line"
    #: One memory serves every line, and holds a waveform they share once.
    SHARED = "shared"


# ── Waveforms ────────────────────────────────────────────────────────────────


def _number(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def _tree(nodes: Sequence[tuple[str, Sequence[float], Sequence[int]]]) -> dict[str, Any] | None:
    """The waveform expression of an event as nested dictionaries."""
    if not nodes:
        return None

    def build(index: int) -> dict[str, Any]:
        name, numbers, children = nodes[index]
        shape, _, custom = name.partition(":")
        node: dict[str, Any] = {"shape": shape}
        if custom:
            node["name"] = custom
        names = _PARAMETERS.get(shape)
        if shape == "custom_samples":
            node["samples"] = [float(v) for v in numbers]
        elif names is not None and len(names) == len(numbers):
            node["params"] = {k: _number(v) for k, v in zip(names, numbers, strict=True)}
        elif numbers:
            node["values"] = [_number(v) for v in numbers]
        if children:
            node["of"] = [build(child) for child in children]
        return node

    return build(len(nodes) - 1)


def _amplitude(node: Mapping[str, Any] | None) -> complex | None:
    """The overall complex amplitude of a waveform, through scale and neg."""
    if node is None:
        return None
    shape = node["shape"]
    if shape == "scale":
        inner = _amplitude(node["of"][0])
        factor = node.get("params", {}).get("factor")
        return None if inner is None or factor is None else inner * factor
    if shape == "neg":
        inner = _amplitude(node["of"][0])
        return None if inner is None else -inner
    if shape == "custom_samples":
        return complex(max(node["samples"], key=abs)) if node.get("samples") else None
    if shape not in _AMPLITUDES:
        return None
    params = node.get("params")
    if params is None:
        return None
    real = params.get("amplitude")
    imag = params.get("amplitude_imag", 0.0)
    if real is None or imag is None:
        return None
    return complex(real, imag)


def _not_a_node(node: Any) -> InvalidTypeError | InvalidValueError:
    """The error for *node* where a waveform node goes: not a mapping, or a
    mapping without a ``"shape"``."""
    what = 'a waveform node of an exported program is a mapping with a "shape"'
    if isinstance(node, Mapping):
        return InvalidValueError(f"{what}, got {node!r}")
    return InvalidTypeError(f"{what}, got {type(node).__name__} {node!r}")


def shape_key(node: Mapping[str, Any] | None) -> tuple[Any, ...] | None:
    """A key equal for waveforms that differ only in overall amplitude.

    Scale and negation drop out, and so does the amplitude of a built-in
    shape, known or not; custom samples are normalized to their largest
    magnitude. ``None`` when a parameter other than the amplitude is not
    known while the program compiles.
    The operands of a sum keep every number, since their amplitudes are no
    overall factor; those of a product drop theirs.

    A node that is not a mapping with a ``"shape"``, or whose ``"of"``,
    ``"params"``, ``"samples"`` or ``"values"`` the key cannot read (a
    ``"scale"`` or ``"neg"`` without an operand, a ``"derivative"`` without
    exactly one, parameters that are not a mapping), raises
    ``InvalidValueError`` for a missing field and ``InvalidTypeError`` for
    one of the wrong type, naming the node.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.kernel
        def one_drive(qudit):
            drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

        qs = pulse.quantum_system("transmon_surface17")
        program = one_drive.lower(qs.qudits[0]).export_to_controller()
        node = next(e["waveform"] for e in program["events"] if e["kind"] == "drive")
        controller.shape_key(node)[0]  # 'gaussian'
    """
    if node is None:
        return None
    try:
        shape = node["shape"]
        if shape in ("scale", "neg"):
            return shape_key(node["of"][0])
        if shape == "derivative" and len(node["of"]) != 1:
            raise IndexError(shape)  # _malformed_fields says why
        if shape == "custom_samples":
            samples = node.get("samples", [])
            peak = max((abs(v) for v in samples), default=0.0) or 1.0
            return (shape, tuple(round(v / peak, 12) for v in samples))
        params = node.get("params")
        if params is None:
            key = shape_key if shape == "mul" else _exact_key
            children = tuple(key(child) for child in node.get("of", ()))
            if any(child is None for child in children):
                return None
            return (shape, tuple(node.get("values", ())), children)
        skip = _AMPLITUDE_NAMES.get(shape, frozenset())
        kept = tuple((k, v) for k, v in params.items() if k not in skip)
        if any(v is None or isinstance(v, dict) for _, v in kept):
            return None
        return (shape, node.get("name"), kept)
    except PulseError:
        raise
    except (TypeError, LookupError, AttributeError):
        error = _first_not_a_node(node)
        if error is None:
            raise
        raise error from None


def _exact_key(node: Mapping[str, Any] | None) -> tuple[Any, ...] | None:
    """A key equal only for equal waveforms: every number is kept. ``None``
    when one is not known while the program compiles."""
    if node is None:
        return None
    try:
        shape = node["shape"]
    except (TypeError, LookupError, AttributeError):
        raise _not_a_node(node) from None
    params = node.get("params", {})
    numbers = (*params.values(), *node.get("values", ()), *node.get("samples", ()))
    children = tuple(_exact_key(child) for child in node.get("of", ()))
    if None in children or any(v is None or isinstance(v, dict) for v in numbers):
        return None
    return (shape, node.get("name"), tuple(params), numbers, children)


def shape_known(node: Mapping[str, Any] | None) -> bool:
    """Whether ``shape_key(node)`` is not ``None``, without building the key.

    A backend that refuses a waveform known only at run time asks this of
    each drive and readout of a format /1 program before it emits anything::

        refused = [
            f"event {event['index']} has a waveform known only at run time"
            for event in program["events"]
            if event["kind"] in ("drive", "readout") and not shape_known(event["waveform"])
        ]

    The answer, and the error for a waveform that is not well formed, are
    those of ``shape_key``; a list of samples that are all floats is not
    read one by one.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.kernel
        def one_drive(qudit):
            drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

        qs = pulse.quantum_system("transmon_surface17")
        program = one_drive.lower(qs.qudits[0]).export_to_controller()
        node = next(e["waveform"] for e in program["events"] if e["kind"] == "drive")
        controller.shape_known(node)  # True
    """
    if node is None:
        return False
    try:
        shape = node["shape"]
        if shape in ("scale", "neg"):
            return shape_known(node["of"][0])
        if shape == "derivative" and len(node["of"]) != 1:
            raise IndexError(shape)  # _malformed_fields says why
        if shape == "custom_samples":
            samples = node.get("samples", [])
            peak = max(map(abs, samples), default=0.0) or 1.0
            # Floats alone have a quotient by their largest magnitude and a
            # rounding each: nothing a key would stop at.
            if samples.__class__ is list and (not samples or {*map(type, samples)} <= {float}):
                return True
            for v in samples:
                round(v / peak, 12)
            return True
        params = node.get("params")
        if params is None:
            known = True
            test = shape_known if shape == "mul" else _exact_key
            for child in node.get("of", ()):
                if not test(child):
                    known = False
            if known:
                tuple(node.get("values", ()))
            return known
        skip = _AMPLITUDE_NAMES.get(shape, frozenset())
        known = True
        for k, v in params.items():
            if k not in skip and known and (v is None or isinstance(v, dict)):
                known = False
        if known:
            node.get("name")
        return known
    except PulseError:
        raise
    except (TypeError, LookupError, AttributeError):
        error = _first_not_a_node(node)
        if error is None:
            raise
        raise error from None


# The terms of the expressions of run-time values; see evaluate_expression.
_ARITHMETIC = frozenset({"add", "sub", "mul", "div", "neg", "max", "min"})
_COMPARISONS: Mapping[str, Any] = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
}
_INTEGER = frozenset({"floor_div", "rem"})
_CONVERSIONS = frozenset({"to_float", "to_int", "controller_cycles"})
# Every op an exported expression of a run-time value may have (ExpressionTerm).
_EXPRESSION_TERMS = frozenset({*_ARITHMETIC, *_COMPARISONS, *_INTEGER, *_CONVERSIONS, "select"})
_TYPES = {"int": int, "float": float, "bool": bool}
# How many operands each term takes.
_OPERANDS: Mapping[str, int] = {
    **dict.fromkeys(_EXPRESSION_TERMS, 2),
    **dict.fromkeys(_CONVERSIONS, 1),
    "neg": 1,
    "select": 3,
}
_INT_MIN = -(1 << 63)


def evaluate_expression(
    expression: Any,
    readouts: Mapping[int, int] | None = None,
    answers: Mapping[int, Sequence[float | int | bool]] | None = None,
) -> float | int | bool:
    """The value an exported run-time *expression* takes, as a controller
    must compute it (see the controller backends guide for each term).

    *readouts* gives the level each readout event the expression reads
    observed, and *answers* the results of each answer event, both by the
    event index the expression names. A frame change's value may be a
    number, which is its value. A term that several terms use is in the
    expression's ``terms`` and ``{"term": n}`` where it is used; it is
    computed once. An expression may be any number of terms deep. Raises
    ``ExecutionError`` where the controller must fail the run (a division
    by zero, say), ``InvalidValueError`` for an input not given or a term
    or leaf not of ``ExpressionTerm``'s form (a term with the wrong number of
    operands, say), and ``InvalidTypeError`` for a value that is neither an
    expression nor a number.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.classical(max_latency_ns=200)
        def idle_steps(bits: pulse.Bits) -> int:
            return 3 + 2 * bits[0]

        @pulse.kernel
        def wait_for_answer(q):
            d = get_drive_line(q)
            m = readout(get_readout_line(q), square(400 * pulse.ns, 0.05))
            n = idle_steps.submit([m]).result()
            wait(d, n * 4)
            drive(d, gaussian(32 * pulse.ns, 0.1, 8 * pulse.ns))

        qs = pulse.quantum_system("transmon_surface17")
        events = wait_for_answer.lower(qs.qudits[0]).export_to_controller()["events"]
        answer = next(e["index"] for e in events if e["kind"] == "answer")
        length = next(e["length"] for e in events if "length" in e)
        for steps in (3, 5):
            print(controller.evaluate_expression(length, answers={answer: [steps]}))

    prints::

        12
        20
    """
    value: float | int | bool = _evaluate(expression, readouts or {}, answers or {})
    return value


def _evaluate(
    expression: Any,
    readouts: Mapping[int, int],
    answers: Mapping[int, Sequence[float | int | bool]],
) -> Any:
    if not _is_term(expression):
        return _leaf(expression, readouts, answers)
    terms = expression.get("terms", ())
    known: dict[int, Any] = {}
    # The terms being computed, innermost last: each with its type, the
    # values of its operands so far, its place in ``terms`` if it is one of
    # them, and how many of ``terms`` it may use. Operands are computed in
    # order, as nested calls would.
    computing: list[tuple[Mapping[str, Any], Any, list[Any], int | None, int]] = [
        (expression, _kind(expression), [], None, len(terms))
    ]
    while True:
        node, kind, values, place, earlier = computing[-1]
        of = node["of"]
        if len(values) < len(of):
            operand = of[len(values)]
            if isinstance(operand, Mapping) and "term" in operand:
                n = operand["term"]
                if type(n) is not int or not 0 <= n < earlier:
                    raise InvalidValueError(
                        f"{operand!r} is not an earlier term of the expression's terms"
                    )
                if n in known:
                    values.append(known[n])
                else:
                    computing.append((terms[n], _kind(terms[n], inner=True), [], n, n))
            elif _is_term(operand):
                computing.append((operand, _kind(operand, inner=True), [], None, earlier))
            else:
                values.append(_leaf(operand, readouts, answers))
            continue
        value = _computed(node, kind, values)
        computing.pop()
        if not computing:
            return value
        if place is not None:
            known[place] = value
        computing[-1][2].append(value)


def _with_leaves(expression: Any, leaf: Callable[[Any], Any]) -> Any:
    """A copy of *expression*, and of its ``terms``, with ``leaf(x)`` for
    each ``x`` that is not computed from operands, however deep it is."""
    if not isinstance(expression, dict) or "of" not in expression:
        return leaf(expression)

    def copied(top: dict[str, Any]) -> dict[str, Any]:
        copying: list[tuple[dict[str, Any], list[Any]]] = [(top, [])]
        while True:
            node, of = copying[-1]
            if len(of) < len(node["of"]):
                operand = node["of"][len(of)]
                if isinstance(operand, dict) and "of" in operand:
                    copying.append((operand, []))
                else:
                    of.append(leaf(operand))
                continue
            copying.pop()
            copy = {**node, "of": of}
            if not copying:
                return copy
            copying[-1][1].append(copy)

    root = copied(expression)
    if "terms" in root:
        root["terms"] = [copied(term) for term in root["terms"]]
    return root


def _is_term(expression: Any) -> bool:
    """Whether *expression* is computed from operands: not a number, a
    constant, a readout's level, an answer's result or a use of a term."""
    return isinstance(expression, Mapping) and not (
        "const" in expression
        or "readout" in expression
        or "answer" in expression
        or "term" in expression
    )


def _kind(expression: Mapping[str, Any], inner: bool = False) -> Any:
    if inner and "terms" in expression:
        raise InvalidValueError("only a whole expression has terms, not a term of it")
    op = expression.get("op")
    if op not in _EXPRESSION_TERMS:
        if "op" not in expression:
            raise InvalidValueError(
                f'term {expression!r} has no "op"; the ops are those of ExpressionTerm'
            )
        raise InvalidValueError(f"{op!r} is not a term of the expression vocabulary")
    name = expression.get("type")
    kind = _TYPES.get(name) if type(name) is str else None
    if kind is None:
        what = 'no "type"' if "type" not in expression else f"type {name!r}"
        raise InvalidValueError(f"term {expression!r} has {what}; the types are int, float, bool")
    of = expression.get("of")
    if not isinstance(of, (list, tuple)):
        what = 'no "of"' if "of" not in expression else f'"of" {of!r}, not a list of operands'
        raise InvalidValueError(f"term {expression!r} has {what}")
    if len(of) != _OPERANDS[op]:
        raise InvalidValueError(
            f"term {expression!r}: {op} takes {_OPERANDS[op]} operands, got {len(of)}"
        )
    return kind


def _leaf(
    expression: Any,
    readouts: Mapping[int, int],
    answers: Mapping[int, Sequence[float | int | bool]],
) -> Any:
    if not isinstance(expression, Mapping):
        if isinstance(expression, (int, float)):
            return expression
        raise InvalidTypeError(f"not an expression: {expression!r}")
    if "const" in expression:
        return expression["const"]
    if "readout" in expression:
        index = expression["readout"]
        if type(index) is not int:
            raise InvalidValueError(f"{expression!r}: a readout event index is an int")
        if index not in readouts:
            raise InvalidValueError(f"no level given for readout event {index}")
        return int(readouts[index])
    if "answer" in expression:
        if "result" not in expression:
            raise InvalidValueError(
                f'{expression!r} has no "result"; an answer leaf is '
                '{"answer": event, "result": index}'
            )
        index, result = expression["answer"], expression["result"]
        if type(index) is not int or type(result) is not int:
            raise InvalidValueError(
                f"{expression!r}: an answer leaf's event and result indices are ints"
            )
        if index not in answers or not 0 <= result < len(answers[index]):
            raise InvalidValueError(f"no result {result} given for answer event {index}")
        return answers[index][result]
    raise InvalidValueError(f"{expression!r} is a term of no expression's terms")


def _computed(expression: Mapping[str, Any], kind: Any, values: list[Any]) -> Any:
    """What term *expression* of type *kind* computes of its operands'
    *values*."""
    op = expression["op"]
    if op == "select":
        condition, then, other = values
        return kind(then if condition else other)
    if op == "to_float":
        return float(int(values[0]))
    if op == "to_int":
        x = float(values[0])
        if not math.isfinite(x) or not _INT_MIN <= math.trunc(x) < -_INT_MIN:
            raise _failed(f"to_int of {x!r}, which no 64-bit integer holds")
        return math.trunc(x)
    if op == "controller_cycles":
        cycles = int(values[0])
        if cycles % expression["timestep"]:
            raise _failed(
                f"{cycles} program cycles, not a whole number of the line's timesteps of "
                f"{expression['timestep']}"
            )
        return cycles * expression["num"] // expression["den"]
    values = [kind(v) for v in values]
    if op in _COMPARISONS:
        return _COMPARISONS[op](*values)
    if op == "neg":
        return _integer(-values[0]) if kind is int else -values[0]
    a, b = values
    if op == "max":
        return a if a > b else b
    if op == "min":
        return a if a < b else b
    if kind is float:
        if op == "div":
            if b == 0.0:
                if a != a or a == 0.0:
                    return math.nan
                return math.copysign(math.inf, a) * math.copysign(1.0, b)
            return a / b
        return a + b if op == "add" else a - b if op == "sub" else a * b
    if op in ("add", "sub", "mul"):
        return _integer(a + b if op == "add" else a - b if op == "sub" else a * b)
    if b == 0 or (a == _INT_MIN and b == -1):
        raise _failed(f"{op} of {a} by {b}")
    quotient = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
    if op == "div":
        return quotient
    if op == "floor_div":
        return a // b
    return a - b * quotient


def _integer(value: int) -> int:
    """*value* in 64-bit two's complement, as integer arithmetic wraps."""
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= 1 << 63 else value


def _failed(what: str) -> ExecutionError:
    return ExecutionError(f"the controller fails the run: {what}")


# sample_waveform's rates as fractions, by the float of the rate.
_RATE_FRACTIONS: dict[float, Any] = {}


def sample_waveform(
    node: Mapping[str, Any],
    duration_cycles: int,
    samples_per_cycle: float = 1,
    *,
    at: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """The complex envelope of a waveform, ``samples_per_cycle`` per cycle.

    Sample ``k`` is the envelope at ``(k + at) / samples_per_cycle`` cycles
    from the start, with the definitions of the waveform ops (times in
    cycles), the same the simulator plays. ``at`` is where in its period a
    controller takes each sample, as a fraction of the period, from 0
    (inclusive) to 1: 0, the default, takes it at the period's start; 0.5
    at its middle, where the held sample best matches the envelope. A
    backend passes what its hardware does. ``samples_per_cycle`` may be fractional, but
    the waveform must then last a whole number of samples. Raises
    ``InvalidValueError`` when it does not, or for a waveform the export
    cannot evaluate: a ``pulse.custom`` op of hand-written IR, whose samples
    the runtime computes, or one whose parameters are not numbers.

    Example::

        from cudaq_pulse.controller import sample_waveform

        @pulse.kernel
        def one_drive(qudit):
            drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

        system = pulse.quantum_system("transmon_surface17")
        lowered = pulse.compile(one_drive, quantum_system=system).lower(system.qudits[0])
        events = lowered.export_to_controller()["events"]
        event = next(event for event in events if event["kind"] == "drive")
        samples = sample_waveform(event["waveform"], event["duration_cycles"])
        len(samples)                # 40, one per cycle
    """
    from fractions import Fraction
    from numbers import Real

    import numpy as np

    if isinstance(duration_cycles, bool) or not isinstance(duration_cycles, Real):
        raise InvalidTypeError(
            "duration_cycles must be a real number, "
            f"got {type(duration_cycles).__name__} {duration_cycles!r}"
        )
    if isinstance(duration_cycles, int):
        cycles = duration_cycles
        if cycles <= 0:
            raise InvalidValueError(
                f"duration_cycles must be a positive whole number, got {duration_cycles!r}"
            )
    else:
        duration = float(duration_cycles)
        if not (0 < duration < math.inf and duration.is_integer()):
            raise InvalidValueError(
                f"duration_cycles must be a positive whole number, got {duration_cycles!r}"
            )
        cycles = int(duration)
    rate = float(samples_per_cycle)
    if not 0 < rate < math.inf:
        raise InvalidValueError(
            f"samples_per_cycle must be a positive finite number, got {samples_per_cycle!r}"
        )
    if isinstance(at, bool) or not isinstance(at, Real):
        raise InvalidTypeError(f"at must be a real number, got {type(at).__name__} {at!r}")
    offset = float(at)
    if not 0.0 <= offset < 1.0:
        raise InvalidValueError(f"at must be at least 0 and less than 1, got {at!r}")
    # The rate as the decimal it is written as, or as the ratio it is the
    # float of, so that rates such as 2.4 samples per cycle and 2.4 / 1.8 (a
    # sample rate over a clock) divide exactly; made once for each rate.
    fraction = _RATE_FRACTIONS.get(rate)
    if fraction is None:
        from ._clocks import _MAX_DENOMINATOR

        if len(_RATE_FRACTIONS) >= 64:
            _RATE_FRACTIONS.clear()
        fraction = Fraction(rate).limit_denominator(_MAX_DENOMINATOR)
        if abs(float(fraction) - rate) > rate * 2.0**-50:
            fraction = Fraction(repr(rate))
        _RATE_FRACTIONS[rate] = fraction
    try:
        return _sample(node, cycles, fraction, np.empty, offset)
    except (TypeError, LookupError, AttributeError):
        error = _first_not_a_node(node)
        if error is None:
            raise
        raise error from None


def _first_not_a_node(node: Any) -> InvalidTypeError | InvalidValueError | None:
    """The error for the first node of the tree *node* that is not a
    waveform node, or whose fields are not well formed, if one is."""
    if not isinstance(node, Mapping) or "shape" not in node:
        return _not_a_node(node)
    error = _malformed_fields(node)
    if error is not None:
        return error
    of = node.get("of", ())
    for child in of if isinstance(of, (list, tuple)) else ():
        error = _first_not_a_node(child)
        if error is not None:
            return error
    return None


def _malformed_fields(node: Mapping[str, Any]) -> InvalidTypeError | InvalidValueError | None:
    """The error for a waveform node whose ``"of"``, ``"params"``,
    ``"samples"`` or ``"values"`` cannot be read, if one cannot: a missing
    or empty operand of ``"scale"``, ``"neg"`` and ``"derivative"``, or more
    than one of ``"derivative"``, is ``InvalidValueError``, a field of the
    wrong type ``InvalidTypeError``."""
    shape = node["shape"]
    where = f'a waveform node of shape "{shape}"'
    for field, what in (("of", "operands"), ("samples", "samples"), ("values", "values")):
        if field in node and not isinstance(node[field], Iterable):
            value = node[field]
            return InvalidTypeError(
                f'{where} has its {what} as a list under "{field}", '
                f"got {type(value).__name__} {value!r}"
            )
    if shape in ("scale", "neg", "derivative") and not node.get("of"):
        return InvalidValueError(f'{where} has one operand under "of", got {dict(node)!r}')
    if shape == "derivative" and len(list(node["of"])) != 1:
        return InvalidValueError(f'{where} has one operand under "of", got {dict(node)!r}')
    params = node.get("params")
    if params is not None and not isinstance(params, Mapping):
        return InvalidTypeError(
            f'{where} has its parameters as a mapping under "params", '
            f"got {type(params).__name__} {params!r}"
        )
    return None


# The kinds of the simulator's waveform callbacks (WaveformCallback.h) that
# take an envelope's parameters; custom samples are kind 7.
_ENVELOPE_KINDS = {"gaussian": 2, "drag": 3, "cosine": 4, "tanh_ramp": 5, "gaussian_square": 6}
# The flag of a callback kind that makes it the envelope's time derivative
# (kDerivativeFlag), and the shapes that have one (pulse.derivative).
_DERIVATIVE_FLAG = 0x400
_DIFFERENTIABLE = frozenset({"gaussian", "cosine", "tanh_ramp", "gaussian_square"})


def _derivative(
    node: Mapping[str, Any], evaluate: Any, count: int, rate: Any, at: float
) -> tuple[list[float], list[float]]:
    """The samples of *node*'s time derivative, per cycle (``_sample``'s
    *count* at *rate*, each *at* into its period): exact for the shapes
    pulse.derivative takes. *evaluate* samples a node itself."""
    from cudaq_pulse._native._cudaq_pulse_native import sample_envelope

    shape = node["shape"]
    of = node.get("of", ())
    params = node.get("params", {})
    if shape in ("add", "sub"):
        (are, aim), (bre, bim) = (
            _derivative(of[0], evaluate, count, rate, at),
            _derivative(of[1], evaluate, count, rate, at),
        )
        sign = 1.0 if shape == "add" else -1.0
        return [x + sign * y for x, y in zip(are, bre, strict=True)], [
            x + sign * y for x, y in zip(aim, bim, strict=True)
        ]
    if shape == "neg":
        re, im = _derivative(of[0], evaluate, count, rate, at)
        return [-x for x in re], [-y for y in im]
    if shape == "scale" and isinstance(params["factor"], (int, float)):
        (re, im), factor = _derivative(of[0], evaluate, count, rate, at), params["factor"]
        return [x * factor for x in re], [y * factor for y in im]
    if shape == "mul" and any(child["shape"] == "square" for child in of):
        # A complex factor, exported as the product with a square.
        constant = 0 if of[0]["shape"] == "square" else 1
        (are, aim), (bre, bim) = (
            evaluate(of[constant]),
            _derivative(of[1 - constant], evaluate, count, rate, at),
        )
        return (
            [ar * br - ai * bi for ar, ai, br, bi in zip(are, aim, bre, bim, strict=True)],
            [ar * bi + ai * br for ar, ai, br, bi in zip(are, aim, bre, bim, strict=True)],
        )
    if shape == "square":
        return [0.0] * count, [0.0] * count
    if shape not in _DIFFERENTIABLE or any(
        not isinstance(v, (int, float)) for v in params.values()
    ):
        raise InvalidValueError(f"cannot sample the derivative of a {shape!r} waveform")
    get = params.get
    shaped = (get("sigma", 0.0), get("beta", 0.0), get("risefall", 0.0))
    envelope = (0.0, get("duration"), get("amplitude"), 0.0, *shaped, 0.0, 0.0, 0.0)
    kind = _ENVELOPE_KINDS[shape] | _DERIVATIVE_FLAG
    real, imag = sample_envelope(kind, envelope, count, rate, at)
    return real, imag


def _sample(
    node: Mapping[str, Any], duration_cycles: int, ratio: Any, new: Any = None, at: float = 0.0
) -> Any:
    """``sample_waveform``'s samples at *ratio* samples per cycle (a whole
    number or a ``Fraction``), each *at* that fraction of its period, as the
    lists of floats the export writes: the simulator's own envelopes,
    sampled natively, without NumPy. With *new*, ``numpy.empty``, they are
    the complex array ``sample_waveform`` returns instead."""
    # Absolute, so that the import costs no relative name's resolution.
    from cudaq_pulse._native._cudaq_pulse_native import sample_envelope

    per, over = ratio.numerator, ratio.denominator
    total = int(duration_cycles) * per
    if total % over:
        raise InvalidValueError(
            f"{duration_cycles} cycles at {per / over:g} samples per cycle is "
            f"{total / over:g} samples, not a whole number"
        )
    count = total // over
    rate = per if over == 1 else per / over

    # Each sample *at* that fraction of its period: bound once, so that a
    # call samples as it did before there was a choice.
    sample = (
        sample_envelope
        if not at
        else lambda kind, params, n, r: sample_envelope(kind, params, n, r, at)
    )

    def evaluate(node: Mapping[str, Any]) -> _Samples:
        shape = node["shape"]
        children = [evaluate(child) for child in node.get("of", ())]
        params = node.get("params", {})
        if shape == "scale" and isinstance(params["factor"], (int, float)):
            (re, im), factor = children[0], params["factor"]
            return [x * factor for x in re], [y * factor for y in im]
        if shape == "neg":
            re, im = children[0]
            return [-x for x in re], [-y for y in im]
        if shape in ("add", "sub"):
            (are, aim), (bre, bim) = children
            sign = 1.0 if shape == "add" else -1.0
            return [x + sign * y for x, y in zip(are, bre, strict=True)], [
                x + sign * y for x, y in zip(aim, bim, strict=True)
            ]
        if shape == "mul":
            (are, aim), (bre, bim) = children
            return (
                [ar * br - ai * bi for ar, ai, br, bi in zip(are, aim, bre, bim, strict=True)],
                [ar * bi + ai * br for ar, ai, br, bi in zip(are, aim, bre, bim, strict=True)],
            )
        # The callback's parameters: start, duration, amplitude (real and
        # imaginary), sigma, beta, risefall, then the phase, quadrature and
        # rotation an envelope leaves at 0, then any samples.
        if shape == "custom_samples":
            held = (0.0, max(duration_cycles, 1), *[0.0] * 8, *node["samples"])
            return sample(7, held, count, rate)
        if shape not in _AMPLITUDES or any(
            not isinstance(v, (int, float)) for v in params.values()
        ):
            if shape == "derivative":
                of = node["of"]
                if len(of) != 1:
                    raise IndexError(shape)  # _malformed_fields says why
                return _derivative(of[0], evaluate, count, rate, at)
            raise InvalidValueError(
                f"cannot sample a {shape!r} waveform without numeric parameters"
            )
        if shape == "square":
            return [float(params["amplitude"])] * count, [float(params["amplitude_imag"])] * count
        get = params.get
        shaped = (get("sigma", 0.0), get("beta", 0.0), get("risefall", 0.0))
        envelope = (0.0, get("duration"), get("amplitude"), 0.0, *shaped, 0.0, 0.0, 0.0)
        return sample(_ENVELOPE_KINDS[shape], envelope, count, rate)

    if new is None:
        return evaluate(node)
    # The parts of the samples: a number each for a square, else a list each.
    real: Any
    imag: Any
    if (
        node.__class__ is dict
        and node["shape"] == "square"
        and node["shape"].__class__ is str
        and -1 < count < 1 << 24
    ):
        # ``evaluate`` of a square, written out: its two numbers fill the
        # array, without a list of floats for each part. (A longer square
        # is listed as before, and so fails as before where it must.)
        for child in node.get("of", ()):
            evaluate(child)
        params = node.get("params", {})
        if any(not isinstance(v, (int, float)) for v in params.values()):
            raise InvalidValueError("cannot sample a 'square' waveform without numeric parameters")
        real, imag = float(params["amplitude"]), float(params["amplitude_imag"])
        samples = new(count, complex)
    else:
        real, imag = evaluate(node)
        samples = new(len(real), complex)
    samples.real = real
    samples.imag = imag
    return samples


# ── Export ───────────────────────────────────────────────────────────────────


class _Waveforms:
    """The distinct waveforms of a format /2 program, in first use order."""

    def __init__(self) -> None:
        self.table: list[dict[str, Any] | None] = []
        self._index: dict[str, int] = {}

    def __call__(
        self, nodes: Sequence[tuple[str, Sequence[float], Sequence[int]]]
    ) -> tuple[int, None]:
        tree = _tree(nodes)
        key = repr(tree)
        index = self._index.get(key)
        if index is None:
            index = self._index[key] = len(self.table)
            self.table.append(tree)
        return index, None

    def inline(self, events: Sequence[dict[str, Any]]) -> None:
        """Give each event of *events* with ``runtime`` a waveform with
        those operands in place, keeping only the waveforms events play."""
        table: list[dict[str, Any] | None] = []
        index: dict[str, int] = {}
        for event in _played(events):
            tree = self.table[event["waveform"]]
            runtime = event.pop("runtime", None)
            if runtime is not None and tree is not None:
                tree = _with_expressions(tree, runtime)
            key = repr(tree)
            if key not in index:
                index[key] = len(table)
                table.append(tree)
            event["waveform"] = index[key]
        self.table, self._index = table, index

    def identified(self) -> list[dict[str, Any] | None]:
        """The table, each waveform with its ``id`` and ``shape_id``."""
        out: list[dict[str, Any] | None] = []
        for key, tree in zip(self._index, self.table, strict=True):
            if tree is None:
                out.append(None)
                continue
            entry = {"id": _digest(key), **tree}
            shape = shape_key(tree)
            if shape is not None:
                entry["shape_id"] = _digest(repr(shape))
            out.append(entry)
        return out


def _digest(text: str) -> str:
    """A content id: 16 hex digits of a hash of *text*."""
    return _blake2b(text.encode(), digest_size=8).hexdigest()


def _infinite_waveform(refused: ValueError) -> None:
    """Raise *refused*, the native walk's refusal of a waveform whose number
    a value makes infinite (``w / x`` with *x* bound to 0), as the
    ``InvalidValueError`` it is; return for any other."""
    if str(refused).startswith("a waveform's "):
        raise InvalidValueError(str(refused)) from None


def _walk(
    lowered: ScheduledKernel,
    values: bool = True,
    own: _clocks.ControllerClock | None = None,
    waveforms: bool = True,
    slots: list[int] | None = None,
    summary: tuple[list[tuple[int, ...]], list[tuple[int, int, int]] | None] | None = None,
    segments: list[Any] | None = None,
    phases: list[Any] | None = None,
    split: list[int] | None = None,
) -> tuple[
    list[Any],
    list[dict[str, Any]],
    dict[str, Any],
    Sequence[tuple[int, int, int]],
    list[str],
]:
    """The lines, events, and frames of *lowered* (``_with_frames``), at
    the values of its call; without *values*, a module with float parameters
    has ``None`` where they reach, and ``{"unknown": ...}`` for a value it
    computes at run time that the export has no term for.

    The lines are the dictionaries of format /1. With *summary*, (repeats,
    periods), for a check, the events are those the check walk gives: in a
    module that computes nothing at run time, a long rolled loop whose
    iterations repeat has its events once, and the list *repeats* gets its
    copies (``_loops``); with a list *periods* too, a loop whose lines move
    by different periods as well, and *periods* gets their (repeat, line,
    period). With *own* too, only loops whose periods are whole timesteps of
    its grid, their periods in its cycles.

    With *own*, the events' times are in that controller's cycles (their
    waveforms' too, with *waveforms*), what they compute at run time too
    (``_clocks.own_run_time``), and the line events off its grid are
    returned as (index, start, duration) in program cycles, with the
    violations of what they compute at run time. *slots* gets the
    runtime-qudit slot of each line (-1 for none). With *summary* and no
    *own*, a list *phases* gets each drive's phase in exact turns
    (``_line_limits._Phases``). With a list *split* and no *summary*, the
    walk of an export: a loop whose lines fall into groups that repeat at
    different periods lists each group's rounds in turn, and *split* gets
    how many it walked so (a check walks every loop whole)."""
    if values:
        if lowered.parameters:
            raise InvalidValueError(
                "the module has float parameters "
                f"({', '.join(lowered.parameters)}); give their values first, as in "
                "program.bind([0.5]), or lower the kernel with them"
            )
        if lowered._role is not None and lowered._unbound():
            raise InvalidValueError("the module has runtime qudits; lower it with handles first")
    # Waveforms and frames depend on the call's values, which only the
    # concrete module holds.
    module = lowered._concrete()
    off_grid: Sequence[tuple[int, int, int]] = ()
    problems: list[str] = []
    try:
        if summary is not None:
            repeats, periods = summary
            with lowered._lock:
                if own is None:
                    lines, events = module.controller_events(
                        _PARAMETERS, _AMPLITUDES, slots, repeats, periods, segments, phases
                    )
                else:
                    ratio = own.ratio
                    lines, events, off_grid, ends = module.controller_events_on(
                        _PARAMETERS,
                        _AMPLITUDES,
                        ratio.numerator,
                        ratio.denominator,
                        own.grid,
                        slots,
                        repeats,
                        periods,
                    )
                    for index, end in ends:
                        events[index]["end_cycles"] = end
            frames: dict[str, Any] = {}
        else:
            # A check (without *values*) needs no value the export cannot name.
            if split is not None:
                # The walk of an export splits loops (keeping the lines that
                # share hardware together); a check's walks every loop whole.
                # The ties are found before the lock is taken, which finding
                # them takes; kept from the last export of this module.
                kept = _kept_ties(lowered)
                tied = kept[1] if kept is not None and kept[0] is module else _tied(lowered)
                with lowered._lock:
                    if own is None:
                        # Positional: the export's walk passes every argument.
                        lines, events, frames = module.controller_program_split(
                            _PARAMETERS,
                            _AMPLITUDES,
                            lowered.classical != (),
                            False,
                            None,
                            None,
                            slots,
                            values,
                            split,
                            tied,
                        )
                    else:
                        ratio = own.ratio
                        lines, events, frames, off_grid = module.controller_program_split(
                            _PARAMETERS,
                            _AMPLITUDES,
                            lowered.classical != (),
                            own=(ratio.numerator, ratio.denominator, own.grid),
                            slots=slots,
                            exportable=values,
                            split=split,
                            tied=tied,
                        )
            else:
                with lowered._lock:
                    if own is None:
                        lines, events, frames = module.controller_program(
                            _PARAMETERS,
                            _AMPLITUDES,
                            lowered.classical != (),
                            slots=slots,
                            exportable=values,
                        )
                    else:
                        ratio = own.ratio
                        lines, events, frames, off_grid = module.controller_program(
                            _PARAMETERS,
                            _AMPLITUDES,
                            lowered.classical != (),
                            own=(ratio.numerator, ratio.denominator, own.grid),
                            slots=slots,
                            exportable=values,
                        )
    except ValueError as refused:
        _infinite_waveform(refused)
        raise
    if own is not None:
        _clocks = _CLOCKS or _load_clocks()

        if ratio != 1:
            # The events of one op share its waveform's parameters.
            factor = float(ratio)
            scaled: set[int] | None = set() if waveforms else None
            if scaled is not None:
                for event in _played(events):
                    tree = event["waveform"]
                    if tree is not None:
                        _clocks._scale(tree, factor, scaled)
            # A probe's pulse and its windows (_detail, _lease) too, in a
            # program that has probes.
            for event in events if lowered._module.holds_probes() else ():
                if event["kind"] == "probe":
                    tree = event["waveform"]
                    if tree is not None and scaled is not None:
                        _clocks._scale(tree, factor, scaled)
                    _clocks.own_windows(event, ratio.numerator, ratio.denominator, scaled)
        if _computes_at_run_time(lowered):
            _clocks = _CLOCKS or _load_clocks()

            for event in events:
                if event["kind"] in _clocks._GRIDDED:
                    problems.extend(
                        _clocks.own_run_time(own, lines[event["line"]], event, waveforms)
                    )
    fine = (lowered._generic or lowered).fine_delays
    if fine is not None:
        for line in lines:
            line["fine_delay_ns"] = fine.get((line["role"], line["qudit"]), 0.0)
    return lines, events, frames, off_grid, problems


def _check_walk(lowered: ScheduledKernel, phases: list[Any]) -> tuple[list[Any], list[Any]]:
    """The lines and events of the check walk of *lowered* playing every
    iteration of every loop, at the values of its call where it has them;
    the list *phases* gets each drive's phase in exact turns
    (``_line_limits._Phases``)."""
    module = lowered._concrete()
    with lowered._lock:
        lines, events = module.controller_events(
            _PARAMETERS, _AMPLITUDES, None, None, None, None, phases
        )
    return lines, events


def _walk_structured(
    lowered: ScheduledKernel, table: _Waveforms, slots: list[int] | None = None
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any], Any, list[str]]:
    """``_walk`` for format /2, on the program clock: the lines as (role,
    qudit), loops whose iterations repeat stay loops, and events give their
    waveform's index in *table*. *slots* gets each line's runtime-qudit
    slot (-1 for none). Fourth, the first drive or readout on a tone not
    known before the program runs (kind, line, cycle), or None."""
    if lowered.parameters:
        raise InvalidValueError(
            "the module has float parameters "
            f"({', '.join(lowered.parameters)}); give their values first, as in "
            "program.bind([0.5]), or lower the kernel with them"
        )
    if lowered._role is not None and lowered._unbound():
        raise InvalidValueError("the module has runtime qudits; lower it with handles first")
    module = lowered._concrete()
    # Found before the lock is taken, which finding them takes.
    tied = _tied(lowered)
    with lowered._lock:
        lines, events, frames = module.controller_program_split(
            _PARAMETERS,
            _AMPLITUDES,
            lowered.classical != (),
            True,
            table,
            slots=slots,
            split=[],
            tied=tied,
        )
    if any("runtime" in event for event in _played(events)):
        table.inline(events)
    # For a tone's frequency, then its phase, the first event on one not
    # known before the program runs and the capability it needs
    # (_UnknownTones), kept out of the export.
    unknown = frames.pop("first_unknown_tone", None)
    return lines, events, frames, unknown, []


def _tied(
    lowered: ScheduledKernel,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None:
    """The lines and links of *lowered* that share hardware, which the walk
    of an export keeps in one group of a loop it splits: (sets of line
    indices, sets of link ids). A line of the control system that reaches
    several qudits is one output for all their handles (each handle of a
    qudit it reaches, if the qudit has other lines of the role too); the
    readout lines of one detector share it; the links of one processor
    share it. The lines of an ``UpdateBus`` are not tied: a bus spaces
    their updates, which leaves their order to the program. ``None`` for
    none, as on a control system that has no line, detector or processor
    that several of them share (found once per system); found once per
    program and placement."""
    module = lowered._concrete()
    kept = _kept_ties(lowered)
    if kept is not None and kept[0] is module:
        found: tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None = kept[1]
        return found
    machine = lowered.options.machine
    controllers = machine.__dict__.get("_tie_sources", _NO_TIE_SOURCES)
    if controllers is _NO_TIE_SOURCES:
        controllers = _tie_sources(machine)
        object.__setattr__(machine, "_tie_sources", controllers)
    ties = None
    if controllers:
        with lowered._lock:
            # In the order the walks number lines (coupling lines apart).
            rows = [row for row in module.lines() if row[0] != "coupling"]
        ties = _ties_of(rows, controllers, machine)
    with _parts_lock:
        held = getattr(lowered, "_export_parts", None)
        try:
            lowered._export_parts = (None if held is None else held[0], (module, ties))
        except AttributeError:
            pass
    return ties


def _kept_ties(lowered: ScheduledKernel) -> tuple[Any, Any] | None:
    """The ties *lowered* keeps (``_tied``), with the module they were found
    in: the second of its ``_export_parts``."""
    held = getattr(lowered, "_export_parts", None)
    return None if held is None else held[1]


def _ties_of(
    rows: Sequence[Any], controllers: Sequence[Any], machine: Any
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None:
    """``_tied`` of the lines *rows* ((role, qudits) by line number) on
    *controllers*, the controllers of *machine* that may tie some."""
    by_handle: dict[tuple[str, int], list[int]] = {}
    for n, (role, qudits) in enumerate(rows):
        by_handle.setdefault((role, qudits[0]), []).append(n)
    parent = list(range(len(rows)))

    def root(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def tie(numbers: Sequence[int]) -> None:
        for n in numbers[1:]:
            parent[root(n)] = root(numbers[0])

    links: list[tuple[int, ...]] = []
    for controller in controllers:
        for each in (*controller.drive_lines, *controller.readout_lines):
            reached = getattr(each, "qudits", ())
            if len(reached) > 1:
                role = each._role
                tie([n for q in set(reached) for n in by_handle.get((role, q), ())])
        detectors: Mapping[int, int] = controller.detectors
        if detectors:
            by: dict[int, list[int]] = {}
            for qudit, detector in detectors.items():
                by.setdefault(detector, []).extend(by_handle.get(("readout", qudit), ()))
            for handles in by.values():
                tie(handles)
        for processor in controller.processors:
            ids = sorted(
                {
                    machine.link_id(link)
                    for link in processor.links
                    if not isinstance(link, str) or link in machine.link_names
                }
            )
            if len(ids) > 1:
                links.append(tuple(ids))
    sets: dict[int, list[int]] = {}
    for n in range(len(rows)):
        sets.setdefault(root(n), []).append(n)
    lines = tuple(tuple(numbers) for numbers in sets.values() if len(numbers) > 1)
    if not lines and not links:
        return None
    return lines, tuple(links)


# Not yet found (``_tie_sources``).
_NO_TIE_SOURCES: Any = object()


def _tie_sources(machine: Any) -> tuple[Any, ...]:
    """The controllers of *machine* whose hardware some lines or links may
    share (``_tied``): with a line of several qudits, a detector of several
    qudits or a processor of several links."""
    system = machine._system
    if system is not None:
        controllers: Sequence[Any] = system.controllers
    else:
        controllers = () if machine.controller is None else (machine.controller,)
    return tuple(
        c
        for c in controllers
        if len(set(c.detectors.values())) < len(c.detectors)
        or any(len(p.links) > 1 for p in c.processors)
        or any(len(getattr(each, "qudits", ())) > 1 for each in (*c.drive_lines, *c.readout_lines))
    )


def _computes_at_run_time(lowered: ScheduledKernel) -> bool:
    """Whether the program computes values at run time: from the answers of
    classical calls, or values a readout selects while it runs."""
    return bool(lowered.classical) or lowered.runtime_selects


def _native_clock(clocks: _clocks.ClockPlan | None) -> _clocks.ControllerClock | None:
    """The controller whose cycles the native walk counts the events in, when
    the program has one and it is not on the program clock or times in
    steps of more than one cycle."""
    if clocks is None or clocks.owners is not None:
        return None
    own = clocks.controllers[0]
    return None if own.ratio == 1 and own.grid == 1 else own


def _one_clock(clocks: _clocks.ClockPlan | None) -> bool:
    """Whether the program's lines all count program cycles one at a time."""
    return clocks is None or (clocks.owners is None and _native_clock(clocks) is None)


def _unknown_kinds(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """The kinds of *events*, in loops too, that format /2 does not have,
    sorted."""
    found: set[str] = set()
    stack = [events]
    while stack:
        for event in stack.pop():
            if event["kind"] == "loop":
                stack.append(event["body"])
            elif event["kind"] not in _EVENT_KINDS:
                found.add(str(event["kind"]))
    return sorted(found)


def _played(events: Sequence[dict[str, Any]]) -> Any:
    """The drives and readouts of *events*, in the bodies of loops too."""
    for event in events:
        if event["kind"] == "loop":
            yield from _played(event["body"])
        elif event["kind"] in _PLAYED:
            yield event


def export(
    lowered: ScheduledKernel,
    sample_rate_ghz: float | None = None,
    controller: int | None = None,
    version: int = 1,
) -> dict[str, Any]:
    """A scheduled kernel for a controller backend, as JSON-serializable data.

    With *sample_rate_ghz*, each drive and readout also carries its
    envelope's samples at that rate (``samples``: real and imaginary parts),
    which must be a whole multiple of the clock. *version* 2 gives format
    ``cudaq-pulse.controller/2``: a loop whose iterations repeat is one
    ``loop`` event holding its body, each distinct waveform is listed once,
    and what follows from the rest is left out (``unroll`` gives format /1
    back). Raises ``ControllerLimitError`` when the limits of its
    controller are exceeded. On a control system of several
    controllers, the program of the one *controller* indexes (see
    ``_export_part``); without it, a program on more than one is a
    ``ValueError``. Without runtime qudits, each line has the frequency of
    its own tone (``_native_frequencies``). A program that measures with
    ``pulse.probe`` and ``pulse.acquire`` is an ``UnsupportedError``: a
    backend reads it through the walk.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.kernel
        def one_drive(qudit):
            drive(get_drive_line(qudit), gaussian(40, 0.2, 10))

        qs = pulse.quantum_system("transmon_surface17")
        lower = one_drive.lower(qs.qudits[0])
        controller.export(lower)["format"]
    """
    if lowered.__class__ not in _SCHEDULED:
        _check_scheduled(lowered)
    if sample_rate_ghz is not None:
        _check_sample_rate(sample_rate_ghz)
    if lowered._module.export_refused():
        _refuse_export(lowered)
    program = _export(lowered, sample_rate_ghz, controller, version)
    if lowered._role is None or lowered._role.slots == 0:
        _native_frequencies(program, lowered.quantum_system)
    return program


def _refuse_export(lowered: ScheduledKernel) -> NoReturn:
    """Raises the ``UnsupportedError`` of a program the controller export
    cannot carry (``export_refused``)."""
    if lowered._module.holds_probes():
        raise UnsupportedError(
            "this program measures with pulse.probe and pulse.acquire, whose "
            "acquisition windows the controller export does not carry; a "
            "backend reads such a program through the walk (the program tree "
            "and Program.detail)"
        )
    raise UnsupportedError(
        "this program leaves a loop at run time (a break on a readout), which the "
        "controller export does not carry: no event of format /1 or /2 says where a "
        'loop is left, or, with loop_exit="run_out", that the rounds after it do '
        "nothing; a backend reads such a program through the walk (the program tree "
        "and Program.detail, where the loop's leave point is a Leave)"
    )


# The classes export() has seen to be scheduled kernels: an export of one
# needs no import and no isinstance call.
_SCHEDULED: list[type] = []


def _check_scheduled(lowered: Any) -> None:
    """Refuse *lowered*, given to ``export``, that is not a scheduled
    kernel; else note its class in ``_SCHEDULED``."""
    from .compiler import ScheduledKernel

    if not isinstance(lowered, ScheduledKernel):
        already = " (already an exported program)" if isinstance(lowered, Mapping) else ""
        raise InvalidTypeError(
            "export() takes a scheduled kernel, as kernel.lower(...) returns; "
            f"got {type(lowered).__name__}{already}"
        )
    _SCHEDULED.append(lowered.__class__)


def _check_sample_rate(rate: Any) -> None:
    """Refuse an export's *rate*, its ``sample_rate_ghz``, that is not a
    positive, finite number."""
    if type(rate) is not float and (isinstance(rate, bool) or not isinstance(rate, numbers.Real)):
        raise InvalidTypeError(f"sample_rate_ghz must be a positive number, got {rate!r}")
    if not 0 < float(rate) < math.inf:
        raise InvalidValueError(f"sample_rate_ghz must be a positive number, got {rate!r}")


def _native_frequencies(program: dict[str, Any], quantum_system: Any) -> None:
    """Give each line of *program* the frequency of its own tone, at which
    every shot starts its frame: on a drive line the frequency its qudit's
    0-1 drive tone plays at (the qudit's ``dressed_frequency_hz``: with the
    system's couplings included, unless the system was made with
    ``frames="bare"``), on a readout line its readout's frequency (else that
    drive frequency), as the compiled module records them; in place. Format /1 gives its qudit's
    (``native_frequency_hz``), format /2 one for each of its ``qudits``
    (``native_frequencies_hz``)."""
    lines = program["lines"]
    structured = program["format"] == _STRUCTURED
    reached = [q for line in lines for q in (line["qudits"] if structured else (line["qudit"],))]
    if not reached:
        return
    _, drive, readout = quantum_system._frequency_tables(max(reached) + 1)
    for line in lines:
        table = drive if line["role"] == "drive" else readout
        if structured:
            line["native_frequencies_hz"] = [table[q] for q in line["qudits"]]
        else:
            line["native_frequency_hz"] = table[line["qudit"]]


def _export(
    lowered: ScheduledKernel,
    sample_rate_ghz: float | None,
    controller: int | None,
    version: int,
) -> dict[str, Any]:
    """``export`` without the lines' native frequencies."""
    from .classical.wire import _export as emulation

    machine = lowered.options.machine
    limits = machine.controller
    system = machine._system
    role = lowered._role
    # An int needs no call; a bool or another type is refused.
    if isinstance(version, bool):
        raise InvalidTypeError(
            f"version= is 1 or 2 (an int), got {type(version).__name__} {version!r}"
        )
    if version.__class__ is not int:
        try:
            version = operator.index(version)
        except TypeError:
            raise InvalidTypeError(
                f"version= is 1 or 2 (an int), got {type(version).__name__} {version!r}"
            ) from None
    if version != 1:
        if version != 2:
            raise InvalidValueError(f"version must be 1 or 2, got {version!r}")
        if system is not None:
            if len(system.controllers) > 1:
                raise UnsupportedError(
                    "format /2 is written for one controller; export version 1 for a control "
                    "system of several"
                )
            if controller is not None:
                _controller_index(controller, 1)
            program, unknown = _export_structured(lowered, sample_rate_ghz, emulation, role)
            if system.controllers and unknown is not None:
                bare = getattr(system._machine, "_bare", False)
                _refuse_unknown_tones(lowered, unknown, system.controllers[0], bare)
            if not system._shares:
                return program
            return system._shares.structured(program, system, lowered)  # type: ignore[no-any-return]
        if controller is not None:
            _controller_index(controller, 1)
        program, unknown = _export_structured(lowered, sample_rate_ghz, emulation, role)
        if limits is not None and unknown is not None:
            _refuse_unknown_tones(lowered, unknown, limits, True)
        return program
    plan: _ExportPlan | None = None
    slots: list[int] | None = None
    if system is not None or role is not None or controller is not None:
        if system is not None and limits is None:
            return _export_part(lowered, sample_rate_ghz, controller)
        if controller is not None:
            _controller_index(controller, 1)
        if role is not None and not role.export_plan:
            slots = []
    clocks = (lowered._generic or lowered).clocks
    native = None if clocks is None else _native_clock(clocks)
    # In the controller's own cycles from here on.
    # A loop split by the walk is listed one group of lines at a time, as
    # format /2 writes it; the checks walk it whole.
    split: list[int] | None = [] if system is None or len(system.controllers) == 1 else None
    lines, events, frames, off, problems = _walk(lowered, True, native, True, slots, split=split)
    walked = None if split and split[0] else (lines, events, frames, off, problems)
    leaves = system is not None and lowered._module.leaves_loops()
    if leaves:
        # The checks place what follows a loop left at run time where the
        # loop runs out, next to its last round, as a check's walk does:
        # listed for the loop left in its first round, it would be checked
        # against the rest of that round, which never runs before it.
        walked = None
    if system is not None:
        if system._one_box:
            assert limits is not None
            _check_at_export(lowered, limits, clocks, walked)
        else:
            whole = walked or _walk(lowered, not leaves, native, True, None)
            violations = system._violations(
                lowered, whole[0], whole[1], clocks, whole[3], whole[4], True, None, None
            )
            if violations:
                raise _limit_error(lowered, violations)
        if system._shares:
            tone_slots = system._shares.flat(system, lines, events, lowered)
    elif limits is not None:
        _check_at_export(lowered, limits, clocks, walked)
    if clocks is None:
        clock = lowered.quantum_system.clock_ghz
    else:
        from . import _clocks

        clock = clocks.controllers[0].clock_ghz
    if sample_rate_ghz is not None:
        _add_samples(events, sample_rate_ghz, clock)
    base = emulation(lowered, False)
    program = {
        "format": FORMAT,
        "quantum_system": lowered.quantum_system.name,
        "clock_ghz": clock,
        **({} if clocks is None else _clocks.clock_keys(clocks, clocks.controllers[0])),
        "schedule": lowered.options.schedule,
        "sample_rate_ghz": sample_rate_ghz,
        "qudits": list(lowered.qudits),
        "lines": lines,
        "events": events,
        "segments": base["segments"],
        "calls": base["calls"],
        "links": base["links"],
        "manifest": base["manifest"],
        "limits": None if limits is None else limits._as_limits(export=True),
    }
    if role is not None:
        key = _walk_key(lowered, split is not None)
        plan = _cached_plan(role, key, events)
        if plan is None:
            if slots is None:
                slots = []
                lines = _walk(lowered, own=native, slots=slots)[0]
            plan = _export_plan(lowered, role, slots, lines, events, key)
        program["program_id"] = role.program_id
        program["symbols"] = _symbols(lowered, plan[0])
        for event, template in zip(events, plan[1], strict=True):
            if template is not None:
                symbols = template[0].copy()
                for key in template[1]:
                    symbols[key] = symbols[key][:]
                event["symbols"] = symbols
    if frames:
        program = _with_frames(program, frames, _slot_names(events, role))
        if system is not None and system._shares:
            system._shares.framed(program, tone_slots)
    return program


def _with_frames(
    program: dict[str, Any], frames: Mapping[str, Any], slots: Mapping[int, str]
) -> dict[str, Any]:
    """*program* with what the native *frames* hold right after its
    ``events``: its ``frame_state``, then its ``runtime_tones``, of the tones
    on its ``lines`` (``_runtime_tones``; *slots* names a runtime qudit's)."""
    added = []
    if "frame_state" in frames:
        added.append(("frame_state", frames["frame_state"]))
    if "runtime_tones" in frames:
        table = _runtime_tones(frames["runtime_tones"], program["lines"], slots)
        if table:
            added.append(("runtime_tones", table))
    items = list(program.items())
    at = list(program).index("events") + 1
    return dict([*items[:at], *added, *items[at:]])


def _runtime_tones(
    found: Sequence[tuple[int, float | None, float | None]],
    lines: Sequence[Mapping[str, Any]],
    slots: Mapping[int, str],
) -> dict[str, dict[str, Any]]:
    """The ``runtime_tones`` of an export: each tone tracked at run time
    that *found* gives, on one of *lines* or on none, by its id, with its
    line and the frame every shot starts it in. On the line of a runtime
    qudit (its slot in *slots*, by line) the tone is the line's own, and its
    reset frequency is the symbol of the slot's native frequency."""
    roles = {line["line"]: line["role"] for line in lines}
    table = {}
    for tone, (line, frequency, phase) in enumerate(found):
        if line >= 0 and line not in roles:
            continue
        entry: dict[str, Any] = {
            "line": None if line < 0 else line,
            "reset_frequency_hz": frequency,
            "reset_phase": phase,
        }
        slot = slots.get(line)
        if slot is not None:
            native = "f01" if roles[line] == "drive" else "f_ro"
            entry["symbols"] = {"qudit": slot, "reset_frequency_hz": [f"{slot}.{native}"]}
        table[str(tone)] = entry
    return table


def _slot_names(events: Sequence[Mapping[str, Any]], role: Any) -> dict[int, str]:
    """The slot of each runtime qudit's line, as format /1 *events* name it."""
    if role is None:
        return {}
    return {
        event["line"]: event["symbols"]["qudit"]
        for event in events
        if "qudit" in event.get("symbols", ())
    }


# What format /2 leaves unknown (``_structured_unknown_tone``): for a tone's
# frequency, then its phase, where some drive or readout is at one not known,
# the capability that needs and the first such (its kind, line and cycle, a
# loop body's of its first iteration).
_UnknownTones = list[tuple[str, str, int, int | None]]


def _refuse_unknown_tones(
    lowered: ScheduledKernel, unknown: _UnknownTones, limits: Controller, bare: bool
) -> None:
    """Raises ``ControllerLimitError`` when a format /2 program plays a tone
    whose frequency or phase it does not know (``null``: known only while
    the program runs) and its one controller *limits* lacks the capability
    that needs, ``runtime_frequency`` or ``runtime_phase``, as format /1
    refuses such a drive. *unknown*: what the native walk found unknown.
    *bare*: the controller is the one compile() was given, not a whole
    system's."""
    texts = _unknown_tone_texts(unknown, limits.supports, bare)
    if texts:
        raise _limit_error(lowered, texts)


def _unknown_tone_texts(
    unknown: _UnknownTones,
    supports: Sequence[str] | None,
    bare: bool,
    noted: Collection[str] = (),
) -> list[str]:
    """What ``_refuse_unknown_tones`` says of *unknown* on a controller that
    *supports* those capabilities, which lower() says too: for each
    capability a tone needs and the controller lacks, the first drive or
    readout that needs it; of a program too long to tell
    (``_structured_unknown_tone``), that it is refused without both. A capability some
    text of *noted* already names is not said again."""
    from ._system import _DESCRIBE

    if supports is None:
        return []
    lacking = [
        capability
        for capability, *_ in unknown
        if capability not in supports and not any(f"'{capability}'" in t for t in noted)
    ]
    if not lacking:
        return []
    named = " and ".join(repr(capability) for capability in lacking)
    if not unknown[0][1]:
        refused = (
            "controllers[0]: the program computes at run time, and its version=2 walk "
            "holds too many records to tell which tones it knows before it runs, so it is "
            "refused unless the controller supports both 'runtime_frequency' and "
            "'runtime_phase'"
        )
        if bare:
            return [
                f"{refused}; the one Controller compile() was given does not support {named}; "
                f"give its loops fewer rounds, or {_DESCRIBE}"
            ]
        return [
            f"{refused}; the controller does not support {named}; give its loops fewer "
            "rounds, or run it on a controller that supports both"
        ]
    texts: list[str] = []
    for capability, kind, line, at in unknown:
        if capability not in lacking:
            continue
        where = f"the {kind} on line {line}"
        if at is not None:
            where += f" at cycle {at}"
        needs = f"controllers[0]: {where} needs '{capability}'"
        if bare:
            texts.append(
                f"{needs}, which the one Controller compile() was given does not support; write "
                f"that part of the program without '{capability}', or {_DESCRIBE}"
            )
        else:
            texts.append(
                f"{needs}, which the controller does not support; run that part of the program "
                f"on a controller that supports it, or write it without '{capability}'"
            )
    return texts


def _structured_unknown_tone(lowered: ScheduledKernel) -> _UnknownTones | None:
    """What format /2 of *lowered* would leave unknown (as
    ``_walk_structured`` finds it): for a tone's frequency, then its phase,
    the capability it needs and the first drive or readout at one not known,
    from the walk the export makes and keeps for the module; None where it
    knows every tone, or where format /2 is not written for the program,
    whose export refuses it. A walk that holds more records than the check
    plays (a loop written out round by round) is too long to tell: None
    where the check plays the program out against that limit, both
    capabilities, each with ``("", -1, None)``, where it computes at run
    time, which the check plays out without it."""
    if lowered.parameters or (lowered._role is not None and lowered._unbound()):
        return None
    generic = lowered._generic or lowered
    clocks = generic.clocks
    on_program_clock = clocks is None or (
        clocks.owners is None and clocks.controllers[0].ratio == 1
    )
    if not on_program_clock or generic.fine_delays is not None:
        return None
    module = lowered._concrete()
    try:
        with lowered._lock:
            found = module.unknown_tone(lowered.classical != ())
    except (UnsupportedError, NotImplementedError, OverflowError):
        return None
    return list(found) or None


def _check_at_export(
    lowered: ScheduledKernel,
    limits: Controller,
    clocks: Any,
    walked: tuple[Any, Any, Any, Any, Any] | None,
) -> None:
    """Raises ``ControllerLimitError`` for the limits an export exceeds.

    On one clock, compile() checked the module it scheduled, and a call
    whose values some limit depends on was checked when it bound them; on
    another, the events in the controller's cycles are checked here, from
    the format /1 *walked* (``None``: walk them).
    """
    if not _one_clock(clocks) or (not lowered.scheduled and not lowered.arguments):
        violations = _limit_violations(lowered, limits, clocks, walked)
        if violations:
            raise _limit_error(lowered, violations)


def _write_structured(lowered: ScheduledKernel) -> tuple[dict[str, Any], Any]:
    """Write format /2 and report the first unknown tones to controller checks."""
    from .classical.wire import _export as emulation

    return _export_structured(lowered, None, emulation, lowered._role)


def _export_structured(
    lowered: ScheduledKernel, sample_rate_ghz: float | None, emulation: Any, role: Any = None
) -> tuple[dict[str, Any], Any]:
    """``export`` in format ``cudaq-pulse.controller/2``; with the *role* of
    a module of list or qudit parameters, its symbols as format /1 gives
    them. Second, for a tone's frequency, then its phase, where some drive
    or readout is at one not known before the program runs, the capability
    that needs and the first such: a list of (capability, kind, line,
    cycle); None where every tone is known."""
    from . import _clocks

    waveforms = _Waveforms()
    limits = lowered.options.machine.controller
    clocks = (lowered._generic or lowered).clocks
    on_program_clock = clocks is None or (
        clocks.owners is None and clocks.controllers[0].ratio == 1
    )
    if not on_program_clock or (lowered._generic or lowered).fine_delays is not None:
        raise UnsupportedError(
            "format /2 is written for a controller on the program clock, without line "
            "delays; export version 1 for this machine"
        )
    slots: list[int] | None = None if role is None else []
    raw_lines, events, frames, unknown, _ = _walk_structured(lowered, waveforms, slots)
    if limits is not None:
        _check_at_export(lowered, limits, clocks, None)
    own = None if clocks is None else clocks.controllers[0]
    clock = lowered.quantum_system.clock_ghz if own is None else own.clock_ghz
    samples_of: list[dict[str, list[float]] | None] = []
    # The controller's converter rate, else sample_rate_ghz, else one sample
    # per cycle.
    own_rate = None if limits is None else limits.sample_rate_ghz
    rate = clock if own_rate is None else own_rate
    if sample_rate_ghz is not None:
        if own_rate is not None and sample_rate_ghz != own_rate:
            raise InvalidValueError(
                f"sample_rate_ghz={sample_rate_ghz}; the controller samples at {own_rate} GHz"
            )
        from fractions import Fraction

        ratio = Fraction(*_clocks.made_for(sample_rate_ghz, clock))
        rate = sample_rate_ghz
        samples_of = _add_samples(events, sample_rate_ghz, clock, waveforms, ratio)
    base = emulation(lowered, False)
    program: dict[str, Any] = {
        "format": _STRUCTURED,
        "quantum_system": lowered.quantum_system.name,
        "clock_ghz": clock,
    }
    if clocks is not None:
        program.update(_clocks.clock_keys(clocks, clocks.controllers[0]))
    program["sample_rate_ghz"] = rate
    program["schedule"] = lowered.options.schedule
    program["qudits"] = list(lowered.qudits)
    # A list, so that a line may later address many qudits.
    program["lines"] = [
        {"line": index, "role": role, "qudits": [qudit]}
        for index, (role, qudit) in enumerate(raw_lines)
    ]
    if clocks is not None and clocks.controllers[0].grid > 1 and _computes_at_run_time(lowered):
        _on_timesteps(clocks.controllers[0], program["lines"], events)
    program["waveforms"] = waveforms.identified()
    if sample_rate_ghz is not None:
        program["samples"] = samples_of
    generic = lowered._generic
    if generic is not None and generic.parameters:
        with lowered._lock:
            roles = generic._module.parameter_roles()
        program["parameters"] = {
            name: {"value": value, "reaches": reaches}
            for name, value, reaches in zip(
                generic.parameters, lowered.arguments, roles, strict=True
            )
        }
    program["events"] = events
    if frames:
        names = {} if slots is None else {i: f"s{k}" for i, k in enumerate(slots) if k >= 0}
        program = _with_frames(program, frames, names)
    program["segments"] = base["segments"]
    program["calls"] = base["calls"]
    program["links"] = base["links"]
    program["manifest"] = base["manifest"]
    program["controller"] = None if limits is None else _structured_controller(limits)
    if role is not None:
        assert slots is not None
        program["program_id"] = role.program_id
        program["symbols"] = _symbols(lowered, _symbol_plan(role, slots, program["lines"]))
        _structured_symbols(lowered, role, events, slots)
    program["links"] = {
        k: {_LINK_KEYS.get(f, f): v for f, v in link.items()}
        for k, link in program["links"].items()
    }
    program["programs"] = {}
    program["bindings"] = {}
    return program, unknown


def _on_timesteps(
    own: _clocks.ControllerClock, lines: Sequence[Mapping[str, Any]], events: list[dict[str, Any]]
) -> None:
    """Give each wait of format /2 *events*, in loops too, whose length is
    computed at run time the length format /1 gives it on *own*'s
    timesteps, in place; the check at export has found any it can decide
    is off them."""
    from . import _clocks

    for event in events:
        if event["kind"] == "loop":
            _on_timesteps(own, lines, event["body"])
        elif event["kind"] == "wait" and "length" in event:
            _clocks.own_run_time(own, lines[event["line"]], event, False)


def _structured_controller(limits: Controller) -> dict[str, Any]:
    """The controller's fields as format /2 writes them, its ``processors``
    always listed."""
    data = limits._as_limits(export=True)
    data.setdefault("processors", [])
    return data


def _flat_controller(data: Mapping[str, Any]) -> dict[str, Any]:
    """A format /2 controller as format /1 writes it, its ``processors``
    listed only when it has some."""
    return {k: v for k, v in data.items() if k != "processors" or v}


def _with_expressions(
    tree: Mapping[str, Any], runtime: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """A copy of waveform *tree* with the operands known at run time
    (``path`` to a node, its ``params`` by name) as expressions in its
    parameters; one the node has no parameter for stays in its ``runtime``."""
    out = copy.deepcopy(dict(tree))
    for item in runtime:
        node = out
        for step in item["path"]:
            node = node["of"][step]
        params = node.get("params", {})
        for name, expression in item["params"].items():
            if name in params:
                params[name] = expression
            else:
                node.setdefault("runtime", {})[name] = expression
    return out


def _run_time_operands(tree: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The operands of format /2 waveform *tree* that are expressions, as
    (``path``, ``params``) items in pre-order."""
    out: list[dict[str, Any]] = []

    def visit(node: Mapping[str, Any], path: list[int]) -> None:
        params = {k: v for k, v in node.get("params", {}).items() if isinstance(v, dict)}
        params.update(node.get("runtime", {}))
        if params:
            out.append({"path": list(path), "params": params})
        for i, child in enumerate(node.get("of", ())):
            visit(child, [*path, i])

    if tree is not None:
        visit(tree, [])
    return out


def _with_runtime(
    tree: Mapping[str, Any], runtime: Sequence[Mapping[str, Any]], resolve: Any = None
) -> dict[str, Any]:
    """A copy of waveform *tree* in format /1: each operand of *runtime*
    (paths to nodes, their operands by name) ``None`` in its node's
    parameters and, with *resolve*, resolved in the node's ``runtime``."""
    out = copy.deepcopy(dict(tree))
    for item in runtime:
        node = out
        for step in item["path"]:
            node = node["of"][step]
        node.pop("runtime", None)
        params = node.get("params", {})
        for name in item["params"]:
            if name in params:
                params[name] = None
        if resolve is not None:
            node["runtime"] = {k: resolve(v) for k, v in item["params"].items()}
    return out


# The keys of a format /2 program that ``unroll`` reads from every program,
# in the order it reads them.
_UNROLL_READS = ("lines", "waveforms", "events", "controller", "links")


def unroll(program: Mapping[str, Any]) -> dict[str, Any]:
    """A format /2 export in format /1: every event once per loop iteration.

    A program already in format /1 is returned as it is. Times, iterations
    and references are those of the /1 export of the same kernel; a phase
    is its first iteration's plus its steps, taken into (-pi, pi], and
    equals the /1 export's modulo a turn up to the rounding of that sum (at
    the ends of the range the two can list pi and the double nearest -pi
    for one phase); branches are
    numbered in the order they first appear.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.kernel(unroll_threshold=0)
        def three_rounds(q):
            d = get_drive_line(q)
            for _ in range(3):
                drive(d, gaussian(32 * pulse.ns, 0.1, 8 * pulse.ns))
                wait(d, 16 * pulse.ns)

        qs = pulse.quantum_system("transmon_surface17")
        program = three_rounds.lower(qs.qudits[0]).export_to_controller(version=2)
        (loop,) = program["events"]
        flat = controller.unroll(program)
        print(loop["kind"], loop["trips"])
        print(len(flat["events"]) == 3 * len(loop["body"]))

    prints::

        loop 3
        True
    """
    what = 'unroll() takes an exported program (a mapping with a "format")'
    if not isinstance(program, Mapping):
        raise InvalidTypeError(f"{what}, got {type(program).__name__}")
    if "format" not in program:
        raise InvalidValueError(f'{what}, got a mapping without "format"')
    if program["format"] == FORMAT:
        return dict(program)
    if program["format"] != _STRUCTURED:
        raise InvalidValueError(f"cannot unroll format {program['format']!r}")
    for key in _UNROLL_READS:
        if key not in program:
            raise InvalidValueError(f"cannot unroll a format /2 program without {key!r}")
    flat_lines, handle_of, handles = _handles(program)
    qudit_of = {line["line"]: line["qudits"][0] for line in program["lines"]}
    waveforms = [
        None if entry is None else {k: v for k, v in entry.items() if k not in _IDS}
        for entry in program["waveforms"]
    ]
    run_time = [_run_time_operands(tree) for tree in waveforms]
    waveforms = [
        _with_runtime(tree, operands) if tree is not None and operands else tree
        for tree, operands in zip(waveforms, run_time, strict=True)
    ]
    amplitudes = [_amplitude(tree) for tree in waveforms]
    samples = program.get("samples")
    # Every event of /2, loops included, by its place in pre-order: the
    # index references give.
    place: dict[int, int] = {}

    def number(items: Sequence[Mapping[str, Any]]) -> None:
        for item in items:
            place[id(item)] = len(place)
            if item["kind"] == "loop":
                number(item["body"])

    number(program["events"])
    unknown = _unknown_kinds(program["events"])
    if unknown:
        raise InvalidValueError(f"cannot unroll events of kind {', '.join(map(repr, unknown))}")
    events: list[dict[str, Any]] = []
    latest: dict[int, int] = {}
    branches: dict[tuple[Any, ...], int] = {}
    # (depth, iteration, iterations since the first, period, the branches
    # around the loop) for each rolled loop around the event being written.
    loops: list[Any] = []

    def branch(condition: Mapping[str, Any]) -> int:
        inner = tuple(j for _, _, j, _, outer in loops if condition["branch"] not in outer)
        return branches.setdefault((condition["branch"], inner), len(branches))

    def place_of(leaf: Any) -> Any:
        if not isinstance(leaf, dict):
            return leaf
        if "readout" in leaf:
            return {"readout": latest[leaf["readout"]]}
        if "answer" in leaf:
            return {"answer": latest[leaf["answer"]], "result": leaf["result"]}
        return dict(leaf)

    def resolve(expression: Any) -> Any:
        """A run-time expression with its /2 places as /1 indices."""
        return _with_leaves(expression, place_of)

    def frame_updates(
        updates: Sequence[Mapping[str, Any]], branch: Any, shift: int = 0
    ) -> list[dict[str, Any]]:
        """Frame changes with their /2 places as /1 indices, made *shift*
        cycles after their place in the loops' first iterations."""
        return [
            {
                **({"tone": update["tone"]} if "tone" in update else {}),
                "conditions": [
                    {
                        "answers": [latest[r] for r in c.get("answers", ())],
                        "arm": c["arm"],
                        "branch": branch(c),
                        **({"expression": resolve(c["expression"])} if "expression" in c else {}),
                        "readouts": [latest[r] for r in c.get("readouts", ())],
                        **({"result": c["result"]} if "result" in c else {}),
                        "test": c["test"],
                    }
                    for c in update.get("conditions", ())
                ],
                "id": update["id"],
                "op": update["op"],
                "start_cycles": (
                    None if update["start_cycles"] is None else update["start_cycles"] + shift
                ),
                "value": resolve(update["value"]),
            }
            for update in updates
        ]

    def expand(items: Sequence[Mapping[str, Any]], whole: int | None) -> None:
        # whole: the cycles the iterations of ``loops`` start after their
        # first ones, while every period is a whole number of cycles.
        nonlocal loops
        for item in items:
            kind = item["kind"]
            if kind == "loop":
                outer = {c["branch"] for c in item.get("conditions", ())}
                depth = len(item.get("iteration", ()))
                first = item.get("first_iteration", 0)
                period = item.get("period_cycles")
                # One more loop on the stack, in place and without a call.
                loops += (None,)
                if whole is not None and period.__class__ is int:
                    at = whole
                    for j in range(item["trips"]):
                        loops[-1] = (depth, first + j, j, period, outer)
                        expand(item["body"], at)
                        at += period
                else:
                    for j in range(item["trips"]):
                        loops[-1] = (depth, first + j, j, item["period_cycles"], outer)
                        expand(item["body"], None)
                del loops[-1]
                continue
            kind = _FLAT_KINDS.get(kind, kind)
            if whole is None:
                # A period of an export written elsewhere that is not an
                # integer: summed as written, to the same rounding.
                shift = sum(j * period for _, _, j, period, _ in loops)
            else:
                shift = whole
            start, duration = item["start_cycles"], item["duration_cycles"]
            if start is not None:
                start += shift
            iteration = list(item.get("iteration", ()))
            for depth, k, _, _, _ in loops:
                iteration[depth] = k
            conditions = [
                {
                    "branch": branch(condition),
                    "arm": condition["arm"],
                    "readouts": [latest[r] for r in condition.get("readouts", ())],
                    "answers": [latest[r] for r in condition.get("answers", ())],
                    "test": condition["test"],
                    **({"result": condition["result"]} if "result" in condition else {}),
                    **(
                        {"expression": resolve(condition["expression"])}
                        if "expression" in condition
                        else {}
                    ),
                }
                for condition in item.get("conditions", ())
            ]
            if kind == "sync":
                line, qudit = None, None
            elif kind in ("submit", "answer"):
                line, qudit = item["link"], -1
            elif "qudits" in item:
                qudit = item["qudits"][0]
                line = handle_of[(item["line"], qudit)]
            else:
                line, qudit = item["line"], qudit_of.get(item["line"], -1)
                if handles is not None and line is not None:
                    line = handle_of[(line, qudit)]
            event: dict[str, Any] = {
                "index": len(events),
                "kind": kind,
                "line": line,
                "qudit": qudit,
                **({"tone_slot": item["tone_slot"]} if "tone_slot" in item else {}),
                "start_cycles": start,
                "duration_cycles": duration,
                "end_cycles": None if start is None or duration is None else start + duration,
                "iteration": iteration,
                "segment": item.get("segment", 0)
                + sum(
                    j * step
                    for (_, _, j, _, _), step in zip(
                        loops, item.get("segment_step", ()), strict=False
                    )
                ),
                "conditions": conditions,
            }
            if kind in _PLAYED or kind == "frame_update":
                (tone,) = item["tones"]
                phase = tone["phase_rad"]
                if phase is not None:
                    steps = sum(
                        j * step
                        for (_, _, j, _, _), step in zip(
                            loops, tone.get("phase_step_rad", ()), strict=False
                        )
                        if j and step is not None
                    )
                    if steps:
                        phase = _stepped(phase, steps)
            if kind == "frame_update":
                event["op"] = item["op"]
                event["value"] = resolve(item["value"])
                event["frequency_hz"] = tone["frequency_hz"]
                event["phase_rad"] = phase
            elif kind in _PLAYED:
                amplitude = amplitudes[item["waveform"]]
                event["waveform"] = waveforms[item["waveform"]]
                event["amplitude"] = (
                    None if amplitude is None else {"re": amplitude.real, "im": amplitude.imag}
                )
                event["frequency_hz"] = tone["frequency_hz"]
                event["phase_rad"] = phase
                if run_time[item["waveform"]]:
                    event["waveform"] = _with_runtime(
                        event["waveform"], run_time[item["waveform"]], resolve
                    )
            elif kind == "sync":
                event["lines"] = (
                    list(item["lines"])
                    if handles is None
                    else [h for line in item["lines"] for h in handles[line]]
                )
            elif kind in ("submit", "answer"):
                event["link"] = item["link"]
                if "controller" in item:
                    event["controller"] = item["controller"]
                event["function"] = item["function"]
                if kind == "submit":
                    event["measurements"] = [latest[r] for r in item["measurements"]]
                else:
                    event["wait"] = item["wait"]
                    event["timeout_ns"] = item.get("timeout_ns")
            if "tone" in item:
                event["tone"] = item["tone"]
                event["frame_updates"] = frame_updates(item["frame_updates"], branch, shift)
                if "phase_offset_rad" in item:
                    event["phase_offset_rad"] = item["phase_offset_rad"]
            if "length" in item:
                event["length"] = resolve(item["length"])
                event["min_cycles"] = item.get("min_cycles")
                event["max_cycles"] = item.get("max_cycles")
            if "operands" in item:
                event["operands"] = [resolve(operand) for operand in item["operands"]]
            if kind in _PLAYED and samples is not None and samples[item["waveform"]] is not None:
                event["samples"] = samples[item["waveform"]]
            if "symbols" in item:
                event["symbols"] = {
                    k: v[:] if type(v) is list else v for k, v in item["symbols"].items()
                }
            latest[place[id(item)]] = event["index"]
            events.append(event)

    expand(program["events"], 0)
    frame_state = [
        {
            **frame,
            "frame_updates": frame_updates(
                frame["frame_updates"],
                lambda c: branches.setdefault((c["branch"], ()), len(branches)),
            ),
        }
        if "frame_updates" in frame
        else dict(frame)
        for frame in program.get("frame_state", ())
    ]
    flat_keys = {"controller": "limits"}
    # Format /1 states the rate after the schedule, and only when sampled.
    rate = program["sample_rate_ghz"] if "samples" in program else None
    if rate is not None:
        from . import _clocks

        if _clocks.made_for(rate, program["clock_ghz"])[1] != 1:
            raise InvalidValueError(
                f"format /1 samples at a whole multiple of the clock; this program samples "
                f"at {rate} GHz on a {program['clock_ghz']} GHz clock"
            )
    flat: dict[str, Any] = {}
    for k, v in program.items():
        if k in ("programs", "bindings", "waveforms", "samples", "parameters", "sample_rate_ghz"):
            continue
        flat[flat_keys.get(k, k)] = v
        if k == "schedule":
            flat["sample_rate_ghz"] = rate
    flat["format"] = FORMAT
    if flat["limits"] is not None:
        flat["limits"] = _flat_controller(flat["limits"])
    names = {v: k for k, v in _LINK_KEYS.items()}
    flat["links"] = {
        k: {names.get(f, f): v for f, v in link.items()} for k, link in flat["links"].items()
    }
    flat["lines"] = flat_lines
    flat["events"] = events
    if "frame_state" in flat:
        flat["frame_state"] = frame_state
    if handles is not None:
        for key in ("frame_state", "runtime_tones"):
            if key in flat:
                flat[key] = _on_handles(flat[key], handle_of, handles)
        flat["segments"] = _segments_on_handles(flat["segments"], events, handles)
    return flat


def _handles(
    program: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], int], list[list[int]] | None]:
    """The format /1 lines of format /2 *program*, the /1 line of each
    (/2 line, qudit), and the /1 lines of each /2 line (``None`` when no
    line is shared, and the lines are the same). A shared line has one /1
    line for each of its qudits the program plays at, in the line's order,
    with the line's ``qudits`` and ``max_concurrent_tones``."""
    if not any("max_concurrent_tones" in line for line in program["lines"]):
        same = [
            {"line": line["line"], "role": line["role"], "qudit": line["qudits"][0]}
            for line in program["lines"]
        ]
        for handle, line in zip(same, program["lines"], strict=True):
            if "native_frequencies_hz" in line:
                handle["native_frequency_hz"] = line["native_frequencies_hz"][0]
            elif "broadcast" in line:
                raise _no_broadcast_unroll(line)
        return same, {(line["line"], line["qudit"]): line["line"] for line in same}, None
    played: set[tuple[int, int]] = set()
    stack = [program["events"]]
    while stack:
        for event in stack.pop():
            if event["kind"] == "loop":
                stack.append(event["body"])
            elif "qudits" in event:
                played.add((event["line"], event["qudits"][0]))
    for key in ("frame_state", "runtime_tones"):
        found = program.get(key, ())
        for item in found.values() if isinstance(found, Mapping) else found:
            if "qudits" in item:
                played.add((item["line"], item["qudits"][0]))
    lines: list[dict[str, Any]] = []
    handle_of: dict[tuple[int, int], int] = {}
    handles: list[list[int]] = []
    for line in program["lines"]:
        shared = "max_concurrent_tones" in line
        qudits = [q for q in line["qudits"] if not shared or (line["line"], q) in played]
        mine = []
        for qudit in qudits or line["qudits"][:1]:
            entry: dict[str, Any] = {"line": len(lines), "role": line["role"], "qudit": qudit}
            if shared:
                entry["qudits"] = list(line["qudits"])
                entry["max_concurrent_tones"] = line["max_concurrent_tones"]
            if "native_frequencies_hz" in line:
                at = line["qudits"].index(qudit)
                entry["native_frequency_hz"] = line["native_frequencies_hz"][at]
            elif "broadcast" in line:
                raise _no_broadcast_unroll(line)
            handle_of[(line["line"], qudit)] = len(lines)
            mine.append(len(lines))
            lines.append(entry)
        handles.append(mine)
    return lines, handle_of, handles


def _no_broadcast_unroll(line: Mapping[str, Any]) -> UnsupportedError:
    return UnsupportedError(
        f"line {line['line']} is a broadcast drive line, which format /1 writes with its "
        "qudits on the line and on each of its events; unrolling one is not supported "
        "yet: export the program in format /1, as export_to_controller(version=1)"
    )


def _on_handles(
    found: Any, handle_of: Mapping[tuple[int, int], int], handles: Sequence[Sequence[int]]
) -> Any:
    """``frame_state`` or ``runtime_tones`` of format /2 with each entry on
    the format /1 line of its qudit (``_handles``)."""

    def entry(item: Mapping[str, Any]) -> dict[str, Any]:
        if "qudits" not in item:
            line = item.get("line")
            if line is None or not 0 <= line < len(handles):
                return dict(item)
            return {**item, "line": handles[line][0]}
        qudit = item["qudits"][0]
        return {
            k: handle_of[(item["line"], qudit)] if k == "line" else v
            for k, v in item.items()
            if k != "qudits"
        }

    if isinstance(found, Mapping):
        return {key: entry(item) for key, item in found.items()}
    return [entry(item) for item in found]


def _segments_on_handles(
    segments: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    handles: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    """*segments* of format /2 with the line of each opened by a variable
    wait the format /1 line of that wait: segment k is opened by the k-th
    barrier of the format /1 *events* (a variable wait, or a blocking wait
    for an answer)."""
    barriers = [
        e
        for e in events
        if (e["kind"] == "wait" and "length" in e)
        or (e["kind"] == "answer" and e["wait"] == "blocking")
    ]
    out = []
    for s in segments:
        if s.get("opened_by") == "wait" and 0 <= s["line"] < len(handles):
            k = s["index"] - 1
            barrier = barriers[k] if 0 <= k < len(barriers) else None
            line = (
                barrier["line"]
                if barrier is not None and barrier["line"] in handles[s["line"]]
                else handles[s["line"]][0]
            )
            s = {**s, "line": line}
        out.append(dict(s))
    return out


def _add_samples(
    events: Sequence[dict[str, Any]],
    sample_rate_ghz: float,
    clock: float,
    waveforms: _Waveforms | None = None,
    ratio: Fraction | int | None = None,
) -> list[dict[str, list[float]] | None]:
    """Give each drive and readout of *events* its envelope's samples at
    *sample_rate_ghz*, a whole multiple of the *clock* its times count; with
    *waveforms* (format /2), the samples of each of its waveforms instead,
    at *ratio* samples per cycle."""
    if ratio is None:
        per_cycles = round(sample_rate_ghz / clock)
        if per_cycles < 1 or abs(sample_rate_ghz / clock - per_cycles) > 1e-9:
            raise InvalidValueError(
                f"sample_rate_ghz={sample_rate_ghz} is not a whole multiple of the "
                f"{clock} GHz clock"
            )
        ratio = per_cycles
    # The events of one op share its waveform, so each is sampled once.
    sampled: dict[tuple[int, int], dict[str, list[float]]] = {}
    samples_of: list[dict[str, list[float]] | None] = []
    if waveforms is not None:
        samples_of = [None] * len(waveforms.table)
    for event in _played(events):
        index: int = event["waveform"] if waveforms is not None else -1
        tree = event["waveform"] if waveforms is None else waveforms.table[index]
        duration = event["duration_cycles"]
        if tree is None or duration is None:
            continue
        key = (id(tree), duration)
        if key not in sampled:
            try:
                real, imag = _sample(tree, duration, ratio)
            except ValueError as e:
                where = event.get("index", "of waveform")
                raise ValueError(f"event {where} ({event['kind']}): {e}") from None
            sampled[key] = {"re": real, "im": imag}
        if waveforms is None:
            event["samples"] = sampled[key]
        else:
            samples_of[index] = sampled[key]
    return samples_of


def _controller_index(controller: Any, count: int) -> int:
    """*controller*, checked as the index of one of *count* controllers."""
    if isinstance(controller, bool):
        raise InvalidTypeError(
            f"controller= is the index of a controller of the control system, got {controller!r}"
        )
    try:
        index = operator.index(controller)
    except TypeError:
        raise InvalidTypeError(
            f"controller= is the index of a controller of the control system, got {controller!r}"
        ) from None
    if not 0 <= index < count:
        raise InvalidValueError(
            f"controller={index}, and the program's control system has "
            + ("one controller (0)" if count == 1 else f"{count} controllers (0 to {count - 1})")
        )
    return index


def _part(
    lowered: ScheduledKernel, controller: int | None
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[int | None],
    list[list[int]],
    int,
    dict[str, Any],
]:
    """Of a program on a control system of several controllers: its lines
    and events in program cycles, each line's controller, the controllers
    taking part in each event, and the controller whose program is wanted:
    *controller*, else the only one the program uses (``ValueError`` when it
    uses more), and the program's frames (``_walk``). A controller the
    program does not use gets an empty part."""
    system = lowered.options.machine._system
    assert system is not None
    lines, events, frames, _, _ = _walk(lowered, slots=None)
    owners, _ = system._owners(lines)
    parts, _ = system._parts(events, owners)
    index = _part_index(
        controller,
        len(system.controllers),
        _known_owners(owners),
        lambda: sorted({c for part in parts for c in part}),
    )
    return lines, events, owners, parts, index, frames


def _known_owners(owners: Sequence[int | None]) -> list[int]:
    return sorted({o for o in owners if o is not None})


def _part_index(
    controller: int | None, count: int, used: list[int], calling: Callable[[], list[int]]
) -> int:
    """The controller of *count* whose part is wanted: *controller*, else
    the only one that plays a line (of *used*), else the only one that makes
    a call (*calling* gives them)."""
    if controller is not None:
        return _controller_index(controller, count)
    if len(used) > 1:
        raise InvalidValueError(
            f"the program plays lines of {len(used)} controllers ("
            + ", ".join(f"controllers[{i}]" for i in used)
            + f"); pass controller= (0 to {count - 1}) to export one controller's program"
        )
    if not used:
        # Without lines, the program is its calls.
        used = calling()
        if len(used) > 1:
            raise InvalidValueError(
                f"the program's calls are made on {len(used)} controllers ("
                + ", ".join(f"controllers[{i}]" for i in used)
                + f"); pass controller= (0 to {count - 1}) to export one controller's "
                "program"
            )
    return used[0] if used else 0


# The nested values of an event that converting it to its controller's cycles
# rewrites (``_clocks.off_grid``).
_CONVERTED = ("frame_updates", "waveform", "acquisitions")


class _Parts:
    """What the exports of each controller's part of one program share: the
    program walked in program cycles and checked against the whole control
    system, once. A program keeps it (first of ``ScheduledKernel._export_parts``)
    until every controller's part has been exported, and each export copies
    the events it takes, so that what it returns shares nothing with the
    next. Once the check fails, only the violations and what chooses the
    controller are kept."""

    __slots__ = (
        "key",
        "lines",
        "events",
        "frames",
        "owners",
        "parts",
        "scanned",
        "used",
        "calling",
        "violations",
        "tone_slots",
        "plan",
        "slot_names",
        "members",
        "played",
        "synced",
        "exported",
        "program",
        "lock",
        "split",
    )

    def __init__(self, lowered: ScheduledKernel, system: Any) -> None:
        self.key = _parts_key(lowered)
        # The export of one controller lists a split loop one group of lines
        # at a time, as format /2 writes it; its check walks it whole.
        split: list[int] | None = [] if len(system.controllers) == 1 else None
        self.lines, self.events, self.frames, _, _ = _walk(lowered, slots=None, split=split)
        self.split = bool(split and split[0])
        self.owners, _ = system._owners(self.lines)
        self.parts: list[list[int]] | None
        self.scanned: _Scanned | None
        self.parts, self.scanned = system._parts(self.events, self.owners)
        self.used = _known_owners(self.owners)
        self.calling: list[int] | None = None
        self.violations: list[str] | None = None
        self.tone_slots: Mapping[int, int] | None = None
        self.plan: _ExportPlan | None = None
        self.slot_names: dict[int, str] | None = None
        self.members: list[list[int]] = []
        self.played: list[list[dict[str, Any]]] = []
        self.synced: dict[int, dict[int, list[int]]] = {}
        self.exported: set[int] = set()
        self.program: tuple[Any, Any] | None = None
        self.lock = threading.Lock()

    def whole(self, lowered: ScheduledKernel) -> tuple[Any, Any]:
        """What each part's emulation data reads of the whole program, its
        segments and calls (``classical.wire._program``), found once."""
        with self.lock:
            if self.program is None:
                from .classical.wire import _program

                self.program = _program(lowered)
            return self.program

    def calls(self) -> list[int]:
        """The controllers that take part in the program's calls."""
        if self.calling is None:
            assert self.parts is not None
            self.calling = sorted({c for part in self.parts for c in part})
        return self.calling

    def check(self, lowered: ScheduledKernel, system: Any, clocks: Any) -> list[str]:
        """The violations of the whole control system, found once; then what
        every part needs of the whole program."""
        with self.lock:
            if self.violations is None:
                self.violations = self._checked(lowered, system, clocks)
            return self.violations

    def _checked(self, lowered: ScheduledKernel, system: Any, clocks: Any) -> list[str]:
        events = self.events
        lines, scanned = self.lines, self.scanned
        leaves = lowered._module.leaves_loops()
        if self.split or leaves:
            # A walk of every loop whole, which the checks read in order;
            # what follows a loop left at run time placed where the loop
            # runs out, next to its last round (see _export).
            lines, events, _, _, _ = _walk(lowered, not leaves, slots=None)
            scanned = None
        # The checks count each controller's events in its cycles, in place (a
        # controller on another clock, or timing in steps what is computed at
        # run time): each event's times and its frame updates' and waveform's.
        checked = events
        if clocks is not None and any(
            c.ratio != 1 or (c.grid > 1 and _computes_at_run_time(lowered))
            for c in clocks.controllers
        ):
            memo: dict[int, Any] = {}
            checked = [
                {**e, **{k: copy.deepcopy(e[k], memo) for k in _CONVERTED if k in e}}
                for e in events
            ]
        # The parts were made from a scan of the events for the controllers
        # that take each answer: the check reads it instead of scanning them
        # again, where it is given those events and not copies of them. It
        # is not kept past the check: a check made again scans.
        violations: list[str] = system._violations(
            lowered, lines, checked, clocks, (), (), True, None, None, scanned
        )
        self.scanned = None
        # What follows reads the export's events, in the walk's order (a split
        # loop one group at a time), not those the check read.
        events = self.events
        if violations:
            self.calls()
            self.lines, self.events, self.frames, self.owners, self.parts = [], [], {}, [], []
            return violations
        if system._shares:
            # From the whole program, in program cycles: a shared line is one
            # controller's, and its slots are those of every export of the
            # program.
            self.tone_slots = system._shares.flat(system, self.lines, events, lowered)
        role = lowered._role
        if role is not None:
            key = _walk_key(lowered, len(system.controllers) == 1)
            plan = _cached_plan(role, key, events)
            if plan is None:
                slots: list[int] = []
                walked = _walk(lowered, slots=slots)[0]
                plan = _export_plan(lowered, role, slots, walked, events, key)
            self.plan = plan
        count = len(system.controllers)
        self.members = [[] for _ in range(count)]
        assert self.parts is not None
        for position, part in enumerate(self.parts):
            for c in part:
                self.members[c].append(position)
        self.played = [[] for _ in range(count)]
        for line, owner in zip(self.lines, self.owners, strict=True):
            if owner is not None:
                self.played[owner].append(line)
        owners = self.owners
        for position, event in enumerate(events):
            if event["kind"] == "sync":
                synced: dict[int, list[int]] = {}
                for line in event["lines"]:
                    owner = owners[line]
                    if owner is not None:
                        synced.setdefault(owner, []).append(line)
                self.synced[position] = synced
        return violations

    def names(self, role: Any) -> dict[int, str]:
        """``_slot_names`` of the program's events with their symbols."""
        if self.slot_names is None:
            names: dict[int, str] = {}
            if role is not None and self.plan is not None:
                for event, template in zip(self.events, self.plan[1], strict=True):
                    if template is not None and "qudit" in template[0]:
                        names[event["line"]] = template[0]["qudit"]
            self.slot_names = names
        return self.slot_names


def _parts_key(lowered: ScheduledKernel) -> tuple[Any, ...]:
    """What a program's walk depends on that a program keeps, compared by
    identity: none of it is replaced once the program is made."""
    return (lowered.options, lowered.quantum_system, lowered.arguments, lowered.carriers)


_parts_lock = threading.Lock()


def _shared_parts(lowered: ScheduledKernel, system: Any) -> _Parts:
    """The ``_Parts`` of *lowered*: the one it keeps for its key, else new,
    kept when its control system has more than one controller."""
    with _parts_lock:
        held = getattr(lowered, "_export_parts", None)
    kept: _Parts | None = None if held is None else held[0]
    if kept is not None:
        key = _parts_key(lowered)
        if all(a is b for a, b in zip(kept.key, key, strict=True)):
            return kept
    shared = _Parts(lowered, system)
    if len(system.controllers) > 1:
        with _parts_lock:
            held = getattr(lowered, "_export_parts", None)
            lowered._export_parts = (shared, None if held is None else held[1])
    return shared


def _exported(lowered: ScheduledKernel, shared: _Parts, index: int, count: int) -> None:
    """Note that the part of controller *index* of *count* is exported: once
    every part is, *lowered* keeps *shared* no longer."""
    with _parts_lock:
        shared.exported.add(index)
        held = getattr(lowered, "_export_parts", None)
        if len(shared.exported) == count and held is not None and held[0] is shared:
            if held[1] is None:
                del lowered._export_parts
            else:
                lowered._export_parts = (None, held[1])


def _copied(value: Any, memo: dict[int, Any]) -> Any:
    """*value*, export data, with its dicts and lists copied; one shared by
    two values in *memo*'s copy stays shared."""
    cls = value.__class__
    if cls is dict:
        found = memo.get(id(value))
        if found is None:
            found = memo[id(value)] = {}
            for key, item in value.items():
                found[key] = _copied(item, memo)
        return found
    if cls is list:
        found = memo.get(id(value))
        if found is None:
            found = memo[id(value)] = []
            found.extend([_copied(item, memo) for item in value])
        return found
    return value


def _export_part(
    lowered: ScheduledKernel, sample_rate_ghz: float | None, controller: int | None
) -> dict[str, Any]:
    """``export`` on a control system of several controllers: the program of
    one, in its own cycles, with its lines and limits and the events it
    takes part in (see ``ControlSystem._parts``); a sync lists its lines
    alone. Line and event ids are the program's, so an event names one
    another controller plays (a readout whose outcome it is sent) by the id
    that controller's program gives it. The walk and the check of the whole
    system are shared by the exports of every controller (``_Parts``)."""
    from .classical.wire import _export as emulation

    machine = lowered.options.machine
    system = machine._system
    assert system is not None
    clocks = (lowered._generic or lowered).clocks
    count = len(system.controllers)
    shared = _shared_parts(lowered, system)
    index = _part_index(controller, count, shared.used, shared.calls)
    violations = shared.check(lowered, system, clocks)
    if violations:
        _exported(lowered, shared, index, count)
        raise _limit_error(lowered, violations)
    role = lowered._role
    plan = shared.plan
    events = shared.events
    memo: dict[int, Any] = {}
    mine: list[dict[str, Any]] = []
    for position in shared.members[index]:
        source = events[position]
        if source["kind"] == "sync":
            # A sync lists its lines alone.
            synced = shared.synced[position].get(index, ())
            event: dict[str, Any] = {
                key: list(synced) if key == "lines" else _copied(value, memo)
                for key, value in source.items()
            }
            if source.get("conditions"):
                # A sync in an arm of a branch on an answer of another
                # controller's instance: its line leaves the branch at one
                # cycle whichever arm is taken, so here the sync holds the
                # line until then with no condition (this controller does
                # not hold the answer).
                event["conditions"] = [
                    condition
                    for condition in event["conditions"]
                    if all(
                        events[answer].get("controller", index) == index
                        for answer in condition.get("answers", ())
                    )
                ]
        else:
            event = _copied(source, memo)
        if plan is not None:
            template = plan[1][position]
            if template is not None:
                symbols = template[0].copy()
                for key in template[1]:
                    symbols[key] = symbols[key][:]
                event["symbols"] = symbols
        mine.append(event)
    played = [_copied(line, memo) for line in shared.played[index]]
    own = None
    keys: dict[str, float] = {}
    if clocks is not None:
        from . import _clocks

        own = clocks.controllers[index]
        keys = _clocks.clock_keys(clocks, own)
        if own.ratio != 1 or own.grid > 1:
            alone = _clocks.ClockPlan(clocks.program_ghz, (own,), clocks.reference_clock_ghz)
            _clocks.off_grid(alone, shared.lines, mine, True, True, _computes_at_run_time(lowered))
    clock = lowered.quantum_system.clock_ghz if own is None else own.clock_ghz
    if sample_rate_ghz is not None:
        _add_samples(mine, sample_rate_ghz, clock)
    functions: frozenset[str] = frozenset(
        e["function"] for e in mine if e["kind"] in ("submit", "answer")
    )
    base = emulation(lowered, False, (index, own, functions, ()), shared.whole(lowered))
    exported = {
        "format": FORMAT,
        "quantum_system": lowered.quantum_system.name,
        "clock_ghz": clock,
        **keys,
        "controller": index,
        "schedule": lowered.options.schedule,
        "sample_rate_ghz": sample_rate_ghz,
        "qudits": sorted({line["qudit"] for line in played}),
        "lines": played,
        "events": mine,
        "segments": base["segments"],
        "calls": base["calls"],
        "links": base["links"],
        "manifest": base["manifest"],
        "limits": system.controllers[index]._as_limits(export=True),
    }
    if role is not None:
        assert plan is not None
        exported["program_id"] = role.program_id
        exported["symbols"] = _symbols(lowered, plan[0])
    frames = shared.frames
    if "runtime_tones" in frames:
        # A controller's part has the run-time tones of its lines, and no
        # frame_state.
        tones = {"runtime_tones": _copied(frames["runtime_tones"], memo)}
        exported = _with_frames(exported, tones, shared.names(role))
        if system._shares:
            assert shared.tone_slots is not None
            system._shares.framed(exported, shared.tone_slots)
    _exported(lowered, shared, index, count)
    return exported


_DEPENDENT_FIELDS = ("frequency_hz", "phase_rad", "waveform")
# The kinds of event, in either format, that name their line's qudit.
_ON_LINE = _PLAYED | {"wait", "frame_update"}


# Where a symbol's value comes from in a call: its float arguments, the
# carrier bound to a slot, or that carrier's 0-1 or readout frequency.
_ARGUMENT, _CARRIER, _NATIVE, _READOUT = range(4)


def _symbols(
    lowered: ScheduledKernel, templates: list[tuple[dict[str, Any], int, int]]
) -> list[dict[str, Any]]:
    """Every symbol of a call's module, with its value in the call: its
    float arguments, its slots (the carriers bound) and the native
    frequencies of each slot that gets a line."""
    arguments = lowered.arguments
    carriers = lowered.carriers
    found = []
    for template, source, k in templates:
        entry = template.copy()
        if source == _ARGUMENT:
            entry["value"] = arguments[k]
        elif source == _CARRIER:
            entry["value"] = carriers[k]
        elif source == _NATIVE:
            entry["value"] = lowered.quantum_system.frequencies[carriers[k]]
        else:
            target = lowered.quantum_system
            carrier = carriers[k]
            entry["value"] = target._frequency_tables(carrier + 1)[2][carrier]
        found.append(entry)
    return found


# Each symbol without its value and where the value comes from; each event's
# symbols, with the keys whose values are lists.
_ExportPlan = tuple[
    list[tuple[dict[str, Any], int, int]],
    list[tuple[dict[str, Any], tuple[str, ...]] | None],
    # Each event's kind and line (_shape).
    list[tuple[str, Any]],
]


def _symbol_plan(
    role: Any, slots: Sequence[int], lines: Sequence[Mapping[str, Any]]
) -> list[tuple[dict[str, Any], int, int]]:
    """Each symbol of a role without its value, and where the value comes
    from (see ``_symbols``). By the runtime-qudit *slots* of *lines*, a slot
    with a drive line has the frequency its 0-1 drive tone plays at
    (``s0.f01``, its ``dressed_frequency_hz``), and one with a readout line
    its readout frequency (``s0.f_ro``): the native frequency of each such
    line's tone."""
    lined = {(slot, line["role"]) for slot, line in zip(slots, lines, strict=True)}
    symbols: list[tuple[dict[str, Any], int, int]] = []
    argument = 0
    for name, kind, parameter, position in role.symbols:
        entry: dict[str, Any] = {"symbol": name, "kind": kind, "parameter": parameter}
        if position is not None:
            entry["position"] = position
        if kind == "slot":
            slot = int(name[1:])
            symbols.append((entry, _CARRIER, slot))
            if (slot, "drive") in lined:
                native = {"symbol": f"{name}.f01", "kind": "frequency", "slot": name}
                symbols.append((native, _NATIVE, slot))
            if (slot, "readout") in lined:
                native = {"symbol": f"{name}.f_ro", "kind": "frequency", "slot": name}
                symbols.append((native, _READOUT, slot))
        else:
            symbols.append((entry, _ARGUMENT, argument))
            argument += 1
    return symbols


def _named_dependencies(role: Any, found: Sequence[Sequence[Any]]) -> list[dict[str, list[str]]]:
    """The arguments of `main` each event depends on (see
    ``controller_dependencies``), as the names of their symbols by field."""
    names = [name for name, kind, _, _ in role.symbols if kind != "slot"]
    names += [f"s{k}.f01" for k in range(role.slots)]
    names += [f"s{k}.f_ro" for k in range(role.slots)]
    return [
        {
            field: [names[a] for a in arguments]
            for field, arguments in zip(_DEPENDENT_FIELDS, item, strict=True)
            if arguments
        }
        for item in found
    ]


def _structured_symbols(
    lowered: ScheduledKernel, role: Any, events: list[dict[str, Any]], slots: Sequence[int]
) -> None:
    """Gives each event of a format /2 program the symbols its fields depend
    on, as format /1 gives them; an event of a loop's body, those of any of
    its iterations. They come from the module the role compiled; a loop
    that rolls only at this call's values is ``UnsupportedError``."""
    segments = lowered.classical != ()
    # The loops the walk of this call's values walked again with, split at
    # phase changes they hold back otherwise: the module the role compiled,
    # whose values are not known, walks with the same. And the walk of an
    # export, which splits loops by the placement's ties (_walk_key).
    concrete = lowered._concrete()
    key = _walk_key(lowered, True)
    with lowered._lock:
        promoted = tuple(concrete.rolled_promoted(segments, key))
    structured = role.structured.get((promoted, key))
    if structured is None:
        with lowered._lock:
            found = lowered._module.controller_rolled_dependencies(segments, list(promoted), key)
        named = _named_dependencies(role, [item for _, _, item in found])
        structured = role.structured[(promoted, key)] = [
            (_KINDS.get(kind, kind), trips, symbols)
            for (kind, trips, _), symbols in zip(found, named, strict=True)
        ]
    place = iter(structured)

    def give(items: list[dict[str, Any]]) -> bool:
        for event in items:
            entry = next(place, None)
            kind = event["kind"]
            if entry is None or entry[0] != kind or entry[1] != event.get("trips", -1):
                return False
            symbols: dict[str, Any] = {}
            line = event.get("line")
            if kind in _ON_LINE and line is not None:
                if 0 <= line < len(slots) and slots[line] >= 0:
                    symbols["qudit"] = f"s{slots[line]}"
            for key, names in entry[2].items():
                symbols[key] = names[:]
            if symbols:
                event["symbols"] = symbols
            if kind == "loop" and not give(event["body"]):
                return False
        return True

    if not give(events) or next(place, None) is not None:
        raise UnsupportedError(
            "format /2 cannot name the symbols of this call: a loop repeats only at "
            "its values; export version 1 for it"
        )


def _export_plan(
    lowered: ScheduledKernel,
    role: Any,
    slots: Sequence[int],
    lines: Sequence[Mapping[str, Any]],
    events: list[dict[str, Any]],
    key: Any,
) -> _ExportPlan:
    """What a role's exports share, built once per role and walk (*key*,
    ``_walk_key``) from a call's *events*, its *lines* and their
    runtime-qudit *slots*: the walk of what the events depend on splits
    loops as the export's walk does."""
    symbols = _symbol_plan(role, slots, lines)
    dependencies = role.dependencies.get(key)
    if dependencies is None:
        with lowered._lock:
            found = lowered._module.controller_dependencies(key)
        named = _named_dependencies(role, [item for _, _, item in found])
        dependencies = role.dependencies[key] = [
            (kind, line, symbols_of)
            for (kind, line, _), symbols_of in zip(found, named, strict=True)
        ]
    aligned = _aligned(dependencies, events)
    templates: list[tuple[dict[str, Any], tuple[str, ...]] | None] = []
    for index, event in enumerate(events):
        template: dict[str, Any] = {}
        line = event["line"]
        if event["kind"] in _ON_LINE and line is not None:
            if 0 <= line < len(slots) and slots[line] >= 0:
                template["qudit"] = f"s{slots[line]}"
        if aligned:
            template.update(dependencies[index][2])
        lists = tuple(k for k, v in template.items() if type(v) is list)
        templates.append((template, lists) if template else None)
    plan: _ExportPlan = (symbols, templates, _shape(events))
    role.export_plan[key] = plan
    return plan


def _aligned(
    dependencies: Sequence[tuple[str, int, Any]], events: Sequence[Mapping[str, Any]]
) -> bool:
    """Whether each event takes what the event of the walk in its place
    depends on: the same kind of event, on the same line (none: -1 in the
    walk, ``None`` in the export)."""
    return len(dependencies) == len(events) and all(
        kind == event["kind"]
        and (kind not in _ON_LINE or line == event["line"] or (line < 0 and event["line"] is None))
        for (kind, line, _), event in zip(dependencies, events, strict=True)
    )


def _shape(events: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
    """Each event's kind and line: what a role's plan is laid out by."""
    return [(event["kind"], event["line"]) for event in events]


def _cached_plan(role: Any, key: Any, events: Sequence[Mapping[str, Any]]) -> _ExportPlan | None:
    """The plan of *role* for walk *key*, if laid out as *events* are."""
    plan: _ExportPlan | None = role.export_plan.get(key)
    if plan is None or len(plan[1]) != len(events):
        return None
    # Each event's kind and line, compared in place: nothing built per export.
    for (kind, line), event in zip(plan[2], events, strict=True):
        if kind != event["kind"] or line != event["line"]:
            return None
    return plan


def _walk_key(lowered: ScheduledKernel, split: bool) -> Any:
    """What the walk of an export of *lowered* splits loops by: ``None`` for
    a walk that splits none, else its ties (``_tied``; none: empty)."""
    if not split:
        return None
    return _tied(lowered) or ((), ())


# ── Checks ───────────────────────────────────────────────────────────────────


def _memory(limits: Controller) -> tuple[int, int, bool, bool, list[str], bool]:
    """The waveform memory of *limits* as the native check takes it:
    (samples, granule, shared, scaling, synthesized shapes, hold)."""
    samples = -1 if limits.waveform_memory_samples is None else limits.waveform_memory_samples
    shared = limits.waveform_memory is WaveformMemoryScope.SHARED
    return samples, 1, shared, True, [], False


def _walks_every(
    lowered: ScheduledKernel, limits: Controller, clocks: _clocks.ClockPlan | None
) -> bool:
    """Whether a check of *limits* walks every execution rather than a walk
    that summarizes loops: for calls that hold the lines, and for update
    buses with a violation to list, which the summarizing walk, without
    frame updates, cannot. On one clock the native check says whether
    there is one (``_bus_fast``); a call binds a runtime qudit's bus."""
    if limits.blocks_on_calls:
        return True
    if not limits.update_buses:
        return False
    if not _one_clock(clocks) or (lowered._role is not None and lowered._role.slots > 0):
        return True
    return bool(_bus_fast(lowered, lowered._concrete(), limits))


def _checks_natively(limits: Controller, clocks: _clocks.ClockPlan | None) -> bool:
    """Whether the native check counts every limit of *limits* on *clocks*;
    it is given the cycles after their offsets that windows open on
    (``_acquire_offsets.lease_cycles``)."""
    return (
        _one_clock(clocks)
        and not (limits.max_pulses is not None and limits._runs_loops)
        and not limits.blocks_on_calls
    )


def _returns_on(limits: Controller) -> bool:
    """Whether a readout line of *limits* states return delays. Only a
    process that has made a controller has loaded ``_system``, which holds
    the classes of such lines (``_acquire_offsets``); it is not loaded for
    this."""
    system = sys.modules.get("cudaq_pulse._system")
    if system is None or not system._RETURNING:
        return False
    return not system._RETURNING.isdisjoint(map(type, limits.readout_lines))


def _native_check(
    lowered: ScheduledKernel, limits: Controller, unresolved: list[str] | None = None
) -> list[str]:
    """The limits *lowered* exceeds as the native check finds them: a loop
    whose iterations repeat is checked once, its first iterations and its
    last standing for all of them, so a violation inside it is reported
    once. With *unresolved*, a tone or waveform whose value is not known yet
    counts only if the limit is exceeded whatever its value; a limit that
    only some values exceed is appended to *unresolved*."""
    num, den = _samples_per_own_cycle(limits, lowered.quantum_system.clock_ghz)
    module = lowered._concrete()
    late: dict[int, int] = {}
    if limits.detectors and _returns_on(limits):
        from ._acquire_offsets import lease_cycles

        late = lease_cycles(limits, None, lowered.quantum_system.clock_ghz, lowered) or {}
    with lowered._lock:
        violations, maybe = module.controller_check(
            limits.instruction_cycles,
            limits.instruction_cycles + limits.min_idle_cycles,
            num,
            den,
            _memory(limits),
            -1 if limits.max_frequencies_per_line is None else limits.max_frequencies_per_line,
            -1 if limits.max_pulses is None else limits.max_pulses,
            dict(limits.detectors),
            limits.detector_recovery_cycles,
            limits.feedback_latency_cycles,
            limits.supports_timeouts,
            [fn.name for fn in lowered.classical if fn.latency_mode == "timeout"],
            unresolved is not None,
            **({"detector_late": late} if late else {}),
        )
    found: list[str] = violations
    if maybe and unresolved is not None:
        # Each under its own label: "tone frequencies or waveform memory",
        # "acquisition windows".
        unresolved.extend(maybe)
    # Any found sends the check to its walk, which counts the amplitudes too.
    if limits.max_amplitude is not None and not found:
        found.extend(_amplitude_violations(lowered, module, limits.max_amplitude, unresolved))
    if _checks_pulse_lengths(limits) and not found:
        found.extend(_pulse_length_violations(lowered, module, limits))
    # A value a call sets is an update here; the walk tells it apart.
    if limits.update_buses and not found:
        found.extend(_bus_fast(lowered, module, limits))
    return found


def _found_natively(
    lowered: ScheduledKernel, limits: Controller, unresolved: list[str] | None = None
) -> bool:
    """Whether *lowered* exceeds a limit of *limits* (``_checks_natively``):
    a check then lists its violations, one per execution, from a walk."""
    if _native_check(lowered, limits, unresolved):
        return True
    return (
        limits is not lowered.options.machine.controller
        and _sample_rates(lowered, limits) is not None
    )


def _limit_violations(
    lowered: ScheduledKernel,
    limits: Controller,
    clocks: _clocks.ClockPlan | None,
    walked: tuple[Any, Any, Any, Any, Any] | None = None,
    unresolved: list[str] | None = None,
) -> Sequence[str]:
    """The limits a call's schedule exceeds, as ``_violations`` finds them,
    one per execution. On one clock, without limits the native check does
    not count, the native check says whether there are any. They are listed
    from the events of *walked* (``_walk``'s format /1, in the controller's
    cycles), else of a walk made here that has a long rolled loop whose
    iterations repeat once (``_loops``).

    With *unresolved*, a tone or waveform whose value is not known yet
    counts only if the limit is exceeded whatever its value; a limit that
    only some values exceed is appended to *unresolved*."""
    if _checks_natively(limits, clocks):
        maybe: list[str] | None = None if unresolved is None else []
        if not _found_natively(lowered, limits, maybe):
            if unresolved is not None and maybe:
                unresolved.extend(maybe)
            if not (lowered.classical and limits.min_idle_cycles > 1):
                return []
            # As in _compile_check: the longer lengths of the waits whose
            # length a run gives, which the native check does not measure.
            from ._run_time_spacing import after_native

            spaced = after_native(lowered, limits, clocks)
            if spaced is not None:
                return spaced
    if walked is not None:
        lines, events, _, off, problems = walked
        return _violations(lowered, events, limits, lines, clocks, off, problems, True, unresolved)
    repeats: list[tuple[int, ...]] = []
    for unsynced in (True, False):
        periods: list[tuple[int, int, int]] | None = [] if unsynced else None
        lines, events, _, off, problems = _walk(
            lowered,
            unresolved is None,
            _native_clock(clocks),
            False,
            # Held lines are checked call by call, every iteration walked.
            summary=None if _walks_every(lowered, limits, clocks) else (repeats, periods),
        )
        if not repeats:
            break
        from ._loops import UnsyncedError, violations

        if problems:
            # A summarizing walk's problems name only the copies it plays.
            lines, events, _, off, problems = _walk(
                lowered, unresolved is None, _native_clock(clocks), False
            )
            break
        own = _native_clock(clocks)
        try:
            return violations(
                lowered, events, repeats, limits, lines, unresolved, None, periods or (), own, off
            )
        except UnsyncedError:
            repeats = []
    return _violations(lowered, events, limits, lines, clocks, off, problems, False, unresolved)


def _exclusive(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two events lie in different arms of one branch execution. A
    walk numbers each execution of a branch apart, so the events of one
    branch id are of one execution, a loop in an arm or not; a summarizing
    walk's copies of a loop share its body's ids, and its callers compare
    only events of one copy (``_loops._Pairs``)."""
    if not a["conditions"] or not b["conditions"]:
        return False
    arms = {c["branch"]: c["arm"] for c in a["conditions"]}
    for c in b["conditions"]:
        arm = arms.get(c["branch"])
        if arm is not None and arm != c["arm"]:
            return True
    return False


_STARTED = operator.itemgetter("start_cycles", "index")


def _holder(event: Mapping[str, Any]) -> str:
    """What holds a detector in *event*, as a violation names it: a readout,
    or the acquisition windows of a probe, which are one acquisition."""
    if event["kind"] != "probe":
        return "the readout"
    if len(event["acquisitions"]) > 1:
        return "the acquisition windows"
    return "the acquisition window"


def _lease(event: Mapping[str, Any], late: int = 0) -> Mapping[str, Any] | None:
    """Timed probe *event* with the cycles its acquisition windows hold its
    qudit's detector as its start and end. The windows of a probe are one
    acquisition: they hold the detector from the first one's start to the
    last one's end, and the recovery follows the last; each opens *late*
    cycles after its offset, its qudit's return delay
    (``_acquire_offsets.lease_cycles``). ``None`` for a probe
    without windows, which holds no detector, or one that is not timed
    (another controller's); *event* itself when a window's offset or length
    is not known (``_unknown_window``)."""
    windows = event.get("acquisitions")
    start = event["start_cycles"]
    if not windows or start is None or event["end_cycles"] is None:
        return None
    first = last = None
    for w in windows:
        offset, length = w["offset_cycles"], w["window_cycles"]
        if offset is None or length is None:
            return event
        first = offset if first is None else min(first, offset)
        last = offset + length if last is None else max(last, offset + length)
    assert first is not None and last is not None
    start += late
    return {**event, "start_cycles": start + first, "end_cycles": start + last}


def _windows_known(event: Mapping[str, Any]) -> bool:
    """Whether the program's values give the offset and the length of each
    acquisition window of probe *event*."""
    return all(
        w["offset_cycles"] is not None and w["window_cycles"] is not None
        for w in event["acquisitions"]
    )


# What follows where a probe whose windows are not known starts, in its
# violation (``_unknown_window``).
_UNKNOWN_WINDOW = (
    " has an offset or a length known only when the program runs; the controller "
    "holds a detector only for windows whose place the program's values give"
)


def _unknown_window(detector: int, event: Mapping[str, Any]) -> str:
    """The violation of probe *event* on *detector* with a window whose
    offset or length the program's values do not give: it is known only
    when the program runs, and a controller holds a detector only for
    windows it knows. A check before the values are bound waits for them
    instead."""
    return (
        f"detector {detector}: the acquisition window of qudit {event['qudit']} anchored at "
        f"{event['start_cycles']}{_UNKNOWN_WINDOW}"
    )


def _early_windows(
    events: Sequence[Mapping[str, Any]],
    unresolved: list[str] | None,
    mine: Callable[[int], bool] | None = None,
) -> list[str]:
    """The acquisition windows of the timed probes of *events* (those
    *mine* gives, when given) that start before the program's first cycle,
    as the program's values place them: the scheduler and pulse-verify see
    offsets that are constants only. With *unresolved*, a window whose
    offset is not known yet is noted there instead; when one is not known
    once the values are bound, the program places it when it runs, and the
    detector check alone reads it."""
    found: list[str] = []
    for k, probe in enumerate(getattr(events, "raw", events)):
        if probe["kind"] != "probe" or (mine is not None and not mine(k)):
            continue
        event = events[k]
        start = event["start_cycles"]
        if start is None or event["end_cycles"] is None:
            continue
        for w in event.get("acquisitions", ()):
            offset = w["offset_cycles"]
            if offset is None:
                if unresolved is not None and "acquisition windows" not in unresolved:
                    unresolved.append("acquisition windows")
            elif start + offset < 0:
                found.append(
                    f"the acquisition window of qudit {event['qudit']} at {start + offset} "
                    f"starts before the program's first cycle: its probe starts at {start} "
                    f"and the offset is {offset}"
                )
    return found


def _pairs(
    events: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Each event with the latest earlier event it can follow on one path:
    for an event without conditions, the one before it."""
    ordered = sorted(events, key=_STARTED)
    pairs = []
    for k in range(1, len(ordered)):
        event = ordered[k]
        if not event["conditions"]:
            pairs.append((ordered[k - 1], event))
            continue
        for j in range(k - 1, -1, -1):
            if not _exclusive(ordered[j], event):
                pairs.append((ordered[j], event))
                break
    return pairs


def _busy(
    events: Sequence[Mapping[str, Any]], hold: int
) -> list[tuple[Mapping[str, Any], Mapping[str, Any], int]]:
    """Each readout or acquisition of *events* (``_lease``), those of one
    detector, that starts while an earlier one holds the detector on a path
    they share, with that one and when it frees the detector: its end plus
    *hold*. Readouts and acquisitions of different lines overlap in time,
    so one is held against every earlier one that is not in another arm of
    a branch it is in, and is listed with the one that frees the detector
    last (of several, the first started)."""
    from bisect import bisect_left, insort

    found = []
    # The readout without conditions that frees the detector last: it is on
    # every path, so what it outlasts is never looked at again.
    last: Mapping[str, Any] | None = None
    free = -1
    # The readouts with conditions that free the detector later than it, the
    # longest held first: (minus when, its place in start order, readout).
    later: list[tuple[int, int, Mapping[str, Any]]] = []
    for order, event in enumerate(sorted(events, key=_STARTED)):
        start = event["start_cycles"]
        conditional = event["conditions"]
        if later:
            for held, _, previous in later:
                if -held <= start:
                    break
                if not conditional or not _exclusive(previous, event):
                    found.append((previous, event, -held))
                    break
            else:
                if free > start and last is not None:
                    found.append((last, event, free))
        elif free > start and last is not None:
            found.append((last, event, free))
        end = event["end_cycles"] + hold
        if end <= free:
            continue
        if conditional:
            insort(later, (-end, order, event))
        else:
            last, free = event, end
            if later:
                del later[bisect_left(later, (-end, order)) :]
    return found


def _violations(
    lowered: ScheduledKernel,
    events: Sequence[dict[str, Any]],
    limits: Controller,
    lines: Sequence[Mapping[str, Any]],
    clocks: _clocks.ClockPlan | None,
    off: Sequence[tuple[int, int, int]] = (),
    run_time: Sequence[str] = (),
    waveforms: bool = True,
    unresolved: list[str] | None = None,
    natives: Sequence[int] | None = None,
    *,
    held: bool = True,
    timed: Sequence[Mapping[str, Any]] | None = None,
    answers: Sequence[Mapping[str, Any]] | None = None,
    updates: Sequence[Mapping[str, Any]] | None = None,
    peaks: dict[str, float | None] | None = None,
    plan: _clocks.ClockPlan | None = None,
) -> list[str]:
    """The limits *events* exceed. With *clocks*, the events are in the
    controller's own cycles: the native walk's, with *off* its line events
    off the grid and *run_time* the violations of what they compute at run
    time, or else (lines on several controllers) converted here in place,
    their waveforms too unless *waveforms* is false (the limits count
    waveforms alike either way). With *unresolved*, a tone or waveform
    whose value is not known yet counts only if the limit is exceeded
    whatever its value; a limit that only some values exceed is appended to
    *unresolved* instead, to be checked with them. *natives* has, by event
    index, the qudit argument whose native frequency the event plays, or -1.
    *held* false leaves the lines held by calls to the caller, which knows
    the controller each call holds. *timed* and *answers*, when the caller
    has them, are the timed drives and readouts of *events* and its answers,
    in order; then only the update-bus check reads all of *events*, or only
    *updates*, the frame updates, drives and readouts of *events* on the
    controller's lines, when the caller has them. *peaks* holds the sampled
    peak of each envelope (``_over_amplitude``), shared with the checks of
    other controllers of the same events. *plan*, from a control system
    whose events come in each controller's own cycles without *clocks*,
    says whose cycles a return delay counts in."""
    if clocks is None:
        found = []
    else:
        from . import _clocks

        if clocks.owners is None:
            found = _clocks.off_grid_messages(clocks.controllers[0], lines, events, off)
            found.extend(run_time)
        else:
            found = _clocks.off_grid(
                clocks, lines, events, True, waveforms, _computes_at_run_time(lowered)
            )
    if timed is None:
        timed = [e for e in events if e["kind"] in _PLAYED and e["end_cycles"] is not None]
    if answers is None:
        answers = () if limits.supports_timeouts else [e for e in events if e["kind"] == "answer"]
    if limits.max_pulses is not None and len(timed) > limits.max_pulses:
        found.extend(_event_count(timed, limits.max_pulses, limits._runs_loops))
    by_line: dict[int, list[Mapping[str, Any]]] = {}
    for event in timed:
        by_line.setdefault(event["line"], []).append(event)
    issue, gap = limits.instruction_cycles, limits.instruction_cycles + limits.min_idle_cycles
    num, den = _samples_per_own_cycle(limits, lowered.quantum_system.clock_ghz)
    shared = limits.waveform_memory is WaveformMemoryScope.SHARED
    stored: dict[Any, int] = {}
    unknown_stored = 0
    if peaks is None:
        peaks = {}
    if lowered.classical and limits.min_idle_cycles > 1:
        # A wait whose length a run gives can start two operations of a line
        # further apart than the lowest lengths do.
        from ._run_time_spacing import unrolled

        found.extend(unrolled(lowered, clocks, lines, by_line, issue, gap))
    for line, items in sorted(by_line.items()):
        for previous, event in _pairs(items):
            distance = event["start_cycles"] - previous["start_cycles"]
            if distance != issue and distance < gap:
                found.append(
                    f"line {line}: {event['kind']} at {event['start_cycles']} starts "
                    f"{distance} cycles after the {previous['kind']} at "
                    f"{previous['start_cycles']}; the controller "
                    f"needs exactly {issue} or at least {gap}"
                )
        if limits.max_frequencies_per_line is not None:
            tones = {e["frequency_hz"] for e in items if e.get("frequency_hz") is not None}
            if len(tones) > limits.max_frequencies_per_line:
                found.append(
                    f"line {line}: {len(tones)} tone frequencies; the controller holds "
                    f"{limits.max_frequencies_per_line} per line"
                )
            elif unresolved is not None:
                unknown = [e for e in items if e.get("frequency_hz") is None]
                if natives is None:
                    count = len(unknown)
                else:
                    # A runtime qudit's own frequency is one tone however
                    # often it plays: an upper bound for every placement.
                    keys = [natives[e["index"]] for e in unknown]
                    count = len({k for k in keys if k >= 0}) + keys.count(-1)
                if len(tones) + count > limits.max_frequencies_per_line:
                    unresolved.append(f"line {line}: tone frequencies")
        if limits.max_amplitude is not None:
            found.extend(
                _over_amplitude(lines[line], items, limits.max_amplitude, unresolved, peaks)
            )
        if _checks_pulse_lengths(limits):
            for e in items:
                duration = e["end_cycles"] - e["start_cycles"]
                violation = _pulse_length(lines[line], e["kind"], duration, limits)
                if violation is not None:
                    found.append(f"{violation[0]}{e['start_cycles']}{violation[1]}")
        if limits.waveform_memory_samples is not None:
            shapes = stored if shared else {}
            unknown_samples = 0
            for e in items:
                key = shape_key(e.get("waveform"))
                samples = -(-e["duration_cycles"] * num // den)
                if key is not None:
                    shapes[(key, e["duration_cycles"])] = samples
                elif unresolved is not None:
                    unknown_samples += samples
                else:
                    shapes[("event", e["index"])] = samples
            used = sum(shapes.values())
            if not shared and used > limits.waveform_memory_samples:
                found.append(
                    f"line {line}: its waveforms take {used} samples; the controller's "
                    f"waveform memory holds {limits.waveform_memory_samples}"
                )
            elif not shared and unresolved is not None:
                if used + unknown_samples > limits.waveform_memory_samples:
                    unresolved.append(f"line {line}: waveform memory")
            unknown_stored += unknown_samples
    if shared and limits.waveform_memory_samples is not None:
        used = sum(stored.values())
        if used > limits.waveform_memory_samples:
            found.append(
                f"its waveforms take {used} samples; the controller's shared waveform "
                f"memory holds {limits.waveform_memory_samples}"
            )
        elif unresolved is not None and used + unknown_stored > limits.waveform_memory_samples:
            unresolved.append("waveform memory")
    if lowered._module.holds_probes():
        found.extend(_early_windows(events, unresolved))
    if limits.detectors:
        by_acquirer: dict[int, list[Mapping[str, Any]]] = {}
        held_by: Iterable[Mapping[str, Any]] = timed
        if lowered._module.holds_probes():
            # The windows of a probe hold the detector, not the probe. The
            # probes are found among the raw events, so that a control
            # system's view of them (another controller's untimed) copies
            # none of the other events.
            leased: list[Mapping[str, Any]] = []
            late = None
            if _returns_on(limits):
                from ._acquire_offsets import lease_cycles

                # On several controllers the events come here in each one's own
                # cycles without *clocks*; the system's *plan* says whose.
                late = lease_cycles(
                    limits,
                    clocks if clocks is not None else plan,
                    lowered.quantum_system.clock_ghz,
                    lowered,
                )
            for k, probe in enumerate(getattr(events, "raw", events)):
                if probe["kind"] != "probe" or probe["qudit"] not in limits.detectors:
                    continue
                lease = _lease(events[k], late.get(probe["qudit"], 0) if late else 0)
                if lease is None:
                    continue
                if not _windows_known(lease):
                    if unresolved is not None:
                        unresolved.append("detectors")
                    else:
                        found.append(_unknown_window(limits.detectors[probe["qudit"]], lease))
                    continue
                leased.append(lease)
            held_by = [*timed, *leased]
        for event in held_by:
            if event["kind"] in ("readout", "probe") and event["qudit"] in limits.detectors:
                by_acquirer.setdefault(limits.detectors[event["qudit"]], []).append(event)
        for detector, items in sorted(by_acquirer.items()):
            for previous, event, free in _busy(items, limits.detector_recovery_cycles):
                found.append(
                    f"detector {detector}: {_holder(event)} of qudit {event['qudit']} "
                    f"at {event['start_cycles']} starts before the detector is free at {free} "
                    f"({_holder(previous)} of qudit {previous['qudit']} at "
                    f"{previous['start_cycles']})"
                )
    if limits.update_buses:
        on_lines = events if updates is None else updates
        found.extend(_bus_violations(lowered, on_lines, limits, lines, clocks, unresolved))
    if limits.feedback_latency_cycles:
        for event in timed:
            for condition in event["conditions"]:
                for ref in condition["readouts"]:
                    readout = events[ref]
                    end = readout["end_cycles"]
                    if end is None:
                        continue
                    what = "readout"
                    if readout["kind"] == "probe":
                        # A branch on a window: ready when the windows of the
                        # probe it reads end, before or after the probe's end.
                        what = "window"
                        read = condition.get("measurements", ())
                        ends = [
                            readout["start_cycles"] + a["offset_cycles"] + a["window_cycles"]
                            for a in readout.get("acquisitions", ())
                            if a["index"] in read and a["offset_cycles"] is not None
                        ]
                        end = max(ends, default=end)
                    ready = end + limits.feedback_latency_cycles
                    if event["start_cycles"] < ready:
                        found.append(
                            f"line {event['line']}: the {event['kind']} at {event['start_cycles']} "
                            f"depends on the {what} ending at {end}; the "
                            f"controller needs {limits.feedback_latency_cycles} cycles of feedback "
                            f"latency (start at {ready} or later; schedule with rcp and "
                            "readout_latency_cycles >= feedback_latency_cycles)"
                        )
    if not limits.supports_timeouts:
        functions = {fn.name: fn for fn in lowered.classical}
        for event in answers:
            fn = functions.get(event["function"])
            if event["wait"] == "timeout" or (fn is not None and fn.latency_mode == "timeout"):
                found.append(
                    f"the wait for {event['function']} at {event['start_cycles']} has a timeout; "
                    "the controller cannot stop waiting for an answer, so take it with "
                    "result() (no timeout)"
                )
    if held and limits.blocks_on_calls:
        found.extend(_held(lowered))
    return found


def _held(lowered: ScheduledKernel) -> list[str]:
    """The drives and readouts of *lowered* that play while one of its
    calls is out, from its submission until its answer is due, for a
    controller that blocks on calls; in program cycles."""
    if not lowered.classical or not lowered.scheduled:
        return []
    events = _walk(lowered, values=False)[1]
    return [
        _held_text(submit, call, event)
        for submit, call, event in _played_while_out(events, lowered.classical_report())
    ]


# How far apart two phases may be and still be the same, in radians.
_PHASE_TOLERANCE = 1e-6


def _bus_violations(
    lowered: ScheduledKernel,
    events: Sequence[Mapping[str, Any]],
    limits: Controller,
    lines: Sequence[Mapping[str, Any]],
    clocks: _clocks.ClockPlan | None,
    unresolved: list[str] | None,
) -> list[str]:
    """The updates (``_updates``) on one of ``limits.update_buses`` that
    start less than its ``cycles_per_update`` after the update before them
    on the bus, on one path; *events* as ``_violations`` takes them. With
    *unresolved*, a bus whose updates need the call's values is noted there
    instead."""
    if clocks is not None and clocks.owners is None:
        clock_ghz = clocks.controllers[0].clock_ghz
    else:
        clock_ghz = lowered.quantum_system.clock_ghz
    clashes = _bus_clashes(lowered.quantum_system, events, limits, lines, clock_ghz, unresolved)
    return [_clash_text(limits, *clash) for clash in clashes]


def _clash_text(
    limits: Controller,
    index: int,
    previous: Mapping[str, Any],
    event: Mapping[str, Any],
    gap: int,
) -> str:
    bus = limits.update_buses[index]
    return (
        f"update bus {index} ({bus._named()}): the {event['kind']} on line "
        f"{event['line']} at {event['start_cycles']} updates its tone {gap} cycles "
        f"after the {previous['kind']} on line {previous['line']} at "
        f"{previous['start_cycles']}; the bus carries one update per "
        f"{bus.cycles_per_update} cycles (Controller.update_buses)"
    )


def _bus_clashes(
    target: QuantumSystem,
    events: Sequence[Mapping[str, Any]],
    limits: Controller,
    lines: Sequence[Mapping[str, Any]],
    clock_ghz: float,
    unresolved: list[str] | None,
    cycles: Sequence[int] | None = None,
) -> list[tuple[int, Mapping[str, Any], Mapping[str, Any], int]]:
    """(bus, previous, update, gap) for each update on one of
    ``limits.update_buses`` that starts less than its *cycles* (by bus;
    else its ``cycles_per_update``) after the update before it on the bus,
    on one path, in time order on each bus; *events* in cycles of
    *clock_ghz*, of a program on quantum system *target*."""
    # A controller that lists its lines plays only those.
    plays = {(line._role, q) for line in limits._all_lines for q in line.qudits}
    bus_of = {}
    for line in lines:
        handle = (line["role"], line["qudit"])
        if line["qudit"] < 0 and unresolved is not None:
            # Which bus a runtime qudit's line is on, each call says.
            unresolved.append("update buses")
            return []
        if plays and handle not in plays:
            continue
        for index, bus in enumerate(limits.update_buses):
            if handle in bus._lines:
                bus_of[line["line"]] = index
    if not bus_of:
        return []
    updates = _updates(target, events, lines, bus_of, clock_ghz, unresolved)
    if updates is None:
        return []
    if cycles is None:
        cycles = [bus.cycles_per_update for bus in limits.update_buses]
    by_bus: list[list[Mapping[str, Any]]] = [[] for _ in limits.update_buses]
    for e in updates:
        by_bus[bus_of[e["line"]]].append(e)
    found = []
    for index, on_bus in enumerate(by_bus):
        for previous, event in _pairs(on_bus):
            gap = event["start_cycles"] - previous["start_cycles"]
            if gap < cycles[index]:
                found.append((index, previous, event, gap))
    return found


# A rolled loop of more trips is played at iterations 0, 1, 2 and its last
# two only (``_bus_fast``).
_SUMMARY_TRIPS = 5


def _bus_fast(lowered: ScheduledKernel, module: Any, limits: Controller) -> list[str]:
    """``_bus_violations`` on one clock, on the format /2 walk of *module*,
    each loop it keeps rolled (each tone's frequency the same in every
    iteration, its phase one step on) played at iterations 0, 1, 2 and its
    last two. Whether a pulse is an update depends only on the pulse before
    it on its line, and a clash only on the update before it on its bus;
    from iteration 1 on, both are those of the iteration before, shifted by
    one period and one phase step, so iterations 1 and 2 clash as every
    later one does, iteration 0 is the entry and the last two what follows
    the loop follows. It finds a violation if any execution has one; a
    caller lists them all from a walk of every execution."""
    with lowered._lock:
        found_lines, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, False, True, _Waveforms(), exportable=False
        )
    lines = [{"line": i, "role": r, "qudit": q} for i, (r, q) in enumerate(found_lines)]
    played: list[dict[str, Any]] = []
    _copies(events, played, 0, ())
    clock_ghz = lowered.quantum_system.clock_ghz
    clashes = _bus_clashes(lowered.quantum_system, played, limits, lines, clock_ghz, None)
    return [_clash_text(limits, *clash) for clash in clashes]


def _copies(
    events: Sequence[Mapping[str, Any]],
    out: list[dict[str, Any]],
    shift: int,
    trips: tuple[int, ...],
) -> None:
    """The format /2 *events* as format /1 events into *out*, each rolled
    loop at the iterations ``_bus_fast`` plays: shifted *shift* cycles, at
    iteration *trips* of each rolled loop around them (outermost first)."""
    for event in events:
        kind = event["kind"]
        if kind == "loop":
            count = event["trips"]
            picked: Iterable[int] = (
                range(count) if count <= _SUMMARY_TRIPS else (0, 1, 2, count - 2, count - 1)
            )
            for k in picked:
                _copies(event["body"], out, shift + k * event["period_cycles"], (*trips, k))
            continue
        start = event.get("start_cycles")
        copy: dict[str, Any] = {
            "kind": _FLAT_KINDS.get(kind, kind),
            "index": len(out),
            "line": event.get("line"),
            "start_cycles": None if start is None else start + shift,
            "conditions": event.get("conditions", []),
            "iteration": _iteration(event.get("iteration", []), trips),
        }
        duration = event.get("duration_cycles")
        copy["end_cycles"] = None if start is None or duration is None else start + shift + duration
        tones = event.get("tones")
        if tones is not None:
            tone = tones[0] if len(tones) == 1 else {}
            phase = tone.get("phase_rad")
            if phase is not None:
                steps = tone.get("phase_step_rad", ())
                phase += sum(k * step for k, step in zip(trips, steps, strict=False))
            copy["frequency_hz"] = tone.get("frequency_hz")
            copy["phase_rad"] = phase
        out.append(copy)


def _stepped(phase: float, steps: float) -> float:
    """*phase* moved on by *steps*, in (-pi, pi] as an export lists a phase.
    The sum is made in double: it is the listed phase of that iteration,
    modulo a turn, up to the rounding of the product of the iteration and
    the step. The double nearest -pi is a little more than -pi: a sum that
    is that double is kept, and one taken there from beyond (-pi, pi] is
    listed as pi."""
    total = phase + steps
    moved = math.remainder(total, 2.0 * math.pi)
    return math.pi if moved == -math.pi and total != moved else moved


def _iteration(given: Sequence[int | None], copies: tuple[int, ...]) -> list[int]:
    """An event's iteration in format /2, a rolled loop's ``None``, with the
    rolled loops' iterations *copies* in their places."""
    rolled = iter(copies)
    return [next(rolled, 0) if k is None else k for k in given]


def _updates(
    target: QuantumSystem,
    events: Sequence[Mapping[str, Any]],
    lines: Sequence[Mapping[str, Any]],
    bus_of: Mapping[int, int],
    clock_ghz: float,
    unresolved: list[str] | None,
) -> list[Mapping[str, Any]] | None:
    """The events on the lines of *bus_of* that update their line's tone:
    each frame update, and each drive or readout whose frequency, or whose
    phase other than as its tone runs on, differs from that of the drive or
    readout before it on its line, on one path; the first on a line is set
    before the shot. A frequency or phase known only at run time is an
    update. With *unresolved*, ``None`` when one waits for the call's
    values, after noting it there."""
    played: dict[int, list[Mapping[str, Any]]] = {}
    found = []
    for event in events:
        line = event.get("line")
        if line is None or line not in bus_of:
            continue
        if event["kind"] == "frame_update":
            found.append(event)
        elif event["kind"] in _PLAYED and event["end_cycles"] is not None:
            played.setdefault(line, []).append(event)
            if unresolved is not None and None in (event["frequency_hz"], event["phase_rad"]):
                unresolved.append("update buses")
                return None
    reached = [lines[line]["qudit"] for line in played]
    _, drive, readout = target._frequency_tables(max(reached, default=-1) + 1)
    for line, items in played.items():
        qudit = lines[line]["qudit"]
        table = drive if lines[line]["role"] == "drive" else readout
        native = None if qudit < 0 else table[qudit]
        found.extend(
            event
            for previous, event in _pairs(items)
            if _retunes(previous, event, native, clock_ghz)
        )
    return found


def _retunes(
    previous: Mapping[str, Any], event: Mapping[str, Any], native: float | None, clock_ghz: float
) -> bool:
    """Whether drive or readout *event* plays another tone than *previous*,
    the one before it on its line: another frequency, or a phase the tone
    does not reach by running on. A tone at its frame's frequency keeps its
    phase; one retuned from its line's *native* frequency gains phase at the
    detuning."""
    before, after = previous["frequency_hz"], event["frequency_hz"]
    if before is None or after is None or before != after:
        return True
    if previous["phase_rad"] is None or event["phase_rad"] is None:
        return True
    turned = event["phase_rad"] - previous["phase_rad"]
    if _same_angle(turned, 0.0):
        return False
    if native is None:
        return True
    seconds = (event["start_cycles"] - previous["start_cycles"]) / clock_ghz * 1e-9
    return not _same_angle(turned, 2.0 * math.pi * (after - native) * seconds)


def _same_angle(a: float, b: float) -> bool:
    off = math.remainder(a - b, 2.0 * math.pi)
    return abs(off) < _PHASE_TOLERANCE


def _played_while_out(
    events: Sequence[Mapping[str, Any]],
    calls: Sequence[ClassicalCall],
    holds: Callable[[int, Mapping[str, Any]], bool] | None = None,
) -> list[tuple[Mapping[str, Any], ClassicalCall, Mapping[str, Any]]]:
    """Each drive or readout of *events* (in program cycles) that plays
    while one of *calls* is out, from its submission until its answer is
    due, with the call's submit event and the call; with *holds*, only
    those ``holds(i, event)`` gives for the call that is submit *i*."""
    import bisect

    played = sorted(
        (e for e in events if e["kind"] in _PLAYED and e["end_cycles"] is not None),
        key=lambda e: e["start_cycles"],
    )
    if not played:
        return []
    starts = [e["start_cycles"] for e in played]
    longest = max(e["end_cycles"] - e["start_cycles"] for e in played)
    submits = [e for e in events if e["kind"] == "submit"]
    found = []
    for index, (submit, call) in enumerate(zip(submits, calls, strict=True)):
        sent, due = submit["start_cycles"], call.due_cycles
        for k in range(bisect.bisect_left(starts, sent - longest), bisect.bisect_left(starts, due)):
            event = played[k]
            if (
                event["end_cycles"] > sent
                and not _exclusive(submit, event)
                and (holds is None or holds(index, event))
            ):
                found.append((submit, call, event))
    return found


def _held_text(submit: Mapping[str, Any], call: ClassicalCall, event: Mapping[str, Any]) -> str:
    return (
        f"line {event['line']}: the {event['kind']} at {event['start_cycles']} "
        f"plays while the call to {submit['function']} sent at {submit['start_cycles']} is out, "
        f"until its answer is due at {call.due_cycles}; the controller blocks on calls "
        "(Controller.blocks_on_calls)"
    )


def _over_amplitude(
    line: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    most: float,
    unresolved: list[str] | None = None,
    peaks: dict[str, float | None] | None = None,
) -> list[str]:
    """The events of *line* whose envelope peaks above *most*. With
    *unresolved*, an envelope whose peak needs the call's values is noted
    there, to be checked with them. Each distinct envelope is sampled once,
    once for all the lines that share *peaks*."""
    found: list[str] = []
    if peaks is None:
        peaks = {}
    # The waveform of the event before, for as long as this check runs: the
    # events of one op share theirs, and its peak stands without its text.
    # (No event's waveform is the list of what is found.)
    tree: Any = found
    for event in events:
        if tree is not (tree := event.get("waveform")):
            key = f"{tree!r}"
            if key not in peaks:
                peaks[key] = _peak_amplitude(tree)
            peak = peaks[key]
        if peak is None:
            if tree is not None and unresolved is not None:
                unresolved.append(f"line {line['line']}: amplitude")
                unresolved = None
        elif peak > most:
            found.append(
                f"line {line['line']} ({line['role']} of qudit {line['qudit']}): the "
                f"{event['kind']} at {event['start_cycles']} peaks at amplitude {peak:.6g}; "
                f"the controller plays at most {most:g} (Controller.max_amplitude)"
            )
    return found


def _amplitude_violations(
    lowered: ScheduledKernel, module: Any, most: float, unresolved: list[str] | None
) -> list[str]:
    """``_over_amplitude`` on one clock, on the format /2 walk of *module*:
    each distinct waveform is sampled once, and a loop whose iterations
    repeat is checked once. With *unresolved*, a waveform a float parameter
    sets is noted there instead, to be checked with each call's values."""
    table = _Waveforms()
    with lowered._lock:
        lines, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, lowered.classical != (), True, table, exportable=False
        )
    peaks: dict[int, float | None] = {}
    by_line: dict[int, list[str]] = {}
    for event in _played(events):
        index = event["waveform"]
        if index not in peaks:
            peaks[index] = _peak_amplitude(table.table[index])
            if peaks[index] is None and unresolved is not None and _unset(table.table[index]):
                unresolved.append(f"line {event['line']}: amplitude")
        peak = peaks[index]
        if peak is not None and peak > most:
            role, qudit = lines[event["line"]]
            by_line.setdefault(event["line"], []).append(
                f"line {event['line']} ({role} of qudit {qudit}): the "
                f"{_FLAT_KINDS.get(event['kind'], event['kind'])} at {event['start_cycles']} "
                f"peaks at amplitude {peak:.6g}; the controller plays at most {most:g} "
                "(Controller.max_amplitude)"
            )
    return [message for _, messages in sorted(by_line.items()) for message in messages]


def _checks_pulse_lengths(limits: Controller) -> bool:
    """Whether *limits* bound the length of a drive or readout."""
    return bool(limits.min_pulse_cycles) or limits.max_pulse_cycles is not None


def _pulse_length(
    line: Mapping[str, Any], kind: str, duration: int, limits: Controller
) -> tuple[str, str] | None:
    """The violation of a *kind* of *duration* cycles on *line* shorter than
    ``limits.min_pulse_cycles`` or longer than ``limits.max_pulse_cycles``,
    before and after its start; ``None`` when its length is allowed."""
    if duration < limits.min_pulse_cycles:
        bound = f"none shorter than {limits.min_pulse_cycles} (Controller.min_pulse_cycles)"
    elif limits.max_pulse_cycles is not None and duration > limits.max_pulse_cycles:
        bound = f"none longer than {limits.max_pulse_cycles} (Controller.max_pulse_cycles)"
    else:
        return None
    return (
        f"line {line['line']} ({line['role']} of qudit {line['qudit']}): the {kind} at ",
        f" lasts {duration} cycles; the controller plays {bound}",
    )


def _pulse_length_violations(
    lowered: ScheduledKernel, module: Any, limits: Controller
) -> list[str]:
    """``_pulse_length`` on one clock, on the format /2 walk of *module*: a
    loop whose iterations repeat is checked once."""
    with lowered._lock:
        lines, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, lowered.classical != (), True, _Waveforms(), exportable=False
        )
    found = []
    for event in _played(events):
        duration = event["duration_cycles"]
        if duration is None:
            continue
        role, qudit = lines[event["line"]]
        line = {"line": event["line"], "role": role, "qudit": qudit}
        kind = _FLAT_KINDS.get(event["kind"], event["kind"])
        violation = _pulse_length(line, kind, duration, limits)
        if violation is not None:
            found.append(f"{violation[0]}{event['start_cycles']}{violation[1]}")
    return found


def _unset(node: Mapping[str, Any]) -> bool:
    """Whether a value of waveform *node* waits for a float argument."""
    return None in node.get("params", {}).values() or any(
        _unset(child) for child in node.get("of", ())
    )


# Samples per cycle the peak of an envelope is found at.
_PEAK_SAMPLES_PER_CYCLE = 8


def _peak_amplitude(node: Mapping[str, Any] | None) -> float | None:
    """The largest magnitude of the envelope of *node*, over its own
    duration; ``None`` when it is not built from numbers alone."""
    if node is None:
        return None
    duration = _span(node)
    if duration is None:
        return None
    try:
        samples = sample_waveform(node, math.ceil(duration), _PEAK_SAMPLES_PER_CYCLE)
    except (ValueError, TypeError, KeyError):
        return None
    return float(abs(samples).max()) if len(samples) else 0.0


def _span(node: Mapping[str, Any]) -> float | None:
    """The duration, in cycles, a waveform tree states for itself."""
    duration = node.get("params", {}).get("duration")
    if duration is not None:
        return float(duration)
    if node["shape"] == "custom_samples":
        return float(len(node.get("samples", ())) or 1)
    for child in node.get("of", ()):
        found = _span(child)
        if found is not None:
            return found
    return None


def _samples_per_own_cycle(limits: Controller, program_ghz: float) -> tuple[int, int]:
    """The controller's samples per cycle of its clock, as (num, den)."""
    if limits.sample_rate_ghz is None:
        return 1, 1
    from . import _clocks

    return _clocks.made_for(limits.sample_rate_ghz, limits.clock_ghz or program_ghz)


def _event_count(timed: Sequence[Mapping[str, Any]], most: int, runs_loops: bool) -> list[str]:
    """The violation of ``max_pulses`` (*most*) by *timed*, which exceeds it
    unrolled; a controller that *runs_loops* holds a rolled body once."""
    if runs_loops:
        held = sum(1 for e in timed if not any(e["iteration"]))
        if held <= most:
            return []
        return [
            f"{held} drives and readouts, a rolled loop's body counted once; the "
            f"controller holds at most {most}"
        ]
    text = f"{len(timed)} drives and readouts; the controller plays at most {most}"
    loops = _rolled_loops(timed)
    if loops:
        grown = "; ".join(
            f"the loop of {trips} iterations from cycle {start} plays {extra} more"
            for trips, start, extra in loops
        )
        text += f". It does not support 'loop', so rolled loops are unrolled for it: {grown}"
    return [text]


def _rolled_loops(timed: Sequence[Mapping[str, Any]]) -> list[tuple[int, int, int]]:
    """Each outermost rolled loop of *timed* (in program order): its trip
    count, its first start cycle and the events past its first iteration."""
    loops: list[list[int]] = []
    previous = -1
    for e in timed:
        iteration = e["iteration"]
        if not iteration:
            previous = -1
            continue
        if previous < 0 or iteration[0] < previous:
            loops.append([0, e["start_cycles"], 0])
        loop = loops[-1]
        loop[0] = max(loop[0], iteration[0] + 1)
        loop[2] += any(iteration)
        previous = iteration[0]
    return [(trips, start, extra) for trips, start, extra in loops if extra]


def check(lowered: ScheduledKernel, limits: Controller | None = None) -> Sequence[str]:
    """The limits *lowered* exceeds, of *limits* or else its controller's:
    a list, or past 10,000 violations in rolled loops a sequence that builds
    each one when read (``ControllerLimitError.violations``).

    Of a module with float parameters (``lowered.generic``), the limits it
    exceeds whatever their values; a call's values are checked when it is
    made, so a limit never fails first at export. A shared line of *limits*
    is checked as compiling for it checks it (the tones it plays at once).
    A program split into programs its controller runs one after another
    (``ScheduledKernel.programs``) is each of them checked, each violation
    naming its program.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import controller

        @pulse.kernel
        def two_drives(q):
            d = get_drive_line(q)
            drive(d, gaussian(32 * pulse.ns, 0.1, 8 * pulse.ns))
            drive(d, gaussian(32 * pulse.ns, 0.2, 8 * pulse.ns))

        qs = pulse.quantum_system("transmon_surface17")
        lowered = two_drives.lower(qs.qudits[0])
        print(controller.check(lowered))
        print(controller.check(lowered, pulse.Controller(max_pulses=1)))

    prints::

        []
        ["2 drives and readouts, a rolled loop's body counted once; the controller holds at most 1"]
    """
    try:
        machine = lowered.options.machine
    except AttributeError:
        raise InvalidTypeError(
            "check() takes a scheduled kernel, as kernel.lower(...) returns; "
            f"got {type(lowered).__name__}"
        ) from None
    if limits is not None:
        from ._system import Controller

        if not isinstance(limits, Controller):
            raise InvalidTypeError(
                f"check()'s limits are a pulse.Controller or None, got {type(limits).__name__}"
            )
    pieces = lowered.programs
    if len(pieces) > 1:
        # Split into programs the controller runs one after another: each
        # is checked, as compiling checked it.
        return [
            f"program {k}: {violation}"
            for k, piece in enumerate(pieces)
            for violation in check(piece, limits)
        ]
    try:
        return _checked(lowered, machine, limits)
    except NotImplementedError as refused:
        # The walks refuse a program that holds a coupling line; its own
        # check walks it.
        from ._coupling_limits import check as coupled
        from ._coupling_limits import refused as holds

        if not holds(refused):
            raise
        return coupled(lowered, limits)


def _checked(lowered: ScheduledKernel, machine: Any, limits: Controller | None) -> Sequence[str]:
    """``check`` of a program its walks walk."""
    limits = limits if limits is not None else machine.controller
    # The drives and readouts at once its control system was given, when
    # checked for that system's controller (or controllers, or none).
    over: Sequence[str] = []
    if limits is machine.controller:
        from .compiler import _over_concurrency

        over = _over_concurrency(lowered)[0]
    if limits is None:
        return over
    found = _counted_check(lowered, limits)[0]
    if any(len(line) > 2 for line in limits._all_lines):
        from ._shared_lines import against

        # A shared line's violations first, as compiling lists them.
        shared = against(lowered, limits)
        if shared:
            from ._loops import joined

            found = [*shared, *found] if type(found) is list else joined(shared, found)
    if limits is not machine.controller and limits._analog:
        # The limits of another controller's lines' analog output.
        from ._line_limits import violations as analog
        from ._loops import joined

        found = joined(found, analog(lowered, limits)[0])
    if over and type(over) is not list:
        from ._loops import joined

        return joined(found, over)
    return [*found, *over] if over else found


def _counted_check(
    lowered: ScheduledKernel, limits: Controller | None, system: ControlSystem | None = None
) -> tuple[Sequence[str], bool]:
    """``_compile_check``, with the instructions each controller holds
    (``max_instructions``) counted after its other limits are checked."""
    found, exact = _compile_check(lowered, limits, system)
    return _with_instructions(lowered, limits, system, found), exact


def _with_instructions(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: ControlSystem | None,
    found: Sequence[str],
) -> Sequence[str]:
    """*found*, the other violations, and after them those of
    ``max_instructions`` (``_instruction_violations``)."""
    counted = _instruction_violations(lowered, limits, system)
    if not counted:
        return found
    if type(found) is list:
        return [*found, *counted]
    from ._loops import joined

    return joined(found, counted)


def _instruction_violations(
    lowered: ScheduledKernel, limits: Controller | None, system: ControlSystem | None
) -> list[str]:
    """The violations of ``max_instructions`` (``_total_violations``) and,
    of a controller that states them (``Controller._programs``), of the
    instructions each line holds and the readouts its branches read
    (``_line_programs``)."""
    found = _total_violations(lowered, limits, system)
    if not (limits is not None and limits._programs) and not (
        system is not None and any(c._programs for c in system.controllers)
    ):
        return found
    from ._line_programs import stating, violations

    controllers = stating(limits, system)
    if not controllers:
        return found
    return [*found, *violations(lowered, controllers, system)]


def _total_violations(
    lowered: ScheduledKernel, limits: Controller | None, system: ControlSystem | None
) -> list[str]:
    """The violations of ``max_instructions``: a controller holds the events
    its export lists (each drive, readout, wait, sync, submission and answer
    it takes part in, and the changes of a tone the export lists apart from
    the drives, as ``ControlSystem._parts`` gives them), every execution of
    each, or a rolled loop's body once on a controller that runs loops, as
    ``max_pulses`` counts drives and readouts. Of *system*'s controllers when
    it has several, else of *limits*. They are counted from the walk that
    keeps loops rolled, a loop's body times its rounds (``_rolled_walk``)."""
    several = system is not None and not system._one_box and len(system.controllers) > 1
    if several:
        assert system is not None
        counted = [
            (index, controller)
            for index, controller in enumerate(system.controllers)
            if controller.max_instructions is not None
        ]
        if not counted:
            return []
        return _instructions_of_each(lowered, system, counted)
    if limits is None and system is not None and len(system.controllers) == 1:
        limits = system.controllers[0]
    if limits is None or limits.max_instructions is None:
        return []
    items = _rolled_walk(lowered)[1]
    total, held = _rolled_counts(items, True)
    text = _instructions_text(limits, total, held, lambda: _rolled_loop_rounds(items))
    return [] if text is None else [text]


def _rolled_counts(items: Sequence[Mapping[str, Any]], first: bool) -> tuple[int, int]:
    """The events of the walk *items* that keeps loops rolled: every
    execution of each, and those of the first round of every loop around
    them (*first*: of the rounds around *items*), as format /1 lists them
    with an iteration of zeros."""
    total = held = 0
    for item in items:
        if item["kind"] == "loop":
            body = _rolled_counts(
                item["body"],
                first and not item.get("first_iteration", 0) and not any(item.get("iteration", ())),
            )
            total += item["trips"] * body[0]
            held += body[1]
        else:
            total += 1
            held += first and not any(item.get("iteration", ()))
    return total, held


def _rolled_loop_rounds(items: Sequence[Mapping[str, Any]]) -> list[tuple[int, int, int]]:
    """Each outermost loop of the walk *items* that keeps loops rolled: its
    rounds, its first start cycle and the events past its first round, as
    ``_rolled_loops`` gives them from format /1."""
    found = []
    for item in items:
        if item["kind"] == "loop" and item["trips"] > 1:
            body = _rolled_counts(item["body"], False)[0]
            starts = [e["start_cycles"] for e in item["body"] if e.get("start_cycles") is not None]
            found.append((item["trips"], min(starts, default=0), (item["trips"] - 1) * body))
    return found


def _instructions_text(
    controller: Controller,
    total: int,
    held: int,
    loops: Callable[[], list[tuple[int, int, int]]],
) -> str | None:
    """The violation of *controller*'s ``max_instructions`` by a program of
    *total* events, *held* of them in the first rounds of its loops; on a
    controller that does not run loops, the rolled loops it unrolls, from
    *loops*, as ``max_pulses`` names them."""
    most = controller.max_instructions
    assert most is not None
    if controller._runs_loops:
        if held <= most:
            return None
        return (
            f"{held} instructions, a rolled loop's body counted once; the controller "
            f"holds at most {most}"
        )
    if total <= most:
        return None
    text = f"{total} instructions; the controller holds at most {most}"
    grown = loops()
    if grown:
        each = "; ".join(
            f"the loop of {trips} iterations from cycle {start} holds {extra} more"
            for trips, start, extra in grown
        )
        text += f". It does not support 'loop', so rolled loops are unrolled for it: {each}"
    return text


def _instructions_of_each(
    lowered: ScheduledKernel, system: ControlSystem, counted: list[tuple[int, Controller]]
) -> list[str]:
    """``_instruction_violations`` of several controllers, *counted*: from
    the walk that keeps loops rolled, each event in format /1's terms (its
    kind, and its index in pre-order, loops included, which the references
    give), so that ``ControlSystem._parts`` says which controllers take part
    in it, counted once for each execution it stands for, or once where it
    is in the first round of every loop around it (``_rolled_walk``)."""
    from ._system import _label

    flat: list[dict[str, Any]] = []
    weights: list[tuple[int, bool, int]] = []
    lines, items, coupling = _rolled_walk(lowered)
    _flattened(items, 1, True, -1, flat, weights)
    if coupling:
        # A pulse or wait on a coupling line, as the view's walks label it.
        for event in flat:
            if event["line"] in coupling and event["kind"] in ("drive", "wait"):
                event["kind"] = "coupling"
    parts = system._parts(flat, system._owners(lines)[0])[0]
    found = []
    for index, controller in counted:
        total = held = 0
        grown: dict[int, list[int]] = {}
        for event, part, (times, first, outer) in zip(flat, parts, weights, strict=True):
            if index not in part or event["kind"] == "loop":
                continue
            total += times
            held += first
            if outer >= 0:
                loop = flat[outer]
                row = grown.setdefault(outer, [loop["trips"], event["start_cycles"], 0])
                row[2] += times - times // loop["trips"]
        rows = [(row[0], row[1], row[2]) for row in grown.values() if row[2]]
        text = _instructions_text(controller, total, held, rows.copy)
        if text is not None:
            found.append(f"{_label(index, controller)}: {text}")
    return found


def _line_counts(
    lowered: ScheduledKernel,
) -> tuple[list[dict[str, Any]], dict[int, list[Any]], list[dict[str, Any]]]:
    """The events each line of *lowered* takes part in, from the walk that
    keeps loops rolled: the lines (as ``_rolled_walk`` gives them); by
    line, ``[total, held, rounds]``: every execution, those in the first
    round of every loop around them, and by outermost loop (its index in
    the flattened walk) ``[trips, per_round, first_start]``; and the
    flattened walk (``_flattened``). An event counts on its line; a sync
    once on each line it names; a call or an answer on none (its line is a
    link)."""
    flat: list[dict[str, Any]] = []
    weights: list[tuple[int, bool, int]] = []
    lines, items, _ = _rolled_walk(lowered)
    _flattened(items, 1, True, -1, flat, weights)
    counts: dict[int, list[Any]] = {}
    for event, (times, first, outer) in zip(flat, weights, strict=True):
        kind = event["kind"]
        if kind == "sync":
            on = event.get("lines") or ()
        elif kind in ("loop", "submit", "answer") or event["line"] is None:
            continue
        else:
            on = (event["line"],)
        for line in on:
            row = counts.setdefault(line, [0, 0, {}])
            row[0] += times
            row[1] += first
            if outer >= 0:
                loop = flat[outer]
                trips = loop["trips"]
                rounds = row[2].setdefault(outer, [trips, 0, event.get("start_cycles") or 0])
                rounds[1] += times // trips
    return lines, counts, flat


def _rolled_walk(
    lowered: ScheduledKernel,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    """The lines (as format /1 has them) and the events of the walk of
    *lowered* that keeps loops rolled, as a check reads them, and its
    coupling lines. A program that holds a coupling line, whose check's view
    (``_coupling_limits._PlainView``) refuses that walk, is walked by its
    module's own walk that knows coupling lines, which lists the same
    events, the changes of a tone apart from the pulses included; each
    coupling line names its controller, as the view's walks give it."""
    module = lowered._concrete()
    segments = lowered.classical != ()
    owners: Mapping[int, int | None] = {}
    try:
        with lowered._lock:
            found, items, _ = module.controller_program(
                _PARAMETERS, _AMPLITUDES, segments, True, None, exportable=False
            )
    except UnsupportedError:
        from ._coupling_limits import _PlainView

        if type(module) is not _PlainView:
            raise
        owners = module._owners
        with lowered._lock:
            found, items, _ = module._module.coupled_controller_program(
                _PARAMETERS, _AMPLITUDES, None, segments, True
            )
    lines = []
    coupling = set()
    for index, (role, qudit) in enumerate(found):
        line = {"line": index, "role": role, "qudit": qudit}
        if role == "coupling":
            line["controller"] = owners.get(index)
            coupling.add(index)
        lines.append(line)
    return lines, items, coupling


def _flattened(
    items: Sequence[Mapping[str, Any]],
    times: int,
    first: bool,
    outer: int,
    flat: list[dict[str, Any]],
    weights: list[tuple[int, bool, int]],
) -> None:
    """The events of the walk *items* that keeps loops rolled, in pre-order,
    loops included, as format /1 has them for ``ControlSystem._parts``, onto
    *flat*; and onto *weights*, for each, the executions it stands for,
    whether it is in the first round of every loop around it, and the
    index in *flat* of the outermost loop around it (-1: none)."""
    for item in items:
        kind = item["kind"]
        at = len(flat)
        flat.append(
            {
                **item,
                "index": at,
                "kind": _FLAT_KINDS.get(kind, kind),
                "line": item.get("line"),
                "conditions": [
                    condition if "answers" in condition else {**condition, "answers": []}
                    for condition in item.get("conditions", ())
                ],
            }
        )
        if kind == "loop":
            weights.append((0, False, outer))
            _flattened(
                item["body"],
                times * item["trips"],
                first and not item.get("first_iteration", 0) and not any(item.get("iteration", ())),
                at if outer < 0 else outer,
                flat,
                weights,
            )
        else:
            weights.append((times, first and not any(item.get("iteration", ())), outer))


def _holds_coupling_line(lowered: ScheduledKernel, system: ControlSystem) -> bool:
    """Whether *lowered* may hold a coupling line, which the walk of its
    check refuses and its own check then refuses by name: its module holds
    one, whatever the controllers declare, or a controller of *system*
    declares one (``coupling_pulses`` reads None of a module with a move
    line)."""
    if any(c.coupling_lines for c in system.controllers):
        return True
    try:
        return lowered._module.coupling_pulses() is not None
    except Exception:
        # Its own walk raises what this one does.
        return True


def _compile_check(
    lowered: ScheduledKernel, limits: Controller | None, system: ControlSystem | None = None
) -> tuple[Sequence[str], bool]:
    """The limits *lowered* exceeds whatever its float values, and whether
    that is exact: ``False`` when some values may exceed others. With
    *system*, of its controllers (*limits* is then its only one, or ``None``).
    The instructions a controller holds (``max_instructions``) are counted
    apart (``_with_instructions``)."""
    if system is not None and system._one_box:
        found, exact = _compile_check(lowered, limits)
        if not system._placement:
            return found, exact
        if lowered.parameters or (lowered._role is not None and lowered._role.slots > 0):
            # When calls are due can depend on a call's values.
            return found, False
        from ._controller_cost import _usage

        extra = _usage(lowered).violations
        return ([*found, *extra] if extra else found), exact
    machine = lowered.options.machine
    if limits is machine.controller:
        clocks = (lowered._generic or lowered).clocks
    else:
        from . import _clocks

        clocks = _clocks.plan(limits, lowered.quantum_system.clock_ghz, machine.reference_clock_ghz)
    slots = lowered._role is not None and lowered._role.slots > 0
    if (
        system is not None
        and slots
        and not system._plays_everything
        and not _holds_coupling_line(lowered, system)
    ):
        # Which controller plays a line depends on the qudits a call binds:
        # each call is checked when it binds them (``_call_violations``). A
        # walk here would play every iteration of every loop for nothing.
        return [], False
    if system is None and not slots:
        assert limits is not None
        maybe: list[str] = []
        if _checks_natively(limits, clocks) and not _found_natively(
            lowered, limits, maybe if lowered.parameters else None
        ):
            # The native check measures the spacing with each wait whose
            # length a run gives at its lowest length; _run_time_spacing
            # measures the longer lengths too.
            if not (lowered.classical and limits.min_idle_cycles > 1):
                return [], not maybe
            from ._run_time_spacing import after_native

            spaced = after_native(lowered, limits, clocks)
            if spaced is not None:
                return spaced, not maybe
    # Held lines are checked call by call, every iteration walked.
    repeats: list[tuple[int, ...]] | None = (
        None if limits is not None and _walks_every(lowered, limits, clocks) else []
    )
    # Loops of lines of different periods summarized too, then not, then none.
    passes: tuple[bool | None, ...] = (True, False, None)
    if system is not None:
        if (
            repeats is None
            or not system._lines_up
            or slots
            and not system._plays_everything
            or any(c.update_buses for c in system.controllers)
        ):
            repeats = None
        elif clocks is not None and clocks.owners is not None:
            # A controller counting cycles of its own is walked in full.
            if any(c.ratio != 1 for c in clocks.controllers):
                repeats = None
    # The copies of rolled loops the next walk plays one by one, as far as
    # the walk before it shows: past those a check plays, it stops here.
    walked = every = 0
    for unsynced in passes:
        periods: list[tuple[int, int, int]] | None = [] if unsynced else None
        if walked:
            from ._loops import refuse_past_budget

            refuse_past_budget(walked)
        lines, events, _, off, problems = _walk(
            lowered,
            values=False,
            own=_native_clock(clocks),
            waveforms=False,
            summary=None if repeats is None else (repeats, periods),
        )
        if not repeats:
            break
        # A summarizing walk's problems name only the copies it plays.
        if not problems:
            from ._loops import summarized_check

            checked = summarized_check(
                lowered, limits, system, clocks, slots, lines, events, repeats, periods, off
            )
            if checked is not None:
                return checked
        from ._loops import walked_copies

        again = unsynced and not problems
        # What a walk of every iteration plays, from the walk in which every
        # loop still is one; the next summarizes those of one period, or none.
        every = max(every, walked_copies(events, repeats, periods or ()))
        walked = walked_copies(events, repeats, periods or (), unsynced=True) if again else every
        repeats = [] if again else None
    if system is not None and slots and not system._plays_everything:
        # Which controller plays a line depends on the qudits a call binds.
        return [], False
    unresolved: list[str] | None = [] if lowered.parameters or slots else None
    natives = None
    if slots and limits is not None and limits.max_frequencies_per_line is not None:
        with lowered._lock:
            natives = lowered._module.controller_native_tones()
    if system is None:
        assert limits is not None
        found = _violations(
            lowered, events, limits, lines, clocks, off, problems, False, unresolved, natives
        )
    else:
        found = system._violations(
            lowered, lines, events, clocks, off, problems, False, unresolved, natives
        )
    if slots and limits is not None and limits.detectors:
        assert unresolved is not None
        # Acquirers are given per carrier, which each call binds.
        unresolved.append("detectors")
    if limits is not None and limits is not machine.controller:
        found.extend(_sample_rate_violations(lowered, limits, clocks, events))
    return found, not unresolved


# The _clocks module, imported once _walk first needs it.
_CLOCKS: Any = None


def _load_clocks() -> Any:
    global _CLOCKS
    from . import _clocks

    _CLOCKS = _clocks
    return _clocks


# compiler._over_concurrency, imported once it is first needed.
_OVER_CONCURRENCY: Any = None


def _load_over_concurrency() -> Any:
    global _OVER_CONCURRENCY
    from .compiler import _over_concurrency as over

    _OVER_CONCURRENCY = over
    return over


def _call_violations(lowered: ScheduledKernel) -> Sequence[str]:
    """The limits one call's values exceed, as its export checks them."""
    over_concurrency = _OVER_CONCURRENCY or _load_over_concurrency()
    found = _system_call_violations(lowered)
    machine = lowered.options.machine
    counted = _instruction_violations(lowered, machine.controller, machine._system)
    if counted:
        if type(found) is list:
            found = [*found, *counted]
        else:
            from ._loops import joined

            found = joined(found, counted)
    over = over_concurrency(lowered)[0]
    if over and type(over) is not list:
        from ._loops import joined

        return joined(found, over)
    return [*found, *over] if over else found


def _system_call_violations(lowered: ScheduledKernel) -> Sequence[str]:
    """``_call_violations`` but the drives and readouts at once."""
    machine = lowered.options.machine
    clocks = (lowered._generic or lowered).clocks
    system = machine._system
    if system is not None and system._one_box:
        assert machine.controller is not None
        found = _limit_violations(lowered, machine.controller, clocks)
        if not system._placement:
            return found
        from ._controller_cost import _usage

        extra = _usage(lowered).violations
        return [*found, *extra] if extra else found
    if system is not None:
        repeats: list[tuple[int, ...]] | None = []
        if (
            not system._lines_up
            or system._blocking
            or any(c.update_buses for c in system.controllers)
        ):
            repeats = None
        elif clocks is not None and clocks.owners is not None:
            # A controller counting cycles of its own is walked in full.
            if any(c.ratio != 1 for c in clocks.controllers):
                repeats = None
        # Summarized while the system's controllers line up, loops of lines
        # of different periods too, then not, else every iteration.
        periods: list[tuple[int, int, int]] | None = []
        # A check's walk places what follows a loop left at run time where
        # the loop runs out (see _export).
        values = not lowered._module.leaves_loops()
        while True:
            lines, events, _, off, problems = _walk(
                lowered,
                values,
                own=_native_clock(clocks),
                summary=None if repeats is None else (repeats, periods),
            )
            if not repeats:
                break
            from ._loops import finished

            # A summarizing walk's problems name only the copies it plays.
            if not problems:
                parts = system._summarized(
                    lowered, lines, events, repeats, clocks, off, None, None, None, periods or ()
                )
                if parts is not None:
                    return finished(parts)
            if periods is not None and not problems:
                repeats, periods = [], None
            else:
                repeats = None
        return system._violations(lowered, lines, events, clocks, off, problems, True, None, None)
    if machine.controller is None:
        return []
    return _limit_violations(lowered, machine.controller, clocks)


def _sample_rate_violations(
    lowered: ScheduledKernel,
    limits: Controller,
    clocks: _clocks.ClockPlan | None,
    events: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """The sample arrays that *limits*' lines would play at another rate than
    the one they were made for: the rate of the lines *lowered* was compiled
    for. *events* are its events, else walked here."""
    rates = _sample_rates(lowered, limits)
    if rates is None:
        return []
    made_ghz, plays_ghz = rates
    if events is None:
        events = _walk(lowered, values=False, own=_native_clock(clocks), waveforms=False)[1]
    return [
        f"line {e['line']}: the {e['kind']} at {e['start_cycles']} plays samples made for "
        f"{made_ghz:g} GHz, and the controller's lines play {plays_ghz:g} GHz"
        for e in events
        if e["kind"] in _PLAYED and _has_samples(e.get("waveform"))
    ]


def _sample_rates(lowered: ScheduledKernel, limits: Controller) -> tuple[float, float] | None:
    """The rate, in GHz, the samples of *lowered* were made for and the one
    *limits*' lines play, when they differ."""
    from . import _clocks

    machine = lowered.options.machine
    made = None
    program = lowered.quantum_system.clock_ghz
    if machine.controller is not None:
        made = _clocks.sample_rate(machine.controller, program)
    plays = _clocks.sample_rate(limits, program)
    if made == plays:
        return None
    made_ghz = program if made is None else program * made[0] / made[1]
    plays_ghz = program if plays is None else program * plays[0] / plays[1]
    return made_ghz, plays_ghz


def _has_samples(node: Mapping[str, Any] | None) -> bool:
    if node is None:
        return False
    return node["shape"] == "custom_samples" or any(_has_samples(c) for c in node.get("of", ()))


# ── pulse.controller(...) ────────────────────────────────────────────────────


if TYPE_CHECKING:
    _Limits = Controller
    _Usage = UsageReport


class ControllerNames(Protocol):
    """The names this module exports, as attributes: what a module
    satisfies of ``ControllerModule``, which it can't be called as."""

    FORMAT: str
    ControllerLimitError: type[ControllerLimitError]
    Event: type[Event]
    FunctionCost: type[FunctionCost]
    LimitExceeded: type[LimitExceeded]
    LinkUsage: type[LinkUsage]
    ControllerUsage: type[ControllerUsage]
    FunctionUsage: type[FunctionUsage]
    ProcessorUsage: type[ProcessorUsage]
    UsageReport: type[UsageReport]
    WaveformMemoryScope: type[WaveformMemoryScope]
    if TYPE_CHECKING:
        CouplingLine: type[CouplingLine]
        DriveLine: type[DriveLine]
        MoveLine: type[MoveLine]
        ReadoutLine: type[ReadoutLine]
        Shot: type[Shot]
        UpdateBus: type[UpdateBus]
        ExpressionTerm: type[ExpressionTerm]
        OpClass: type[OpClass]
        OpCounts: type[OpCounts]
        OpCycles: type[OpCycles]

    def check(self, lowered: ScheduledKernel, limits: _Limits | None = None) -> Sequence[str]: ...
    def evaluate_expression(
        self,
        expression: Any,
        readouts: Mapping[int, int] | None = None,
        answers: Mapping[int, Sequence[float | int | bool]] | None = None,
    ) -> float | int | bool: ...
    def export(
        self,
        lowered: ScheduledKernel,
        sample_rate_ghz: float | None = None,
        controller: int | None = None,
        version: int = 1,
    ) -> dict[str, Any]: ...
    def sample_waveform(
        self,
        node: Mapping[str, Any],
        duration_cycles: int,
        samples_per_cycle: float = 1,
        *,
        at: float = 0.0,
    ) -> npt.NDArray[np.complex128]: ...
    def shape_key(self, node: Mapping[str, Any] | None) -> tuple[Any, ...] | None: ...
    def shape_known(self, node: Mapping[str, Any] | None) -> bool: ...
    def unroll(self, program: Mapping[str, Any]) -> dict[str, Any]: ...
    def usage(self, lowered: ScheduledKernel) -> _Usage: ...


class ControllerModule(ControllerNames, Protocol):
    """What type checkers take ``pulse.controller`` to be: the loader of
    controller descriptions, with this module's names as attributes.

    ``pulse.controller("vendor.model", drive_lines=..., readout_lines=...)``
    is the ``Controller`` an installed description (or a TOML file, by path)
    states, with the installation's wiring; each file is parsed once. A
    module can't be declared callable, so ``cudaq_pulse`` declares its
    ``controller`` attribute with this type for checkers only; at run time
    it is this module.
    """

    def __call__(self, description: str | os.PathLike[str], /, **wiring: Any) -> Controller: ...


class _Loaded(str):
    """The name of a ``_controller_cost`` attribute (or of another module's,
    by ``_ELSEWHERE``), imported on first use and then kept in this module's
    namespace, where later reads find it as a plain attribute. Being its own
    name, it is built without a call into Python."""

    def __get__(self, instance: types.ModuleType | None, owner: type) -> Any:
        if instance is None:
            return self
        name = str(self)
        module = _ELSEWHERE.get(name)
        if module is None:
            import cudaq_pulse._controller_cost as reports
        else:
            import importlib

            reports = importlib.import_module(module)
        value = instance.__dict__[name] = getattr(reports, name)
        return value


# The names _Loaded imports from elsewhere than _controller_cost: building
# an enum costs more than the rest of an export.
_ELSEWHERE = {
    "CouplingLine": "cudaq_pulse._coupling_lines",
    "DriveLine": "cudaq_pulse._system",
    "MoveLine": "cudaq_pulse._move_lines",
    "ReadoutLine": "cudaq_pulse._system",
    "Shot": "cudaq_pulse._shot_time",
    "UpdateBus": "cudaq_pulse._system",
    "ExpressionTerm": "cudaq_pulse._op_classes",
    "OpClass": "cudaq_pulse._op_classes",
    "OpCounts": "cudaq_pulse._op_tables",
    "OpCycles": "cudaq_pulse._op_tables",
}


class _ControllerModule(types.ModuleType):
    """This module, callable as ``pulse.controller(description, **wiring)``."""

    def __call__(self, description: str | os.PathLike[str], /, **wiring: Any) -> Controller:
        from ._system import load_controller

        return load_controller(description, **wiring)

    def __dir__(self) -> list[str]:
        loaded = [
            name for name, value in vars(_ControllerModule).items() if isinstance(value, _Loaded)
        ]
        return sorted({*super().__dir__(), *loaded})

    # An export builds no report and analyzes no function: building their
    # dataclasses and the analyzer costs more than the export itself.
    if TYPE_CHECKING:
        # ControllerModule's attributes are settable, and a descriptor with
        # no __set__ is not, to a checker.
        FunctionCost: Any
        ControllerUsage: Any
        FunctionUsage: Any
        LimitExceeded: Any
        LinkUsage: Any
        ProcessorUsage: Any
        UsageReport: Any
        usage: Any
        ExpressionTerm: Any
        OpClass: Any
        OpCounts: Any
        OpCycles: Any
        CouplingLine: Any
        DriveLine: Any
        MoveLine: Any
        ReadoutLine: Any
        Shot: Any
        UpdateBus: Any

    FunctionCost = _Loaded("FunctionCost")
    ControllerUsage = _Loaded("ControllerUsage")
    FunctionUsage = _Loaded("FunctionUsage")
    LimitExceeded = _Loaded("LimitExceeded")
    LinkUsage = _Loaded("LinkUsage")
    ProcessorUsage = _Loaded("ProcessorUsage")
    UsageReport = _Loaded("UsageReport")
    usage = _Loaded("usage")
    ExpressionTerm = _Loaded("ExpressionTerm")
    OpClass = _Loaded("OpClass")
    OpCounts = _Loaded("OpCounts")
    OpCycles = _Loaded("OpCycles")
    CouplingLine = _Loaded("CouplingLine")
    DriveLine = _Loaded("DriveLine")
    MoveLine = _Loaded("MoveLine")
    ReadoutLine = _Loaded("ReadoutLine")
    Shot = _Loaded("Shot")
    UpdateBus = _Loaded("UpdateBus")


sys.modules[__name__].__class__ = _ControllerModule
