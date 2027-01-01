# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling lines while a kernel is traced: ``get_coupling_line(*qudits)``
and ``drive`` on the line it gives.

A coupling line reaches a control of the quantum system, one qudit's own
tuning or the control of several qudits, and plays a real waveform at
baseband: it has no tone. The tracer hands ``get_coupling_line`` over from
where it already handles a call it has no emitter for; from the first
coupling line on, the tracers of the trace are of a class that sends a
``drive`` on a coupling line here (``_DrivesCouplingLines``). A kernel
without coupling lines runs nothing of this, and the module loads with the
first kernel that fetches one."""

from __future__ import annotations

import math
import struct
import sys
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from .._errors import CompilationError, NotFoundError, UnsupportedError, _hide
from ._acquire import _WF_SCALE_COMPLEX
from .ir_builder import IRValue
from .packed_ir_builder import (
    _MAX_PAYLOAD,
    _UNSCHEDULED,
    _WF_ADD,
    _WF_COSINE,
    _WF_CUSTOM_SAMPLES,
    _WF_DERIVATIVE,
    _WF_DRAG,
    _WF_GAUSS_SQUARE,
    _WF_GAUSSIAN,
    _WF_MUL,
    _WF_NEG,
    _WF_SCALE,
    _WF_SQUARE,
    _WF_SUB,
    _WF_TANH_RAMP,
    PackedIRBuilder,
    _header,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter

# The records this module writes: a coupling line (count, result, qudits...)
# and a drive on one, which has no tone (line, waveform, result, start,
# duration).
# OpCodes
# The tone of a coupling line (result, frequency, phase, a, scale a, b,
# scale b), and its key among the trace's held lines and tones.
# A drive on a coupling line at its tone (line, waveform, tone, result
# line, result tone, start, duration).
# BEGIN GENERATED packed-schema
_ALLOC_COUPLING = 44
_DRIVE_COUPLING = 45
_COUPLING_TONE = 50
_DRIVE_COUPLING_TONED = 51
# END
_TONE = "tone"
# The key of a coupling line's tone among the trace's held tones, after the
# line's: a pair, as a drive line's transition tone's (lower, upper) is.
_PUMP = ("pump", "tone")

_FETCH = "get_coupling_line"
_F64, _I64 = struct.Struct("=d"), struct.Struct("=q")
_LINE = "coupling_line"


# What the tracer's tables say of a coupling line, written when this module
# loads: its word in messages, wait() and sync() taking one as they take the
# lines with a tone (_emitter.take_timed_line), and its code in a sync's
# record (the decoder's second compilation reads it, bindings.cpp). Each is
# one assignment, so a tracer in another thread reads a table as it was or
# as it now is; they need not change together, since a kernel without a
# coupling line gets the same from either.
def _extend_tracer() -> None:
    from . import _emitter, packed_ir_builder

    packed_ir_builder._LINE_TYPE_CODES[_LINE] = 2
    _emitter.take_timed_line(_LINE, "coupling line")


_extend_tracer()


class _Acquired(tuple):  # type: ignore[type-arg]
    """A coupling line first fetched in an arm of an if, or fetched again
    after one, in the tracer's log of acquisitions (``_Lines.log``): a loop
    around the if that is kept fetches it before the loop, as a qudit's
    line. Its qudits; its ``vid`` is the newest one's, which a loop
    fetches before it only if the qudit is made before it."""

    __slots__ = ()

    @property
    def vid(self) -> int:
        return int(max(q.vid for q in self))


def get_coupling_line(emitter: PulseIREmitter, call_args: list[Any]) -> tuple[Any, ...]:
    """``get_coupling_line(*qudits)``: the line of the control of *qudits*,
    fetched once for the whole program, as the other lines are."""
    if len(call_args) == 1 and call_args[0].__class__ is _Acquired:
        # Fetched before a kept loop (``_emitter._roll``).
        call_args = list(call_args[0])
    if not call_args:
        raise CompilationError(
            "get_coupling_line() takes the qudits the line reaches (one qudit: its own "
            "tuning; two: the control of their coupling), got none",
            code="wrong_argument",
        )
    for place, qudit in enumerate(call_args):
        if qudit.__class__ is not IRValue or qudit.vtype != "qref":
            # A handle read from a global or a closure names that qudit.
            from ._qudit_handles import qudit_ref

            ref = qudit_ref(emitter, "get_coupling_line", qudit, place + 1)
            if ref is not None:
                call_args[place] = ref
                continue
            from ._emitter import _describe

            raise CompilationError(
                f"get_coupling_line(): argument {place + 1} must be a qudit, got "
                f"{_describe(qudit)}",
                code="wrong_argument",
                fix="pass the qudits themselves, as get_coupling_line(a) or "
                "get_coupling_line(a, d)",
            )
    b = emitter.b
    indices: dict[int, int] = getattr(b, "_qref_to_qudit", {})
    # The line is named by the set of its qudits: in the system's order where
    # they are known, so that any order of the call fetches one line.
    qudits = sorted(call_args, key=lambda q: (indices.get(q.vid, q.vid), q.vid))
    named = [indices.get(q.vid, ("value", q.vid)) for q in qudits]
    if len(set(named)) != len(named) or len({q.vid for q in qudits}) != len(qudits):
        raise CompilationError(
            "get_coupling_line() got the same qudit twice; a coupling line reaches each of "
            "its qudits once",
            code="wrong_argument",
        )
    _refuse_in_a_fill(emitter, qudits, indices)
    lines = emitter._lines
    key = ("_".join(str(q.vid) for q in qudits), _FETCH)
    held = lines.held.get(key)
    _watch_drives(emitter)
    if held is not None:
        lines.share(held)
        _taken(emitter, key, held)
        return (held.cells[0].value,)
    kept = getattr(b, "_arm_lines", None)
    if kept is not None:
        from ._arm_lines import first_fetch, kept_entry

        # Listed among the acquisitions a kept loop fetches before it where
        # fetched in an arm or again after one, as a drive line is, so that
        # a loop around stays kept; elsewhere a loop whose body first
        # fetches a coupling line is written out.
        regions = b._regions
        logged = (bool(regions) and "if" in regions[-1]) or kept_entry(emitter, key) is not None
        if logged:
            log: list[Any] = lines.log
            log.append((_FETCH, _Acquired(qudits)))
        first_fetch(emitter, key, _FETCH, qudits, logged)
    reached = [indices.get(q.vid) for q in qudits]
    _require_declared(b, reached)
    owner, delay, grid = _scheduled_on(b, reached)
    # Counted as an acquisition, and listed among those a rolled loop lifts
    # out only where fetched in an arm (above).
    emitter._acquired[0] += 1
    results: tuple[IRValue, ...]
    if isinstance(b, PackedIRBuilder):
        results = (_packed_line(b, qudits, indices, owner, delay, grid),)
    else:
        said: dict[str, Any] = {}
        if owner >= 0:
            said["controller"] = owner
        if delay:
            said["delay_cycles"] = delay
        if grid:
            said["grid_cycles"] = grid
        results = b.emit("pulse.get_coupling_line", tuple(qudits), (_LINE,), said)
    lines.add(key, results)
    _made(emitter, key)
    return results


def _refuse_in_a_fill(emitter: Any, qudits: list[Any], indices: dict[int, int]) -> None:
    """Refuses a coupling line fetched by the fill of an idle replacement
    unless it reaches the fill's own qudit: a fill may drive that line at
    its tone, as a cat's fill keeps its pump on. The kernel's own coupling
    lines are time on the qudits they reach, which idle replacement reads
    from the module. A trace that fills nothing has no record to ask."""
    sites = getattr(emitter.b, "_sites", None)
    if sites is not None and sites.filling is not None:
        filling = sites.filling
        # A fill that reads out (``_idle_fills``) plays on no coupling line;
        # only a fill that drives and waits names its qudit.
        if getattr(filling, "qudit", None) is None:
            raise filling.refuse("fetches a coupling line")
        if filling.qudit not in [indices.get(q.vid) for q in qudits]:
            raise filling.refuse("fetches a coupling line that does not reach its qudit")
        # The fill's tracer refuses a pulse on a coupling line at baseband:
        # only a tracer that fetched a line in a fill checks, so a kernel's
        # own drives pay nothing for it.
        _watch_drives(emitter)
        # A fill that fetches a second line, or whose tracer was made by
        # one that fetched a line, already checks its drives.
        if isinstance(emitter, _FillDrivesCouplingLines):
            return
        cls = emitter.__class__
        checked = _FILLING.get(cls)
        if checked is None:
            checked = _FILLING[cls] = type(
                f"Filling{cls.__name__}", (_FillDrivesCouplingLines, cls), {"__slots__": ()}
            )
        emitter.__class__ = checked


class _DrivesCouplingLines:
    """A tracer that has fetched a coupling line: its pulse calls come here
    first. A ``drive`` or ``readout`` whose line is a coupling line is this
    module's (it takes no tone, and no calibrated pulse yet); every other
    call goes on to the tracer."""

    __slots__ = ()

    def _emit_pulse_call(self, fname: str, call_args: list[Any]) -> Any:
        if (fname == "drive" or fname == "readout") and call_args:
            line = call_args[0]
            if line.__class__ is IRValue and line.vtype == _LINE:
                return drive(self, fname, call_args)  # type: ignore[arg-type]
        return super()._emit_pulse_call(fname, call_args)  # type: ignore[misc]

    def _value_attribute(self, value: IRValue, name: str) -> Any:
        if value.vtype == _LINE:
            if name == "tone":
                return line_tone(self, value)
            if name == "tones":
                return _LineTones(self, value)
            raise attribute_error(name)
        return super()._value_attribute(value, name)  # type: ignore[misc]


class _FillDrivesCouplingLines(_DrivesCouplingLines):
    """The tracer of a fill that has fetched a coupling line: a ``drive``
    on a coupling line at baseband is refused (a fill drives one only at
    its tone); every other call goes on as for any tracer of coupling
    lines."""

    __slots__ = ()

    def _emit_pulse_call(self, fname: str, call_args: list[Any]) -> Any:
        if fname == "drive" and call_args and (len(call_args) < 3 or call_args[2] is None):
            line = call_args[0]
            if line.__class__ is IRValue and line.vtype == _LINE:
                sites = self.b._sites  # type: ignore[attr-defined]
                if sites.filling is not None:
                    raise sites.filling.refuse("drives a coupling line at baseband")
        return super()._emit_pulse_call(fname, call_args)


# The class of a fill's tracer that has fetched a coupling line, by the
# class it had.
_FILLING: dict[type, type] = {}


class _LineTones(Mapping[tuple[int, int], IRValue]):
    """``line.tones`` of a coupling line: its one tone, by the level change
    of each qudit (in the order the coupling names them) of the part of its
    operator the tone is at."""

    __slots__ = ("_emitter", "_line", "_key")

    def __init__(self, emitter: Any, line: IRValue) -> None:
        self._emitter = emitter
        self._line = line
        self._key = _pump(emitter, line).key

    def __getitem__(self, change: tuple[int, int]) -> IRValue:
        if change != self._key:
            raise NotFoundError(
                f"the coupling line's operator turns at one frequency, by the level changes "
                f"{self._key!r}: line.tones has that key only, line.tone; got {change!r}"
            )
        return line_tone(self._emitter, self._line)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter((self._key,))

    def __len__(self) -> int:
        return 1

    def __repr__(self) -> str:
        return f"<tones of level changes {self._key!r}>"


class _Pump:
    """What the tone of a coupling line of two qudits is: its frequency in
    Hz, the qudits (*a*, *b*, the coupling's order), the scale each qudit's
    drive tone's phase changes turn it by, and the level
    change of the operator's part it is at (``line.tones``' key)."""

    __slots__ = ("frequency_hz", "qudits", "scales", "key")

    def __init__(
        self,
        frequency_hz: float,
        qudits: tuple[int, int],
        scales: tuple[int, int],
        key: tuple[int, int],
    ) -> None:
        self.frequency_hz = frequency_hz
        self.qudits = qudits
        self.scales = scales
        self.key = key


def _line_qudits(emitter: Any, line: IRValue) -> tuple[Any, list[int | None]]:
    """The held channel of the coupling line *line* and the system's
    indices of its qudits."""
    chan = line.chan
    if chan is None:
        raise CompilationError(
            "line.tone of a coupling line needs the line as get_coupling_line() gave it",
            code="wrong_argument",
        )
    held = chan.held
    indices: dict[int, int] = getattr(emitter.b, "_qref_to_qudit", {})
    reached = [indices.get(int(v)) for v in str(held.key[0]).split("_")]
    return held, reached


def _pump(emitter: Any, line: IRValue) -> _Pump:
    """The tone of the coupling line *line*, as its quantum system gives
    it: a line of two qudits whose coupling's operator (``operator=``, or
    the model's exchange) turns in the qudits' references at one frequency
    has a tone there (decision 1776); any other line is refused by name."""
    _, reached = _line_qudits(emitter, line)
    return _pump_of(emitter.b, reached)


def _pump_of(builder: Any, reached: list[int | None]) -> _Pump:
    """``_pump`` of the coupling line of the qudits *reached* (their indices
    in the system), for the builder *builder* (or what ``pulse.load``
    gives in its place, ``_Loaded``)."""
    if len(reached) != 2:
        raise CompilationError(
            "a coupling line of one qudit (its tuning) has no tone: it plays a baseband "
            "waveform, drive(line, waveform)",
            code="unknown_attribute",
        )
    if any(q is None or q < 0 for q in reached):
        raise CompilationError(
            "line.tone of the coupling line of a qudit that a call binds (a parameter "
            "annotated Qudit) is not available yet; pass the qudit as a static argument",
            code="unknown_attribute",
        )
    target = getattr(getattr(builder, "line_tones", None), "__self__", None)
    if target is None:
        raise CompilationError(
            "line.tone of a coupling line needs the quantum system: compile the kernel for one",
            code="unknown_attribute",
        )
    from ..quantum_systems.base import _coupling_operator

    described = target._description
    a, b = described.coupling(*reached).qudits
    coupling = described.coupling(a, b)
    where = f"the coupling of qudits {a} and {b}"
    model = described.model
    if coupling.operator is not None:
        from ..runtime._operator_terms import groups

        changes = list(groups(coupling, int(model.levels_of(a)), int(model.levels_of(b))))
    elif _coupling_operator(model) == "exchange":
        # g (a b^dagger + h.c.): one part, at f_b - f_a.
        changes = [(-1, 1)]
    else:
        changes = []
    frequencies = {q: builder.line_tones(q, False) for q in (a, b)}
    fa, fb = (tones[default] for default, tones in (frequencies[a], frequencies[b]))
    offsets = getattr(described, "_frame", None) == "shared_reference"
    turning: dict[float, list[tuple[int, int]]] = {}
    for p, q in changes:
        if offsets and p + q:
            raise CompilationError(
                f"line.tone: a part of the operator of {where} changes the levels by "
                f"({p}, {q}), so it turns at {p} f_{a} + {q} f_{b}, which takes the frequencies "
                "in Hz the system gives as offsets",
                code="unknown_attribute",
                fix="give the qudits their frequencies in Hz",
            )
        w = p * fa + q * fb
        if w != 0.0:
            turning.setdefault(abs(w), []).append((p, q) if w > 0 else (-p, -q))
    if not turning:
        raise CompilationError(
            f"the operator of {where} does not turn in its qudits' references, so its coupling "
            "line has no tone; it plays at baseband: drive(line, waveform)",
            code="unknown_attribute",
        )
    if len(turning) > 1:
        shown = " and ".join(f"{f / 1e9:g} GHz" for f in sorted(turning))
        raise CompilationError(
            f"the operator of {where} turns at {shown}; a coupling line's tone is at one frequency",
            code="unknown_attribute",
            fix="give the coupling an operator whose parts turn at one frequency",
        )
    ((frequency, oriented),) = turning.items()
    if len(set(oriented)) > 1:
        raise CompilationError(
            f"the operator of {where} turns at {frequency / 1e9:g} GHz through the level "
            f"changes {sorted(set(oriented))}, which a phase change of its qudits turns "
            "differently; a coupling line's tone follows one",
            code="unknown_attribute",
        )
    # The part turning at -|w| as the operator writes it, else at +|w|:
    # line.tones' key.
    key = next((c for c in changes if c[0] * fa + c[1] * fb == -frequency), None)
    if key is None:
        key = next(c for c in changes if c[0] * fa + c[1] * fb == frequency)
    # A virtual Z x on qudit a's drive tone turns the pump by p x, oriented
    # as the part that turns at +|w| (exec/CAT-step5.INTERFACE.md).
    sa, sb = oriented[0]
    return _Pump(float(frequency), (a, b), (sa, sb), key)


def line_tone(emitter: Any, line: IRValue) -> IRValue:
    """``line.tone`` of a coupling line: the line's tone, made once for the
    whole program, as a drive line's is."""
    held, _ = _line_qudits(emitter, line)
    lines = emitter._lines
    key = (*held.key, _PUMP)
    tone = lines.held.get(key)
    if tone is not None:
        lines.share(tone)
        _taken(emitter, key, tone)
        return tone.cells[0].value  # type: ignore[no-any-return]
    pump = _pump(emitter, line)
    b = emitter.b
    if getattr(b, "_arm_lines", None) is not None:
        # Taken first in an arm, or again after one, as a line is fetched.
        from ._arm_lines import first_take

        first_take(emitter, held.key, key, "line.tone")
    (a, sa), (c, sc) = zip(pump.qudits, pump.scales, strict=True)
    if isinstance(b, PackedIRBuilder):
        from .packed_ir_builder import _f2i

        vid = b._next_id
        b._next_id = vid + 1
        b._op_count += 1
        b._put((_header(_COUPLING_TONE, 7), vid, _f2i(pump.frequency_hz), _f2i(0.0), a, sa, c, sc))
        value = IRValue(vid, _TONE)
    else:
        (value,) = b.emit(
            "pulse.tone",
            (),
            (_TONE,),
            {
                "frequency_hz": pump.frequency_hz,
                "phase_rad": 0.0,
                "transition": (),
                "coupling_tone": (a, sa, c, sc),
            },
        )
    # Made once for the whole program, like a line: a rolled loop body that
    # makes one is unrolled.
    emitter._acquired[0] += 1
    made = value.vid
    lines.add(key, (value,))
    if getattr(b, "_arm_lines", None) is not None:
        from ._arm_lines import adopted

        value = adopted(emitter, lines.held[key], made)
    _made(emitter, key)
    return value


def _made(emitter: Any, key: tuple[Any, ...]) -> None:
    """A coupling line or its tone made just now under *key*: one that a
    fill made is noted, for the kernel's first take of it (``_taken``).
    A trace that fills nothing, or whose fills make none, pays one lookup."""
    b = emitter.b
    sites = getattr(b, "_sites", None)
    if sites is None or sites.filling is None:
        return
    made = _made_by_fills(b, sites)
    made.held[key] = emitter._lines.held[key]
    tile = _tile(sites.plan, sites.inserting)
    if tile is not None and tile.scope and getattr(sites, "made_in_loop", None) is None:
        # Made once for the whole program, so a loop of the kernel whose
        # body makes one is unrolled, and the windows planned in it as one
        # body are not written: ``Sites.finish`` raises this then.
        filling = sites.filling
        reached = sorted(filling.qudits.get(int(vid), -1) for vid in key[0].split("_"))
        what = "the tone of the" if key[-1] == _PUMP else "the"
        named = f"qudit{'s' if len(reached) > 1 else ''} {' and '.join(map(str, reached))}"
        sites.made_in_loop = CompilationError(
            f"idle replacement: fill {filling.name}() takes {what} coupling line of {named} "
            "first in a loop of the kernel, where it fills a window in each round; a "
            "coupling line and its tone are made once for the whole program, so that loop "
            "cannot be kept as one body",
            code="unsupported_construct",
            fix="fetch the coupling line and take its tone (line.tone) in the kernel before "
            "the loop",
        )


def _taken(emitter: Any, key: tuple[Any, ...], held: Any) -> None:
    """The kernel takes the coupling line or tone *held*. If a fill made
    it, the kernel's first take counts as making it, as it does in the
    trace without fills from which the windows were planned: a rolled loop
    body that takes it first is unrolled in both."""
    b = emitter.b
    made = getattr(b, "_made_by_fills", None)
    if made is None or made.held.get(key) is not held or b._sites.filling is not None:
        return
    made.hook(b)
    del made.held[key]
    made.taken.append((key, held))
    emitter._acquired[0] += 1


class _MadeByFills:
    """The coupling lines and tones the fills of one trace made, by their
    key among its held lines, that the kernel has not taken yet; and the
    kernel's first takes of such ones, in order. A rollback (a loop body
    traced again) undoes the takes made since its checkpoint, so the next
    one is the first again: ``marks`` has the number of takes at each
    checkpoint, by the checkpoint's id, with its cursor and next value id."""

    __slots__ = ("held", "taken", "marks", "rollback", "checkpoint")

    def __init__(self) -> None:
        self.held: dict[tuple[Any, ...], Any] = {}
        self.taken: list[tuple[tuple[Any, ...], Any]] = []
        self.marks: dict[int, tuple[int, int, int]] = {}
        self.rollback: Any = None
        self.checkpoint: Any = None

    def hook(self, b: Any) -> None:
        """Put the builder's checkpoint and rollback through this record,
        again if a tracer put its own rollback back since (``_loop_bits.
        _as_it_is``)."""
        if self.rollback is None or b.__dict__.get("rollback") is not self.rollback:
            rollback = b.rollback

            def rolled_back(checkpoint: tuple[Any, ...]) -> None:
                rollback(checkpoint)
                mark = self.marks.get(id(checkpoint))
                # A checkpoint from before this record has no takes after it.
                count = 0
                if mark is not None and mark[1:] == (checkpoint[0], checkpoint[1]):
                    count = mark[0]
                taken = self.taken
                while len(taken) > count:
                    key, held = taken.pop()
                    self.held[key] = held

            # What it is put over (``_arm_lines._hook``).
            rolled_back.wraps = rollback  # type: ignore[attr-defined]
            self.rollback = b.rollback = rolled_back
        if self.checkpoint is None or b.__dict__.get("checkpoint") is not self.checkpoint:
            checkpoint = b.checkpoint

            def checkpointed() -> tuple[Any, ...]:
                point: tuple[Any, ...] = checkpoint()
                self.marks[id(point)] = (len(self.taken), point[0], point[1])
                return point

            self.checkpoint = b.checkpoint = checkpointed


def _made_by_fills(b: Any, sites: Any) -> _MadeByFills:
    """The record of *b*'s trace, made with its first fill's line or tone
    (a trace again has a builder of its own: a refusal noted in the trace
    before is dropped)."""
    made: _MadeByFills | None = getattr(b, "_made_by_fills", None)
    if made is None:
        made = b._made_by_fills = _MadeByFills()
        sites.made_in_loop = None
    made.hook(b)
    return made


def _tile(plan: Any, number: int | None) -> Any:
    """The tile *number* of *plan* (the one being written), or None."""
    if plan is None or number is None:
        return None
    for tiles in (*plan.before.values(), *plan.after.values(), plan.end or ()):
        for tile in tiles:
            if tile.number == number:
                return tile
    return None


# The class of a tracer that has fetched a coupling line, by the class it had.
_WATCHING: dict[type, type] = {}


def _watch_drives(emitter: Any) -> None:
    """From the first coupling line of a trace on, the tracer is of a class
    that looks at its pulse calls first (``_DrivesCouplingLines``), and so
    are the tracers of the kernels and helpers it is called from, which
    the line may go back to: they are the tracers of this trace on the call
    stack, since a helper is traced inside its caller. A tracer made later
    takes its maker's class. A trace without coupling lines keeps the
    tracer's class."""
    if isinstance(emitter, _DrivesCouplingLines):
        return
    _watch(emitter)
    from ._emitter import PulseIREmitter as Tracer

    builder = emitter.b
    caller: Any = sys._getframe(1)
    while caller is not None:
        owner = caller.f_locals.get("self")
        # Only a tracer of this trace: nothing else on the stack is read.
        if (
            isinstance(owner, Tracer)
            and getattr(owner, "b", None) is builder
            and not isinstance(owner, _DrivesCouplingLines)
        ):
            _watch(owner)
        caller = caller.f_back


def _watch(emitter: Any) -> None:
    cls = emitter.__class__
    watching = _WATCHING.get(cls)
    if watching is None:
        watching = _WATCHING[cls] = type(
            f"Coupled{cls.__name__}", (_DrivesCouplingLines, cls), {"__slots__": ()}
        )
    emitter.__class__ = watching


def _scheduled_on(b: Any, reached: list[int | None]) -> tuple[int, int, int]:
    """What the control system says of the coupling line of *reached* (the
    qudits' indices) to the scheduler: the index of the controller that
    drives it among several (-1 with one controller, or where no control
    system is given), its delay in program cycles, whole timesteps of the
    line as a drive line's are (``_clocks.line_delays``), and, for a line
    that states its own timestep or sample rate, its timestep in program
    cycles (0: its controller's)."""
    machine: Any = getattr(b, "machine", None)
    system = getattr(machine, "_system", None)
    # One controller of a system is compiled for as the only one, as the
    # program's clock plan is made (compiler._clocked_builder).
    if getattr(machine, "controller", None) is not None:
        controllers = (machine.controller,)
    elif system is not None:
        controllers = system.controllers
    else:
        return (-1, 0, 0)
    several = len(controllers) > 1
    if any(q is None or q < 0 for q in reached):
        # A qudit a call binds: which line it is, is known when it is bound.
        if several or any(
            line.delay_ns or own_grid(line) for c in controllers for line in c.coupling_lines
        ):
            raise UnsupportedError(
                "the coupling line of a qudit that a call binds (a parameter annotated Qudit) "
                "is not scheduled on a control system of several controllers, or one whose "
                "coupling lines have a delay or a timestep of their own, yet; pass the qudit "
                "as a static argument"
            )
        return (-1, 0, 0)
    acts_on = tuple(sorted(q for q in reached if q is not None))
    for index, controller in enumerate(controllers):
        for line in controller.coupling_lines:
            if line.qudits == acts_on:
                clock = _clock_of(b, index)
                grid = (
                    line_grid(line, controller, clock, float(b.clock_ghz)) if own_grid(line) else 0
                )
                delay = _delay_cycles(b, line, controller, clock, grid) if line.delay_ns else 0
                return (index if several else -1, delay, grid)
    return (-1, 0, 0)


def own_grid(line: Any) -> bool:
    """Whether coupling line *line* states a timestep or a sample rate of its own."""
    return line.cycles_per_timestep is not None or line.sample_rate_ghz is not None


def line_grid(line: Any, controller: Any, clock: Any, program_ghz: float) -> int:
    """The timestep of coupling line *line* of *controller* in program
    cycles: whole steps of its ``cycles_per_timestep`` (else the
    controller's) of the controller's clock (*clock*, its ``ControllerClock``,
    or ``None`` on the program clock) and whole samples of its sample rate
    (else the controller's), as a controller's grid is made
    (``_clocks._plan``)."""
    from fractions import Fraction

    from .. import _clocks

    steps = line.cycles_per_timestep or controller.cycles_per_timestep
    rate = line.sample_rate_ghz if line.sample_rate_ghz is not None else controller.sample_rate_ghz
    ratio = Fraction(1) if clock is None else clock.ratio
    grid = _clocks.timestep(ratio, steps)
    if rate is not None:
        grid = math.lcm(grid, _clocks._sample_step(rate, program_ghz))
    return grid


def _clock_of(b: Any, index: int) -> Any:
    """The ``ControllerClock`` of the *index*-th controller of the program
    *b* traces, or ``None`` where the program has no clock plan."""
    plan = getattr(getattr(b, "line_grid", None), "__self__", None)
    if plan is None:
        return None
    clocks = plan.controllers
    return clocks[index if index < len(clocks) else 0]


def _delay_cycles(b: Any, line: Any, controller: Any, clock: Any, own: int) -> int:
    """The delay of *line*, a coupling line of *controller* (whose clock is
    *clock*), in program cycles: whole timesteps of the line (*own*, its
    timestep of its own, else the controller's)."""
    from .._clocks import told
    from .._errors import InvalidValueError

    program_ghz = float(b.clock_ghz)
    grid = own or (1 if clock is None else clock.grid)
    own_ghz = program_ghz if clock is None else clock.clock_ghz
    ns = line.delay_ns
    step_ns = grid / program_ghz
    steps = ns / step_ns
    fine_max = controller.max_fine_delay_ns
    whole = math.floor(steps + 1e-9) if fine_max > 0 else round(steps)
    rest = ns - whole * step_ns
    if abs(rest) < 1e-9:
        rest = 0.0
    if fine_max > 0 and rest > fine_max + 1e-9:
        raise InvalidValueError(
            f"{line!r} is delayed {ns:g} ns (its delay_ns), {rest:g} ns past a whole number "
            f"of its {step_ns:g} ns timesteps, and the controller adds at most {fine_max:g} ns "
            f"of fine delay; raise its max_fine_delay_ns to {told(rest)}, or calibrate the "
            f"delay to {told(whole * step_ns)} or {told((whole + 1) * step_ns)} ns"
        )
    if fine_max == 0 and abs(rest) * own_ghz > controller.alignment_tolerance_cycles + 1e-9:
        low = math.floor(steps + 1e-9) * step_ns
        raise InvalidValueError(
            f"{line!r} is delayed {ns:g} ns (its delay_ns), {abs(rest):g} ns "
            f"({abs(rest) * own_ghz:g} of its controller's cycles) from a whole number of its "
            f"{step_ns:g} ns timesteps, and the controller has no fine delay; give it "
            f"max_fine_delay_ns, raise its alignment_tolerance_cycles to "
            f"{told(abs(rest) * own_ghz)}, or calibrate the delay to {told(low)} or "
            f"{told(low + step_ns)} ns"
        )
    if abs(whole * grid) > 2**60:
        raise InvalidValueError(
            f"{line!r} is delayed {ns:g} ns (its delay_ns), more than a program lasts: at "
            f"most 2**60 cycles, {2**60 / program_ghz:.3g} ns"
        )
    return int(whole * grid)


def _require_declared(b: Any, reached: list[int | None]) -> None:
    """Refuses a line the quantum system declares no control for, or that no
    coupling line of the control system reaches: *reached* are the qudits'
    indices in the system (None, or negative, for a qudit a call binds at
    run time: its line is checked when it is bound, by the control system's
    check of each call, so it is refused without a control system)."""
    target = getattr(getattr(b, "line_tones", None), "__self__", None)
    if target is None:
        return
    # The control system the kernel is compiled for, else the quantum system's.
    machine: Any = getattr(b, "machine", None)
    system = getattr(machine, "_system", None)
    if system is not None:
        controllers: Any = system.controllers
    elif getattr(machine, "controller", None) is not None:
        controllers = (machine.controller,)
    else:
        system = target.control_system
        controllers = None if system is None else system.controllers
    if any(q is None or q < 0 for q in reached):
        if controllers is None:
            from .._calibration_definitions import DEFINING

            if DEFINING.get():
                # A definition's: the call that binds the qudits fetches the
                # line of each (kernel/_definition_calls.py) and checks it.
                return
            raise CompilationError(
                "get_coupling_line(): the line of a qudit that a call binds (a parameter "
                "annotated Qudit) is checked when the qudit is bound, which a kernel with no "
                "control system does not do",
                code="control_system",
                fix="compile the kernel for a control system, or pass the qudit as a static "
                "argument (leave its parameter unannotated)",
            )
        return
    from .._coupling_lines import _and, reach_problem

    acts_on = tuple(sorted(q for q in reached if q is not None))
    if controllers is not None:
        declared = [line for controller in controllers for line in controller.coupling_lines]
        if not any(line.qudits == acts_on for line in declared):
            near = [repr(line) for line in declared if not set(acts_on).isdisjoint(line.qudits)]
            many = len(acts_on) > 1
            if near:
                fix = f"the coupling lines that reach {'them' if many else 'it'} are " + ", ".join(
                    near
                )
            elif declared:
                fix = "the control system's coupling lines are " + ", ".join(map(repr, declared))
            else:
                fix = (
                    "the control system has no coupling line: give the controller that plays "
                    f"it one, as controller.with_coupling_lines([CouplingLine("
                    f"{acts_on[0] if len(acts_on) == 1 else acts_on!r})]), or compile the "
                    "kernel for the quantum system with no control system "
                    "(quantum_system.replace(control_system=None))"
                )
            raise CompilationError(
                f"get_coupling_line(): no coupling line of the control system acts on exactly "
                f"qudit{'s' if many else ''} {_and(acts_on)}",
                code="wrong_argument",
                fix=fix,
            )
    problem = reach_problem(acts_on, target._description, system)
    if problem is not None:
        raise CompilationError(
            f"get_coupling_line(): {problem[0]}", code="wrong_argument", fix=problem[1]
        )


def _packed_line(
    b: Any,
    qudits: list[IRValue],
    indices: dict[int, int],
    owner: int = -1,
    delay: int = 0,
    grid: int = 0,
) -> IRValue:
    """The packed record of a coupling line: its result takes one value id
    and each further qudit one more, unused, so that the builder's table
    of the qudits that lines are on lists every qudit of the line and
    forgets them with the line when a traced loop body is undone. With what
    the control system says of the line (*owner*, the controller that drives
    it among several; *delay*, in program cycles; *grid*, its own timestep
    in program cycles), the record ends in the two, or the three with a
    timestep; without, it is the record it was."""
    count = len(qudits)
    facts: tuple[int, ...] = ()
    if grid:
        facts = (owner, delay, grid)
    elif owner >= 0 or delay != 0:
        facts = (owner, delay)
    if count + len(facts) + 2 >= _MAX_PAYLOAD:
        raise CompilationError(
            f"get_coupling_line() of {count} qudits: a coupling line reaches at most "
            f"{_MAX_PAYLOAD - len(facts) - 3}",
            code="limit_exceeded",
        )
    vid = b._next_id
    b._next_id = vid + count
    b._op_count += 1
    reached = [indices.get(q.vid, 0) for q in qudits]
    for place, qudit in enumerate(reached):
        b._line_qudit[vid + place] = qudit
    b._put((_header(_ALLOC_COUPLING, count + 2 + len(facts)), count, vid, *reached, *facts))
    return IRValue(vid, _LINE)


def drive(emitter: PulseIREmitter, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
    """``drive(line, waveform)`` on a coupling line: the waveform itself, at
    baseband, with no tone."""
    line = call_args[0]
    if len(call_args) < 2:
        from ._emit_errors import line_op_arity_error

        raise line_op_arity_error(fname, len(call_args))
    if fname != "drive":
        raise CompilationError(
            f"{fname}() takes a readout line, got a coupling line; a coupling line plays "
            "with drive(line, waveform)",
            code="wrong_argument",
        )
    tone = call_args[2] if len(call_args) > 2 else None
    if tone is not None:
        own = None
        if line.__class__ is IRValue and line.chan is not None:
            own = emitter._lines.held.get((*line.chan.held.key, _PUMP))
        if (
            tone.__class__ is not IRValue
            or tone.vtype != _TONE
            or own is None
            or tone.chan is None
            or tone.chan.held is not own
        ):
            raise CompilationError(
                "drive() on a coupling line plays at baseband, or at the line's own tone: "
                "a coupling line takes no other tone",
                code="wrong_argument",
                fix="call it as drive(line, waveform), or drive(line, waveform, tone=line.tone)",
            )
    waveform = call_args[1]
    if waveform.__class__ is not IRValue or waveform.vtype != "waveform":
        from ..quantum_systems.base import _Component
        from ._emitter import _describe

        if isinstance(waveform, _Component):
            raise calibrated_error(waveform, fname)
        raise CompilationError(
            f"drive(): argument 2 must be a waveform, got {_describe(waveform)}",
            code="wrong_argument",
            fix="pass a real waveform such as square(duration, amplitude)",
        )
    chan = line.chan
    if chan is not None and chan.value is not line:
        line = chan.value
    b = emitter.b
    rates = getattr(b, "coupling_rates", None)
    if rates is not None:
        waveform = _at_line_rate(emitter, line, waveform, rates)
    if tone is not None:
        return _toned(emitter, fname, line, waveform, tone)
    if isinstance(b, PackedIRBuilder):
        complex_by = _complex_by(b, waveform.vid)
        if complex_by:
            raise CompilationError(
                "drive() on a coupling line plays a real waveform; this one is made from "
                f"{complex_by}",
                code="invalid_waveform",
                fix="a coupling line plays at baseband: give it a real amplitude, and a "
                "drag() only with beta 0",
            )
    results: tuple[IRValue, ...]
    if isinstance(b, PackedIRBuilder):
        vid = b._next_id
        b._next_id = vid + 1
        b._op_count += 1
        # start_cycles and duration_cycles are set by the scheduler.
        b._put(
            (_header(_DRIVE_COUPLING, 5), line.vid, waveform.vid, vid, _UNSCHEDULED, _UNSCHEDULED)
        )
        results = (IRValue(vid, _LINE),)
    else:
        results = b.emit("pulse.drive_baseband", (line, waveform), (_LINE,), {})
    # Through the channels, which note the move for an open if.
    emitter._lines.rebind_linear(emitter, fname, [line, waveform], results)
    return results


def _at_line_rate(
    emitter: Any,
    line: IRValue,
    waveform: IRValue,
    rates: Mapping[tuple[int, ...], tuple[int, int] | None],
) -> IRValue:
    """*waveform* with its samples made for the sample rate of the
    coupling line *line* (*rates*, by the qudits each line reaches): what
    custom() made is sampled again for it, and samples given for another
    rate fail."""
    from ._durations import _rate_ghz, _rate_text, _resampled

    sampled = getattr(emitter, "_sampled", None)
    record = None if sampled is None else sampled.get(waveform.vid)
    if record is None or line.chan is None:
        return waveform
    _, reached = _line_qudits(emitter, line)
    acts_on = tuple(sorted(q for q in reached if q is not None and q >= 0))
    if len(acts_on) != len(reached) or acts_on not in rates:
        # A qudit a call binds: its line states no rate of its own
        # (_scheduled_on refuses one that does).
        return waveform
    rate = rates[acts_on]
    again = _resampled(emitter, waveform, rate)
    if again is None:
        from .._coupling_lines import _and

        program = float(getattr(emitter.b, "clock_ghz", 2.0))
        shown = " and ".join(sorted(f"{_rate_ghz(m, program):g} GHz" for m in record[0]))
        line_ghz = _rate_ghz(rate, program)
        many = len(acts_on) > 1
        raise CompilationError(
            f"drive(): the waveform on the coupling line of qudit{'s' if many else ''} "
            f"{_and(acts_on)} holds samples made for {shown}, and the line's sample rate "
            f"is {line_ghz:g} GHz ({_rate_text(rate or (1, 1))}), which would change how "
            f"long they last; make them for it with sample_rate_ghz={line_ghz:g}, or build "
            "the waveform with custom(duration, f), which samples it at the rate of the "
            "line it drives",
            code="invalid_waveform",
        )
    return again


def _toned(
    emitter: Any, fname: str, line: IRValue, waveform: IRValue, tone: IRValue
) -> tuple[Any, ...]:
    """``drive(line, waveform, tone=line.tone)``: the regular ``pulse.drive``
    on the coupling line, at its tone (decision 308): the waveform may be
    complex, as at any tone."""
    b = emitter.b
    current = tone.chan.value if tone.chan is not None else tone
    # In the fill of an idle replacement, the pulse is one the fill writes.
    sites = getattr(b, "_sites", None)
    filling = None if sites is None else sites.filling
    if filling is not None:
        mark = b._cur
    results: tuple[IRValue, ...]
    if isinstance(b, PackedIRBuilder):
        vid = b._next_id
        b._next_id = vid + 2
        b._op_count += 1
        b._put(
            (
                _header(_DRIVE_COUPLING_TONED, 7),
                line.vid,
                waveform.vid,
                current.vid,
                vid,
                vid + 1,
                _UNSCHEDULED,
                _UNSCHEDULED,
            )
        )
        results = (IRValue(vid, _LINE), IRValue(vid + 1, _TONE))
    else:
        results = b.emit("pulse.drive", (line, waveform, current), (_LINE, _TONE), {})
    if sites is not None and filling is not None:
        sites.written_coupling(b, mark, line, waveform, isinstance(b, PackedIRBuilder))
    emitter._lines.rebind_linear(emitter, fname, [line, waveform, current], results)
    return results


def calibrated_error(pulse: Any, fname: str = "drive") -> CompilationError:
    """The error for a calibrated pulse driven on a coupling line."""
    return CompilationError(
        f"{fname}(): {pulse!r} is a calibrated pulse; the calibrated gates of a coupling line "
        "are not available yet",
        code="calibration",
        fix="drive the coupling line with a waveform, such as square(duration, amplitude)",
    )


# The waveform records pulse-verify knows to be real, and those made from
# other waveforms.
_REAL_SHAPES = frozenset(
    {_WF_GAUSSIAN, _WF_COSINE, _WF_TANH_RAMP, _WF_GAUSS_SQUARE, _WF_CUSTOM_SAMPLES}
)
_COMBINED = frozenset({_WF_ADD, _WF_SUB, _WF_MUL})
# Those of one waveform: [result, waveform, ...].
_UNARY = frozenset({_WF_NEG, _WF_SCALE, _WF_DERIVATIVE})


def _complex_by(b: Any, vid: int) -> str | None:
    """What the waveform *vid* of the packed program is made from that has
    an imaginary part, where the program says: a square with an imaginary
    amplitude, a DRAG pulse with a beta other than 0, a waveform times a
    complex factor, or a sum, difference, product, multiple, negation or
    derivative of one. None for a real waveform and for
    one the program does not decide (a beta that is a kernel argument, a
    waveform chosen at run time), which pulse-verify decides. The records
    are read once: each call reads those written since the last."""
    scan = b.__dict__.get("_coupling_waveforms")
    if scan is None:
        scan = b._coupling_waveforms = [0, {}]
        undo = b.rollback

        def rollback(checkpoint: tuple[Any, ...]) -> None:
            # A traced body that is undone gives its records and value ids
            # back: read from the start again.
            scan[0] = 0
            scan[1].clear()
            undo(checkpoint)

        b.rollback = rollback
    found: dict[int, str | None] = scan[1]
    buf, cur, end = b._buf, scan[0], b._cur
    while cur < end:
        word = buf[cur]
        opcode, length, mask = word & 0xFF, (word >> 8) & 0xFF, word >> 16
        start = cur + 1
        if length == _MAX_PAYLOAD:
            length, start = buf[cur + 1], cur + 2
        if opcode == _WF_SQUARE:
            imaginary = _F64.unpack(_I64.pack(buf[start + 3]))[0]
            literal = not mask & (1 << 3)
            found[buf[start]] = (
                f"square() with the amplitude's imaginary part {imaginary!r}"
                if literal and imaginary != 0.0
                else None
            )
        elif opcode == _WF_DRAG:
            beta = _F64.unpack(_I64.pack(buf[start + 4]))[0]
            if mask & (1 << 4):
                found.pop(buf[start], None)
            else:
                found[buf[start]] = f"drag() with beta {beta!r}" if beta != 0.0 else None
        elif opcode in _REAL_SHAPES:
            found[buf[start]] = None
        elif opcode == _WF_SCALE_COMPLEX:
            found[buf[start]] = "a waveform times a complex factor"
        elif opcode in _COMBINED or opcode in _UNARY:
            operands = buf[start + 1 : start + (2 if opcode in _UNARY else length)]
            reasons = [found.get(v, "") for v in operands]
            by = next((r for r in reasons if r), None)
            if by:
                found[buf[start]] = by
            elif all(r is None for r in reasons):
                found[buf[start]] = None
            else:
                found.pop(buf[start], None)
        cur = start + length
    scan[0] = end
    return found.get(vid)


def attribute_error(name: str) -> CompilationError:
    """The error for ``line.name`` on a coupling line."""
    if name == "get_calibration":
        return CompilationError(
            "the calibrated gates of a coupling line are not available yet",
            code="calibration",
            fix="drive the coupling line with a waveform, such as square(duration, amplitude)",
        )
    return CompilationError(
        f"a coupling line has no attribute {name!r}",
        code="unknown_attribute",
        fix="a coupling line plays a baseband waveform: it has no tone, so no phase or "
        "frequency to change"
        if name in ("tone", "tones")
        else "a coupling line is driven with drive(line, waveform)",
    )


class _Loaded:
    """What ``get_coupling_line`` and ``line.tone`` read of the builder of a
    kernel, for a function ``pulse.load`` loads: the control system it is
    loaded on (*machine*), the quantum system's tones and the clock plan's
    grids (*traced*, what the plan was set on)."""

    __slots__ = ("clock_ghz", "line_grid", "line_tones", "machine")

    def __init__(self, machine: Any, target: Any, traced: Any) -> None:
        self.machine = machine
        self.clock_ghz = target.clock_ghz
        self.line_tones = target._line_tones
        self.line_grid = getattr(traced, "line_grid", None)


def place_loaded_lines(bound: Any, machine: Any, target: Any, traced: Any, classical: bool) -> bool:
    """Each coupling line of *bound*, a function ``pulse.load`` bound to its
    qudits, gets what compile gives a line it fetches: the controller that
    drives it, its delay and its own timestep from the control system, and
    for a line driven at its tone, that tone's frequency and following from
    the quantum system. What compile refuses of a line, this refuses in
    the same words, a classical call (*classical*, whether the function
    calls one) beside a line among it. Whether some coupling line has a
    delay."""
    lines = bound.coupling_lines()
    if not lines:
        return False
    if classical:
        raise UnsupportedError(
            "a program that holds a coupling line cannot hold a classical call yet"
        )
    b = _Loaded(machine, target, traced)
    facts = []
    for qudits, toned in lines:
        reached: list[int | None] = list(qudits)
        _require_declared(b, reached)
        owner, delay, grid = _scheduled_on(b, reached)
        pump = None
        if toned:
            found = _pump_of(b, reached)
            (a, sa), (c, sc) = zip(found.qudits, found.scales, strict=True)
            pump = (found.frequency_hz, a, sa, c, sc)
        facts.append((list(qudits), owner, delay, grid, pump))
    bound.place_coupling_lines(facts)
    return any(delay for _, _, delay, _, _ in facts)
