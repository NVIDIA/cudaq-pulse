# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement for fills that do more than drive and wait: a fill
that reads out, syncs its lines, branches on what it read or sends
requests, on its own qudit's lines and on the lines other qudits have in
the kernel (an anchored fill).

A rule whose fill only drives and waits is compiled by ``_idle`` and
``_idle_windows`` and runs none of this module, which is not imported for
it. A fill that does more says so while it is traced (``NotPlainError``).
``_specialize_fills`` then compiles the program: with its own record of
the trace (``FillSites``) and its own checks of a fill, lengths read from
the schedule, windows left alone for what their fills bring, and the proof
of what a fill reads out and sends. It plans with ``_idle_windows.plan``
and proves with ``_idle_windows.prove`` and the checks that runs, the same
code, raising the internal error it marks as misplaced (``_rebound``).
"""

from __future__ import annotations

import dataclasses
import functools
import sys
import threading
import types
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Any

from . import _idle as _driver
from . import _idle_reads as _reads
from . import _idle_windows as _windows
from ._errors import (
    CompilationError,
    InternalError,
    InvalidValueError,
    UnsupportedError,
)
from ._idle import (
    _TRIALS,
    _chosen,
    _cycles,
    _EmptyFillError,
    _float_wait,
    _guard_fill,
    _IdleKernel,
    _IdleOptions,
    _traced,
)
from ._idle_index import _reach, _Spans
from ._idle_reads import NotPlainError
from ._idle_rules import _Rules
from ._idle_windows import (
    _ACQUIRING,
    _INDEX_FROM,
    _LETTERS,
    _PLAYS,
    _SITE_CALLS,
    _SITE_KINDS,
    Gap,
    IdleWindows,
    Plan,
    Site,
    Tile,
    _Event,
    _lay,
    _overlap,
    gaps,
    read,
    report,
)
from .compiler import _DEFAULT_MACHINE, CompileOptions

if TYPE_CHECKING:
    from .kernel._emitter import PulseIREmitter
    from .kernel._kernel import Kernel, _Entry


# The globals of every function ``_rebound`` made: ``Counting`` counts the
# ``_overlap`` they call too.
_SCOPES: list[dict[str, Any]] = []


def _rebound(function: Any, **names: Any) -> Any:
    """*function* of ``_idle_windows``, the same code, with *names* in
    place of that module's own names (the others as they are when this
    module is imported). ``_idle_windows`` stays what a fill that only
    drives and waits has always run, to the bytecode: where the other
    fills need one of its functions with another check inside, they take
    it this way and it takes nothing for them."""
    scope = dict(vars(_windows))
    scope.update(names)
    _SCOPES.append(scope)
    return types.FunctionType(
        function.__code__, scope, function.__name__, function.__defaults__, function.__closure__
    )


# The gaps being found by this thread: by the id of a qudit's list of
# readouts, [the list, how many gaps asked about it, its index if built].
_near = threading.local()


def _lay_near(gap: Gap, readouts: list[_Event]) -> None:
    """``_lay`` in a program that has many gaps and readouts of a qudit:
    once the gaps asked about times the readouts pass ``_INDEX_FROM``,
    each gap is given the readouts that can run during it
    (``_ReadoutIndex``) and not all."""
    entry = _near.state.setdefault(id(readouts), [readouts, 0, None])
    if entry[2] is None:
        entry[1] += 1
        if entry[1] * len(readouts) <= _INDEX_FROM:
            _lay(gap, readouts)
            return
        entry[2] = _ReadoutIndex(readouts)
    _lay(gap, entry[2].near(gap))


def gaps_near(
    lines: list[tuple[str, int]], items: list[Any], reaches_moving: Any = ()
) -> dict[int, list[Gap]]:
    """``gaps``, each gap given the readouts near it (``_lay_near``)."""
    _near.state = {}
    try:
        found: dict[int, list[Gap]] = _gaps_near(lines, items, reaches_moving)
        return found
    finally:
        _near.state = None


class FillSites:
    """``Sites`` for a fill that may do more than drive and wait, and for
    an anchored fill: the record one trace keeps of its numbered ops,
    in program order.

    With a *plan*, the trace also writes it: at the points the plan names,
    the waits and fills of its tiles (``rule`` gives the fill)."""

    reads: list[tuple[int, int, Any, int]]
    sends: list[tuple[int, int, int, tuple[int, ...]]]
    readout_lines: dict[Any, int]
    numbers: dict[int, Any]

    def __init__(self, plan: Plan | None = None, rule: Any = None) -> None:
        self.log: list[Site] = []
        # The kernel's own ops recorded so far (all of them without a plan).
        self.hosts = 0
        # Whether a pulse call is being emitted (calls nest: a calibrated
        # gate emits its ops through the same entry), or a tile written.
        self.busy = False
        # By number of the next op of the kernel: the regions in which a
        # statement began since the op before it.
        self.entering: dict[int, set[tuple[int, ...]]] = {}
        self.plan = plan
        self.rule = rule
        # A staggered rule's colour of each qudit and the number of
        # colours: its fill is traced as fill(qudit, window, colour).
        self.colours = None if plan is None else plan.colours
        # The tile being written (its number), the window of its fill being
        # written ((start, end) as reported), and the fill being traced.
        self.inserting: int | None = None
        self.part: tuple[int, int] | None = None
        self.filling: _ReadingFilling | None = None
        # The tiles of the plan already written, by number, with the
        # buffer's cursor then: a loop body traced again writes its tiles
        # again.
        self.done: dict[int, int] = {}
        # The trace's waveform lengths, by value id (the tracer's own dict).
        self.durations: dict[int, Any] = {}
        # The fill's length by (qudit, window), once it has been traced.
        self.lengths: dict[tuple[int, int], int] = {}
        # By tile, the qudits whose lines its fill plays on, its own first,
        # where it plays on another qudit's line (an anchored fill).
        self.members: dict[int, list[int]] = {}
        # The (qudit, window) a fill traced into writes nothing for.
        self.nothing: set[tuple[int, int]] = set()
        # The fills, as (tile, window), that use their qudit's readout line
        # too (a readout, a sync, a measured branch): the length of one is
        # not the sum of what it writes on the drive line, so it is read
        # from the schedule of a compilation made for that (``measured``,
        # by the same key; None in that compilation itself).
        self.spans: set[tuple[int, int]] = set()
        self.measured: dict[tuple[int, int], int] | None = None
        # How many requests to classical functions the fills traced so far
        # send, and by tile.
        self.calls = 0
        self.requests: dict[int, int] = {}
        # What identifies each request of a fill for the proof of the
        # filled program (``calls_in_place``), set when a trace begins
        # (``attach``): ``reads``, per readout a fill plays, (the buffer's
        # cursor, its tile, its line, its outcome's value id); ``sends``,
        # per request, (cursor, tile, the function's index, the value ids
        # it sends, in order); ``readout_lines``, the qudit of each readout
        # line a fill may play on. A readout is then the n-th its tile
        # plays on its line, in the trace and in the schedule alike. And
        # ``numbers``: by value id, each plain number a fill made a value
        # of (what a request of a fill carries beside its readouts).
        # Whether the kernel's trace has ended: an error after it is the
        # schedule's or a check's, not the fill's own.
        self.traced = False

    def attach(self, builder: Any, tracer: type[PulseIREmitter] | None) -> type[PulseIREmitter]:
        """Record what *builder* is given from here on; returns the tracer
        to trace with, which is *tracer* (or the one *builder*'s sample
        rates take) and notes the points between statements."""
        from .kernel._emitter import PulseIREmitter
        from .kernel.ir_builder import is_symbolic
        from .kernel.packed_ir_builder import _SITE

        # The tracer's main function: its innermost frame is tracing the
        # instruction an op is written for (a Site's ``at``), the only one
        # read, as in ``Sites``.
        loop = PulseIREmitter._loop.__code__
        getframe = sys._getframe

        # A kernel is traced again when a float parameter turns out to set
        # a length: the record starts over with each trace.
        log = self.log
        log.clear()
        self.hosts = 0
        self.entering.clear()
        self.done.clear()
        self.lengths.clear()
        self.members.clear()
        self.spans.clear()
        self.calls = 0
        self.requests.clear()
        self.reads, self.sends, self.readout_lines = [], [], {}
        self.numbers = {}
        self.traced = False
        self.nothing.clear()
        self.busy = False
        self.inserting = self.filling = None
        emit = builder.emit
        rollback = builder.rollback
        submit = builder.classical_submit
        wait = builder.classical_wait
        numeric = builder._get_numeric_vid

        def numbered(value: Any, *args: Any, **kwargs: Any) -> Any:
            vid = numeric(value, *args, **kwargs)
            if self.filling is not None and value.__class__ in (int, float):
                self.numbers[vid] = value
            return vid

        def submitted(*args: Any, **kwargs: Any) -> Any:
            if self.filling is not None:
                # A request the fill sends; its answer is not taken there.
                _saw(self.filling, self.colours)
                self.calls += 1
                if self.inserting is not None:
                    self.requests[self.inserting] = self.requests.get(self.inserting, 0) + 1
                    self.sends.append((builder._cur, self.inserting, args[0], tuple(args[1])))
            return submit(*args, **kwargs)

        def waited(*args: Any, **kwargs: Any) -> Any:
            if self.filling is not None:
                raise self.filling.refuse("takes the answer of a classical function")
            return wait(*args, **kwargs)

        def recorded(
            kind: str,
            operands: tuple[Any, ...] = (),
            result_types: tuple[str, ...] = (),
            attrs: dict[str, Any] | None = None,
        ) -> tuple[Any, ...]:
            filling = self.filling
            if filling is not None:
                seen = attrs or {}
                if kind == "pulse.wait" and seen.get("duration", 0).__class__ is not int:
                    # A wait given as a time: in cycles, as the builder
                    # converts it when it emits the wait.
                    if seen.get("bounds") is None and not is_symbolic(seen["duration"]):
                        seen = dict(seen)
                        builder._times("wait", seen)
                filling.take(kind, operands, seen, builder._cur, self.durations)
            if kind not in _LETTERS:
                return emit(kind, operands, result_types, attrs)  # type: ignore[no-any-return]
            mark = builder._cur
            scope = tuple(builder._scope)
            results = emit(kind, operands, result_types, attrs)
            cycles = None
            if kind == "pulse.wait":
                cycles = (attrs or {}).get("duration")
            elif kind in ("pulse.drive", "pulse.readout"):
                cycles = self.durations.get(operands[1].vid)
            if cycles.__class__ is not int:
                cycles = None
            if self.inserting is None:
                number = self.hosts
                self.hosts += 1
                enter = self.entering.pop(number, set())
            else:
                number = -1 - self.inserting
                enter = set()
                if kind == "pulse.readout" and filling is not None:
                    for result in results:
                        if result.vtype == "measurement":
                            self.reads.append((mark, self.inserting, operands[0].chan, result.vid))
            frame: types.FrameType | None = getframe(1)
            while frame is not None and frame.f_code is not loop:
                frame = frame.f_back
            at = None
            if frame is not None:
                local = frame.f_locals
                at = (local["prog"], local["pc"] - 1)
            site = Site(kind, mark, scope, at, cycles, enter, number)
            log.append(site)
            # The op's number travels with it in the packed buffer, so the
            # module is built with it, before any pass runs.
            builder._record(_SITE, [number, _SITE_KINDS[_LETTERS[kind]]])
            return results  # type: ignore[no-any-return]

        def rolled_back(checkpoint: tuple[Any, ...]) -> None:
            # A loop body traced again: what it emitted is gone.
            rollback(checkpoint)
            cursor = checkpoint[0]
            while log and log[-1].mark >= cursor:
                if log.pop().number >= 0:
                    self.hosts -= 1
            for number in [number for number in self.entering if number > self.hosts]:
                del self.entering[number]
            # A tile written at the cursor was written before what is undone.
            for tile in [tile for tile, mark in self.done.items() if mark > cursor]:
                del self.done[tile]
            for noted in (self.reads, self.sends):
                while noted and noted[-1][0] >= cursor:
                    noted.pop()
            if self.filling is not None:
                self.filling.undo(cursor)

        builder.emit = recorded
        builder.rollback = rolled_back
        builder.classical_submit = submitted
        builder.classical_wait = waited
        builder._sites = self
        builder._get_numeric_vid = numbered
        base: type[Any]
        if tracer is not None:
            base = tracer
        elif builder.tracer is None:
            from .kernel._emitter import PulseIREmitter

            base = PulseIREmitter
        else:
            # Lines of different sample rates, or a broadcast drive line.
            base = builder.tracer
        sited = _FILL_SITED.get(base)
        if sited is None:
            sited = _FILL_SITED[base] = type(
                f"FillSited{base.__name__}", (_FillTracer, base), {"__slots__": ()}
            )
        return sited

    def finish(self) -> None:
        """After the filled program's trace: each tile planned was written.
        (The module was built with each op's number from the packed
        buffer's site records, which also check each op's kind.)"""
        plan = self.plan
        if plan is not None and len(self.done) != plan.tiles:
            raise InternalError(
                "idle replacement: the program traced differently the second time, so "
                "not every idle window was written"
            )


class _ReadingFilling:
    """The fill being traced into a window: what it may do and how long it
    is. It drives and waits on its own qudit's drive line, at that line's
    tone, and shifts the tone's phase by constants that add up to zero; on
    a qudit whose readout line the kernel holds it may also read the qudit
    out, sync its two lines, wait on the readout line and branch on what it
    read; and it may send requests to classical functions.

    It may also play on the lines that other qudits have in the kernel
    (*partners*: each such line with its qudit and tone): drive a partner's
    drive line, read a partner out on its readout line, and wait on either,
    each between a sync of its own drive line with that line and a later
    sync of both, so the fill is one stretch on every line it plays on. It
    is then written at its own qudit's window, which those lines must be
    free over (``readouts_in_order``), and ``reached`` names the qudits."""

    __slots__ = (
        "name",
        "line",
        "tone",
        "ops",
        "drives",
        "readout",
        "readout_tone",
        "spans",
        "reads",
        "arms",
        "loops",
        "tied",
        "partners",
        "reached",
        "loose",
        "shifted",
        "driven",
        "opened",
        "fn",
        "at",
    )

    def __init__(
        self,
        name: str,
        line: Any,
        tone: Any,
        readout: Any = None,
        readout_tone: Any = None,
        partners: dict[Any, tuple[int, Any]] | None = None,
    ) -> None:
        self.name = name
        # The lines of other qudits that the kernel holds, each with its
        # qudit and its tone; the qudits whose lines the fill played on; the
        # partner lines played on since a sync of each with the fill's own
        # drive line; the phase left on each partner tone; and how many
        # partner pulses it plays.
        self.partners = partners or {}
        self.reached: set[int] = set()
        self.loose: set[Any] = set()
        self.shifted: dict[Any, float] = {}
        self.driven = 0
        # The partner lines a sync with the fill's own drive line has
        # opened: the fill may play on them from there.
        self.opened: set[Any] = set()
        # The fill's function, and the qudit and window it is traced into
        # (``_saw``).
        self.fn: Any = None
        self.at: tuple[int, int] = (-1, 0)
        self.line = line
        self.tone = tone
        # The qudit's readout line, if the kernel holds it; whether the
        # fill used it or branched (its length is then the schedule's);
        # how many readouts it plays.
        self.readout = readout
        self.readout_tone = readout_tone
        self.spans = False
        self.reads = 0
        # The branch arms open now ("if" or "else", innermost last), and
        # whether the fill has a loop of its own.
        self.arms: list[str] = []
        self.loops = False
        # Whether its two lines are in step: None before the fill syncs
        # them, True after a sync of both, False once it has played or
        # waited on the readout line since. What it does on the readout
        # line lies between two syncs of both lines, so the fill starts
        # and ends on both lines together, whatever the schedule policy
        # and in every round of a loop (between the two syncs the policy
        # still places what has slack).
        self.tied: bool | None = None
        # (cursor of the buffer, what, value): "length" in cycles, "phase"
        # in radians, "for" with a trip count, "end".
        self.ops: list[tuple[int, str, Any]] = []
        # The cursors of the pulses it plays.
        self.drives: list[int] = []

    def refuse(self, what: str) -> CompilationError:
        return CompilationError(
            f"idle replacement: fill {self.name}() {what}; in this version a fill plays on "
            "its own qudit's drive line and readout line and nothing else",
            code="unsupported_construct",
        )

    def take(
        self,
        kind: str,
        operands: tuple[Any, ...],
        attrs: dict[str, Any],
        mark: int,
        durations: dict[int, Any],
    ) -> None:
        """Check the op the fill emits, and note what it adds."""
        if self.arms:
            if kind == "pulse.shift_phase":
                # Its shifts must add up to zero whichever arm runs.
                raise self.refuse("shifts its tone's phase in a branch")
            if kind in ("pulse.drive", "pulse.wait") and "else" in self.arms:
                raise self.refuse("plays in the else arm of a branch, which is not supported yet")
            if kind == "scf.for":
                raise self.refuse("has a loop in a branch")
        if kind in ("pulse.drive", "pulse.readout", "pulse.wait") and (
            operands[0].chan in self.partners
        ):
            self.on_partner(kind, operands, attrs, durations)
            return
        if kind == "pulse.sync" and any(operand.chan in self.partners for operand in operands):
            self.sync_partners(operands)
            return
        if kind == "pulse.shift_phase" and operands[0].chan in self.partner_tones():
            phase = attrs.get("phase_rad", 0.0)
            if self.arms or not isinstance(phase, (int, float)):
                raise self.refuse("shifts a phase that is not a number, or in a branch")
            tone = operands[0].chan
            self.shifted[tone] = self.shifted.get(tone, 0.0) + float(phase)
            return
        if kind == "pulse.drive":
            if operands[0].chan is not self.line:
                raise self.refuse("drives another line than its qudit's drive line")
            if operands[2].chan is not self.tone:
                raise self.refuse("plays a tone that is not its drive line's own")
            cycles = durations.get(operands[1].vid)
            if cycles.__class__ is not int:
                raise self.refuse("plays a waveform whose length is not known when it compiles")
            self.ops.append((mark, "length", cycles))
            self.drives.append(mark)
        elif kind == "pulse.wait":
            own = operands[0].chan is self.line
            if not own and (self.readout is None or operands[0].chan is not self.readout):
                raise self.refuse("waits on a line that is not its qudit's")
            cycles = attrs.get("duration", 0)
            if cycles.__class__ is not int or attrs.get("bounds") is not None:
                raise self.refuse("waits a length that is not a whole number of cycles")
            if own:
                self.ops.append((mark, "length", cycles))
            else:
                self.spans = True
                self.on_readout_line()
        elif kind == "pulse.readout":
            if self.readout is None or operands[0].chan is not self.readout:
                raise self.refuse("reads out on a line that is not its qudit's readout line")
            if operands[2].chan is not self.readout_tone:
                raise self.refuse("reads out at a tone that is not its readout line's own")
            if "else" in self.arms:
                raise self.refuse("plays in the else arm of a branch, which is not supported yet")
            self.spans = True
            self.reads += 1
            self.on_readout_line()
        elif kind == "pulse.sync":
            for operand in operands:
                if operand.chan is not self.line and (
                    self.readout is None or operand.chan is not self.readout
                ):
                    raise self.refuse("syncs a line that is not its qudit's")
            self.spans = True
            chans = [operand.chan for operand in operands]
            if self.readout is not None and self.line in chans and self.readout in chans:
                if self.arms:
                    raise self.refuse("syncs its lines in a branch")
                self.tied = True
        elif kind in _BRANCHES:
            # A branch on what the fill read: its arms' ops are checked as
            # the fill's other ops are.
            self.spans = True
            if kind == "scf.if":
                self.arms.append("if")
            elif kind == "scf.else":
                self.arms[-1] = "else"
            else:
                self.arms.pop()
        elif kind == "pulse.shift_phase":
            phase = attrs.get("phase_rad", 0.0)
            if operands[0].chan is not self.tone or not isinstance(phase, (int, float)):
                raise self.refuse("shifts a phase that is not a number, or of another tone")
            self.ops.append((mark, "phase", float(phase)))
        elif kind == "scf.for":
            trips = max(0, -(-(attrs.get("ub", 0) - attrs.get("lb", 0)) // attrs.get("step", 1)))
            self.loops = True
            self.ops.append((mark, "for", trips))
        elif kind == "scf.for_end":
            self.ops.append((mark, "end", None))
        elif kind == "scf.yield":
            pass
        elif kind == "pulse.get_readout_line":
            raise self.refuse(
                "fetches a readout line the kernel does not hold (fetch the qudit's readout "
                "line in the kernel, before the window)"
            )
        elif kind in _LETTERS or kind.startswith("scf.") or kind in _ACQUIRING:
            raise self.refuse(f"uses {kind.removeprefix('pulse.').removeprefix('scf.')}")

    out_of_step = (
        "ends on its readout line with its two lines out of step (end with "
        "sync(line, readout_line))"
    )

    def partner_tones(self) -> set[Any]:
        return {tone for _, tone in self.partners.values()}

    def on_partner(
        self, kind: str, operands: tuple[Any, ...], attrs: dict[str, Any], durations: dict[int, Any]
    ) -> None:
        """A drive, readout or wait on another qudit's line."""
        chan = operands[0].chan
        qudit, tone = self.partners[chan]
        if "else" in self.arms:
            raise self.refuse("plays in the else arm of a branch, which is not supported yet")
        if chan not in self.opened:
            raise self.refuse(
                f"plays on a line of qudit {qudit} before a sync of its own drive line with "
                "that line (start with one)"
            )
        if kind == "pulse.wait":
            cycles = attrs.get("duration", 0)
            if cycles.__class__ is not int or attrs.get("bounds") is not None:
                raise self.refuse("waits a length that is not a whole number of cycles")
        else:
            if operands[2].chan is not tone:
                raise self.refuse(f"plays a tone on a line of qudit {qudit} that is not its own")
            if durations.get(operands[1].vid).__class__ is not int:
                raise self.refuse("plays a waveform whose length is not known when it compiles")
            if kind == "pulse.readout":
                self.reads += 1
            else:
                self.driven += 1
        self.spans = True
        self.reached.add(qudit)
        self.loose.add(chan)

    def sync_partners(self, operands: tuple[Any, ...]) -> None:
        """A sync that holds a partner's line: with the fill's own drive
        line, it starts or ends the fill's stretch on those lines."""
        chans = {operand.chan for operand in operands}
        for chan in chans:
            if chan is not self.line and chan is not self.readout and chan not in self.partners:
                raise self.refuse(
                    "syncs a line that is neither its qudit's nor one the kernel holds"
                )
        if self.arms:
            raise self.refuse("syncs its lines in a branch")
        self.spans = True
        partners = {chan for chan in chans if chan in self.partners}
        if self.line not in chans:
            # A sync among lines it has opened: they stay in its stretch,
            # which a later sync with its own drive line closes.
            unopened = sorted(self.partners[chan][0] for chan in partners - self.opened)
            if unopened:
                raise self.refuse(
                    f"syncs a line of qudit {unopened[0]} before a sync of its own drive line "
                    "with that line (start with one)"
                )
            return
        self.loose -= partners
        self.opened |= partners
        if self.readout is not None and self.readout in chans:
            # Its own two lines are in step here too.
            self.tied = True

    def on_readout_line(self) -> None:
        """It plays or waits on the readout line here."""
        if self.tied is None:
            raise self.refuse(
                "uses its readout line before a sync of its two lines (start with "
                "sync(line, readout_line))"
            )
        self.tied = False

    def undo(self, cursor: int) -> None:
        ops = self.ops
        while ops and ops[-1][0] >= cursor:
            ops.pop()
        drives = self.drives
        while drives and drives[-1] >= cursor:
            drives.pop()

    def pulses(self) -> int:
        """How many pulses it plays, a loop's body counted once per
        iteration (a loop of no iterations plays none); its readouts
        count."""
        drives = set(self.drives)
        stack = [1]
        count = self.reads
        for mark, what, value in self.ops:
            if what == "for":
                stack.append(stack[-1] * value)
            elif what == "end":
                stack.pop()
            elif what == "length" and mark in drives:
                count += stack[-1]
        return count + self.driven

    def totals(self) -> tuple[int, float]:
        """Its length in cycles and the phase it leaves its tone shifted
        by, a loop's body counted once per iteration."""
        stack: list[list[Any]] = [[1, 0, 0.0]]
        for _, what, value in self.ops:
            if what == "for":
                stack.append([value, 0, 0.0])
            elif what == "end":
                trips, length, phase = stack.pop()
                stack[-1][1] += trips * length
                stack[-1][2] += trips * phase
            elif what == "length":
                stack[-1][1] += value
            else:
                stack[-1][2] += value
        phase = float(stack[0][2])
        # A partner's tone must be left as it was too: the largest it is not.
        left = max((abs(p) for p in self.shifted.values()), default=0.0)
        return int(stack[0][1]), phase if abs(phase) >= left else left


_BRANCHES = ("scf.if", "scf.else", "scf.if_end")
# What a fill fetches of the lines the kernel holds (``_FillTracer._held_line``).
_FETCHES = ("get_drive_line", "get_readout_line")


class _FillTracer:
    """Notes, for the record of its builder, the points between kernel
    statements, and writes the record's plan at them; emits as the tracer
    it is mixed into."""

    __slots__ = ()

    def _emit_pulse_call(self, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        if sites.filling is not None and fname in _FETCHES:
            held = self._held_line(fname, call_args)
            if held is not None:
                self._lines.share(held)  # type: ignore[attr-defined]
                return held.cells[0].value, held.cells[1].value
        if sites.busy:
            return super()._emit_pulse_call(fname, call_args)  # type: ignore[misc,no-any-return]
        sites.durations = self._durations  # type: ignore[attr-defined]
        before = sites.hosts
        if fname in _SITE_CALLS:
            self._statement_begins(before)
        sites.busy = True
        try:
            results: tuple[Any, ...] = super()._emit_pulse_call(fname, call_args)  # type: ignore[misc]
        finally:
            sites.busy = False
        if sites.hosts > before:
            self._statement_ends()
        return results

    def _dispatch_call(self, callable_val: Any, call_args: list[Any], kwargs: Any) -> None:
        # A call of a kernel is a statement too: what its first op starts
        # after or its last op ends before can be written around the call,
        # in the caller's region (the kernel may be scheduled on its own).
        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        if sites.busy or getattr(callable_val, "__pulse_kernel_fn__", None) is None:
            super()._dispatch_call(callable_val, call_args, kwargs)  # type: ignore[misc]
            return
        before = sites.hosts
        self._statement_begins(before)
        super()._dispatch_call(callable_val, call_args, kwargs)  # type: ignore[misc]
        if sites.hosts > before:
            self._statement_ends()

    def _statement_begins(self, number: int) -> None:
        """A statement begins here, before the kernel's op *number*: note
        the point, or write what the plan has for it."""
        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        scope = tuple(builder._scope)
        if sites.plan is None:
            sites.entering.setdefault(number, set()).add(scope)
        else:
            self._write(sites.plan.before.get(number), scope)

    def _statement_ends(self) -> None:
        """A statement that emitted ops of the kernel ends here."""
        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        scope = tuple(builder._scope)
        if sites.plan is None:
            # Without a plan the record holds the kernel's ops only.
            sites.log[sites.hosts - 1].leave.add(scope)
        else:
            self._write(sites.plan.after.get(sites.hosts - 1), scope)

    def trace(self, prog: Any) -> Any:
        """Trace the kernel, then write what the plan has for its end."""
        result = super().trace(prog)  # type: ignore[misc]
        builder: Any = self.b  # type: ignore[attr-defined]
        plan = builder._sites.plan
        if plan is not None:
            self._write(plan.end, tuple(builder._scope))
        builder._sites.traced = True
        return result

    def _write(self, tiles: list[Tile] | None, scope: tuple[int, ...]) -> None:
        """Write here, in the region *scope*, those of *tiles* that belong
        to it and are not written yet."""
        if not tiles:
            return
        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        tiles = [tile for tile in tiles if tile.scope == scope and tile.number not in sites.done]
        if not tiles:
            return
        sites.busy = True
        # The regions a fill opens (a loop of its own) are closed again when
        # it is written: the kernel's later regions keep the numbers they
        # had in the trace the plan was made from.
        regions = builder._next_scope
        try:
            for tile in tiles:
                sites.done[tile.number] = builder._cur
                held = self._drive_channel(tile.qudit)
                sites.inserting = tile.number
                parts = iter(tile.parts)
                for item in tile.items:
                    if item[0] == "wait":
                        self._emit_pulse_call("wait", [held.cells[0].value, item[1]])
                    else:
                        sites.part = next(parts, None)
                        self._fill(held, item[1])
        finally:
            sites.busy = False
            sites.inserting = None
            sites.filling = None
            sites.part = None
        builder._next_scope = regions
        self._refresh_lines()  # type: ignore[attr-defined]

    def _held_line(self, fname: str, call_args: list[Any]) -> Any:
        """The line the kernel holds that a fill's ``get_drive_line(q)`` or
        ``get_readout_line(q)`` fetches: the one of that role it holds of
        q, if it holds one, whatever value of q keys it. A system that
        names its lines keys each line by a value of its own, not by the
        qudit's value the fill is given."""
        from .kernel.ir_builder import IRValue

        if len(call_args) != 1:
            return None
        first = call_args[0]
        if first.__class__ is not IRValue or first.vtype != "qref":
            return None
        qudits = self.b._qref_to_qudit  # type: ignore[attr-defined]
        qudit = qudits.get(first.vid)
        if qudit is None or qudit < 0:
            return None
        found = [
            held
            for key, held in self._lines.held.items()  # type: ignore[attr-defined]
            if len(key) == 2 and key[1] == fname and qudits.get(key[0]) == qudit
        ]
        return found[0] if len(found) == 1 else None

    def _drive_channel(self, qudit: int) -> Any:
        """The drive channel the trace holds of *qudit*."""
        qudits = self.b._qref_to_qudit  # type: ignore[attr-defined]
        for key, held in self._lines.held.items():  # type: ignore[attr-defined]
            if len(key) == 2 and key[1] == "get_drive_line" and qudits.get(key[0]) == qudit:
                return held
        raise InternalError(f"idle replacement: the trace holds no drive line of qudit {qudit}")

    def _partners(self, qudit: int) -> dict[Any, tuple[int, Any]]:
        """The lines the trace holds of qudits other than *qudit*, each
        with its qudit and its tone: those an anchored fill may play on."""
        qudits = self.b._qref_to_qudit  # type: ignore[attr-defined]
        found: dict[Any, tuple[int, Any]] = {}
        for key, held in self._lines.held.items():  # type: ignore[attr-defined]
            if len(key) != 2 or key[1] not in ("get_drive_line", "get_readout_line"):
                continue
            other = qudits.get(key[0])
            if other is not None and other >= 0 and other != qudit:
                found[held.cells[0]] = (other, held.cells[1])
        return found

    def _readout_channel(self, qudit: int) -> tuple[Any, Any]:
        """The readout line the trace holds of *qudit* and its tone, or
        (None, None)."""
        qudits = self.b._qref_to_qudit  # type: ignore[attr-defined]
        for key, held in self._lines.held.items():  # type: ignore[attr-defined]
            if len(key) == 2 and key[1] == "get_readout_line" and qudits.get(key[0]) == qudit:
                return held.cells[0], held.cells[1]
        return None, None

    def _fill(self, held: Any, window: int) -> None:
        """Trace the rule's fill into a window of *window* cycles on the
        channel *held*, as a call ``fill(qudit, window)`` written here, and
        complete it with waits to the window's length."""
        from .kernel._emitter import _channel_values, _restore_channels

        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        rule = sites.rule
        line = held.cells[0]
        if sites.plan is not None and sites.plan.pads:
            self._emit_pulse_call("wait", [line.value, window])
            return
        qudit = builder._qref_to_qudit.get(held.key[0])
        rule = _rule_of(rule, qudit)
        length = None
        if rule.align != "start":
            # The wait before the fill is as long as the fill leaves over:
            # the fill is traced once to learn its length, and undone.
            length = sites.lengths.get((qudit, window))
            if length is None:
                channels = self._lines.held  # type: ignore[attr-defined]
                count, values = len(channels), _channel_values(channels)
                checkpoint = builder.checkpoint()
                assert sites.inserting is not None
                calls, asked = sites.calls, sites.requests.get(sites.inserting)
                length = self._traced_fill(held, window, qudit)
                builder.rollback(checkpoint)
                # The requests it sent are undone with it, and what it wrote.
                sites.calls = calls
                if asked is None:
                    sites.requests.pop(sites.inserting, None)
                else:
                    sites.requests[sites.inserting] = asked
                _restore_channels(channels, count, values)
                self._refresh_lines()  # type: ignore[attr-defined]
                if (sites.inserting, window) not in sites.spans:
                    # A length the trace gives holds for the qudit; one the
                    # schedule gives is its tile's.
                    sites.lengths[qudit, window] = length
            # A length not known yet (_UNMEASURED): the fill is written at
            # the window's start, for the schedule to give its length.
            if length > window:
                raise _too_long(rule.fill.__name__, length, window, qudit)
            spare = 0 if length == _UNMEASURED else window - length
            lead = spare if rule.align == "end" else spare // 2
            if lead:
                self._emit_pulse_call("wait", [line.value, lead])
        else:
            lead = 0
        traced = self._traced_fill(held, window, qudit)
        if length is not None and traced != length:
            raise CompilationError(
                f"idle replacement: fill {rule.fill.__name__}() has another length each time "
                "it is traced; a fill must trace the same way every time",
                code="unsupported_construct",
            )
        if traced == _UNMEASURED:
            # Where the fill's last sync meets: a wait of no length starts
            # there, for measure() to read.
            self._emit_pulse_call("wait", [line.value, 0])
        elif window - traced - lead:
            self._emit_pulse_call("wait", [line.value, window - traced - lead])

    def _traced_fill(self, held: Any, window: int, qudit: int) -> int:
        """Trace the fill here; its length in cycles."""
        from .kernel.ir_builder import IRValue

        builder: Any = self.b  # type: ignore[attr-defined]
        sites: FillSites = builder._sites
        fill = _rule_of(sites.rule, qudit).fill
        name = fill.__name__
        line, tone = held.cells
        first: Any = IRValue(held.key[0], "qref")
        tracer: Any = self
        unroll = tracer._unroll
        partners = self._partners(qudit)
        filling = sites.filling = _ReadingFilling(
            name, line, tone, *self._readout_channel(qudit), partners=partners
        )
        filling.fn = fill.__pulse_kernel_fn__
        filling.at = (qudit, window)
        if filling.readout is not None:
            sites.readout_lines[filling.readout] = qudit
        for chan, (partner, _) in partners.items():
            if self._readout_channel(partner)[0] is chan:
                sites.readout_lines.setdefault(chan, partner)
        try:
            if getattr(fill, "schedule", None) is not None:
                raise filling.refuse("has a schedule= of its own")
            if sites.colours is None:
                self._dispatch_call(fill, [first, window], None)
            else:
                colour, count = sites.colours[0][qudit], sites.colours[1]
                try:
                    self._dispatch_call(fill, [first, window, colour], None)
                except CompilationError as error:
                    # As ``_idle_windows`` says it: the colour it was given.
                    text, *rest = error.args
                    error.args = (
                        f"{text} (while tracing {name}(qudit {qudit}, window {window}, colour "
                        f"{colour}); the qudits of this program take {count} colours, 0 to "
                        f"{count - 1})",
                        *rest,
                    )
                    raise
            self.stack.pop()  # type: ignore[attr-defined]
        finally:
            sites.filling = None
            tracer._unroll = unroll
        length, phase = filling.totals()
        if not filling.pulses():
            # It plays no pulse here: the window is planned again as left
            # alone (_idle._filled).
            sites.nothing.add((qudit, window))
        if abs(phase) > 1e-9:
            raise filling.refuse(
                f"leaves its tone's phase shifted by {phase:g} rad (its shifts must add up to zero)"
            )
        if filling.spans:
            _saw(filling, sites.colours)
            if filling.loops:
                # A rolled loop of the fill is read from the schedule for
                # two of its iterations only.
                raise filling.refuse(
                    "reads out, syncs or branches and has a loop of its own, which is not "
                    "supported yet (write the rounds out)"
                )
            # Its length is where its last op ends on either of its lines:
            # the schedule's, read from a compilation made to learn it.
            if filling.tied is False:
                raise filling.refuse(filling.out_of_step)
            if filling.loose:
                raise filling.refuse(
                    "ends with a line of another qudit out of step with its own drive line "
                    "(end with a sync of both)"
                )
            assert sites.inserting is not None
            key = (sites.inserting, window)
            sites.spans.add(key)
            if filling.reached:
                sites.members[sites.inserting] = sorted({qudit, *filling.reached})
            if sites.measured is None or key not in sites.measured:
                return _UNMEASURED
            length = sites.measured[key]
            if length > window:
                # Its length is the schedule's (a controller's feedback
                # time, what the kernel holds its lines with), which no
                # threshold can foresee: under every policy the window is
                # left alone and says so (``_filled_fills``).
                longer = _too_long(name, length, window, qudit)
                if sites.part is not None:
                    longer.left_alone = (  # type: ignore[attr-defined]
                        (qudit, *sites.part),
                        f"left alone: {name}() takes {length} cycles here, {length - window} "
                        "more than the window",
                    )
                raise longer
        if length > window:
            raise _too_long(name, length, window, qudit)
        return length


def _too_long(name: str, length: int, window: int, qudit: int) -> CompilationError:
    return CompilationError(
        f"idle replacement: fill {name}() takes {length} cycles, {length - window} more "
        f"than its window of {window} cycles on qudit {qudit}",
        fix="shorten the fill, or raise threshold= so that this window is left alone",
        code="invalid_duration",
    )


# The length of a fill that the schedule has yet to give.
_UNMEASURED = -1


class LeftAloneError(Exception):
    """Windows ((qudit, start, end)) that turn out, once the program is
    compiled with its fills, to be ones the fill cannot be written into,
    each with the reason its report gives: they are planned again as left
    alone. With *together*, the reason is one the compiler gave of the
    program with the fills of all those windows written, which does not
    say whose fill brought it."""

    def __init__(self, windows: dict[tuple[int, int, int], str], together: bool = False) -> None:
        super().__init__()
        self.windows = windows
        self.together = together


def _misplaced(message: str) -> InternalError:
    """The internal error the proof of a filled program raises where a
    fill is not where the plan put it: the program has another shape than
    the plan's, a written pulse runs while its qudit is busy, a tile runs
    another number of times than its windows report. It is marked
    (``misplaced``): for fills that read out, sync or branch, whose lines
    the schedule can hold where the plan could not see it, the windows are
    then tried one by one. Any other internal error of the proof is
    raised."""
    error = InternalError(message)
    error.misplaced = True  # type: ignore[attr-defined]
    return error


_FILL_SITED: dict[type[Any], type[Any]] = {}


class Counting:
    """For tests and probes: while entered, counts the work of the
    interval index and of the exact tests it saves. ``queries`` asked of
    an index, ``ends`` of intervals it read to answer them, ``candidates``
    it gave back, and ``exact`` tests made (``_overlap`` between two
    operations, ``_starts`` of a readout over a gap), with or without an
    index. Nothing is counted, and nothing costs, outside of it. Several
    may be nested, left in the reverse order they were entered in; one is
    not entered twice; the count is the process's, not one thread's."""

    __slots__ = ("queries", "ends", "candidates", "exact", "_real", "_inside", "_mine")

    def __init__(self) -> None:
        self.queries = self.ends = self.candidates = self.exact = 0
        self._real: tuple[Any, ...] = ()
        self._inside = False
        self._mine: Any = None

    def __enter__(self) -> Counting:
        global _overlap
        if self._real:
            raise InternalError("Counting is entered already; nest another Counting()")
        meeting, overlap, starts = self._real = (_Spans.meeting, _overlap, _windows._starts)

        def counted_meeting(spans: _Spans, bottom: int, top: int) -> list[int]:
            # The ends ``meeting`` reads: those of the places it scans.
            scanned = bisect_left(spans.lows, top) - bisect_right(spans.tops, bottom)
            self.queries += 1
            self.ends += max(0, scanned)
            found = meeting(spans, bottom, top)
            self.candidates += len(found)
            return found

        def counted_overlap(a: _Event, b: _Event) -> bool:
            self.exact += 1
            return overlap(a, b)

        def counted_starts(*args: Any) -> bool:
            # One test per readout laid; it asks itself about each loop.
            if self._inside:
                return starts(*args)
            self.exact += 1
            self._inside = True
            try:
                return starts(*args)
            finally:
                self._inside = False

        _Spans.meeting = counted_meeting  # type: ignore[method-assign,assignment]
        _overlap = _windows._overlap = counted_overlap
        for scope in _SCOPES:
            scope["_overlap"] = counted_overlap
        _windows._starts = counted_starts  # type: ignore[assignment]
        self._mine = counted_overlap
        return self

    def __exit__(self, *exc: object) -> None:
        global _overlap
        if _overlap is not self._mine:
            raise InternalError("a Counting entered after this one is still entered")
        _Spans.meeting, _overlap, _windows._starts = self._real  # type: ignore[method-assign]
        _windows._overlap = _overlap
        for scope in _SCOPES:
            scope["_overlap"] = _overlap
        self._real = ()


class _ReadoutIndex:
    """A qudit's own readouts, to give ``_lay`` those that can run during
    a gap, in their order: the ones in a loop the gap is in too (every
    iteration of such a loop is laid, and a readout out of step there
    marks the gap), and the others where some execution can meet the
    gap."""

    __slots__ = ("readouts", "spans", "loops")

    def __init__(self, readouts: list[_Event]) -> None:
        self.readouts = readouts
        spans = []
        self.loops: dict[int, list[int]] = {}
        for place, event in enumerate(readouts):
            start = event.start
            reach = sum(
                period * (trips - 1)
                for (_, _, trips), period in zip(event.path, event.shifts, strict=True)
                if period > 0
            )
            # ``_lay`` lays an execution that starts strictly between the
            # gap's start less its length and the gap's end.
            spans.append((start, start + reach + event.end - event.start))
            if event.path:
                self.loops.setdefault(event.path[0][0], []).append(place)
        self.spans = _Spans(spans)

    def near(self, gap: Gap) -> list[_Event]:
        places = self.spans.meeting(gap.start, gap.end)
        beat = gap.lo or gap.hi
        if beat is not None and beat.path:
            shared = self.loops.get(beat.path[0][0])
            if shared:
                places = sorted({*places, *shared})
        readouts = self.readouts
        return [readouts[place] for place in places]


def _all_tiles(planned: Plan) -> list[Tile]:
    groups = (*planned.before.values(), *planned.after.values(), planned.end)
    return [tile for group in groups for tile in group]


def span_windows(planned: Plan, spans: set[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """The windows, as (qudit, start, end), of the fills in *spans*
    ((tile, window): those that use their qudit's readout line)."""
    return [
        (tile.qudit, start, end)
        for tile in _all_tiles(planned)
        for start, end in tile.parts
        if (tile.number, end - start) in spans
    ]


def not_free(name: str) -> str:
    return (
        f"left alone: {name}() uses the qudit's readout line, which is not free when the "
        "window begins (a sync of the kernel holds it, the qudit's own readout, or the time "
        "the controller takes to act on one)"
    )


def measure(
    module: Any,
    planned: Plan,
    spans: set[tuple[int, int]],
    name: str,
    forward: bool,
    held: str | None = None,
) -> dict[tuple[int, int], int]:
    """The lengths of the fills in *spans* ((tile, window): those that use
    their qudit's readout line or branch), read from *module*: the program
    compiled with each of them written at its window's start and nothing
    after it but a wait of no length, which starts where the fill's last
    sync meets. A fill's length is from where it starts to there, in the
    first execution of its window. A window is planned again as left alone
    (``LeftAloneError``) where the fill takes another time in a later
    round of a loop, and, under a policy that places forward (*forward*),
    where the fill's first sync meets later than the fill's own ops before
    it end: a line it syncs is held past the window's start. A
    tile that holds several fills (its window shares a stretch of idle
    with another) cannot be read this way: its windows are planned again
    as left alone (``LeftAloneError``)."""
    _, final = read(module)
    # By tile, per round (the copies of the loops around it): from where
    # to where it runs.
    extent: dict[int, dict[tuple[int, ...], tuple[int, int]]] = {}
    # By tile, in the first round: where its ops before its first sync
    # end, whether that sync is passed, and where the op after it starts,
    # which is where the sync meets (a sync has no time of its own here).
    opening: dict[int, tuple[int | None, bool, int | None]] = {}
    for item in final:
        if item.__class__ is tuple or item.site is None or item.site >= 0:
            continue
        sync = item.kind == "sync"
        if item.kind not in _PLAYS and item.kind != "wait" and not sync:
            continue
        tile = -1 - item.site
        copies = tuple(copy for _, copy, _ in item.path)
        if not any(copies):
            before, synced, met = opening.get(tile, (None, False, None))
            if sync:
                opening[tile] = (before, True, met)
            elif not synced:
                opening[tile] = (max(before or 0, item.end), False, None)
            elif met is None:
                opening[tile] = (before, True, item.start)
        if sync:
            continue
        rounds = extent.setdefault(tile, {})
        low, high = rounds.get(copies, (item.start, item.end))
        rounds[copies] = (min(low, item.start), max(high, item.end))
    lengths: dict[tuple[int, int], int] = {}
    shared: dict[tuple[int, int, int], str] = {}
    # The fills are not completed to their windows here, so of the pieces
    # of one gap a later one need not be where it belongs. Under a policy
    # that places forward a piece is read if it starts where it is planned
    # (below); under the others the last piece of a gap is the one read.
    pieces: dict[int, list[Tile]] = {}
    for tile in _all_tiles(planned):
        if tile.gap is not None and any((tile.number, b - a) in spans for a, b in tile.parts):
            pieces.setdefault(tile.gap, []).append(tile)
    unread: set[int] = set()
    for tiles in pieces.values():
        tiles.sort(key=lambda tile: tile.first[0][0] if tile.first else 0)
        if not forward:
            unread.update(tile.number for tile in tiles[:-1])
    for tile in _all_tiles(planned):
        mine = [(a, b) for a, b in tile.parts if (tile.number, b - a) in spans]
        if not mine:
            continue
        if tile.number in unread:
            reason = (
                f"left alone: {name}() reads out, syncs or branches, and the window shares its "
                "stretch of idle with another"
            )
            shared.update({(tile.qudit, a, b): reason for a, b in mine})
            continue
        rounds = extent.get(tile.number, {})
        first = next((span for copies, span in rounds.items() if not any(copies)), None)
        if len(tile.parts) != 1 or first is None:
            reason = (
                f"left alone: {name}() reads out, syncs or branches, and the window shares its "
                "stretch of idle with another"
            )
            shared.update({(tile.qudit, a, b): reason for a, b in mine})
            continue
        ((a, b),) = mine
        low, high = first
        if any(late - early != high - low for early, late in rounds.values()):
            shared[tile.qudit, a, b] = (
                f"left alone: {name}() does not take the same time in every round of the loop "
                "here (a line it syncs is held from the round before)"
            )
            continue
        before, _, met = opening.get(tile.number, (None, False, None))
        opens = tile.first[0][0]
        lead = 0
        for kind, cycles in tile.items:
            if kind == "fill":
                break
            lead += cycles
        # Where the tile starts: at its first op, or where its first sync
        # meets.
        starts = low if before is not None or met is None else met
        if forward and starts < opens - lead:
            shared[tile.qudit, a, b] = (
                f"left alone: {name}() reads out, syncs or branches, and the window shares its "
                "stretch of idle with another"
            )
            continue
        if forward and met is not None and before in (None, opens) and met > opens:
            shared[tile.qudit, a, b] = held or not_free(name)
            continue
        pads = sum(cycles for kind, cycles in tile.items if kind == "wait")
        lengths[tile.number, b - a] = high - low - pads
    if shared:
        raise LeftAloneError(shared)
    return lengths


def readouts_in_order(
    lines: list[tuple[str, int]],
    base: list[Any],
    planned: Plan,
    spans: set[tuple[int, int]],
    name: str,
    members: dict[int, list[int]] | None = None,
    forward: bool = True,
) -> None:
    """Check, for the fills in *spans* (those that use their qudit's
    readout line; with *members*, by tile, the qudits an anchored fill plays
    on, for every line of the others too), that the line is free when the
    window begins,
    and that the kernel's own operations on that readout line run in the
    order the program writes them around the window: what the
    program writes before the point the fill is written at ends before the
    window, and what it writes after starts after it. Under a policy that
    places as late as possible a readout written before an idle stretch
    can run after it; the fill's readout, written after it, could then
    only run after it too. A sync of the readout line that the program
    writes after the fill must not meet before the window ends either
    (*forward* says which way the policy places): the fill would hold it
    up, or be held up by it.
    Such windows are planned again
    as left alone (``LeftAloneError``). *base* is ``read()``'s list of the program
    without fills; a loop's first round is looked at."""
    readout_of = {qudit: index for index, (role, qudit) in enumerate(lines) if role == "readout"}
    points = [("before", site, tile) for site, tiles in planned.before.items() for tile in tiles]
    points += [("after", site, tile) for site, tiles in planned.after.items() for tile in tiles]
    points += [("end", 0, tile) for tile in planned.end]
    first_round = [
        item
        for item in base
        if item.__class__ is not tuple and not any(copy for _, copy, _ in item.path)
    ]
    left: dict[tuple[int, int, int], str] = {}
    own_texts = (
        not_free(name),
        f"left alone: {name}() uses the qudit's readout line, which a sync the program "
        "writes after the window takes before the window ends",
        f"left alone: {name}() uses the qudit's readout line, and what the kernel does on "
        "that line does not run on the side of the window the program writes it on",
    )
    for where, site, tile in points:
        reached = (members or {}).get(tile.number)
        watched = {readout_of[q] for q in [tile.qudit] if q in readout_of}
        kinds: tuple[str, ...] = ("readout", "wait")
        texts = own_texts
        if reached:
            # An anchored fill: the lines of the other qudits it plays on
            # must be free over its window too.
            others = [q for q in reached if q != tile.qudit]
            watched |= {index for index, (_, qudit) in enumerate(lines) if qudit in others}
            kinds = ("drive", "readout", "wait")
            listed = ", ".join(map(str, others))
            texts = (
                f"left alone: {name}() plays on the lines of qudit {listed}, and one of them "
                "is not free when the window begins",
                f"left alone: {name}() plays on the lines of qudit {listed}, and a sync the "
                "program writes after the window takes one of them before the window ends",
                f"left alone: {name}() plays on the lines of qudit {listed}, and what the "
                "kernel does on them does not run on the side of the window the program "
                "writes it on",
            )
        if not watched:
            continue
        # Where each line is free at the point the fill is written at: after
        # the last op the program writes on it before that point, and where
        # a sync it takes part in meets.
        free: dict[int, int] = {}
        for item in first_round:
            if item.site is not None and where != "end":
                if item.site > site or (where == "before" and item.site == site):
                    break
            if item.kind == "sync":
                meet = max((free.get(line, 0) for line in item.lines), default=0)
                for line in item.lines:
                    free[line] = meet
            elif item.kind in ("drive", "readout", "wait") and item.line >= 0:
                free[item.line] = max(free.get(item.line, 0), item.end)
        # Where the syncs of a watched line that the program writes after
        # that point meet, the earliest of them. Placed forward, a sync
        # meets where the last of its lines is free; placed backward, where
        # the first of its lines is next needed.
        early = None
        written_after = [
            item
            for item in first_round
            if where != "end"
            and item.site is not None
            and (item.site > site or (where == "before" and item.site == site))
        ]
        if forward:
            after = dict(free)
            for item in written_after:
                if item.kind == "sync":
                    meet = max((after.get(line, 0) for line in item.lines), default=0)
                    for line in item.lines:
                        after[line] = meet
                    if watched.intersection(item.lines):
                        early = meet if early is None else min(early, meet)
                elif item.kind in ("drive", "readout", "wait") and item.line >= 0:
                    after[item.line] = max(after.get(item.line, 0), item.end)
        else:
            needed: dict[int, int] = {}
            for item in reversed(written_after):
                if item.kind == "sync":
                    known = [needed[line] for line in item.lines if line in needed]
                    if not known:
                        continue
                    meet = min(known)
                    for line in item.lines:
                        needed[line] = meet
                    if watched.intersection(item.lines):
                        early = meet if early is None else min(early, meet)
                elif item.kind in ("drive", "readout", "wait") and item.line >= 0:
                    needed[item.line] = item.start
        for (start, end), (opens, closes) in zip(tile.parts, tile.first, strict=True):
            if (tile.number, end - start) not in spans:
                continue
            if any(free.get(line, 0) > opens for line in watched):
                left[tile.qudit, start, end] = texts[0]
                continue
            if early is not None and early < closes:
                left[tile.qudit, start, end] = texts[1]
                continue
            for item in first_round:
                if item.site is None or item.line not in watched:
                    continue
                if item.kind not in kinds:
                    continue
                earlier = where == "end" or (
                    item.site < site if where == "before" else item.site <= site
                )
                if (earlier and item.end > opens) or (not earlier and item.start < closes):
                    left[tile.qudit, start, end] = texts[2]
    if left:
        raise LeftAloneError(left)


def within_windows(module: Any, planned: Plan, name: str) -> None:
    """Check where the fills are: every pulse and readout of a tile lies
    in a window that tile fills, in the window's first execution
    (``Tile.first``, which is also what the report of a filled program
    gives the window as: ``_first_executions``); and in a loop of the
    kernel, the tile runs the same way in the loop's second round as in
    its first (the rounds after it repeat the second, and
    ``_back_to_back`` holds each round's ops to their neighbours)."""
    _, final = read(module)
    tiles = {tile.number: tile for tile in _all_tiles(planned)}
    written: dict[int, dict[tuple[int, ...], list[_Event]]] = {}
    for item in final:
        if item.__class__ is tuple or item.site is None or item.site >= 0:
            continue
        if item.kind not in _PLAYS:
            continue
        copies = tuple(copy for _, copy, _ in item.path)
        written.setdefault(-1 - item.site, {}).setdefault(copies, []).append(item)
    for number, rounds in written.items():
        tile = tiles[number]
        first = None
        for copies in sorted(rounds):
            events = rounds[copies]
            low = min(event.start for event in events)
            shape = sorted((e.kind, e.line, e.start - low, e.end - low) for e in events)
            if not any(copies):
                first = shape
                for event in events:
                    if not any(a <= event.start and event.end <= b for a, b in tile.first):
                        raise CompilationError(
                            f"idle replacement: a {event.kind} that fill {name}() writes on "
                            f"qudit {tile.qudit} runs from cycle {event.start} to {event.end}, "
                            "outside the window it fills",
                            fix="shorten the fill",
                            code="timing",
                        )
            elif first is not None and shape != first:
                raise CompilationError(
                    f"idle replacement: fill {name}() does not play the same way in every "
                    f"round of the loop its window on qudit {tile.qudit} is in",
                    code="timing",
                )


def mark_contested(found: dict[int, list[Gap]], base: list[Any]) -> None:
    """Mark the gaps that end at an op in an arm of a branch whose other
    arm plays or waits on the same line too: the two arms' ops need not
    start together, so what is written up to the one may run into the
    other. *base* is ``read()``'s list of the program."""
    arms: set[tuple[int, int, int]] = set()
    for item in base:
        if item.__class__ is tuple or item.kind not in ("drive", "readout", "wait"):
            continue
        for branch, arm in item.arms:
            arms.add((item.line, branch, arm))
    for listed in found.values():
        for gap in listed:
            gap.contested = False
            for execution in gap.executions:
                execution.contested = False
                hi = execution.hi
                # Every branch around the op: an outer one's other arm
                # can be on the line as well.
                if hi is not None and any(
                    (hi.line, branch, 1 - arm) in arms for branch, arm in hi.arms
                ):
                    gap.contested = execution.contested = True


# In what ``_requests_of`` gives: a readout or an answer that what the
# controller is given does not name. Two of them compare equal.
_LOST = "\0not named"


def _lost(value: Any) -> int:
    """How many times *value* (a request, or a part of one) holds ``_LOST``."""
    if value.__class__ is not tuple:
        return 0
    if value and value[0] is _LOST:
        return 1
    return sum(_lost(part) for part in value)


def _no_waveform(nodes: Any) -> tuple[int, None]:
    return 0, None


def _requests_of(lowered: Any) -> list[tuple[Any, ...]]:
    """Every request the program *lowered* sends, in program order, as
    (function, link, controller, start, cycles, loops, operands,
    measurements): what the controller is given of it. *loops* are the
    loops around it, each as (start, trips, period); in *operands* (its
    arguments in the function's order) and *measurements* each readout and
    answer referred to is named by what it is, not by its number among the
    program's events, which a fill's readouts shift: a readout by its
    line, start, length and loops, an answer by its function, link, start
    and loops."""
    from .controller import _AMPLITUDES, _PARAMETERS

    module = lowered._concrete() if lowered.rescheduled or lowered.carriers else lowered._module
    with lowered._lock:
        _, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, True, True, _no_waveform, exportable=False
        )
    named: dict[int, tuple[Any, ...]] = {}
    calls: list[tuple[dict[str, Any], tuple[Any, ...]]] = []
    place = 0

    def walk(items: list[dict[str, Any]], loops: tuple[Any, ...]) -> None:
        # An event's number is its place in a pre-order walk, loops included.
        nonlocal place
        for item in items:
            mine = place
            place += 1
            kind = item["kind"]
            if kind == "loop":
                inner = (item["start_cycles"], item["trips"], item["period_cycles"])
                walk(item["body"], (*loops, inner))
            elif kind == "readout":
                named[mine] = (
                    "readout",
                    item["line"],
                    item["start_cycles"],
                    item["duration_cycles"],
                    loops,
                )
            elif kind == "answer":
                named[mine] = (
                    "answer",
                    item["function"],
                    item["link"],
                    item["start_cycles"],
                    loops,
                )
            elif kind == "call":
                calls.append((item, loops))

    def of(expression: Any) -> Any:
        if expression.__class__ is dict:
            if "unknown" in expression:
                # What the walk cannot name (a readout that leaves a loop).
                return (_LOST, str(expression["unknown"]))
            if "readout" in expression:
                return named.get(expression["readout"], (_LOST, "readout"))
            if "answer" in expression:
                answer = named.get(expression["answer"], (_LOST, "answer"))
                return (*answer, expression.get("result"))
            return tuple(sorted((key, of(value)) for key, value in expression.items()))
        if expression.__class__ is list:
            return tuple(of(value) for value in expression)
        return expression

    walk(events, ())
    return [
        (
            item["function"],
            item["link"],
            item.get("controller"),
            item["start_cycles"],
            item["duration_cycles"],
            loops,
            of(item.get("operands", [])),
            tuple(named.get(at, (_LOST, "readout")) for at in item.get("measurements", ())),
        )
        for item, loops in calls
    ]


def _route(call: Any) -> tuple[Any, ...]:
    """What a row of ``classical_report()`` says of where a call goes."""
    return (call.link, call.controller, call.dispatch_key, tuple(call.iteration))


def _rows(program: Any) -> list[tuple[Any, ...]]:
    """The calls ``classical_report()`` lists of *program*: each with its
    compiled name, when it is submitted, due and answered, and its route."""
    return [
        (c.compiled_name, c.submit_cycles, c.due_cycles, c.taken_cycles, _route(c))
        for c in program.classical_report()
    ]


def _links_of(filled: Any, sites: FillSites) -> set[int]:
    """The links the requests of the fills travel on."""
    from .compiler import _routes

    routes = _routes(filled)
    return {routes[function][0] for _, _, function, _ in sites.sends}


# Why a window is left alone whose fill moves a call of the kernel.
_CALL_MOVES = (
    "left alone: with its fill written in, a classical call of the kernel would be "
    "submitted, due or answered at another time"
)
# ... whose fill sends a request from a window in a loop.
_IN_A_LOOP = (
    "left alone: {}() sends a request to a classical function, and the window runs more "
    "than once (in a loop), which idle replacement does not support yet"
)
# ... whose fill's request would be sent after the window.
_SENT_LATE = (
    "left alone: a request that {}() sends from this window would be sent after it (its "
    "link is busy with another request until then)"
)
# ... whose fill's request makes the program longer.
_LONGER = (
    "left alone: with its fill written in, the program would last longer (a request that "
    "{}() sends holds its link past the program's end)"
)
# ... whose fill does not fit the control system where it is written.
_OVER_A_LIMIT = "left alone: with {}() written in, the program does not fit the control system"


def kernel_calls_kept(
    was: list[tuple[Any, ...]],
    now: list[tuple[Any, ...]],
    links: set[int],
    name: str,
    host: str,
) -> list[tuple[Any, ...]]:
    """Check that every call of the kernel (*was*, the rows of the program
    without fills) is in the filled program (*now*) as it was: submitted,
    due and answered when it was, on the link, by the controller, under
    the key and in the loop round it was. Returns the rows of *now* that
    are left over: the requests the fills send.

    A call that is there with its route and at another time was moved by
    a fill. Where the fills send requests on its link (*links*) and it is
    submitted or due at another time, a request of a fill took its place
    on the link: the error that says so. Otherwise (its answer is taken at
    another time, or no fill sends on its link) the windows are tried one
    by one and the fill that moves it is left alone (``_LaneGapError``).
    A call that is not there with its route is an internal error."""
    left = list(now)
    for call in was:
        if call in left:
            left.remove(call)
            continue
        alike = [other for other in left if other[0] == call[0] and other[4] == call[4]]
        if not alike:
            raise InternalError(
                f"idle replacement: with the idle windows of {host}() filled, the call of "
                f"{call[0]}() submitted at cycle {call[1]} goes another way than it did (its "
                "link, its controller, its key or its iteration)"
            )
        if call[4][0] in links and not any(other[1:3] == call[1:3] for other in alike):
            raise CompilationError(
                f"idle replacement: with the idle windows of {host}() filled, the call of "
                f"{call[0]}() submitted at cycle {call[1]} and due at {call[2]} is submitted, due "
                f"or taken at another time: a request that fill {name}() sends holds the link it "
                "travels on",
                fix="send the fill's requests on a link of their own, or one with a free slot",
                code="timing",
            )
        raise _LaneGapError(True, _CALL_MOVES)
    return left


def calls_in_place(
    plain: Any,
    filled: Any,
    planned: Plan,
    sites: FillSites,
    lines: list[tuple[str, int]],
    name: str,
    host: str,
    left: list[tuple[Any, ...]] | None = None,
) -> None:
    """Check the classical calls of *filled*, the program of *plain* with
    its windows filled by fills that send requests (*sites*: the record of
    the filled program's trace, with what each tile's fill sends; *lines*
    as ``read()`` gives them):

    - every call of the kernel is submitted, due and taken when it was, on
      the link, by the controller and under the key it was
      (``kernel_calls_kept``, whose leftover rows are *left* when the
      caller has asked it already);
    - each request a fill's trace sent is in the program, once, on its
      function's link, and carries the readouts the fill sent with it, in
      the fill's order (a readout is the n-th its tile plays on its line);
    - it is submitted inside the window that tile fills (at its end at the
      latest: a request that carries the fill's last readout is sent where
      that readout ends);
    - with the fills' requests taken away, the requests of the program
      are the ones it sent before, in their order, each with its link and
      the same readouts and answers in its arguments.

    Requests that are alike in everything the controller is given (the
    function, the link, the loops, what they carry) are one request sent
    several times: which of them the kernel wrote is not asked.

    Not checked: a value a fill computes and sends (only that the request
    has as many arguments, with its readouts and plain numbers in their
    places); which arm of a measured
    branch a request is in; and of a tile that holds several fills, which
    of its windows a request is sent in. A request from a window in a loop
    is not supported yet: the window is planned again as left alone
    (``LeftAloneError``). A program whose requests carry
    more than one readout that leaves a loop is refused as unsupported:
    what the controller is given does not tell two such readouts apart."""
    requests = sites.requests
    if left is None:
        left = kernel_calls_kept(_rows(plain), _rows(filled), _links_of(filled, sites), name, host)
    tiles = [tile for tile in _all_tiles(planned) if requests.get(tile.number, 0)]
    for tile in tiles:
        count = requests[tile.number]
        if planned.runs.get(tile.number, 1) != 1:
            # Not supported yet: its windows are planned again as left alone.
            raise LeftAloneError(
                dict.fromkeys(((tile.qudit, a, b) for a, b in tile.parts), _IN_A_LOOP.format(name))
            )
        mine = [call for call in left if any(a <= call[1] <= b for a, b in tile.first)][:count]
        for call in mine:
            left.remove(call)
        if len(mine) < count and not left:
            raise InternalError(
                f"idle replacement: fill {name}() sends {count} "
                f"request{'s' if count != 1 else ''} from its window on qudit {tile.qudit}, and "
                f"the filled program reports {len(mine)} of them"
            )
        if len(mine) < count:
            first, last = min(a for a, _ in tile.first), max(b for _, b in tile.first)
            if any(call[1] > last for call in left) and not any(call[1] < first for call in left):
                # Ready inside the window and sent after it: the link was
                # busy with another request. Not this fill's mistake.
                raise LeftAloneError(
                    dict.fromkeys(
                        ((tile.qudit, a, b) for a, b in tile.parts), _SENT_LATE.format(name)
                    )
                )
            function, submit = left[0][0], left[0][1]
            raise CompilationError(
                f"idle replacement: fill {name}() sends its request to {function}() at cycle "
                f"{submit}, outside the window it fills: a request is sent as soon as its "
                "arguments are ready",
                fix="send a readout of the fill with it",
                code="timing",
            )
    if left:
        function, submit = left[0][0], left[0][1]
        raise CompilationError(
            f"idle replacement: fill {name}() sends its request to {function}() at cycle "
            f"{submit}, outside the window it fills: a request is sent as soon as its "
            "arguments are ready",
            fix="send a readout of the fill with it",
            code="timing",
        )
    _requests_as_sent(plain, filled, tiles, sites, lines, name, host)


def _requests_as_sent(
    plain: Any,
    filled: Any,
    tiles: list[Tile],
    sites: FillSites,
    lines: list[tuple[str, int]],
    name: str,
    host: str,
) -> None:
    """The part of ``calls_in_place`` that reads what the controller is
    given: each request of a fill with its link and the readouts it
    carries, in order, and the kernel's own requests unchanged."""
    from .compiler import _routes

    before = _requests_of(plain)
    now = _requests_of(filled)
    if sum(_lost(request[6]) for request in now) > 1:
        # One such readout cannot be taken for another; two can.
        request = next(request for request in now if _lost(request[6]))
        raise UnsupportedError(
            f"idle replacement: the request to {request[0]}() sent at cycle {request[3]} "
            "carries a readout that leaves a loop, and the program sends more than one such "
            "readout: they cannot be told apart yet, so the requests of "
            f"{host}() cannot be checked beside those that fill {name}() sends"
        )
    # The kernel's own requests are those of before, in their order; what
    # is left over is what the fills send.
    pending: list[tuple[Any, ...]] = []
    kept = 0
    for request in now:
        if kept < len(before) and request == before[kept]:
            kept += 1
        else:
            pending.append(request)
    if kept < len(before):
        a = before[kept]
        if any(b[:3] == a[:3] and b[4:] == a[4:] and b[3] != a[3] for b in now):
            # As it was but for when it is sent: a fill's request, ready
            # no later, took its place on the link.
            raise CompilationError(
                f"idle replacement: with the idle windows of {host}() filled, the call of "
                f"{a[0]}() submitted at cycle {a[3]} is submitted, due or taken at another "
                f"time: a request that fill {name}() sends holds the link it travels on",
                fix="send the fill's requests on a link of their own; a request of the fill "
                "that carries none of its readouts is sent as soon as the program starts, "
                "before its window: send a readout of the fill with it",
                code="timing",
            )
        raise InternalError(
            f"idle replacement: with the idle windows of {host}() filled, the request to "
            f"{a[0]}() sent at cycle {a[3]} is not the request the program sent before: its "
            "link, its controller, or the readouts and answers it carries, in their order, differ"
        )
    # Where each tile's readouts are in the schedule, per line, in order.
    _, final = read(filled._module)
    read_at: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for item in final:
        if item.__class__ is tuple or item.kind != "readout" or item.site is None:
            continue
        if item.site < 0 and not any(copy for _, copy, _ in item.path):
            read_at.setdefault((-1 - item.site, item.line), []).append((item.start, item.end))
    for spans in read_at.values():
        spans.sort()
    index_of = {line: index for index, line in enumerate(lines)}
    # Each outcome a fill read, by value id: the readout it is of.
    outcome: dict[int, tuple[Any, ...]] = {}
    nth: dict[tuple[int, Any], int] = {}
    for _, tile, chan, vid in sites.reads:
        place = nth.get((tile, chan), 0)
        nth[tile, chan] = place + 1
        line = index_of.get(("readout", sites.readout_lines.get(chan, -1)), -1)
        spans = read_at.get((tile, line), [])
        if place >= len(spans):
            raise InternalError(
                f"idle replacement: fill {name}() reads out {place + 1} times on a line where "
                f"the filled program has {len(spans)} of its readouts"
            )
        start, end = spans[place]
        outcome[vid] = ("readout", line, start, end - start, ())
    routes = _routes(filled)
    functions = filled.classical
    windows = {tile.number: tile for tile in tiles}
    for _, number, function, operands in sites.sends:
        owner = windows[number]
        compiled = functions[function].name
        # What it carries: its readouts, the plain numbers it sends, and
        # None for a value it computes.
        sent = [
            outcome.get(vid) or ((("const", sites.numbers[vid]),) if vid in sites.numbers else None)
            for vid in operands
        ]
        for at, request in enumerate(pending):  # noqa: B007
            carried = request[6]
            if (
                request[0] == compiled
                and len(carried) == len(sent)
                and all(a is None or a == b for a, b in zip(sent, carried, strict=True))
            ):
                break
        else:
            raise InternalError(
                f"idle replacement: a request that fill {name}() sends to {compiled}() from its "
                f"window on qudit {owner.qudit} is not in the filled program with the readouts "
                "the fill sends, in their order"
            )
        del pending[at]
        if None not in sent and set(request[7]) != {
            a for a in sent if a is not None and a[0] == "readout"
        }:
            raise InternalError(
                f"idle replacement: a request that fill {name}() sends to {compiled}() lists "
                "other readouts than the ones it carries"
            )
        if request[1] != routes[function][0]:
            raise InternalError(
                f"idle replacement: a request that fill {name}() sends to {compiled}() travels "
                f"on link {request[1]}, not on its function's link {routes[function][0]}"
            )
        if request[5] or not any(a <= request[3] <= b for a, b in owner.first):
            raise CompilationError(
                f"idle replacement: fill {name}() sends its request to {compiled}() at cycle "
                f"{request[3]}, outside the window it fills: a request is sent as soon as its "
                "arguments are ready",
                fix="send a readout of the fill with it",
                code="timing",
            )
    if pending:
        a = pending[0]
        raise InternalError(
            f"idle replacement: with the idle windows of {host}() filled, the program sends a "
            f"request to {a[0]}() at cycle {a[3]} that it did not send before and that no fill "
            "sends"
        )


def _lanes_too(reason: str, lanes: bool) -> str:
    """*reason*, that a line the fill uses is not free when the window
    begins, as it reads under a policy with drive lanes: there the fill's
    first pulse may also be waiting for a lane."""
    if not lanes:
        return reason
    return reason[:-1] + ", or a pulse of the fill waits for a drive lane)"


class _LaneGapError(Exception):
    """With the plan's fills written, an operation of the kernel moves, a
    fill leaves its window or the program changes its length, where that
    is no error: under a policy with drive lanes, and (*moves*) for fills
    that read out, sync or branch under any policy, whose lines the
    schedule can hold where the plan could not see it. specialize() then
    keeps the windows whose fills hold, one by one; a window that does not
    says *reason*, when one is given, and else what its policy says."""

    def __init__(self, moves: bool = False, reason: str | None = None) -> None:
        super().__init__()
        self.moves = moves
        self.reason = reason


# Why a window is left alone whose fill uses a line the kernel fetches and
# never uses.
_UNUSED_LINE = (
    "left alone: {}() uses a line that {}() fetches and never uses, so the program without the "
    "fill does not have it (a sync of that line with the qudit's drive line in the kernel, "
    "before the window, is enough)"
)


# Why a window whose fill reads out, syncs or branches was not kept.
_MOVES = (
    "left alone: with its fill written in, the program does not keep its times (another "
    "operation would move, or the fill would leave its window)"
)


def _counted(rounds: int, most: int, name: str) -> int:
    """One more round of planning and compiling; past *most* of them, the
    internal error that says the plan does not settle."""
    if rounds >= most:
        raise InternalError(
            f"idle replacement: the idle windows of {name}() were planned {rounds} times "
            "and each plan left another window alone than the program has"
        )
    return rounds + 1


def _first_bounds(gap: Gap, filled: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Each idle part in *filled* (as ``gap.idle()`` gives them) as it is in
    the gap's first execution, which is longer than the reported one where
    a loop's first round idles more: what a fill that reads out is held to
    (``Tile.first``)."""
    opening = gap.executions[0].idle() if gap.executions else []
    listed = gap.idle()
    if len(opening) != len(listed):
        return list(filled)
    return [opening[listed.index(part)] for part in filled]


def _at_clock(rule: Any, target: Any) -> Any:
    """*rule* as a compilation for *target* reads it: several rules on its
    clock (``_idle_rules._RulesAt``), one rule (or None) as it is."""
    return rule.at(target.clock_ghz) if rule.__class__ is _Rules else rule


def _found(gaps: Any, lines: list[Any], items: list[Any], options: Any, module: Any) -> Any:
    """The gaps of each qudit of scheduled *module* (``gaps``, given what
    ``read`` gave of it), as ``_idle.specialize`` finds them: the drive
    lines that reach moving qudits are passed (``_reaching``), and a qudit
    two drive lines of the program reach idles on neither alone (its
    windows are those of one line), so it has none."""
    found = gaps(lines, items, _driver._reaching(lines, options, module))
    # A line with a name is made by the control systems' module: until it
    # is imported (a program with no control system), no line has one.
    system_module = sys.modules.get(f"{__package__}._system")
    if system_module is not None and system_module._Line._named:
        from ._named_lines import crowded

        for crowded_qudit in crowded(lines, module, options.machine):
            found.pop(crowded_qudit, None)
    return found


def _at_its_branch(gap: Gap) -> bool:
    """Whether *gap*, branched, is a window of this way of compiling
    (``_idle_windows.kept``): it ends where a branch on the qudit itself
    begins (only the op it ends at lies in an arm), and is not
    ``contested`` (both arms on the line, which need not start together)."""
    hi = gap.hi
    if gap.contested or hi is None or not hi.arms:
        return False
    return not any(
        event is not None and event.arms
        for event in (gap.lo, *(event for event, _, _, _ in gap.inner))
    )


def _rule_of(rule: Any, qudit: int | None) -> Any:
    """The rule that fills *qudit*'s windows: *rule*, or with several
    rules (``_idle_rules._RulesAt``) the qudit's own."""
    per = getattr(rule, "per", None)
    return rule if per is None else per[qudit][0]


def _keep_parts(tile: Tile, gap: Gap, filled: list[tuple[int, int]], bounded: bool) -> None:
    """Give *tile*, a piece of *gap*, what the plan of fills that read out
    reads of it (``Tile.parts``, ``first`` and ``gap``): the parts its
    fills fill, and, where *bounded*, their bounds in the gap's first
    execution (``_first_bounds``), else the parts themselves."""
    tile.parts = filled
    tile.first = _first_bounds(gap, filled) if bounded else filled
    tile.gap = id(gap)


def _specialize_fills(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: CompileOptions,
) -> _Entry:
    """``specialize`` for a rule whose fill may do more than drive and wait
    on its qudit's drive line (read the qudit out, sync, branch, send
    requests). ``specialize`` comes here when
    the fill turns out to be one (``NotPlainError``), with the program
    without the rule that it compiled (*base*) and that trace's record
    (*sites*).
    """
    assert isinstance(options, _IdleOptions)
    if kernel._relocatable:
        raise UnsupportedError(
            f"idle replacement: {kernel.__name__}() takes qudits or lists that each call "
            "binds (parameters annotated Qudit, Register or list), which idle replacement "
            "does not support yet; leave the qudit parameters unannotated"
        )
    if target.control_system is not None and options.machine is _DEFAULT_MACHINE:
        # Compiled for no control system: the one of the qudits' quantum
        # system, as any compilation takes it (Kernel._specialize).
        options = dataclasses.replace(options, machine=target.control_system._machine)
    if options.machine._line_delays:
        raise UnsupportedError(
            "idle replacement: the control system delays some lines (delay_ns), which idle "
            "replacement does not support yet"
        )

    # Each tile keeps what the checks of a fill that reads out read of it.
    plan: Any = functools.partial(_windows.plan, keeps_parts=_keep_parts)
    rule: Any = _at_clock(options.idle_replacement, target)
    assert rule is not None
    grouped = () if rule.stagger is True or not rule.stagger else rule.stagger
    named = [("qudits=", q) for q in rule.qudits or ()]
    named += [("stagger=", q) for group in grouped for q in group]
    for keyword, qudit in named:
        if qudit.quantum_system.fingerprint != target.fingerprint:
            raise InvalidValueError(
                f"idle replacement: {keyword} names {qudit!r}, a qudit of another quantum "
                f"system than the one {kernel.__name__}() is compiled for ({target.name})"
            )
    sites = FillSites()
    base = _traced(kernel, values, target, options, sites)
    refused = _float_wait(kernel, base)
    if refused is not None:
        raise refused
    lowered = base.lowered
    if lowered.options.schedule != options.schedule:
        # Placed past a limit as rcp or alap_rcp places it: the windows are
        # that schedule's, and the fills are placed by it too.
        options = dataclasses.replace(options, schedule=lowered.options.schedule)
    if not lowered.scheduled:
        raise UnsupportedError(
            f"idle replacement: {kernel.__name__}() is scheduled only once a call gives "
            "its arguments' values, so its idle windows differ at every call"
        )
    module = lowered._module
    lines, items = read(module)
    # Found as ``specialize`` finds them (moves, crowded qudits).
    found = _found(gaps_near, lines, items, options, module)
    mark_contested(found, items)
    # The gaps a branch on their qudit ends (``_plain_at_branches``).
    branched = frozenset(id(gap) for listed in found.values() for gap in listed if gap.branched())
    # Asked when a fill turns out to read out: where the kernel has read a
    # qudit out and has yet to act on the outcome, and where each idle
    # part's last execution ends.
    asked: list[Any] = []

    def decided() -> Any:
        if not asked:
            # Read off the controller's program, which a program that holds
            # a coupling line does not have yet (None: not known).
            coupled = any(role == "coupling" for role, _ in lines)
            asked.append((None if coupled else _decided(lowered), _last_ends(found)))
        return asked[0]

    threshold, chosen = _cycles(rule.threshold, target.clock_ghz), _chosen(rule)
    if rule.stagger:
        from ._stagger import colours

        # As ``specialize`` colours them: every plan names each window's
        # colour, and each fill is traced as fill(qudit, window, colour).
        plan = functools.partial(plan, colours=colours(target, rule, found))
    forward = options.schedule in ("asap", "rcp")
    if rule.fill is None:
        windows = report(found, rule, sites.log, threshold, chosen, forward)
    else:
        planned, windows = plan(found, rule, sites.log, threshold, chosen, forward, _driver._PADS)
        # The windows the fill writes nothing in, found by filling them.
        nothing: frozenset[tuple[int, int]] = frozenset()
        # The windows ((qudit, start, end)) that a fill which reads out, syncs
        # or branches cannot be written into, each with why: found by
        # filling them too.
        unfit: dict[tuple[int, int, int], str] = {}
        moves = False
        if planned.tiles and base.guard.impure:
            raise UnsupportedError(
                f"idle replacement: {kernel.__name__}() calls a function whose result can "
                "differ each time the kernel is traced (such as random.random()), and "
                "replacing its idle windows traces it twice"
            )
        # Each time round, a window more is planned as left alone: more
        # rounds than there are windows is this function's own mistake.
        most = len(windows) + 2
        rounds = 0
        while planned.tiles:
            rounds = _counted(rounds, most, kernel.__name__)
            try:
                return _filled_fills(
                    kernel,
                    values,
                    target,
                    options,
                    planned,
                    windows,
                    lines,
                    items,
                    sites,
                    lowered,
                    decided,
                    branched,
                )
            except _LaneGapError as gap:
                moves = gap.moves
                break
            except _EmptyFillError as empty:
                nothing |= empty.windows
                planned, windows = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _driver._PADS,
                    nothing=nothing,
                    unfit=unfit,
                )
            except LeftAloneError as alone:
                if alone.together and len(alone.windows) > 1:
                    # One error for the fills of several windows: which of
                    # them bring it is found by trying each.
                    def again(
                        allowed: frozenset[tuple[int, int]],
                        nothing: frozenset[tuple[int, int]] = nothing,
                    ) -> tuple[Plan, IdleWindows]:
                        return plan(  # type: ignore[no-any-return]
                            found,
                            rule,
                            sites.log,
                            threshold,
                            chosen,
                            forward,
                            _driver._PADS,
                            allowed,
                            nothing=nothing,
                            unfit=unfit,
                        )

                    unfit.update(
                        _tried_apart(kernel, values, target, options, windows, alone, again)
                    )
                else:
                    unfit.update(alone.windows)
                planned, windows = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _driver._PADS,
                    nothing=nothing,
                    unfit=unfit,
                )
        if planned.tiles:
            # Under rcp or alap_rcp: each window's fill kept if, with those
            # kept before it, no operation of the kernel moves; the others
            # are left alone and say why.
            ready = [(w.qudit, w.end) for w in windows if w.filled]
            earlier = {(w.qudit, w.end): w.result for w in windows if not w.filled}
            kept: list[tuple[int, int]] = []
            left: list[tuple[int, int]] = []
            # One compilation each; past _TRIALS windows, the rest are not tried.
            for window in ready[:_TRIALS]:
                allowed = frozenset((*kept, window))
                attempt, tried = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _driver._PADS,
                    allowed,
                    nothing=nothing,
                    unfit=unfit,
                )
                try:
                    _filled_fills(
                        kernel,
                        values,
                        target,
                        options,
                        attempt,
                        tried,
                        lines,
                        items,
                        sites,
                        lowered,
                        decided,
                        branched,
                    )
                except _LaneGapError as gap:
                    if moves or gap.reason is not None:
                        unfit.update(
                            ((w.qudit, w.start, w.end), gap.reason or _MOVES)
                            for w in tried
                            if (w.qudit, w.end) == window
                        )
                    else:
                        left.append(window)
                    continue
                except _EmptyFillError as empty:
                    # At a length the full plan did not trace: left alone,
                    # and planned so from here on.
                    nothing |= empty.windows
                    continue
                except CompilationError as error:
                    if error.code != "invalid_duration":
                        raise
                    # Tried on its own, the fill is longer than the window
                    # (its length is the schedule's there): not a window
                    # the program has to take the fill in.
                    said = str(error).removeprefix("idle replacement: ").split("; ")[0]
                    unfit.update(
                        ((w.qudit, w.start, w.end), f"left alone: tried on its own, {said}")
                        for w in tried
                        if (w.qudit, w.end) == window
                    )
                    continue
                except LeftAloneError as alone:
                    # Only the window tried: the ones kept before it
                    # compiled without it.
                    mine = {key: why for key, why in alone.windows.items() if key[::2] == window}
                    if not mine:
                        # It unsettles a window kept before it.
                        mine = {
                            (w.qudit, w.start, w.end): "left alone: with it filled, a window "
                            "filled before it does not take its fill"
                            for w in tried
                            if (w.qudit, w.end) == window
                        }
                    unfit.update(mine)
                    continue
                kept.append(window)
            planned, windows = plan(
                found,
                rule,
                sites.log,
                threshold,
                chosen,
                forward,
                _driver._PADS,
                frozenset(kept),
                frozenset(left),
                earlier,
                nothing,
                unfit=unfit,
            )
            rounds = 0
            while planned.tiles:
                rounds = _counted(rounds, most, kernel.__name__)
                try:
                    return _filled_fills(
                        kernel,
                        values,
                        target,
                        options,
                        planned,
                        windows,
                        lines,
                        items,
                        sites,
                        lowered,
                        decided,
                        branched,
                    )
                except _EmptyFillError as empty:
                    nothing |= empty.windows
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _driver._PADS,
                        frozenset(kept),
                        frozenset(left),
                        earlier,
                        nothing,
                        unfit=unfit,
                    )
                    continue
                except LeftAloneError as alone:
                    unfit.update(alone.windows)
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _driver._PADS,
                        frozenset(kept),
                        frozenset(left),
                        earlier,
                        nothing,
                        unfit=unfit,
                    )
                    continue
                except _LaneGapError as gap:
                    # The kept fills together still move an operation: none.
                    if moves or gap.reason is not None:
                        unfit.update(
                            ((w.qudit, w.start, w.end), gap.reason or _MOVES)
                            for w in windows
                            if w.filled
                        )
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _driver._PADS,
                        frozenset(),
                        frozenset(ready[:_TRIALS]),
                        earlier,
                        nothing,
                        unfit=unfit,
                    )
    # Nothing is replaced: the program is the one compiled without the rule.
    module.strip_sites()
    lowered.options = options.without_rule()
    lowered.metrics.idle_windows = _own_names(windows, rule)  # type: ignore[attr-defined]
    if rule.fill is not None:
        _guard_fill(base, rule)
    return base


def _read_lengths(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: _IdleOptions,
    planned: Plan,
    record: type[FillSites],
) -> tuple[FillSites, _Entry]:
    """*kernel* compiled for *values* with *planned* written into it (its
    trace's record a *record*, which is ``Sites``: the caller has it), each
    fill that reads out, syncs or branches at its window's start with
    nothing after it: the compilation that reads the lengths of those
    fills (the only one, for a plan of fills that only drive).

    The program without the fills compiled, so a compilation error raised
    once the trace has ended (a CompilationError, or the scheduler's own
    under its headline) is one the fills bring: ``LeftAloneError`` for the
    windows of those fills together, with the error's sentence. An error
    while tracing is the fill's own and stays an error, as does every
    other kind (an unsupported construct, an internal error)."""
    rule: Any = _at_clock(options.idle_replacement, target)
    filling = record(planned, rule)
    try:
        entry = kernel._specialize(values, target, options.traced(filling, keeps_schedule=True))
    except RuntimeError as error:
        from .controller import ControllerLimitError

        assert rule is not None and rule.fill is not None
        brought = isinstance(error, CompilationError) or (
            error.__class__ is RuntimeError and str(error).startswith("pulse scheduling failed")
        )
        if not (brought and filling.spans and filling.traced):
            raise
        if error.__class__ is ControllerLimitError:
            reason = (
                f"left alone: with {rule.fill.__name__}() at the window's start, where "
                "its length is read, the program does not fit the control system"
            )
        else:
            said = [line.strip() for line in str(error).splitlines() if line.strip()]
            problems = getattr(error, "problems", None)
            if problems:
                # A timing the program cannot meet: what the first missed
                # one is, without where (``Problem.message`` and its fix).
                first = problems[0].message
            else:
                # The scheduler's own errors come under a headline, each
                # with the place it was found at in front.
                first = (
                    said[1] if len(said) > 1 and said[0] == "pulse scheduling failed" else said[0]
                )
            first = first.removeprefix("loc(unknown): ")
            reason = (
                f"left alone: with {rule.fill.__name__}() at the window's start, where "
                f"its length is read, the program does not compile ({first})"
            )
        raise LeftAloneError(
            dict.fromkeys(span_windows(planned, filling.spans), reason), together=True
        ) from None
    return filling, entry


# What a window says that was not tried on its own (past ``_TRIALS``).
_TOGETHER = (
    "left alone: not tried on its own (past the {} windows that are); with the others like it, "
)


def _tried_apart(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: _IdleOptions,
    windows: IdleWindows,
    alone: Any,
    again: Any,
) -> dict[tuple[int, int, int], str]:
    """The windows of *alone* that do not take their fill, each with why.

    *alone* is what the compilation that reads the fills' lengths raised
    for several windows at once (``LeftAloneError.together``): the error
    is one sentence of the whole program and does not say whose fill
    brought it. So the windows are tried one after another, each with the
    ones kept before it and the fills the error does not name
    (*again(allowed)* plans for those windows, *windows* is the plan's
    report), by that compilation alone: a window whose fill the program
    compiles with is kept, another says what the compiler said of it. One
    compilation each, for ``_TRIALS`` windows; those past them are tried
    together, once, and say so if they are left alone."""

    candidates = list(alone.windows)
    named = {(qudit, end) for qudit, _, end in candidates}
    kept = [(w.qudit, w.end) for w in windows if w.filled and (w.qudit, w.end) not in named]

    def fails(tried: list[tuple[int, int, int]]) -> str | None:
        allowed = frozenset((*kept, *((qudit, end) for qudit, _, end in tried)))
        try:
            _read_lengths(kernel, values, target, options, again(allowed)[0], FillSites)
        except LeftAloneError as error:
            if not error.together:
                raise
            reasons = [why for key, why in error.windows.items() if key in tried]
            return reasons[0] if reasons else next(iter(alone.windows.values()))
        return None

    found: dict[tuple[int, int, int], str] = {}
    for window in candidates[:_TRIALS]:
        reason = fails([window])
        if reason is None:
            kept.append((window[0], window[2]))
        else:
            found[window] = reason
    rest = candidates[_TRIALS:]
    if rest:
        reason = fails(rest)
        if reason is not None:
            said = _TOGETHER.format(_TRIALS) + reason.removeprefix("left alone: ")
            found.update(dict.fromkeys(rest, said))
    if not found:
        # Each compiles with the ones before it and all of them did not:
        # what was said of all stands.
        return dict(alone.windows)
    return found


def _decided(lowered: Any) -> dict[int, list[tuple[int, int]]]:
    """Per qudit, the stretches in which the kernel has read the qudit out
    and has yet to act on the outcome: each from where a readout of the
    qudit ends to where the last operation on one of the qudit's lines
    ends that is made of that readout. An operation is made of a readout
    when a value derived from the outcome is used by it in any way: as the
    condition of a branch around it, or as its phase, frequency, amplitude
    or length; the outcome itself, or the answer of a classical function
    it was sent to (or of one sent such an answer). It is read off the
    values of the controller's program, where every operation says what it
    is given. *lowered* is the program without fills.

    In loops this is asked no finer than the loop: an operation in a loop
    counts to the end of the outermost loop around it, a readout from its
    first execution. A condition on a value the controller's program
    cannot name (an outcome carried from one round of a loop to the next)
    counts as decided on every readout of its qudit."""
    from collections import deque

    from .controller import _AMPLITUDES, _PARAMETERS

    module = lowered._concrete() if lowered.rescheduled or lowered.carriers else lowered._module
    with lowered._lock:
        lines, events, _ = module.controller_program(
            _PARAMETERS, _AMPLITUDES, True, True, _no_waveform, exportable=False
        )
    readouts: dict[int, tuple[int, int]] = {}
    answers: dict[int, tuple[set[int], bool]] = {}
    sent: dict[tuple[Any, Any], deque[tuple[set[int], bool]]] = {}
    acts: list[tuple[int, set[int], bool, int]] = []
    place = 0

    def carried(expression: Any) -> tuple[set[int], bool]:
        """The readouts *expression* is made of, and whether it holds a
        value that is not named."""
        found: set[int] = set()
        unknown = False
        if expression.__class__ is dict:
            if "unknown" in expression:
                return found, True
            if "readout" in expression:
                return {expression["readout"]}, False
            if "answer" in expression:
                return answers.get(expression["answer"], (found, True))
            parts: Any = expression.values()
        elif expression.__class__ is list:
            parts = expression
        else:
            return found, False
        for part in parts:
            more, hidden = carried(part)
            found |= more
            unknown = unknown or hidden
        return found, unknown

    def walk(items: list[dict[str, Any]], loop_end: int | None) -> None:
        nonlocal place
        for item in items:
            mine = place
            place += 1
            kind = item["kind"]
            start = item["start_cycles"]
            end = start + item.get("duration_cycles", 0)
            if kind == "loop":
                walk(item["body"], end if loop_end is None else loop_end)
                continue
            if kind == "readout":
                readouts[mine] = (lines[item["line"]][1], end)
            elif kind == "call":
                key = (item["function"], item["link"])
                sent.setdefault(key, deque()).append(carried(item.get("operands", [])))
            elif kind == "answer":
                waiting = sent.get((item["function"], item["link"]))
                answers[mine] = waiting.popleft() if waiting else (set(), True)
            if kind == "call" or kind == "answer" or "line" not in item:
                continue
            # What this operation is made of: the conditions of the
            # branches around it, and every value it is given (a phase, a
            # frequency, an amplitude, a length), wherever it is written.
            on: set[int] = set()
            unknown = False
            for name, value in item.items():
                if name == "conditions":
                    for condition in value:
                        on.update(condition.get("readouts", ()))
                        for answer in condition.get("answers", ()):
                            more, hidden = answers.get(answer, (set(), True))
                            on |= more
                            unknown = unknown or hidden
                        more, hidden = carried(condition.get("expression"))
                        on |= more
                        unknown = unknown or hidden
                else:
                    more, hidden = carried(value)
                    on |= more
                    unknown = unknown or hidden
            if on or unknown:
                acts.append(
                    (lines[item["line"]][1], on, unknown, end if loop_end is None else loop_end)
                )

    walk(events, None)
    held: dict[int, list[tuple[int, int]]] = {}
    for qudit, on, unknown, until in acts:
        for index, (owner, since) in readouts.items():
            if owner == qudit and (unknown or index in on) and until > since:
                held.setdefault(qudit, []).append((since, until))
    return held


def _last_ends(found: dict[int, list[Gap]]) -> dict[tuple[int, int, int], int]:
    """Per idle part, as (qudit, start, end): where its last execution
    ends, over the rounds of the loops around it."""
    ends: dict[tuple[int, int, int], int] = {}
    for qudit, listed in found.items():
        for gap in listed:
            later = 0
            for event in (gap.lo, gap.hi):
                if event is not None:
                    first, last = _reach(event)
                    later = max(later, last - first - (event.end - event.start))
            for start, end in gap.idle():
                ends[qudit, start, end] = end + later
    return ends


# Why a window is left alone whose fill reads out between a readout of
# the kernel and what the kernel does on its outcome.
_DECIDED = (
    "left alone: {}() reads out, and the kernel has read the qudit out and acts on the "
    "outcome after this window"
)


def _plain_at_branches(planned: Plan, filling: FillSites, branched: frozenset[int]) -> None:
    """Leave alone (``LeftAloneError``) each window of a gap in *branched*
    whose fill reads out, syncs and branches on nothing there (it is not in
    ``FillSites.spans``): next to an arm of a branch only such a fill is
    written; one that only drives and waits gets what it gets from
    ``specialize``, which leaves the window alone."""
    alone: dict[tuple[int, int, int], str] = {}
    for tile in _all_tiles(planned):
        if tile.gap not in branched:
            continue
        lengths = [cycles for kind, cycles in tile.items if kind == "fill"]
        for (a, b), cycles in zip(tile.parts, lengths, strict=True):
            if (tile.number, cycles) not in filling.spans:
                alone[tile.qudit, a, b] = "left alone: in or next to an arm of a branch"
    if alone:
        raise LeftAloneError(alone)


# Why a window is left alone whose fill reads out in a program that holds
# a coupling line.
_COUPLED = (
    "left alone: {}() reads out, and the program holds a coupling line: where the kernel acts "
    "on its own readouts is read from the controller's program, which such a program does not "
    "have yet"
)


def _not_while_coupled(planned: Plan, filling: FillSites, rule: Any) -> None:
    """Leave alone (``LeftAloneError``) each window of a fill that reads
    out, in a program that holds a coupling line: where the kernel acts on
    its readouts (``_decided``) cannot be read there yet."""
    reading = {number for _, number, _, _ in filling.reads}
    alone = {
        (tile.qudit, a, b): _COUPLED.format(_driver._fill_of(rule, tile.qudit).__name__)
        for tile in _all_tiles(planned)
        if tile.number in reading
        for a, b in tile.parts
    }
    if alone:
        raise LeftAloneError(alone)


def _not_while_decided(
    planned: Plan,
    filling: FillSites,
    rule: Any,
    decided: dict[int, list[tuple[int, int]]],
    last_ends: dict[tuple[int, int, int], int],
) -> None:
    """Leave alone (``LeftAloneError``) each window of a fill that reads
    out, on a qudit the kernel has read out and has yet to act on
    (*decided*, ``_decided``): written there, the fill would read the
    qudit out again, or change it, between a readout of the kernel and
    what the kernel does on that outcome. For an anchored fill that reads
    out, every qudit it plays on is asked; a fill that reads nothing out
    is not asked. *last_ends* is ``_last_ends``."""
    reading = {number for _, number, _, _ in filling.reads}
    alone: dict[tuple[int, int, int], str] = {}
    for tile in _all_tiles(planned):
        if tile.number not in reading:
            continue
        members = filling.members.get(tile.number)
        for a, b in tile.parts:
            last = last_ends.get((tile.qudit, a, b), b)
            for qudit in members or (tile.qudit,):
                if any(since < last and a < until for since, until in decided.get(qudit, ())):
                    alone[tile.qudit, a, b] = _DECIDED.format(
                        _driver._fill_of(rule, tile.qudit).__name__
                    )
    if alone:
        raise LeftAloneError(alone)


def _first_executions(windows: IdleWindows, planned: Plan) -> IdleWindows:
    """*windows* with each filled window given as its first execution
    (``Tile.first``), which is where its fill was checked to lie: the
    plan's rows give a window that runs more than once as its shortest
    execution, wherever that one is."""
    moved: dict[tuple[int, int, int], tuple[int, int]] = {}
    for tile in _all_tiles(planned):
        for part, first in zip(tile.parts, tile.first, strict=True):
            if part != first:
                moved[tile.qudit, part[0], part[1]] = first
    if not moved:
        return windows
    rows = []
    for row in windows:
        at = moved.get((row.qudit, row.start, row.end)) if row.filled else None
        rows.append(row if at is None else dataclasses.replace(row, start=at[0], end=at[1]))
    return type(windows)(rows)


def _filled_fills(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: _IdleOptions,
    planned: Plan,
    windows: IdleWindows,
    lines: list[tuple[str, int]],
    items: list[Any],
    sites: FillSites,
    plain: Any,
    decided: Any = None,
    branched: frozenset[int] = frozenset(),
) -> _Entry:
    """``_filled`` for fills that may read out, sync, branch or send
    requests. *kernel* compiled again for *values* with
    *planned* written into it, checked against *plain*, the program
    without: *lines* and *items* are what was read of that one, *sites*
    its trace's record; *decided()* gives ``_decided`` and ``_last_ends``
    of the program: where a fill that reads out is not written; *branched*
    are the gaps (by identity) that a branch on their qudit ends, where a
    fill that turns out to read out nothing is not written either."""

    rule: Any = _at_clock(options.idle_replacement, target)
    assert rule is not None and rule.fill is not None
    from .controller import ControllerLimitError

    lanes = options.schedule in ("rcp", "alap_rcp")
    try:
        filling, entry = _read_lengths(kernel, values, target, options, planned, FillSites)
        filling.finish()
        if branched:
            # Before what it writes is asked about: such a window says
            # what ``specialize`` says of it.
            _plain_at_branches(planned, filling, branched)
        if filling.nothing:
            raise _EmptyFillError(frozenset(filling.nothing))
        if filling.reads and decided is not None:
            held, last_ends = decided()
            if held is None:
                _not_while_coupled(planned, filling, rule)
            if held:
                _not_while_decided(planned, filling, rule, held, last_ends)
        if filling.spans:
            # Fills that use their qudit's readout line, or branch: each was
            # written at its window's start with nothing after it, and the
            # schedule gives its length; the program is compiled once more
            # with each window written to the cycle.
            forward = options.schedule in ("asap", "rcp")
            lengths = measure(
                entry.lowered._module,
                planned,
                filling.spans,
                rule.fill.__name__,
                forward,
                _lanes_too(not_free(rule.fill.__name__), lanes),
            )
            readouts_in_order(
                lines,
                items,
                planned,
                filling.spans,
                rule.fill.__name__,
                filling.members,
                forward,
            )
            filling = FillSites(planned, rule)
            filling.measured = lengths
            try:
                entry = kernel._specialize(
                    values, target, options.traced(filling, keeps_schedule=True)
                )
            except CompilationError as error:
                alone = getattr(error, "left_alone", None)
                if alone is not None:
                    # Longer than its window where the schedule placed it,
                    # under every policy: left alone, and says so.
                    raise LeftAloneError(dict([alone])) from None
                if lanes and error.code == "invalid_duration":
                    # A length read where the policy's lanes displaced the
                    # fill: the window is one the lanes cannot hold.
                    raise _LaneGapError() from None
                raise
            filling.finish()
    except ControllerLimitError:
        # The program without the fills fits: the fills' pulses do not,
        # where they are written, as they count against the control system
        # like any pulse. Under every policy and alignment the windows are
        # tried one by one, and the one whose fill does not fit is left
        # alone and says so.
        raise _LaneGapError(True, _OVER_A_LIMIT.format(rule.fill.__name__)) from None
    if entry.guard.impure:
        raise UnsupportedError(
            f"idle replacement: {rule.fill.__name__}() calls a function whose result can "
            "differ each time it is traced (such as random.random()), and replacing "
            f"the idle windows of {kernel.__name__}() traces it twice"
        )
    lowered = entry.lowered
    module = lowered._module
    try:
        prove(
            lines,
            items,
            module,
            sites.log,
            kernel.__name__,
            options.schedule in ("asap", "rcp"),
            None if planned.pads else planned.runs,
            _driver._reaching(lines, options, plain._module),
        )
    except CompilationError as error:
        if error.code == "timing" and lanes:
            # Not an error: specialize() leaves the windows whose fills
            # move another operation unfilled.
            raise _LaneGapError() from None
        if error.code == "timing" and filling.spans:
            raise _LaneGapError(True) from None
        raise
    except _windows._UncomparedError as unknown:
        # Whether an operation moved is not known: the windows are tried
        # one by one, and one whose fill brings it says so.
        raise _LaneGapError(True, unknown.args[1]) from None
    except InternalError as error:
        if not filling.spans:
            raise
        if not getattr(error, "misplaced", False) and "has other lines" not in str(error):
            # Not a fill out of place: an error of the proof itself.
            raise
        if "has other lines" in str(error):
            # The window is optional: left alone, and says why (tried one
            # by one, so that only those whose fills use such a line are).
            raise _LaneGapError(
                True, _UNUSED_LINE.format(rule.fill.__name__, kernel.__name__)
            ) from None
        # The filled program has another shape than the plan's: with fills
        # that sync their lines the schedule can hold them where the plan
        # could not see it. The fills that hold are kept.
        raise _LaneGapError(not lanes) from None
    try:
        if not planned.pads:
            within_windows(module, planned, rule.fill.__name__)
    except CompilationError as error:
        if error.code == "timing":
            raise _LaneGapError(not lanes) from None
        raise
    # The kernel's own calls, whether or not a fill sends a request: a
    # fill can move the time an answer is taken at without moving a pulse.
    was = _rows(plain) if plain.classical else []
    if was or filling.calls:
        links = _links_of(lowered, filling) if filling.calls else set()
        left = kernel_calls_kept(was, _rows(lowered), links, rule.fill.__name__, kernel.__name__)
        if filling.calls:
            # Before the program's length: a request of a fill that holds
            # a link can lengthen the program, and this says why. The
            # fills are where they belong by now.
            calls_in_place(
                plain, lowered, planned, filling, lines, rule.fill.__name__, kernel.__name__, left
            )
        elif left:
            raise InternalError(
                f"idle replacement: with the idle windows of {kernel.__name__}() filled, the "
                f"program sends a request to {left[0][0]}() at cycle {left[0][1]} that it did "
                "not send before and that no fill sends"
            )
    if lowered.duration != plain.duration:
        if filling.calls:
            raise _LaneGapError(not lanes, _LONGER.format(rule.fill.__name__))
        if lanes:
            raise _LaneGapError()
        if filling.spans:
            raise _LaneGapError(True)
        raise CompilationError(
            f"idle replacement: with the idle windows of {kernel.__name__}() filled, the "
            f"program lasts {lowered.duration} instead of {plain.duration}",
            code="timing",
        )
    module.strip_sites()
    lowered.options = options.without_rule()
    lowered.metrics.idle_windows = _own_names(  # type: ignore[attr-defined]
        _first_executions(windows, planned), rule
    )
    _guard_fill(entry, rule)
    if planned.colours is not None:
        _driver._guard_colours(entry, target, rule, planned.colours)
    return entry


def _own_names(windows: IdleWindows, rule: Any) -> IdleWindows:
    """*windows* with each reason naming the fill of its own qudit: with
    several rules (``_idle_rules._RulesAt``) the checks name the rules' fills
    together (``_idle_rules._FillNames``)."""
    per = getattr(rule, "per", None)
    if per is None:
        return windows
    together = f"{rule.fill.__name__}()"
    rows = []
    for row in windows:
        if together in row.result:
            own = f"{per[row.qudit][0].fill.__name__}()"
            row = dataclasses.replace(row, result=row.result.replace(together, own))
        rows.append(row)
    return type(windows)(rows)


def _handed_over(
    wrapper: _IdleKernel,
    values: tuple[Any, ...],
    target: Any,
    options: CompileOptions,
    branch: bool = False,
) -> _Entry:
    """Compile for a rule that ``specialize`` gave up on (``NotPlainError``):
    its fill does more than drive and wait, in a window it fills, or
    (*branch*) in one next to an arm of a branch that it would leave alone.
    The program is compiled the other way.

    For *branch*, where none of the fills traced that way reads out, syncs,
    branches or sends a request (``_seen``), the program is the one
    ``specialize`` compiles without handing over, as for any fill that only
    drives and waits: that way's error, or its program where it compiles,
    is the answer only where ``specialize`` cannot compile the fill either.
    So which way a program takes changes its cost, not what it is. A
    program whose fill was seen to read out comes here from then on
    (``_idle_reads._seen_reading``), as for *branch*."""
    _seen.more = False
    _seen.fns = {}
    failed: Exception | None = None
    entry: _Entry | None = None
    try:
        entry = _specialize_fills(wrapper._kernel, values, target, options)
    except (CompilationError, InternalError, UnsupportedError) as error:
        failed = error
    seen, _seen.fns = _seen.fns, None
    if getattr(_seen, "more", False):
        # Each fill that did is traced alone where it did, and goes the
        # other way at once while what that trace read holds.
        rule = _at_clock(getattr(options, "idle_replacement", None), target)
        _reads._saw_reading(seen, rule, target, options)
    del seen
    if not branch or getattr(_seen, "more", False):
        if failed is not None:
            raise failed
        assert entry is not None
        return entry
    try:
        plain = _driver.specialize(wrapper._kernel, values, target, options, hand_over=False)
    except NotPlainError:
        if failed is not None:
            raise failed from None
        assert entry is not None
        return entry
    return plain


# Whether a fill traced by ``_specialize_fills`` read out, synced, branched
# or sent a request (``more``), and the functions of those that did, each
# with where (``fns``), for ``_handed_over``.
_seen = threading.local()


def _saw(filling: _ReadingFilling, colours: Any) -> None:
    """The fill being traced (*filling*) read out, synced, branched or sent
    a request: noted by its function, with the qudit and window it did so
    in and the colours given (``_idle_reads._saw_reading``)."""
    _seen.more = True
    fns = getattr(_seen, "fns", None)
    if fns is not None:
        fns.setdefault(filling.fn, (filling.at, colours))


# ``gaps`` and ``prove`` of ``_idle_windows`` with what this module has for
# the readouts laid over a gap, for the checks of what was written and for
# a program of another shape than the plan's.
_gaps_near = _rebound(gaps, _lay=_lay_near)
# ``prove`` of ``_idle_windows`` and the checks it runs, the same code,
# raising the internal error the proof of these fills marks as misplaced
# (``_misplaced``), where a fill is not where the plan put it.
_back_to_back = _rebound(_windows._back_to_back, InternalError=_misplaced, _FILLS_SYNC=True)
_clear_of_the_qudit = _rebound(_windows._clear_of_the_qudit, InternalError=_misplaced)
_runs_as_reported = _rebound(_windows._runs_as_reported, InternalError=_misplaced)
_in_other_loops = _rebound(_windows._in_other_loops, InternalError=_misplaced)
prove = _rebound(
    _windows.prove,
    _back_to_back=_back_to_back,
    _in_other_loops=_in_other_loops,
    _clear_of_the_qudit=_clear_of_the_qudit,
    _runs_as_reported=_runs_as_reported,
    InternalError=_misplaced,
)
