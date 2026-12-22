# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls that take the module kept for their lengths.

A compiled kernel whose float values set lengths (of a wait or a waveform)
and set other things too (amplitudes, phases, frequencies) is scheduled
with each call's lengths, its other values put in afterwards: what its
schedule holds depends on its code and its lengths, never on those other
values. ``PulseModule.kept_call`` gives the module with a call's lengths put
in and scheduled, its other values still arguments, and keeps the latest
few: a call whose lengths one of them has is not scheduled again. Its
schedule is read from that module, and what needs its values (an export,
its text) specializes it, which puts the values in. ``compiler`` gives a
module these classes when ``kept_call`` can serve its calls.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from operator import itemgetter
from typing import Any

from ._errors import _hide
from ._named_values import _COPIED, _copied, copy_programs
from ._programs import _CheckedPerCall, _schedule_args
from .compiler import _LISTED_EVENTS, ScheduledEvent, ScheduledKernel, _View

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# For a _KeptValuesChecked module (on a control system with a limit that
# reads the values): how many checked calls with some lengths come before
# the module kept for them is made (each call with them is still checked,
# on it).
_VALUES_AFTER = 3
# The most lengths a _KeptValuesChecked module counts at once: more than the
# modules kept for lengths (PulseModule.kept_call), so that a sweep that
# repeats as many lengths keeps a module for each.
_COUNTED = 128


class _KeptView(_View):
    """A call's view of the module kept for its lengths: its times come from
    scheduling that module with them (it is ``rescheduled``), and its
    schedule is read from that module, which has the ops, lines and times of
    the call's module with its values put in."""

    __slots__ = ()

    @property
    def rescheduled(self) -> bool:
        return True

    @property
    def schedule(self) -> Sequence[ScheduledEvent]:
        if self.waits is not None:
            return ScheduledKernel.schedule.fget(self)  # type: ignore[attr-defined,no-any-return]
        module = self._module
        # The events of the last call's kept module, which every call with
        # its lengths has (events are frozen: a list of them is shared).
        # The events of a kept module, which every call with its lengths
        # has (events are frozen: one list of them is shared), kept on it
        # once a second call reads them.
        shared = module.kept_events
        if shared:
            return list(shared)
        with self._lock:
            events = module.event_tree(_LISTED_EVENTS)
        if type(events) is list:
            made = [ScheduledEvent(*event) for event in events]
            if shared is None:
                module.kept_events = False
                return made
            module.kept_events = made
            return list(made)
        from ._loops import Schedule

        return Schedule(events[0], ScheduledEvent)


def _taken(view: ScheduledKernel, timed: Any) -> ScheduledKernel:
    """*view*, a call, as a call of *timed*, the module kept for its lengths:
    scheduled, so that its schedule is read from it."""
    view._module = timed
    view.scheduled = True
    view.waits = None
    if view.__class__ is _View:
        view.__class__ = _KeptView
    return view


# Lengths no call has: _let_go's mark of a module let go.
_NONE: Any = object()


def _let_go(generic: _KeptLowered | _KeptChecked) -> bool:
    """Whether calls after the one that took the last kept module took it too
    (``kept_call``'s ``recurred``); if not, *generic* lets that module go
    before another is made, so that its memory is freed first."""
    last = generic._kept_last
    if last is None:
        return False
    if last[4] > 1:
        return True
    last[1] = _NONE
    last[2] = None
    return False


def _remember(generic: _KeptLowered | _KeptChecked, values: Sequence[float], timed: Any) -> None:
    """Note on *generic* that a call with *values* took *timed*: a call with
    its lengths takes it without asking the module."""
    last = generic._kept_last
    if last is None:
        positions = _key_positions(generic)
        if not positions:
            return
        get = itemgetter(*positions)
    else:
        get = last[0]
    uses = last[4] + 1 if last is not None and last[2] is timed else 1
    # A _KeptChecked module's counts of calls by lengths and how many it
    # takes before a module is kept for them.
    known = last[5:] if last is not None else []
    generic._kept_last = [get, get(values), timed, len(values), uses, *known]


def kept(generic: _KeptLowered, view: ScheduledKernel) -> ScheduledKernel:
    """*view*, a call of *generic*, taking the module kept for its lengths
    when there is one (``kept_call`` schedules with the options
    ``_KeptLowered`` gave the module)."""
    module = generic._module
    if view._module is not module:
        return view
    arguments = view.arguments
    try:
        timed = module.kept_call(arguments, _let_go(generic))
    except TypeError:
        # A value that is not a float: the call is checked where it is used.
        return view
    if timed is None:
        return view
    _remember(generic, arguments, timed)
    return _taken(view, timed)


def retaken(generic: ScheduledKernel, view: ScheduledKernel) -> None:
    """*view*, a call of *generic* loaded from a pickle, taking the module
    kept for its lengths and its schedule options, as the call it was did."""
    try:
        timed = generic._module.kept_module(
            view.arguments, *_schedule_args(view.options, generic.clocks)
        )
    except TypeError:
        return
    if timed is not None:
        _taken(view, timed)


def keep(lowered: ScheduledKernel) -> ScheduledKernel:
    """*lowered*, a ``ScheduledKernel`` its compile made, as one whose calls
    take the module kept for their lengths (a ``_KeptLowered``, which holds
    what they keep: a program of another kernel holds nothing for it)."""
    kept = _KeptLowered.__new__(_KeptLowered)
    # The slots loaded() copies (_named_values._copied).
    for name in _COPIED.get(ScheduledKernel) or _copied(ScheduledKernel):
        try:
            setattr(kept, name, getattr(lowered, name))
        except AttributeError:
            pass
    copy_programs(lowered, kept)
    keep_module(kept)
    return kept


def kept_checked(lowered: ScheduledKernel) -> _KeptChecked:
    """*lowered*, a program its compile made, as a ``_CheckedPerCall`` whose
    calls take the module kept for their lengths: a ``_KeptValuesChecked``
    when a limit of its control system reads the values."""
    if _values_limited(lowered):
        return _KeptValuesChecked(lowered)
    return _KeptChecked(lowered)


def keep_module(lowered: _KeptLowered | _KeptChecked) -> None:
    """Give *lowered*'s module the schedule options its calls' kept modules
    are scheduled with (also for a module loaded from a pickle), and a
    ``_KeptValuesChecked`` its counts of calls by lengths."""
    lowered._module.keep_schedule(*_schedule_args(lowered.options, lowered.clocks))
    lowered._kept_last = None
    if isinstance(lowered, _KeptChecked):
        positions = lowered._module.length_positions()
        # A module with no lengths to keep a module for (none: kept_checked
        # makes one for a module with them) has each call checked.
        lengths: Any = itemgetter(*positions) if positions else _no_lengths
        # The getter of the last call's key (_remember): the lengths, and
        # the values its sigmas read where it has some. Calls are counted
        # and accepted by their lengths alone (the last entry).
        key = _key_positions(lowered)
        get: Any = lengths if tuple(key) == tuple(positions) else itemgetter(*key)
        counts: dict[Any, int] | None = {} if lowered._values_read else None
        lowered._kept_last = [get, _NONE, None, -1, 0, counts, lengths]


def _key_positions(generic: ScheduledKernel) -> Sequence[int]:
    """The positions of the values a call's kept module is taken by: its
    lengths', and those of the values its sigmas are computed from, which a
    call that takes the module of its lengths unchecked must keep."""
    positions = generic._module.length_positions()
    waits = generic.waits
    if waits is not None and waits.sigmas:
        from ._waits import sigma_positions

        if positions:
            return sorted({*positions, *sigma_positions(waits)})
    return positions  # type: ignore[no-any-return]


def _no_lengths(values: Sequence[float]) -> tuple[()]:
    return ()


def _view_of(generic: ScheduledKernel, values: Sequence[float], timed: Any) -> ScheduledKernel:
    """A call of *generic* with *values* taking *timed*, the module kept for
    its lengths, made as ``ScheduledKernel._with_values`` makes a call."""
    view = _KeptView()
    view._module = timed
    view._text = None
    view._lock = generic._lock
    view._concrete_module = None
    view.quantum_system = generic.quantum_system
    view.metrics = generic.metrics
    view.parameters = ()
    view.arguments = tuple(values)
    view.qudits = generic.qudits
    view.options = generic.options
    view.scheduled = True
    view._generic = generic
    view.waits = None
    view.classical = generic.classical
    view.runtime_selects = generic.runtime_selects
    return view


class _KeptLowered(ScheduledKernel):
    """A ``ScheduledKernel`` whose calls take the module kept for their
    lengths."""

    # The last call's lengths and the module kept for them (_remember).
    __slots__ = ("_kept_last",)
    _kept_last: list[Any] | None
    _takes_kept = True

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return kept(self, ScheduledKernel.bind(self, values))

    # A call with the lengths of the last call needs no check of its
    # lengths, which that call passed (the check written in).
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        last = self._kept_last
        if last is not None and len(values) == last[3] and last[0](values) == last[1]:
            last[4] += 1
            return _view_of(self, values, last[2])
        # kept() written in: a call with new lengths, its lengths checked.
        self.waits.check(values)  # type: ignore[union-attr]
        recurred = last is not None and last[4] > 1
        if last is not None and not recurred:
            # _let_go: freed before another is made.
            last[1] = _NONE
            last[2] = None
        try:
            timed = self._module.kept_call(values, recurred)
        except TypeError:
            timed = None
        if timed is None:
            # A value that is not a float, checked where it is used.
            return ScheduledKernel._with_values(self, values)
        if last is None:
            _remember(self, values, timed)
        else:
            last[4] = last[4] + 1 if last[2] is timed else 1
            last[1] = last[0](values)
            last[2] = timed
            last[3] = len(values)
        return _view_of(self, values, timed)


# The fields of a controller known to read no value of a program: its
# clocks, the times and counts of its ops and lines, its wiring and its
# names. Its lines' own limits are read by _analog, and the instructions
# a line holds (``max_instructions``) by _limits_read_values when the
# controller names a backend. Any other field it states
# (not at its default), whether a limit known to read values
# (``max_amplitude``, ``max_slew_per_ns``, ``update_buses``) or one this
# module does not know, is taken to read them.
_VALUE_FREE = frozenset(
    {
        "clock_ghz",
        "cycles_per_timestep",
        "instruction_cycles",
        "min_idle_cycles",
        "min_pulse_cycles",
        "max_pulse_cycles",
        "detectors",
        "detector_recovery_cycles",
        "feedback_latency_cycles",
        "acquisition_stop_dead_cycles",
        "max_fine_delay_ns",
        "fine_delay_step_ns",
        "alignment_tolerance_cycles",
        "supports_timeouts",
        "max_program_duration",
        "waveform_memory",
        "blocks_on_calls",
        # The readouts a measured branch reads are the program's, whatever
        # its values (max_line_instructions is not: a backend counts the
        # instructions from the export, which holds them).
        "max_condition_readouts",
        "drive_lines",
        "readout_lines",
        "peer_latency_cycles",
        "clock_skew_cycles",
        "backend",
        "model",
        "version",
    }
)
# The other fields of a controller and a controller stating none (made
# once _limits_read_values is first asked).
_STATED: tuple[tuple[str, ...], Any] | None = None


# By controller (held, so that its id is not reused): _reads_values's answer.
_READS: dict[int, tuple[Any, bool]] = {}


def _reads_values(controller: Any) -> bool:
    """Whether a limit of *controller* reads a program's values."""
    known = _READS.get(id(controller))
    if known is not None and known[0] is controller:
        return known[1]
    if len(_READS) >= 64:
        _READS.clear()
    reads = _limits_read_values(controller)
    _READS[id(controller)] = (controller, reads)
    return reads


def _limits_read_values(controller: Any) -> bool:
    if controller._analog or getattr(controller, "coupling_lines", ()):
        # It or one of its lines states a limit of the lines' output, or it
        # has coupling lines, whose own limits (max_volts,
        # max_volts_per_ns) read the values (not a field of it).
        return True
    if controller.backend is not None and any(
        getattr(line, "max_instructions", None) is not None
        for line in (*controller.drive_lines, *controller.readout_lines)
    ):
        # A line states the instructions it holds, and the backend may
        # count them (count_instructions) from the export, which holds the
        # values: its wiring reads them then.
        return True
    global _STATED
    if _STATED is None:
        from ._system import Controller

        names = tuple(f.name for f in dataclasses.fields(Controller) if f.name not in _VALUE_FREE)
        _STATED = (names, Controller())
    names, default = _STATED
    return any(getattr(controller, name) != getattr(default, name) for name in names)


def _values_limited(view: ScheduledKernel) -> bool:
    """Whether a controller of *view*'s control system has a limit that
    reads a program's values (``_reads_values``)."""
    machine = view.options.machine
    if machine._analog:
        return True
    system = machine._system
    controllers = (machine.controller,) if system is None else system.controllers
    return any(c is not None and _reads_values(c) for c in controllers)


class _KeptChecked(_CheckedPerCall):
    """A ``_CheckedPerCall`` whose calls take the module kept for their
    lengths, on a control system none of whose limits reads the values. A
    call with lengths no call had lately is scheduled with its values and
    checked, as a ``_CheckedPerCall`` checks it; within the limits, it makes
    every call with its lengths so, and the next ones take the module kept
    for them unchecked."""

    # The last call's lengths and the module kept for them (_remember). The
    # lengths of calls within the limits are kept with the values of such
    # calls (_accepted), and let go with them.
    __slots__ = ("_kept_last",)
    _kept_last: list[Any]
    _takes_kept = True
    # Whether a limit reads the values (_KeptValuesChecked).
    _values_read = False

    def __init__(self, lowered: ScheduledKernel) -> None:
        super().__init__(lowered)
        keep_module(self)

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        # The path of lower(): a call's values are checked as a call's are.
        view = ScheduledKernel.bind(self, values)
        if view is self or view._module is not self._module or view.__class__ is not _View:
            return self._accept(view)
        return self._with_values(view.arguments)

    # A call with the lengths of the last call, whose kept module keeps to
    # the limits whatever the other values, needs no check.
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        last = self._kept_last
        key = last[0](values)
        if key == last[1] and last[2].limits_hold:
            return _view_of(self, values, last[2])
        lengths = key if last[6] is last[0] else last[6](values)
        # _accept's first call with some lengths, written in.
        accepted = self._accepted
        if lengths in accepted:
            return self._take(ScheduledKernel._with_values(self, values), last)
        view = ScheduledKernel._with_values(self, values)
        checked = _CheckedPerCall._accept(self, view)
        if checked is view:
            accepted.add(lengths)
        return checked

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        module = self._module
        if view._module is not module or placement:
            return _CheckedPerCall._accept(self, view, placement)
        last = self._kept_last
        accepted = self._accepted
        try:
            lengths = last[6](view.arguments)
            within = lengths in accepted
        except (IndexError, TypeError):
            return _CheckedPerCall._accept(self, view, placement)
        if within:
            return self._take(view, last)
        # Scheduled with its values and checked, in one step. Its lengths
        # are noted when it keeps to the limits as asap or alap place it.
        checked = _CheckedPerCall._accept(self, view, placement)
        if checked is view:
            accepted.add(lengths)
        return checked

    def _take(self, view: ScheduledKernel, last: list[Any]) -> ScheduledKernel:
        """*view*, a call whose lengths are counted enough, taking the module
        kept for them."""
        module = self._module
        arguments = view.arguments
        try:
            timed = module.kept_call(arguments, _let_go(self))
        except TypeError:
            return _CheckedPerCall._accept(self, view)
        if timed is None:
            return _CheckedPerCall._accept(self, view)
        _remember(self, arguments, timed)
        if not self._values_read:
            # No limit reads the values: these lengths keep to them.
            timed.limits_hold = True
            return _taken(view, timed)
        # A limit reads the values: they are checked on the kept module.
        taken = _taken(view, timed)
        checked = _CheckedPerCall._accept(self, taken)
        if checked is not taken:
            # Placed by the limits (rcp or alap_rcp): scheduled per call from
            # the module itself with that policy, as a compile places it.
            checked._module = module
            checked.scheduled = self.scheduled
            checked.waits = self.waits
            checked._concrete_module = None
            checked._text = None
            if type(checked) is _KeptView:
                checked.__class__ = _View  # type: ignore[assignment]
        return checked


class _KeptValuesChecked(_KeptChecked):
    """A ``_KeptChecked`` on a control system with a limit that reads the
    values (``max_amplitude``, say): each call is checked with its values,
    and the module is kept for lengths that ``_VALUES_AFTER`` calls had
    before."""

    __slots__ = ()
    _values_read = True

    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        last = self._kept_last
        lengths = last[6](values)
        counts = last[5]
        seen = counts.get(lengths, 0)
        if seen < _VALUES_AFTER:
            view = ScheduledKernel._with_values(self, values)
            checked = _CheckedPerCall._accept(self, view)
            if checked is view:
                if len(counts) > _COUNTED:
                    counts.clear()
                counts[lengths] = seen + 1
            return checked
        return self._take(ScheduledKernel._with_values(self, values), last)

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        module = self._module
        if view._module is not module or placement:
            return _CheckedPerCall._accept(self, view, placement)
        last = self._kept_last
        try:
            lengths = last[6](view.arguments)
            seen = last[5].get(lengths, 0)
        except (IndexError, TypeError):
            return _CheckedPerCall._accept(self, view, placement)
        if seen < _VALUES_AFTER:
            checked = _CheckedPerCall._accept(self, view, placement)
            if checked is view:
                counts = last[5]
                if len(counts) > _COUNTED:
                    counts.clear()
                counts[lengths] = seen + 1
            return checked
        return self._take(view, last)
