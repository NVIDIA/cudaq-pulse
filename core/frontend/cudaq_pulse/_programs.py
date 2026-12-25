# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The modules a one-controller program of float parameters never makes:
modules with list or qudit parameters (``_Placed``, bound per call), modules
on several clocks or with line delays (``_ClockedLowered``), and modules whose
controller limits each call's values are checked against (``_CheckedPerCall``).
``compiler`` imports it when it makes one of them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ._errors import _hide, pump_refusal
from .compiler import (
    _VALUES_TYPES,
    ScheduledKernel,
    Segment,
    _bind_checked,
    _bind_count_error,
    _values_type,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from . import _clocks
    from ._device import QuantumSystem
    from ._exposure import Exposure
    from .compiler import CompileOptions

# Placements whose qudits a role remembers.
_PLACEMENTS = 4096
# Placed modules a role keeps for simulations: each is a copy of the module.
_PLACED_MODULES = 16

# Values whose controller limits were checked, kept per module.
_ACCEPTED_CALLS = 4096
_PACKERS: dict[int, Callable[..., bytes]] = {}


def _bits(values: tuple[float, ...]) -> bytes:
    """*values* as a key, by their bits, so that -0.0 and 0.0, or two NaNs,
    are told apart."""
    try:
        return _PACKERS[len(values)](*values)
    except KeyError:
        import struct

        pack = _PACKERS[len(values)] = struct.Struct(f"{len(values)}d").pack
        return pack(*values)


def _concrete_general(self: ScheduledKernel) -> Any:
    """``ScheduledKernel._concrete`` of a module with clocks or runtime qudits: the
    module with the values and carriers substituted, shared by every view
    with the same ones, or the module itself without them."""
    if not self.arguments and not self.carriers:
        return self._module
    if self._concrete_module is None:
        arguments: Sequence[float] = self.arguments
        for v in arguments:
            if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
                arguments = self._checked_arguments()
                break
        args = _schedule_args(self.options, self.clocks)
        with self._lock:
            if self.carriers:
                target = self.quantum_system
                _, frequencies, readouts = target._frequency_tables(max(self.carriers) + 1)
                module = self._module.specialize_placed(
                    list(arguments),
                    [],
                    *args,
                    self.carriers,
                    frequencies,
                    target.fingerprint,
                    readouts,
                )
            else:
                try:
                    module = self._module.specialize(list(arguments), [], *args)
                except RuntimeError as error:
                    refused = pump_refusal(str(error))
                    if refused is None:
                        raise
                    raise refused from None
        self._concrete_module = module
    return self._concrete_module


class _ClockedLowered(ScheduledKernel):
    """A module with a clock plan or line delays, or one scheduled again for
    other line delays (``with_line_delays``). Its own class keeps them off
    every other module and every call's view, which stay the size they are
    on one clock."""

    __slots__ = ("clocks", "fine_delays", "_reused_trace", "_unspaced")
    _concrete = _concrete_general


class _Role:
    """What the calls of a module with list or qudit parameters share: its
    symbols, which slots and static qudits get a line, and a content hash of
    the module without any call's values (``program_id``).

    ``symbols`` holds ``(name, kind, parameter, position)`` for each float
    argument of the module, in order (kind ``"float"``, or ``"vector"`` for a
    list element), then for each slot (kind ``"slot"``); *position* is the
    element's or qudit's index in its parameter, or ``None``.
    """

    __slots__ = (
        "symbols",
        "slots",
        "lines",
        "used",
        "every",
        "program_id",
        "dependencies",
        "placed",
        "views",
        "modules",
        "export_plan",
        "structured",
    )

    def __init__(self, symbols: tuple[tuple[str, str, str, int | None], ...]) -> None:
        self.symbols = symbols
        self.slots = 0
        self.lines: tuple[int, ...] = ()
        self.used: tuple[int, ...] = ()
        self.every: tuple[int, ...] = ()
        self.program_id = ""
        # By the walk of an export (controller._walk_key: a placement's
        # ties), each exported event's kind and line (-1: none) and the
        # symbols its fields depend on, once exported.
        self.dependencies: dict[Any, list[tuple[str, int, dict[str, list[str]]]]] = {}
        # The qudits a call uses, by its carriers (at most _PLACEMENTS).
        self.placed: dict[tuple[int, ...], tuple[int, ...]] = {}
        # A call without float values is its carriers and quantum system: its view,
        # shared by the calls that repeat them (at most _PLACEMENTS).
        self.views: dict[tuple[tuple[int, ...], QuantumSystem], ScheduledKernel] = {}
        # The module with a placement's carriers bound and its float
        # arguments kept, for simulations (the latest _PLACED_MODULES).
        self.modules: dict[tuple[tuple[int, ...], QuantumSystem], Any] = {}
        # By the walk of an export, what every export walked so shares, built
        # by the first (controller._export_plan).
        self.export_plan: dict[Any, Any] = {}
        # The format /2 export's: each event's kind, trips and symbols, by
        # the loops its walk walked again with and the walk of an export
        # (controller._structured_symbols).
        self.structured: dict[
            tuple[tuple[tuple[int, str, int], ...], Any],
            list[tuple[str, int, dict[str, list[str]]]],
        ] = {}

    def __reduce__(self) -> tuple[Any, ...]:
        # Without what its calls made, which holds native modules.
        return (
            _rebuilt_role,
            (self.symbols, self.slots, self.lines, self.used, self.every, self.program_id),
        )

    @staticmethod
    def identify(
        buffer: Any,
        name: str,
        parameters: Sequence[str],
        target: QuantumSystem,
        options: CompileOptions,
    ) -> str:
        import hashlib

        digest = hashlib.blake2b(digest_size=16)
        digest.update(memoryview(buffer).cast("B"))
        structure = target._structure or _structure(target)
        digest.update(repr((name, tuple(parameters), structure, options)).encode())
        return digest.hexdigest()


def _structure(quantum_system: QuantumSystem) -> str:
    """``quantum_system._structure``: what a kernel whose qudits are runtime
    parameters depends on, not the carriers or their calibration, which are
    bound per call."""
    import hashlib

    content = repr((quantum_system._description.model, quantum_system.clock_ghz)).encode()
    made = quantum_system._structure = hashlib.blake2b(content, digest_size=16).hexdigest()
    return made


def _rebuilt_role(
    symbols: tuple[tuple[str, str, str, int | None], ...],
    slots: int,
    lines: tuple[int, ...],
    used: tuple[int, ...],
    every: tuple[int, ...],
    program_id: str,
) -> _Role:
    role = _Role(symbols)
    role.slots = slots
    role.lines = lines
    role.used = used
    role.every = every
    role.program_id = program_id
    return role


class _Placed(ScheduledKernel):
    """A module with list or qudit parameters, or a call's view of one."""

    __slots__ = ("_role", "carriers", "clocks", "fine_delays")
    _concrete = _concrete_general

    def __init__(self, *args: Any, role: _Role, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._role = role
        self.carriers = ()
        self.clocks = None
        self.fine_delays = None

    def bind(
        self,
        values: Sequence[float],
        carriers: tuple[int, ...] = (),
        target: QuantumSystem | None = None,
    ) -> ScheduledKernel:
        """This module with values for its float parameters and, with
        *carriers*, its runtime qudits bound on *target*, sharing it. The
        values are checked as ``ScheduledKernel.bind`` checks them."""
        if values.__class__ not in _VALUES_TYPES:
            _values_type(self, values)
        return _place(self, values, carriers, target)

    def _bind_call(
        self,
        values: Sequence[float],
        carriers: tuple[int, ...] = (),
        target: QuantumSystem | None = None,
    ) -> ScheduledKernel:
        """``bind`` for a call of the kernel, whose values are a list the
        call made: their type needs no check."""
        return _place(self, values, carriers, target)

    # A call placed on given qudits has a schedule of its own where the
    # control system lists one of their lines (a delayed line, or any line
    # of several controllers): its segments are read from the placed
    # module, which its events and its duration read too.
    # ``ScheduledKernel._segments`` builds them the same way from the module
    # a program without carriers has. Which segment each event lies in is
    # the same in both modules (``_event_segments``).
    def _segments(self) -> tuple[list[Segment], list[int | None]]:
        if not self.carriers:
            return super()._segments()
        module = self._concrete()
        with self._lock:
            boundaries = module.segment_boundaries()
        segments = [Segment(0, "start", -1, 0, 0, 0)]
        after: list[int | None] = [None]
        for k, (kind, line, start, lowest, highest, before) in enumerate(boundaries, start=1):
            most = segments[before].max_shift_cycles
            extra = None if most is None or highest < 0 else most + highest - lowest
            segments.append(Segment(k, kind, line, start + lowest, 0, extra))
            after.append(before)
        return segments, after

    @property
    def exposure(self) -> Exposure:
        """``ScheduledKernel.exposure``; of a call placed on given qudits,
        read from the placed module, whose lines have their qudits: with
        the call's values where they set a wait length, else with the
        carriers bound and, as a program without carriers has it, the float
        arguments kept."""
        from ._exposure import report

        if not self.carriers or self.rescheduled:
            return report(self)
        return report(self, _placement(self) if self.arguments else self._concrete())


def _placement(view: ScheduledKernel) -> Any:
    """*view*'s module with its carriers bound and its float arguments kept,
    shared by the views of one placement."""
    role = view._role
    assert role is not None and view.carriers
    key = (view.carriers, view.quantum_system)
    module = role.modules.get(key)
    if module is None:
        with view._lock:
            target = view.quantum_system
            _, frequencies, readouts = target._frequency_tables(max(view.carriers) + 1)
            # A scheduled module is scheduled again where the control system
            # lists a line of a carrier, as the call's own module is
            # (``_concrete_general``).
            args = _schedule_args(view.options, view.clocks) if view.scheduled else ()
            module = view._module.place_carriers(view.carriers, frequencies, readouts, *args)
        if len(role.modules) >= _PLACED_MODULES:
            role.modules.clear()
        role.modules[key] = module
    return module


def _place(
    lowered: ScheduledKernel,
    values: Sequence[float],
    carriers: tuple[int, ...],
    target: QuantumSystem | None,
) -> _Placed:
    """``ScheduledKernel.bind`` of a module with list or qudit parameters,
    after the check of what *values* is."""
    if lowered._generic is not None:
        if not carriers:
            if not _bind_checked(lowered.parameters, values):
                # A call's values and qudits are bound: binding none keeps
                # them.
                return lowered  # type: ignore[return-value]
        else:
            # A call placed on other qudits takes its values anew, one per
            # float parameter of the module without values, which a call
            # that was itself placed again reaches through the calls
            # before it.
            module = lowered._generic
            while module._generic is not None:
                module = module._generic
            try:
                fits = len(values) == len(module.parameters)
            except TypeError:
                # Not a list of values at all: the same error says so.
                fits = False
            if not fits:
                raise _bind_count_error(module.parameters, values)
    try:
        fits = len(values) == len(lowered.parameters)
    except TypeError:
        fits = False
    if not fits and lowered._generic is None:
        values = _bind_checked(lowered.parameters, values)
    waits = lowered.waits
    if waits is not None:
        try:
            waits.check(values)
        except TypeError:
            _bind_checked(lowered.parameters, values)
            raise
    role = lowered._role
    assert role is not None
    view = _Placed.__new__(_Placed)
    view._module = lowered._module
    view._text = None
    view._lock = lowered._lock
    view._concrete_module = None
    view.quantum_system = lowered.quantum_system
    view.metrics = lowered.metrics
    view.parameters = ()
    view.arguments = tuple(values)
    view.qudits = lowered.qudits
    view.options = lowered.options
    view.scheduled = lowered.scheduled
    view._generic = lowered
    view.waits = waits
    view.classical = lowered.classical
    view.runtime_selects = lowered.runtime_selects
    view._role = role
    view.carriers = carriers
    view.clocks = lowered.clocks
    view.fine_delays = lowered.fine_delays
    if carriers:
        assert target is not None
        view.quantum_system = target
        placed = role.placed.get(carriers)
        if placed is None:
            qudits = {*role.used, *(carriers[k] for k in role.lines)}
            placed = tuple(sorted(qudits or {*role.every, *carriers}))
            if len(role.placed) < _PLACEMENTS:
                role.placed[carriers] = placed
        view.qudits = placed
    return view


class _CheckedPerCall(ScheduledKernel):
    """A module whose controller limits some float values exceed and others
    do not: each call's values are checked when they are bound, once per
    distinct values, so that no limit fails first at export."""

    __slots__ = ("_accepted", "clocks", "fine_delays", "_reused_trace", "_unspaced")
    _concrete = _concrete_general
    # Whether its _violations check is its own, used on every call.
    _own_check = False

    def __init__(self, lowered: ScheduledKernel) -> None:
        super().__init__(
            lowered._module,
            quantum_system=lowered.quantum_system,
            metrics=lowered.metrics,
            parameters=lowered.parameters,
            qudits=lowered.qudits,
            options=lowered.options,
            scheduled=lowered.scheduled,
            waits=lowered.waits,
        )
        self.classical = lowered.classical
        self.runtime_selects = lowered.runtime_selects
        self._reused_trace = lowered._reused_trace
        self.clocks = lowered.clocks
        self.fine_delays = lowered.fine_delays
        # The keys of calls within the limits (and a _KeptChecked's lengths of them).
        self._accepted: set[Any] = set()

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return self._accept(super().bind(values))

    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        return self._accept(ScheduledKernel._with_values(self, values))

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        """*view*, once its values are within the limits (checked once per
        distinct values and *placement*). Its values are checked here, not
        where it is used: the limits need them."""
        arguments = view.arguments
        for v in arguments:
            if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
                arguments = tuple(view._checked_arguments())
                break
        key = _bits(arguments) + placement
        accepted = self._accepted
        if key in accepted:
            return view
        # The first call with its values (*key*): within the limits; or, when
        # asap or alap place it past one, placed as the policy that keeps to
        # them places it (rcp or alap_rcp), as compile() places a program
        # with those values. Either is kept for the values.
        if _PLACED in accepted and key + _PLACED in accepted:
            return self._place(view)
        # The controller module, read once: its functions are looked up on it
        # at each call.
        controller = _CONTROLLER or _controller()
        if self._own_check:
            violations = self._violations(view, controller._call_violations)
        else:
            try:
                violations = controller._call_violations(view)
            except NotImplementedError:
                violations = self._violations(view, controller._call_violations)
        if violations:
            # Raised here, where the call's view is (schedule_summary reads it).
            error = controller._limit_error(view, violations)
            if not _placeable(view.options):
                raise error
            placed = self._place(view)
            if self._violations(placed, controller._call_violations):
                raise error from None
            view = placed
            key += _PLACED
            if len(accepted) >= _ACCEPTED_CALLS:
                accepted.clear()
            # Some values are placed: their keys end in _PLACED.
            accepted.add(_PLACED)
        elif len(accepted) >= _ACCEPTED_CALLS:
            accepted.clear()
        accepted.add(key)
        return view

    def _place(self, view: ScheduledKernel) -> ScheduledKernel:
        """*view* placed by the limits (``_placed``)."""
        return _placed(view)

    def _violations(self, view: ScheduledKernel, check: Callable[..., Any]) -> Any:
        """The limits *view*'s values exceed (``controller._call_violations``,
        *check*)."""
        try:
            return check(view)
        except NotImplementedError as refused:
            # The walks refuse a program that holds a coupling line: its own
            # check walks it, as for a program checked when compiled.
            from ._coupling_limits import _call_violations as coupled
            from ._coupling_limits import _quiet
            from ._coupling_limits import refused as walked

            if not walked(refused):
                raise
            return _quiet(coupled, view)


_CONTROLLER: Any = None


def _controller() -> Any:
    global _CONTROLLER
    from . import controller

    _CONTROLLER = controller
    return controller


# The end of a key of _CheckedPerCall._accepted whose values asap or alap
# place past a limit: the call is placed by the limits (_placed).
_PLACED = b"\x00placed"


def _placeable(options: Any) -> bool:
    """Whether a call that *options* place past a limit is placed by the
    limits, as compile() places such a program (compiler._limits_policy)."""
    from .compiler import _PLACED_BY_LIMITS

    machine = options.machine
    return (
        options.schedule in _PLACED_BY_LIMITS
        and not getattr(options, "keeps_schedule", False)
        and (
            machine.max_concurrent_drives is not None or machine.max_concurrent_readouts is not None
        )
    )


def _placed(view: ScheduledKernel) -> ScheduledKernel:
    """A copy of *view*, a call that asap or alap place past a limit of its
    control system, placed as rcp or alap_rcp places it: its module is
    scheduled with that policy when it is used."""
    from .compiler import _PLACED_BY_LIMITS

    policy = _PLACED_BY_LIMITS.get(view.options.schedule)
    if policy is None:
        # Placed already (a first bind checks its call twice).
        return view
    made = object.__new__(type(view))
    from ._named_values import _copied, copy_programs

    for name in _copied(type(view)):
        try:
            setattr(made, name, getattr(view, name))
        except AttributeError:
            pass
    copy_programs(view, made)
    made._text = None
    made._concrete_module = None
    made.options = dataclasses.replace(view.options, schedule=policy)
    return made


class _CheckedPlaced(_CheckedPerCall):
    """A ``_CheckedPerCall`` module with list or qudit parameters."""

    __slots__ = ("_role", "carriers")

    def __init__(self, lowered: ScheduledKernel) -> None:
        super().__init__(lowered)
        self._role = lowered._role
        self.carriers = ()

    def bind(
        self,
        values: Sequence[float],
        carriers: tuple[int, ...] = (),
        target: QuantumSystem | None = None,
    ) -> ScheduledKernel:
        if values.__class__ not in _VALUES_TYPES:
            _values_type(self, values)
        # This class's own, not an override: bind() takes every value, as
        # _Placed.bind() does (a call's view gets the numbers its calls name
        # from _bind_call of a program of definition calls).
        return _CheckedPlaced._bind_call(self, values, carriers, target)

    def _bind_call(
        self,
        values: Sequence[float],
        carriers: tuple[int, ...] = (),
        target: QuantumSystem | None = None,
    ) -> ScheduledKernel:
        """``bind`` for a call of the kernel, whose values are a list the
        call made: their type needs no check."""
        view = _place(self, values, carriers, target)
        if not carriers:
            return self._accept(view)
        return self._accept(
            view, _bits(tuple(map(float, carriers))) + view.quantum_system.fingerprint.encode()
        )


def _checked(lowered: ScheduledKernel) -> _CheckedPerCall:
    """*lowered*, a compile's program, as one whose calls' values are checked
    against its controllers' limits: a ``_KeptChecked`` when a call takes the
    module kept for its lengths (``_kept_lengths``)."""
    if lowered._role is not None:
        return _CheckedPlaced(lowered)
    if lowered.waits and lowered._module.keeps_lengths():
        from ._kept_lengths import kept_checked

        return kept_checked(lowered)
    return _CheckedPerCall(lowered)


def _schedule_args(
    options: CompileOptions, clocks: _clocks.ClockPlan | None
) -> tuple[str, int, int, int, int]:
    """The scheduler's arguments, with *clocks*' readout latency when its
    controllers count it in their own cycles."""
    args = options._scheduler_args
    if clocks is None or clocks.readout_latency_cycles is None:
        return args
    return (*args[:3], clocks.readout_latency_cycles, args[4])
