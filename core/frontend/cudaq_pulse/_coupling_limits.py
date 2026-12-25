# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The check of a controller's limits on a program that holds a coupling
line (decisions 343, 344).

The walks every other program is checked from refuse such a program (its
exports refuse it too). It is checked in two parts:

- everything but its coupling lines, by the check every program takes,
  given a view of the program (``_PlainView``) in which the pulses and waits
  on coupling lines are events of the kind ``"coupling"``: no limit of a
  drive or readout counts them;
- its coupling lines, here: each is held to its controller's timing and
  counting limits as a drive line is, with what its ``CouplingLine`` states
  for itself in place of the controller's (``sample_rate_ghz``,
  ``cycles_per_timestep``, ``min_idle_cycles``, ``min_pulse_cycles``,
  ``max_pulse_cycles``, ``waveform_memory_samples``), to ``max_volts`` and
  ``max_volts_per_ns`` through ``amplitude_per_volt``, and never to
  ``Controller.max_amplitude``, ``Controller.max_slew_per_ns`` or the limits
  of a tone. The pulses on coupling lines count toward ``max_pulses`` and a
  shared waveform memory with the controller's others.

Both parts read a long rolled loop whose rounds repeat from a walk that
lists its events once (``coupled_controller_events``, as ``_loops`` reads a
plain program's). The coupling lines' own check reads such a loop from a
few of its rounds (``_Summary``): its first, its second, which stands for
every round but the first and the last, its last, and rounds beside them;
their counts take every round. Where the second round does not stand for
the others, the check walks every execution, up to ``MAX_EXECUTIONS``.

A program without a coupling line never loads this module."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._errors import UnsupportedError, _hide
from ._loops import _at
from ._programs import _CheckedPerCall

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller
    from .compiler import ScheduledKernel

# What the walks of every other program say of one that holds a coupling
# line (bindings.cpp, refuseCouplingLines), word for word: the refusal the
# check of such a program takes for its own walk.
REFUSAL = (
    "this program holds a coupling line, which is not exported: not in "
    "cudaq-pulse.controller/1, cudaq-pulse.controller/2 or "
    "cudaq-pulse.emulation/1, whose formats do not change. A backend is "
    "to read such a program through the typed walk of the scheduled "
    "program, which is not available yet. It compiles for a control "
    "system, which checks its controller's limits, and pulse.simulate "
    "simulates it"
)

# The kind a pulse or wait on a coupling line has in the plain view.
_KIND = "coupling"

# A value this much past a limit is past it; less is rounding.
_ROUNDING = 1e-9

# The most executions of operations the check of a program that holds a
# coupling line walks one by one (about 2.5 KB and 22 us each), where the
# rounds of its loops cannot be read from a few of them: past it, the
# program is refused by name instead of filling memory.
MAX_EXECUTIONS = 2_000_000

# Whether the check reads a long rolled loop whose rounds repeat from a walk
# that lists its events once; else (the tests' oracle) every execution.
_SUMMARIZE = True


def refused(error: BaseException) -> bool:
    """Whether *error* is the walks' refusal of a program that holds a coupling line."""
    return isinstance(error, UnsupportedError) and str(error) == REFUSAL


def _quiet(run: Any, *args: Any) -> Any:
    """``run(*args)``, called while the walks' refusal is handled: what it
    raises is shown without that refusal, which is not the user's."""
    try:
        return run(*args)
    except BaseException as error:
        error.__suppress_context__ = True
        raise


# Where the check of a program that holds a coupling line walks every
# execution: the rest of its check (``_PlainView``), or its coupling lines'
# own (``_source``).
_OTHER_LINES = (
    "where the check of its other limits walks every execution (as for a controller that "
    "blocks on calls, or a slew check that cannot read a loop from a few of its rounds)"
)
_OWN_ROUNDS = (
    "where the check of its coupling lines cannot read a loop from a few of its rounds (as "
    "where the rounds overlap in time on a coupling line, or another pulse on the line plays "
    "while its later rounds run)"
)


def _bounded(module: Any, where: str = _OTHER_LINES) -> None:
    """Refuses by name a walk of every execution of *module* past
    ``MAX_EXECUTIONS``, counted before any is made; *where* says why the
    check walks it."""
    executions = module.coupled_executions()
    if executions is None or executions > MAX_EXECUTIONS:
        counted = "more than 2**63" if executions is None else f"{executions:,}"
        raise UnsupportedError(
            "a program that holds a coupling line is checked against its controller's limits "
            f"one pulse, readout, wait, sync and tone change at a time {where}, each loop round "
            f"and both arms of a measured if counted, at most {MAX_EXECUTIONS:,} of them yet, "
            f"and this one has {counted}; give its loops fewer rounds, or compile it with no "
            "control system to simulate it"
        )


def _relabeled(
    lines: list[dict[str, Any]], events: list[dict[str, Any]], owners: Mapping[int, int | None]
) -> set[int]:
    """Gives each pulse and wait on a coupling line of *events* the kind
    ``"coupling"`` and each coupling line of *lines* its controller; its
    coupling lines."""
    coupling = set()
    for line in lines:
        if line["role"] == "coupling":
            coupling.add(line["line"])
            line["controller"] = owners.get(line["line"])
    for event in events:
        if event.get("line") in coupling and event["kind"] in ("drive", "wait"):
            event["kind"] = _KIND
    return coupling


class _PlainView:
    """A program's module as the check of everything but its coupling lines
    reads it: its controller walks are the walks that know coupling lines
    (``coupled_controller_program``, ``coupled_controller_events``), with
    each pulse and wait on a coupling line an event of the kind
    ``"coupling"`` and each coupling line naming its controller
    (``"controller"``); the rest is the module's."""

    __slots__ = ("_module", "_owners")

    def __init__(self, module: Any, owners: Mapping[int, int | None]) -> None:
        self._module = module
        # By line index, the controller of each coupling line.
        self._owners = owners

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def specialize(self, *args: Any, **kwargs: Any) -> _PlainView:
        return _PlainView(self._module.specialize(*args, **kwargs), self._owners)

    def controller_program_split(
        self,
        parameters: Any,
        amplitudes: Any,
        segments: bool = False,
        rolled: bool = False,
        waveform: Any = None,
        own: Any = None,
        slots: list[int] | None = None,
        exportable: bool = True,
        split: list[int] | None = None,
        tied: Any = None,
    ) -> tuple[Any, ...]:
        # The walk of a program that holds a coupling line splits no loop.
        if split is not None:
            split.append(0)
        return self.controller_program(
            parameters, amplitudes, segments, rolled, waveform, own, slots, exportable
        )

    def controller_dependencies(self, tied: Any = None) -> Any:
        # As its walk, which splits no loop.
        return self._module.controller_dependencies(None)

    def controller_rolled_dependencies(
        self, segments: bool, promoted: Any, tied: Any = None
    ) -> Any:
        return self._module.controller_rolled_dependencies(segments, promoted, None)

    def rolled_promoted(self, segments: bool, tied: Any = None) -> Any:
        return self._module.rolled_promoted(segments, None)

    def controller_check(self, *args: Any, **kwargs: Any) -> tuple[list[str], list[str]]:
        # Sends the check to its walk, which reads this view's events.
        return ["a program that holds a coupling line is checked from its walk"], []

    def controller_program(
        self,
        parameters: Any,
        amplitudes: Any,
        segments: bool = False,
        rolled: bool = False,
        waveform: Any = None,
        own: Any = None,
        slots: list[int] | None = None,
        exportable: bool = True,
        ids: Any = None,
    ) -> tuple[Any, ...]:
        if rolled or waveform is not None or ids is not None:
            raise UnsupportedError(
                "the check of a program that holds a coupling line reads every execution of "
                "the program, not a rolled walk"
            )
        _bounded(self._module)
        walked = self._module.coupled_controller_program(parameters, amplitudes, own)
        lines, events = walked[0], walked[1]
        _relabeled(lines, events, self._owners)
        if slots is not None:
            slots.extend(-1 for _ in lines)
        if own is None:
            return lines, events, walked[2]
        off = [entry for entry in walked[3] if events[entry[0]]["kind"] != _KIND]
        return lines, events, walked[2], off

    def controller_events(
        self,
        parameters: Any,
        amplitudes: Any,
        slots: list[int] | None = None,
        repeats: Any = None,
        periods: Any = None,
        segments: Any = None,
        phases: list[Any] | None = None,
    ) -> tuple[Any, Any]:
        if not _SUMMARIZE:
            repeats = periods = None
        if repeats is None:
            _bounded(self._module)
        # With *phases*, for the slew check of drive lines, their phases too.
        lines, events = self._module.coupled_controller_events(
            parameters, amplitudes, slots, repeats, periods, phases
        )
        _relabeled(lines, events, self._owners)
        return lines, events

    def controller_events_on(
        self,
        parameters: Any,
        amplitudes: Any,
        num: int,
        den: int,
        grid: int,
        slots: list[int] | None = None,
        repeats: Any = None,
        periods: Any = None,
    ) -> tuple[Any, Any, Any, Any]:
        if not _SUMMARIZE:
            repeats = periods = None
        if repeats is None:
            _bounded(self._module)
        lines, events, off, ends = self._module.coupled_controller_events(
            parameters, amplitudes, slots, repeats, periods, None, (num, den, grid)
        )
        _relabeled(lines, events, self._owners)
        off = [entry for entry in off if events[entry[0]]["kind"] != _KIND]
        return lines, events, off, ends


def _plain_view(lowered: ScheduledKernel, owners: Mapping[int, int | None]) -> Any:
    """A copy of *lowered* whose module, and module of its values, are seen
    through ``_PlainView``: *lowered* itself is not changed, so the check is
    the same from any thread and leaves nothing behind."""
    concrete = lowered._concrete()
    copy = object.__new__(type(lowered))
    for cls in type(lowered).__mro__:
        for name in cls.__dict__.get("__slots__", ()):
            if name in ("__weakref__", "__dict__"):
                continue
            slot = cls.__dict__.get(name)
            try:
                value = slot.__get__(lowered, type(lowered))  # type: ignore[union-attr]
            except AttributeError:
                continue
            object.__setattr__(copy, name, value)
    own = getattr(lowered, "__dict__", None)
    if own:
        copy.__dict__.update(own)
    module = lowered._module
    object.__setattr__(copy, "_module", _PlainView(module, owners))
    object.__setattr__(
        copy, "_concrete_module", None if concrete is module else _PlainView(concrete, owners)
    )
    return copy


def _controllers(lowered: ScheduledKernel) -> tuple[Any, ...]:
    """The controllers ``lowered.lines`` numbers its lines' controllers among."""
    machine = lowered.options.machine
    system = machine._system
    if system is not None:
        return tuple(system.controllers)
    return () if machine.controller is None else (machine.controller,)


def _refuse_unsupported(lowered: ScheduledKernel, controllers: Sequence[Any] | None = None) -> None:
    """Refuses by name what the check of a program that holds a coupling
    line does not do yet: a qudit that a call binds, and a controller that
    plays the program and has update buses (*controllers*, else those that
    play its lines)."""
    if lowered._role is not None:
        raise UnsupportedError(
            "a program that holds a coupling line and binds qudits when it is called (a "
            "parameter annotated Qudit) does not compile for a control system yet; pass the "
            "qudits as static arguments"
        )
    buses(_playing(lowered) if controllers is None else controllers)


def _playing(lowered: ScheduledKernel) -> list[Any]:
    """The controllers that play a line of *lowered*."""
    controllers = _controllers(lowered)
    machine = lowered.options.machine
    system = machine._system
    if machine.controller is not None and len(controllers) <= 1:
        return [machine.controller]
    if system is not None and system._plays_everything:
        return list(controllers[:1])
    owners = {row.controller for row in lowered.lines if row.controller is not None}
    return [controllers[index] for index in sorted(owners) if index < len(controllers)]


# Why a program that holds a coupling line does not compile for a controller with update buses.
BUSES = (
    "a controller with update_buses does not compile a program that holds a coupling line "
    "yet: the check and the spacing of its update buses do not read coupling lines; compile "
    "it for a controller without update_buses, or with no control system to simulate it"
)


def buses(controllers: Sequence[Any]) -> None:
    """Refuses a program that holds a coupling line for controllers with
    update buses, which its check does not read yet."""
    for controller in controllers:
        if controller is not None and controller.update_buses:
            raise UnsupportedError(BUSES)


def checked(lowered: ScheduledKernel) -> ScheduledKernel:
    """``compiler._check_controller`` of a program that holds a coupling line."""
    return _quiet(_checked, lowered)  # type: ignore[no-any-return]


def _checked(lowered: ScheduledKernel) -> ScheduledKernel:
    from .compiler import _over_concurrency
    from .controller import _limit_error

    if lowered._role is not None:
        from ._calibration_definitions import DEFINING

        if DEFINING.get():
            # A definition's: each call binds its qudits, fetches their
            # lines, and the program that calls it is checked with them.
            return lowered
    _refuse_unsupported(lowered)
    machine = lowered.options.machine
    exact = False
    if lowered.scheduled and not lowered.waits:
        violations: Sequence[str] = []
        exact = True
        if machine.controller is not None or machine._system is not None:
            violations, exact = _found(lowered, machine.controller, machine._system)
        over, known = _over_concurrency(_plain_view(lowered, _owners(lowered)))
        if over:
            violations = _joined(violations, over)
        exact = exact and known
        if violations:
            raise _limit_error(lowered, violations)
    if exact:
        return lowered
    return _CoupledPerCall(lowered)


def _joined(first: Sequence[str], then: Sequence[str]) -> Sequence[str]:
    """The violations *first*, then *then* (``_loops.joined``)."""
    if not then:
        return first
    if type(first) is list and type(then) is list:
        return [*first, *then]
    from ._loops import joined

    return joined(first, then)


def check(lowered: ScheduledKernel, limits: Controller | None) -> Sequence[str]:
    """``controller.check`` of a program that holds a coupling line."""
    return _quiet(_check, lowered, limits)  # type: ignore[no-any-return]


def _check(lowered: ScheduledKernel, limits: Controller | None) -> Sequence[str]:
    from .compiler import _over_concurrency

    machine = lowered.options.machine
    limits = limits if limits is not None else machine.controller
    other = limits is not machine.controller
    _refuse_unsupported(lowered, (limits,) if other else None)
    over: Sequence[str] = []
    if not other:
        over = _over_concurrency(_plain_view(lowered, _owners(lowered)))[0]
    if limits is None:
        return over if type(over) is not list else list(over)
    seen = _plain_view(lowered, _owners(lowered))
    shared: Sequence[str] = []
    if any(len(line) > 2 for line in limits._all_lines):
        from ._shared_lines import against

        shared = against(seen, limits)
    # The shared lines' violations first, before the plain and the coupling
    # lines', as compiling for *limits* lists them.
    if not other:
        found = _found(lowered, limits, machine._system, shared=shared)[0]
    else:
        found = _found(lowered, limits, None, (limits,), shared=shared)[0]
    if other and limits._analog:
        # The limits of the other controller's drive lines' analog output,
        # as the check of a program without a coupling line adds them.
        from ._line_limits import violations as analog

        found = _joined(found, analog(seen, limits)[0])
    return _joined(found, over)


def _owners(lowered: ScheduledKernel) -> dict[int, int | None]:
    return {row.index: row.controller for row in lowered.lines if row.role == "coupling"}


def _found(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: Any,
    controllers: tuple[Any, ...] | None = None,
    shared: Sequence[str] = (),
) -> tuple[Sequence[str], bool]:
    """The limits *lowered* exceeds whatever its float values, and whether
    that is exact (``controller._counted_check``): of *limits* (one
    controller) or of the controllers of *system*; *shared*, a shared
    line's violations, come first, before the plain lines' and the
    coupling lines', as compiling lists them."""
    from .controller import _counted_check

    owners = _owners(lowered)
    if controllers is not None:
        # Checked for a controller it was not compiled for: its lines.
        owners = dict.fromkeys(owners, 0)
    found, exact = _counted_check(_plain_view(lowered, owners), limits, system)
    found = _joined(shared, found) if shared else found
    unresolved: list[str] = []
    found = _coupling_violations(lowered, found, unresolved, controllers)
    return found, exact and not unresolved


class _CoupledPerCall(_CheckedPerCall):
    """A program that holds a coupling line whose controller limits some
    float values exceed and others do not: each call's values are checked
    when they are bound, as ``_CheckedPerCall``'s are."""

    __slots__ = ()

    _own_check = True

    def _violations(self, view: ScheduledKernel, check: Any = None) -> Sequence[str]:
        return _quiet(_call_violations, view)  # type: ignore[no-any-return]


class _LoadedCoupled(_CoupledPerCall):
    """A loaded function (``_named_values._LoadedChecked``) that holds a
    coupling line: each call's values are checked as ``_CoupledPerCall``'s
    are."""

    __slots__ = ("_fixed", "_reload")
    _fixed: dict[str, int | float]
    _reload: Any

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        from ._named_values import _viewed
        from .compiler import ScheduledKernel

        return self._accept(_viewed(ScheduledKernel.bind(self, values)))


def _call_violations(view: ScheduledKernel) -> Sequence[str]:
    """The limits one call's values exceed (``controller._call_violations``)."""
    from .compiler import _over_concurrency
    from .controller import _system_call_violations

    _refuse_unsupported(view)
    seen = _plain_view(view, _owners(view))
    found = _system_call_violations(seen)
    over = _over_concurrency(seen)[0]
    found = _coupling_violations(view, found, None, None)
    return _joined(found, over)


# ── The coupling lines' own check ───────────────────────────────────────────


class _NotSummarizedError(Exception):
    """The few rounds the check reads of a loop do not stand for every
    round of it: the check walks every execution instead."""


def _what(qudits: Sequence[int]) -> str:
    from ._coupling_lines import _and

    many = len(qudits) > 1
    return f"coupling of qudit{'s' if many else ''} {_and(qudits)}"


def _line_period(rep: Any, line: Any) -> int:
    """The cycles a copy of loop *rep* moves the events of *line* by."""
    return rep.period if rep.lines is None else rep.lines.get(line, 0)  # type: ignore[no-any-return]


class _Said:
    """A violation whose times move with the copies of loops: ``make`` of
    its times, each (cycles, key) moved as ``_loops._at`` moves it."""

    __slots__ = ("make", "times")

    def __init__(self, make: Callable[..., str], times: tuple[tuple[int, int], ...]) -> None:
        self.make, self.times = make, times

    def render(self, shift: Any) -> str:
        return self.make(*[_at(t, shift) for t in self.times])


class _Keys:
    """The keys of the times of violations (``_loops._Copies`` by key): a
    time moves with the copies of the loops its event is in, by its line's
    period, in program cycles or in a controller's own (a of them every b
    program cycles); key 0 moves with none."""

    __slots__ = ("ids", "of")

    def __init__(self) -> None:
        self.ids: dict[tuple[Any, ...], int] = {}
        self.of: list[tuple[Any, ...]] = [()]

    def __call__(self, row: Mapping[str, Any], a: int = 1, b: int = 1) -> int:
        reps = row.get("_reps")
        if not reps:
            return 0
        key = (a, b, row["line"], reps)
        found = self.ids.get(key)
        if found is None:
            found = self.ids[key] = len(self.of)
            self.of.append(key)
        return found

    def say(self, make: Callable[..., str], *times: tuple[int, int]) -> Any:
        """The violation *make* states of *times*: its text where none moves."""
        if not any(key for _, key in times):
            return make(*[value for value, _ in times])
        return _Said(make, times)

    def steps(self, rep: Any) -> dict[int, int]:
        """By key, the cycles a copy of loop *rep* moves its times by."""
        out: dict[int, int] = {}
        for key in range(1, len(self.of)):
            a, b, line, reps = self.of[key]
            if rep not in reps:
                continue
            cycles = _line_period(rep, line) * a
            if cycles % b:
                raise _NotSummarizedError
            if cycles:
                out[key] = cycles // b
        return out


# A loop of at most this many copies is read from every one.
_ALL_ROUNDS = 8


def _rounds(copies: int) -> list[tuple[int, str]]:
    """The copies of a loop a summarized check reads, with their role: the
    first; the second, which stands for every one but the first and the
    last; the third and the last but one, which must be the second moved
    (``_assembled``); the last; and the fourth and the last but two, beside
    them, whose violations are not read."""
    if copies <= _ALL_ROUNDS:
        return [(j, "all") for j in range(copies)]
    n = copies
    return [
        (0, "first"),
        (1, "mid"),
        (2, "check"),
        (3, "aux"),
        (n - 3, "aux"),
        (n - 2, "check"),
        (n - 1, "last"),
    ]


class _Every:
    """The events of every execution of a program, as the coupling lines'
    check reads them: each counted once, its violations listed."""

    def __init__(self, lines: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
        self.lines = lines
        # The events the check reports at, and those their conditions name.
        self.rows = self.pool = events
        self.counted = [(e, 1) for e in events]
        self.keys = _Keys()

    def on_grid(self, line: int, grid: int) -> None:
        return None

    def pulses(
        self, chosen: list[Mapping[str, Any]], clock: Any, most: int, runs_loops: bool
    ) -> list[str]:
        """The violation of ``max_pulses`` (*most*) by the drives and readouts *chosen*."""
        from .controller import _event_count

        if len(chosen) <= most:
            return []
        return _event_count([_in_own(e, clock) for e in chosen], most, runs_loops)

    def assembled(self, block: list[tuple[Any, Any]]) -> list[Any]:
        return [text for _, text in block]


class _Summary:
    """The events of a summarizing walk (``coupled_controller_events``), as
    the coupling lines' check reads them: each counted as often as it plays
    (``counted``), and the pulses and waits on coupling lines (``rows``) at
    the copies of each loop ``_rounds`` names, their times moved, the
    branches of each copy apart and the readouts their conditions name in
    ``pool``. ``_NotSummarizedError`` where the rounds read do not stand for
    every round: the rounds of a loop overlap in time on a coupling line,
    or other pulses on it play while a loop does."""

    def __init__(
        self,
        lines: list[dict[str, Any]],
        events: list[dict[str, Any]],
        repeats: Sequence[Sequence[int]],
        periods: Sequence[Sequence[int]],
    ) -> None:
        from ._loops import _keep, _tree

        self.lines = lines
        self.events = events
        self.tree, self.chains = _tree(events, repeats, periods)
        # Of each loop, the first branch of its first copy and how many
        # more each copy numbers.
        self.firsts = {(r[0], r[1]): (r[5], r[6]) for r in repeats}
        self.keys = _Keys()
        self.pool: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self._made: dict[tuple[int, tuple[Any, ...]], int] = {}
        # The coupling lines of each loop that plays on some.
        self._plays: dict[Any, set[int]] = {}
        self._own: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self.counted: list[tuple[dict[str, Any], int]] = []
        for i, event in enumerate(events):
            times = 1
            for rep in self.chains[i]:
                times *= rep.copies
            self.counted.append((event, times))
        coupling = {line["line"] for line in lines if line["role"] == "coupling"}
        timed = _keep(
            self.tree,
            lambda i: events[i].get("line") in coupling and events[i]["kind"] in ("drive", "wait"),
        )
        for number in coupling:
            self._windows(
                _keep(
                    timed,
                    lambda i: (
                        events[i]["line"] == number  # noqa: B023
                        and events[i]["kind"] == "drive"
                        and events[i]["end_cycles"] is not None
                    ),
                ),
                number,
            )
        self._visit(timed, (), ())

    def _windows(self, nodes: list[Any], line: int) -> list[tuple[int, int, bool]]:
        """The first start and last end on *line* of each of *nodes*, every
        copy of a loop; ``_NotSummarizedError`` where a loop's copies overlap in
        time or another pulse plays while it does."""
        spans: list[tuple[int, int, bool]] = []
        for node in nodes:
            if type(node) is int:
                event = self.events[node]
                spans.append((event["start_cycles"], event["end_cycles"], False))
                continue
            inner = self._windows(node.body, line)
            lo = min(span[0] for span in inner)
            hi = max(span[1] for span in inner)
            period = _line_period(node.orig, line)
            if hi - lo > period:
                raise _NotSummarizedError
            spans.append((lo, hi + (node.copies - 1) * period, True))
        for k, (lo, hi, loop) in enumerate(spans):
            if loop:
                for m, (other_lo, other_hi, _) in enumerate(spans):
                    if m != k and other_lo < hi and lo < other_hi:
                        raise _NotSummarizedError
        return spans

    def _visit(self, nodes: list[Any], path: tuple[Any, ...], ctx: tuple[Any, ...]) -> None:
        for node in nodes:
            if type(node) is int:
                event = self.events[node]
                if path and event["start_cycles"] is None:
                    raise _NotSummarizedError
                row = self.pool[self.row_at(node, path)]
                row["index"] = len(self.rows)
                row["_at"] = ctx
                self.rows.append(row)
                for rep, _ in path:
                    self._plays.setdefault(rep, set()).add(event["line"])
                continue
            rep = node.orig
            if rep.begin < rep.end - rep.begin:
                raise _NotSummarizedError
            for j, role in _rounds(rep.copies):
                self._visit(node.body, (*path, (rep, j)), (*ctx, (rep, j, role)))

    def row_at(self, index: int, path: tuple[Any, ...]) -> int:
        """The place in ``pool`` of event *index* in the copies *path*, (loop,
        copy) of each loop it is in, outermost first."""
        made = self._made.get((index, path))
        if made is not None:
            return made
        event = self.events[index]
        row = dict(event)
        if path:
            line = event.get("line")
            shift = sum(j * _line_period(rep, line) for rep, j in path)
            if shift:
                for field in ("start_cycles", "end_cycles"):
                    if row.get(field) is not None:
                        row[field] += shift
            row["_reps"] = frozenset(rep for rep, _ in path)
        if event["conditions"]:
            conditions = []
            for condition in event["conditions"]:
                condition = dict(condition)
                branch = condition["branch"]
                for rep, j in path:
                    first, stride = self.firsts[(rep.begin, rep.end)]
                    if condition["branch"] >= first:
                        branch += j * stride
                condition["branch"] = branch
                condition["readouts"] = [self._resolved(r, path) for r in condition["readouts"]]
                conditions.append(condition)
            row["conditions"] = conditions
        row["index"] = -1
        self.pool.append(row)
        made = self._made[(index, path)] = len(self.pool) - 1
        return made

    def _resolved(self, ref: int, path: tuple[Any, ...]) -> int:
        """The place in ``pool`` of the readout *ref* an event in copies
        *path* names: in its copy of each loop they share, and in the last
        copy of a loop the event comes after. A readout of the round before
        a later copy is not read here (no walk names one today: a readout
        carried to the next round names none), so the check then walks
        every execution."""
        for k in range(len(path) - 1, -1, -1):
            rep, j = path[k]
            size = rep.end - rep.begin
            if rep.begin - size <= ref < rep.begin:
                if j:
                    raise _NotSummarizedError
                break
            if rep.begin <= ref < rep.end:
                break
        copies = dict(path)
        return self.row_at(ref, tuple((x, copies.get(x, x.copies - 1)) for x in self.chains[ref]))

    def on_grid(self, line: int, grid: int) -> None:
        """``_NotSummarizedError`` where a loop moves *line* by other than whole timesteps."""
        for rep, plays in self._plays.items():
            if line in plays and _line_period(rep, line) % grid:
                raise _NotSummarizedError

    def pulses(
        self, chosen: list[Mapping[str, Any]], clock: Any, most: int, runs_loops: bool
    ) -> list[str]:
        """``_Every.pulses``, each copy of a loop counted (``_loops.parts``)."""
        from ._loops import _count, _keep, _rolled_loops

        ids = {e["index"] for e in chosen}
        timed = _keep(self.tree, ids.__contains__)
        total = _count(timed)
        if total <= most:
            return []
        own = self._own.get(_ratio(clock))
        if own is None:
            own = self._own[_ratio(clock)] = [_in_own(e, clock) for e in self.events]
        if runs_loops:
            held = sum(1 for i in timed if type(i) is int and not any(own[i]["iteration"]))
            if held <= most:
                return []
            return [
                f"{held} drives and readouts, a rolled loop's body counted once; the "
                f"controller holds at most {most}"
            ]
        text = f"{total} drives and readouts; the controller plays at most {most}"
        loops = _rolled_loops(timed, own)
        if loops:
            grown = "; ".join(
                f"the loop of {trips} iterations from cycle {start} plays {extra} more"
                for trips, start, extra in loops
            )
            text += f". It does not support 'loop', so rolled loops are unrolled for it: {grown}"
        return [text]

    def assembled(self, block: list[tuple[Any, Any]]) -> list[Any]:
        return _assembled(block, 0, self.keys)


def _assembled(items: list[tuple[Any, Any]], depth: int, keys: _Keys) -> list[Any]:
    """The violations *items* (the copies of loops their event is in, and
    the violation), in order, as ``_loops.Violations`` parts: those of a
    loop's second copy stand for every copy but its first and last, where
    its third and its last but one are the second moved; else
    ``_NotSummarizedError``."""
    from ._loops import _Copies, _Shift

    parts: list[Any] = []
    seen: set[int] = set()
    k = 0
    while k < len(items):
        ctx, text = items[k]
        if len(ctx) <= depth:
            parts.append(text)
            k += 1
            continue
        rep = ctx[depth][0]
        if id(rep) in seen:
            raise _NotSummarizedError
        seen.add(id(rep))
        rounds: dict[int, list[tuple[Any, Any]]] = {}
        end, last = k, -1
        while end < len(items) and len(items[end][0]) > depth and items[end][0][depth][0] is rep:
            j = items[end][0][depth][1]
            if j < last:
                raise _NotSummarizedError
            last = j
            rounds.setdefault(j, []).append(items[end])
            end += 1
        n = rep.copies
        if n <= _ALL_ROUNDS:
            for j in sorted(rounds):
                parts.extend(_assembled(rounds[j], depth + 1, keys))
        else:
            made = {
                j: _assembled(rounds.get(j, []), depth + 1, keys) for j in (0, 1, 2, n - 2, n - 1)
            }
            steps = keys.steps(rep)
            mid = made[1]
            for j in (2, n - 2):
                moved = _Shift(0, {key: (j - 1) * step for key, step in steps.items()})
                if _signature(mid, moved) != _signature(made[j], 0):
                    raise _NotSummarizedError
            parts.extend(made[0])
            if mid:
                parts.append(_Copies(mid, 0, n - 2, steps))
            parts.extend(made[n - 1])
        k = end
    return parts


def _signature(parts: list[Any], shift: Any) -> list[Any]:
    """*parts* at *shift*, each loop's copies by their first."""
    from ._loops import _Copies, _render

    out: list[Any] = []
    for part in parts:
        if type(part) is _Copies:
            period = part.period
            steps = tuple(sorted(period.items())) if isinstance(period, dict) else period
            out.append((part.first, part.count, steps, _signature(part.parts, shift)))
        else:
            out.append(_render(part, shift))
    return out


def _source(lowered: ScheduledKernel, module: Any, summarize: bool) -> Any:
    """The events the coupling lines' check reads: of a summarizing walk
    where *summarize*, else of every execution."""
    from .controller import _AMPLITUDES, _PARAMETERS

    if summarize:
        repeats: list[Any] = []
        periods: list[Any] = []
        with lowered._lock:
            lines, events = module.coupled_controller_events(
                _PARAMETERS, _AMPLITUDES, None, repeats, periods
            )
        if not repeats:
            return _Every(lines, events)
        return _Summary(lines, events, repeats, periods)
    with lowered._lock:
        _bounded(module, _OWN_ROUNDS)
        lines, events, _ = module.coupled_controller_program(_PARAMETERS, _AMPLITUDES)
    return _Every(lines, events)


def _coupling_violations(
    lowered: ScheduledKernel,
    found: Sequence[str],
    unresolved: list[str] | None,
    controllers: tuple[Any, ...] | None,
) -> Sequence[str]:
    """*found*, the violations of everything but the coupling lines, with
    those of the coupling lines: each line's own (below), and the counts a
    controller keeps of all its lines (``max_pulses``, a shared waveform
    memory), which replace the ones *found* has. With *unresolved*, what
    depends on a call's values is noted there."""
    machine = lowered.options.machine
    program_ghz = float(lowered.quantum_system.clock_ghz)
    if controllers is None:
        # The controllers it was compiled for, on its clocks.
        controllers = _controllers(lowered)
        if machine.controller is not None and len(controllers) == 1:
            controllers = (machine.controller,)
        clocks = (lowered._generic or lowered).clocks
    else:
        from . import _clocks

        clocks = _clocks.plan(controllers[0], program_ghz, machine.reference_clock_ghz)
    if not controllers:
        return found
    module = lowered._concrete()
    try:
        source = _source(lowered, module, _SUMMARIZE)
        return _violations_of(lowered, source, found, unresolved, controllers, clocks)
    except _NotSummarizedError:
        pass
    source = _source(lowered, module, False)
    return _violations_of(lowered, source, found, unresolved, controllers, clocks)


def _violations_of(
    lowered: ScheduledKernel,
    source: Any,
    found: Sequence[str],
    unresolved: list[str] | None,
    controllers: tuple[Any, ...],
    clocks: Any,
) -> Sequence[str]:
    """``_coupling_violations`` of the events of *source* (``_Every``, ``_Summary``)."""
    from ._coupling_lines import CouplingLine
    from ._loops import labeled
    from ._system import _label

    machine = lowered.options.machine
    program_ghz = float(lowered.quantum_system.clock_ghz)
    lines = source.lines
    table = lowered.lines
    several = len(controllers) > 1
    system = machine._system

    def owner_of(index: int) -> int | None:
        row = table[index]
        if row.role == "coupling":
            if len(controllers) == 1:
                return 0
            return row.controller
        if not several:
            return 0
        if system is None:
            return 0
        if system._plays_everything:
            return 0
        return system._line_owners.get((row.role, row.qudits[0]))

    def clock_of(index: int) -> Any:
        if clocks is None:
            return None
        if clocks.owners is None:
            return clocks.controllers[0]
        return clocks.controllers[index]

    def prefix(index: int) -> str:
        return f"{_label(index, controllers[index])}: " if several else ""

    by_line: dict[int, list[dict[str, Any]]] = {}
    for event in source.rows:
        if event["kind"] in ("drive", "readout", "wait") and event.get("line") is not None:
            by_line.setdefault(event["line"], []).append(event)
    counted_on: dict[int, list[tuple[dict[str, Any], int]]] = {}
    for event, times in source.counted:
        if event["kind"] == "drive" and event.get("end_cycles") is not None:
            counted_on.setdefault(event["line"], []).append((event, times))

    out: list[Any] = []
    for line in lines:
        index = line["line"]
        if line["role"] != "coupling":
            continue
        row = table[index]
        owner = owner_of(index)
        if owner is None:
            continue
        controller = controllers[owner]
        declared: CouplingLine | None = next(
            (c for c in controller.coupling_lines if c.qudits == row.qudits), None
        )
        name = f"line {index} ({_what(row.qudits)})"
        if declared is None:
            out.append(
                prefix(owner) + f"{name} is not a coupling line of this controller; give it "
                f"CouplingLine({row.qudits[0] if len(row.qudits) == 1 else row.qudits!r})"
            )
            continue
        blocks = _line_violations(
            name,
            declared,
            controller,
            clock_of(owner),
            program_ghz,
            by_line.get(index, []),
            counted_on.get(index, []),
            source,
            unresolved,
            index,
        )
        mine: list[Any] = []
        for block in blocks:
            mine.extend(source.assembled(block))
        out.extend(labeled(mine, prefix(owner)) if several else mine)

    if any(c is not None and c.supports is not None for c in controllers):
        block = _capabilities(lowered, lines, source, table, controllers, owner_of, found)
        out.extend(source.assembled(block))

    # The counts a controller keeps of all its lines.
    for owner, controller in enumerate(controllers):
        clock = clock_of(owner)
        mine_counted = [
            (e, times)
            for e, times in source.counted
            if e["kind"] in ("drive", "readout", "probe")
            and e.get("end_cycles") is not None
            and owner_of(e["line"]) == owner
        ]
        coupled = {id(e) for e, _ in mine_counted if table[e["line"]].role == "coupling"}
        if not coupled:
            continue
        if controller.max_pulses is not None:
            runs = controller._runs_loops
            most = controller.max_pulses
            plain = [e for e, _ in mine_counted if id(e) not in coupled]
            was = source.pulses(plain, clock, most, runs)
            now = source.pulses([e for e, _ in mine_counted], clock, most, runs)
            found = _replaced(found, [prefix(owner) + t for t in was])
            out.extend(prefix(owner) + t for t in now)
        if (
            controller.waveform_memory_samples is not None
            and str(controller.waveform_memory) == "shared"
        ):
            shared = [
                (_in_own(e, clock), e, times)
                for e, times in mine_counted
                if id(e) not in coupled or _memory_of(table, e, controller) is None
            ]
            text = _shared_memory(shared, controller, clock, program_ghz, unresolved, table)
            plain_text = _shared_memory(
                [entry for entry in shared if id(entry[1]) not in coupled],
                controller,
                clock,
                program_ghz,
                None,
                table,
            )
            if plain_text is not None:
                found = _replaced(found, [prefix(owner) + plain_text])
            if text is not None:
                out.append(prefix(owner) + text)
    return _finished(found, out)


def _finished(found: Sequence[str], parts: list[Any]) -> Sequence[str]:
    """The violations *found*, then those of *parts* (``_loops.Violations``
    parts): a list, or past ``_loops.LAZY_AFTER`` built when read."""
    from ._loops import LAZY_AFTER, Violations, _each, _length

    if type(found) is list and all(type(p) is str for p in parts):
        return [*found, *parts]
    whole = [*(found._parts if isinstance(found, Violations) else found), *parts]
    if _length(whole) <= LAZY_AFTER:
        return list(_each(whole, 0))
    return Violations(whole)


def _capabilities(
    lowered: ScheduledKernel,
    lines: Sequence[Mapping[str, Any]],
    source: Any,
    table: Any,
    controllers: Sequence[Any],
    owner_of: Any,
    before: Sequence[str],
) -> list[tuple[Any, Any]]:
    """What the pulses and waits on coupling lines need of their controller
    that it does not support (``Controller.supports``): ``"play"`` or
    ``"wait"``, ``"branch"`` in a measured branch, and ``"forward_outcome"``
    of the controller that reads a measurement it depends on; as the check
    of a drive line words it, and each once: none of *before*, what the rest
    of the check found."""
    from ._system import _DESCRIBE, _NEEDS, _label

    machine = lowered.options.machine
    system = machine._system
    bare = system is not None and getattr(system._machine, "_bare", False)
    several = len(controllers) > 1
    coupling = {line["line"] for line in lines if line["role"] == "coupling"}
    keys = source.keys
    pool = source.pool
    found: list[tuple[Any, Any]] = []
    said: set[str] = set()
    # What the rest of the check found, read where a need is about to be
    # said: of a readout, the rest of the check says it too. Past a list,
    # not read from a summary.
    earlier: set[str] | None = None

    def need(
        index: int | None, capability: str, event: Mapping[str, Any], at: Mapping[str, Any]
    ) -> None:
        nonlocal earlier
        if index is None:
            return
        controller = controllers[index]
        if controller.supports is None or capability in controller.supports:
            return
        name = _label(index, controller) if several else f"controllers[{index}]"
        line = event["line"]
        if line in coupling:
            where = f"the {event['kind']} on line {line} ({_what(table[line].qudits)})"
        else:
            where = f"the {event['kind']} on line {line} (qudit {event['qudit']})"
        if bare:
            tail = (
                f", which the one Controller compile() was given does not support; write "
                f"that part of the program without {capability!r}, or {_DESCRIBE}"
            )
        else:
            tail = (
                ", which the controller does not support; run that part of the "
                f"program on a controller that supports it, or write it without {capability!r}"
            )
        start = event["start_cycles"]
        if start is None:
            text = keys.say(lambda: f"{name}: {where} needs {capability!r}{tail}")
        else:
            text = keys.say(
                lambda s: f"{name}: {where} at cycle {s} needs {capability!r}{tail}",
                (start, keys(event)),
            )
        seen = text if type(text) is str else text.render(0)
        if capability == "forward_outcome":
            if earlier is None:
                if type(before) is not list and isinstance(source, _Summary):
                    raise _NotSummarizedError
                earlier = set(before)
            if seen in earlier:
                return
        if seen not in said:
            said.add(seen)
            found.append((at.get("_at", ()), text))

    for event in source.rows:
        if event.get("line") not in coupling or event["kind"] not in _NEEDS:
            continue
        index = owner_of(event["line"])
        need(index, _NEEDS[event["kind"]], event, event)
        if event["conditions"]:
            need(index, "branch", event, event)
        for condition in event["conditions"]:
            for ref in condition["readouts"]:
                readout = pool[ref]
                source_index = owner_of(readout["line"])
                if source_index is not None and index is not None and source_index != index:
                    need(source_index, "forward_outcome", readout, event)
    return found


def _replaced(found: Sequence[str], old: list[str]) -> Sequence[str]:
    """*found* without the texts *old*, which are whole texts of their own
    (not of a loop's copies)."""
    if not old:
        return found
    gone = set(old)
    if type(found) is list:
        return [text for text in found if text not in gone]
    from ._loops import Violations

    assert isinstance(found, Violations)
    return Violations([p for p in found._parts if not (type(p) is str and p in gone)])


def _memory_of(rows: Any, event: Mapping[str, Any], controller: Any) -> int | None:
    """The waveform memory of its own of the coupling line *event* plays on."""
    qudits = rows[event["line"]].qudits
    for line in controller.coupling_lines:
        if line.qudits == qudits:
            return line.waveform_memory_samples  # type: ignore[no-any-return]
    return None


def _ratio(clock: Any) -> tuple[int, int]:
    """Own cycles per program cycle, as (a, b)."""
    if clock is None:
        return 1, 1
    return clock.ratio.numerator, clock.ratio.denominator


def _in_own(event: Mapping[str, Any], clock: Any) -> dict[str, Any]:
    """A copy of *event* with its times in the cycles of *clock*'s controller."""
    a, b = _ratio(clock)
    copy = dict(event)
    if a != b:
        for key in ("start_cycles", "duration_cycles", "end_cycles"):
            value = copy.get(key)
            if value is not None:
                copy[key] = -((-value * a) // b)
    return copy


def _samples_per_own(rate: float | None, controller: Any, program_ghz: float) -> tuple[int, int]:
    """Samples per cycle of *controller*'s clock at *rate* (else one per cycle)."""
    if rate is None:
        return 1, 1
    from . import _clocks

    return _clocks.made_for(rate, controller.clock_ghz or program_ghz)


def _shared_memory(
    entries: list[tuple[dict[str, Any], Mapping[str, Any], int]],
    controller: Any,
    clock: Any,
    program_ghz: float,
    unresolved: list[str] | None,
    rows: Any,
) -> str | None:
    """The violation of *controller*'s shared waveform memory by the played
    events of *entries* (each in its controller's cycles, as walked, and how
    often it plays)."""
    from .controller import shape_key

    stored: dict[Any, int] = {}
    unknown = 0
    each = 0
    for own, event, times in entries:
        rate = controller.sample_rate_ghz
        if rows[event["line"]].role == "coupling":
            for line in controller.coupling_lines:
                if line.qudits == rows[event["line"]].qudits and line.sample_rate_ghz is not None:
                    rate = line.sample_rate_ghz
        num, den = _samples_per_own(rate, controller, program_ghz)
        samples = -(-own["duration_cycles"] * num // den)
        key = shape_key(event.get("waveform"))
        if key is not None:
            stored[(key, own["duration_cycles"])] = samples
        elif unresolved is not None:
            unknown += times * samples
        else:
            each += times * samples
    used = sum(stored.values()) + each
    most = controller.waveform_memory_samples
    if used > most:
        return (
            f"its waveforms take {used} samples; the controller's shared waveform memory "
            f"holds {most}"
        )
    if unresolved is not None and used + unknown > most:
        unresolved.append("waveform memory")
    return None


def _line_violations(
    name: str,
    line: Any,
    controller: Any,
    clock: Any,
    program_ghz: float,
    items: list[dict[str, Any]],
    counted: list[tuple[dict[str, Any], int]],
    source: Any,
    unresolved: list[str] | None,
    number: int,
) -> list[list[tuple[Any, Any]]]:
    """What the events *items* of coupling line *line* (as walked, in
    program cycles) exceed of its limits and its *controller*'s: blocks of
    (the copies of loops the event is in, violation), in order. Its
    waveform memory is counted from *counted*, its played events and how
    often each plays."""
    from .controller import _pairs, _peak_amplitude, _unset, shape_key
    from .kernel._coupling import line_grid, own_grid

    keys = source.keys
    pool = source.pool
    a, b = _ratio(clock)
    blocks: list[list[tuple[Any, Any]]] = []
    shown = line._shown(line.qudits)

    def at(row: Mapping[str, Any]) -> Any:
        return row.get("_at", ())

    def own_time(row: Mapping[str, Any], value: int) -> tuple[int, int]:
        return value, keys(row, a, b)

    def source_of(own: Any, field: str) -> str:
        return f"{shown}.{field}" if own is not None else f"Controller.{field}"

    # Its timestep, in program cycles.
    grid = (
        line_grid(line, controller, clock, program_ghz)
        if own_grid(line)
        else (1 if clock is None else clock.grid)
    )
    if grid > 1:
        from . import _clocks

        source.on_grid(number, grid)
        block: list[tuple[Any, Any]] = []
        for e in items:
            start, duration = e["start_cycles"], e["duration_cycles"]
            if start is None or duration is None:
                continue
            if start % grid or duration % grid:
                kind = e["kind"]
                block.append(
                    (
                        at(e),
                        keys.say(
                            lambda s, k=kind, d=duration: _clocks.off_timestep(
                                name[5:], grid, k, s, d
                            ),
                            (start, keys(e)),
                        ),
                    )
                )
        blocks.append(block)
    played = [e for e in items if e["kind"] == "drive" and e.get("end_cycles") is not None]
    own = [_in_own(e, clock) for e in played]
    # The spacing of its instructions.
    issue = controller.instruction_cycles
    idle = line.min_idle_cycles
    gap = issue + (controller.min_idle_cycles if idle is None else idle)
    stated = f" ({shown}.min_idle_cycles)" if idle is not None else ""
    block = []
    for previous, event in _pairs(own):
        distance = event["start_cycles"] - previous["start_cycles"]
        if distance != issue and distance < gap:
            kind, before = event["kind"], previous["kind"]
            block.append(
                (
                    at(event),
                    keys.say(
                        lambda s, p, k=kind, q=before, d=distance: (
                            f"{name}: {k} at {s} starts {d} cycles after the {q} at {p}; "
                            f"the controller needs exactly {issue} or at least {gap}" + stated
                        ),
                        own_time(event, event["start_cycles"]),
                        own_time(previous, previous["start_cycles"]),
                    ),
                )
            )
    blocks.append(block)
    # Its pulses' lengths.
    least_own, most_own = line.min_pulse_cycles, line.max_pulse_cycles
    least = controller.min_pulse_cycles if least_own is None else least_own
    most = controller.max_pulse_cycles if most_own is None else most_own
    block = []
    for e in own:
        duration = e["end_cycles"] - e["start_cycles"]
        if duration < least:
            who = "line" if least_own is not None else "controller"
            bound = f"none shorter than {least} ({source_of(least_own, 'min_pulse_cycles')})"
        elif most is not None and duration > most:
            who = "line" if most_own is not None else "controller"
            bound = f"none longer than {most} ({source_of(most_own, 'max_pulse_cycles')})"
        else:
            continue
        block.append(
            (
                at(e),
                keys.say(
                    lambda s, d=duration, w=who, t=bound: (
                        f"{name}: the drive at {s} lasts {d} cycles; the {w} plays {t}"
                    ),
                    own_time(e, e["start_cycles"]),
                ),
            )
        )
    blocks.append(block)
    # Its waveform memory: its own, else the controller's memory of a line.
    memory = line.waveform_memory_samples
    if memory is None and str(controller.waveform_memory) != "shared":
        memory = controller.waveform_memory_samples
    if memory is not None:
        rate = line.sample_rate_ghz
        if rate is None:
            rate = controller.sample_rate_ghz
        num, den = _samples_per_own(rate, controller, program_ghz)
        shapes: dict[Any, int] = {}
        unknown = 0
        each = 0
        for walked, times in counted:
            duration = _in_own(walked, clock)["duration_cycles"]
            key = shape_key(walked.get("waveform"))
            samples = -(-duration * num // den)
            if key is not None:
                shapes[(key, duration)] = samples
            elif unresolved is not None:
                unknown += times * samples
            else:
                each += times * samples
        used = sum(shapes.values()) + each
        whose = "line's" if line.waveform_memory_samples is not None else "controller's"
        if used > memory:
            blocks.append(
                [
                    (
                        (),
                        f"{name}: its waveforms take {used} samples; the {whose} waveform memory "
                        f"holds {memory}",
                    )
                ]
            )
        elif unresolved is not None and used + unknown > memory:
            unresolved.append(f"{name}: waveform memory")
    # The feedback latency of a pulse that depends on a readout.
    latency = controller.feedback_latency_cycles
    if latency:
        block = []
        for e, walked in zip(own, played, strict=True):
            for condition in walked["conditions"]:
                for ref in condition["readouts"]:
                    readout = _in_own(pool[ref], clock)
                    if readout["end_cycles"] is None:
                        continue
                    ready = readout["end_cycles"] + latency
                    if e["start_cycles"] < ready:
                        block.append(
                            (
                                at(e),
                                keys.say(
                                    lambda s, end, r: (
                                        f"{name}: the drive at {s} depends on the "
                                        f"readout ending at {end}; the controller needs {latency} "
                                        f"cycles of feedback latency (start at {r} or later; "
                                        "schedule with rcp and readout_latency_cycles >= "
                                        "feedback_latency_cycles)"
                                    ),
                                    own_time(e, e["start_cycles"]),
                                    own_time(readout, readout["end_cycles"]),
                                    own_time(readout, ready),
                                ),
                            )
                        )
        blocks.append(block)
    # Volts at the output, and how fast they change.
    per_volt = line.amplitude_per_volt
    if per_volt is not None and (line.max_volts is not None or line.max_volts_per_ns is not None):
        peaks: dict[str, float | None] = {}
        block = []
        for e, walked in zip(own, played, strict=True):
            tree = walked.get("waveform")
            text = repr(tree)
            if text not in peaks:
                peaks[text] = _peak_amplitude(tree)
            peak = peaks[text]
            if peak is None:
                if tree is not None and unresolved is not None and _unset(tree):
                    unresolved.append(f"{name}: volts")
                continue
            if line.max_volts is None:
                continue
            volts = peak / abs(per_volt)
            if volts > line.max_volts * (1.0 + _ROUNDING):
                said = (
                    f" reaches {volts:.6g} V; the line plays at most {line.max_volts:g} V "
                    f"({shown}.max_volts; {peak:.6g} at {per_volt:g} per volt)"
                )
                block.append(
                    (
                        at(e),
                        keys.say(
                            lambda s, t=said: f"{name}: the drive at {s}{t}",
                            own_time(e, e["start_cycles"]),
                        ),
                    )
                )
        blocks.append(block)
        if line.max_volts_per_ns is not None:
            blocks.append(
                _slew(
                    name, shown, line, controller, clock, program_ghz, played, own, unresolved, keys
                )
            )
    return blocks


def _slew(
    name: str,
    shown: str,
    line: Any,
    controller: Any,
    clock: Any,
    program_ghz: float,
    played: list[dict[str, Any]],
    own: list[dict[str, Any]],
    unresolved: list[str] | None,
    keys: _Keys,
) -> list[tuple[Any, Any]]:
    """The pulses of a coupling line whose output changes faster than its
    ``max_volts_per_ns``: between the samples it plays, at its sample rate,
    from idle and into idle at its ends, and from the pulse it follows
    where one ends as it starts."""
    from . import _clocks
    from ._line_limits import _exclusive, _sampled

    rate = line.sample_rate_ghz if line.sample_rate_ghz is not None else None
    if rate is None:
        rate = controller.sample_rate_ghz
    if rate is not None:
        n, d = _clocks.made_for(rate, program_ghz)
        spc = Fraction(n, d)
    else:
        a, b = _ratio(clock)
        spc = Fraction(a, b)
    a, b = _ratio(clock)
    per_ns = float(spc) * program_ghz
    most = line.max_volts_per_ns
    per_volt = abs(line.amplitude_per_volt)
    bound = f"the line plays at most {most:g} V per ns ({shown}.max_volts_per_ns)"
    samples: dict[Any, Any] = {}
    of = [
        _sampled(e.get("waveform"), e["end_cycles"] - e["start_cycles"], spc, samples)
        for e in played
    ]
    found: list[tuple[Any, Any]] = []

    def over(step: float) -> bool:
        return bool(step / per_volt * per_ns > most * (1.0 + _ROUNDING))

    def say(k: int, step: float, where: str, other: int | None = None) -> None:
        changes = f"{step / per_volt * per_ns:.6g}"
        row = own[k]
        times = [(row["start_cycles"], keys(row, a, b))]
        if other is not None:
            times.append((own[other]["start_cycles"], keys(own[other], a, b)))
            text = keys.say(
                lambda s, o: (
                    f"{name}: the drive at {s} changes by {changes} V per ns from the "
                    f"drive at {o} it follows; {bound}"
                ),
                *times,
            )
        else:
            text = keys.say(
                lambda s: (
                    f"{name}: the drive at {s} changes by {changes} V per ns {where}; {bound}"
                ),
                *times,
            )
        found.append((row.get("_at", ()), text))

    # The pulses that end, and that start, at each cycle.
    ending: dict[int, list[int]] = {}
    starting: dict[int, list[int]] = {}
    for j, p in enumerate(played):
        ending.setdefault(p["end_cycles"], []).append(j)
        starting.setdefault(p["start_cycles"], []).append(j)
    for k, (e, mine) in enumerate(zip(played, of, strict=True)):
        if mine is None:
            if unresolved is not None:
                unresolved.append(f"{name}: volts per ns")
            continue
        inside, first, last = mine[:3]
        if over(inside):
            say(k, inside, "within its envelope")
        before = [
            j
            for j in ending.get(e["start_cycles"], ())
            if of[j] is not None and not _exclusive(played[j], e)
        ]
        if before:
            for j in before:
                step = abs(first - of[j][2])
                if over(step):
                    say(k, step, "", j)
        elif over(abs(first)):
            say(k, abs(first), "from idle at its start")
        after = [j for j in starting.get(e["end_cycles"], ()) if not _exclusive(played[j], e)]
        if not after and over(abs(last)):
            say(k, abs(last), "into idle at its end")
    return found
