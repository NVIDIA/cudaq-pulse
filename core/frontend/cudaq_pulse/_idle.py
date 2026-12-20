# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement: the rule ``compiled.replace_idle(rule)`` takes, the
options of the kernel it returns, and how that kernel compiles. Only a
kernel whose idle windows are replaced loads this.

An idle window is a stretch of the schedule, at least the rule's threshold
long, in which a qudit does nothing; the rule's kernel, the fill, replaces
it. The windows are known only once the program is scheduled, so the
replacement is not one of the rewrites that ``passes=`` runs before the
schedule: it applies to a compiled kernel, whose compilations it runs.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from typing import TYPE_CHECKING, Any

from ._errors import (
    CompilationError,
    InvalidTypeError,
    InvalidValueError,
    UnsupportedError,
    _closest,
    _hide,
)
from .compiler import _DEFAULT_MACHINE, CompileOptions
from .kernel._kernel import CompiledKernel
from .kernel._unroll import MAX_TRACED_OPERATIONS

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._device import Qudit
    from ._idle_fills import FillSites
    from ._idle_rules import _Rules
    from ._idle_windows import IdleWindows, Plan, Sites
    from ._units import Time
    from .kernel._kernel import Kernel, _Entry

__all__ = ["IdleReplacement"]

_ALIGNS = ("start", "center", "end")
# The float parameters a wait's length reads, as its source names them.
_ARGUMENT = re.compile(r"a\[(\d+)\]")


def _threshold(value: Any) -> int | Time:
    """*value* as a threshold: an int of clock cycles or a time."""
    from ._units import Time

    if isinstance(value, Time):
        if float(value) < 0:  # a time compares only with a time; its float is nanoseconds
            raise InvalidValueError(
                f"IdleReplacement(): threshold is {value!r}; it cannot be negative"
            )
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidTypeError(
            "IdleReplacement(): threshold is an int number of clock cycles or a time with "
            f"units, as 100 * pulse.ns, not {value!r}"
        )
    if isinstance(value, float):
        shown = f"{value:g}"
        whole = str(round(value)) if value == value and abs(value) != float("inf") else shown
        raise InvalidTypeError(
            f"IdleReplacement(): threshold is a float ({value!r}). It is an int number of "
            "clock cycles, or a time with units:\n"
            f"    threshold={whole}\n"
            f"    threshold={shown} * pulse.ns"
        )
    if value < 0:
        raise InvalidValueError(f"IdleReplacement(): threshold is {value}; it cannot be negative")
    return value


def _fill(fill: Any, staggered: bool) -> Kernel[...] | None:
    """*fill* as the kernel that replaces a window, or None; a staggered
    rule's fill takes the qudit's colour too."""
    if fill is None:
        return None
    from .kernel._kernel import Kernel

    if not isinstance(fill, Kernel):
        takes = "(qudit, window, colour)" if staggered else "(qudit, window)"
        raise InvalidTypeError(
            f"IdleReplacement(): fill is a @pulse.kernel that takes {takes}, or None "
            f"to list the idle windows only, not {fill!r}"
        )
    parameters = list(fill.__signature__.parameters.values())
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    taken = 3 if staggered else 2
    plain = len(positional) == len(parameters) == taken and not fill.runtime_parameters
    if not plain and staggered:
        raise InvalidTypeError(
            f"IdleReplacement(): fill {fill.__name__}{fill.__signature__} does not take "
            "(qudit, window, colour): with stagger= a fill takes the idle qudit, the window's "
            "length in clock cycles and the qudit's colour (0, 1, ...), none annotated float "
            "or Qudit"
        )
    if not plain and len(positional) == len(parameters) == 3:
        raise InvalidTypeError(
            f"IdleReplacement(): fill {fill.__name__}{fill.__signature__} does not take "
            "(qudit, window); a third parameter, the qudit's colour, is given only with "
            "stagger=True or groups"
        )
    if not plain:
        raise InvalidTypeError(
            f"IdleReplacement(): fill {fill.__name__}{fill.__signature__} does not take "
            "(qudit, window): a fill takes the idle qudit and the window's length in clock "
            "cycles, neither annotated float or Qudit"
        )
    return fill


def _qudits(qudits: Iterable[Qudit] | None) -> tuple[Qudit, ...] | None:
    if qudits is None:
        return None
    from ._device import Qudit

    if isinstance(qudits, Qudit):
        qudits = (qudits,)
    try:
        chosen = tuple(qudits)
    except TypeError:
        chosen = (qudits,)  # type: ignore[assignment]
    for qudit in chosen:
        if not isinstance(qudit, Qudit):
            raise InvalidTypeError(
                "IdleReplacement(): qudits are qudit handles of a quantum system, as "
                f"system.qudits[0:4], not {qudit!r}"
            )
    if not chosen:
        raise InvalidValueError(
            "IdleReplacement(): qudits is empty, so no window could be replaced; leave it "
            "out for every qudit"
        )
    return chosen


def _stagger(value: Any) -> bool | tuple[tuple[Qudit, ...], ...]:
    """*value* as a rule's stagger: False, True (each qudit by itself), or
    groups of qudits, each of which takes one colour."""
    if value is True or value is False:
        return value
    from ._device import Qudit

    try:
        groups = tuple(tuple(group) for group in value)
    except TypeError:
        groups = ()
    plain = all(group and all(isinstance(q, Qudit) for q in group) for group in groups)
    if not groups or not plain:
        raise InvalidTypeError(
            "IdleReplacement(): stagger is True, False, or groups of qudit handles that each "
            f"take one colour, as [(qs.qudits[0], qs.qudits[1]), ...], not {value!r}"
        )
    seen: dict[Qudit, int] = {}
    for number, group in enumerate(groups):
        for qudit in group:
            if qudit in seen:
                where = "twice in one group" if seen[qudit] == number else "in two groups"
                raise InvalidValueError(
                    f"IdleReplacement(): stagger names {qudit!r} {where}; a qudit is in one "
                    "group, once"
                )
            seen[qudit] = number
    return groups


class IdleReplacement:
    """What ``compiled.replace_idle(rule)`` replaces idle time with.

    *fill* is a ``@pulse.kernel`` that takes ``(qudit, window)``: the idle
    qudit and the length of its idle window in clock cycles. It is traced
    once for each window, where the window is, as a kernel called there;
    ``None`` replaces nothing and only lists the windows
    (``ScheduledKernel.idle_windows``). In this version a fill drives and
    waits on its own qudit's drive line, at that line's tone, and may shift
    the tone's phase by constants that add up to zero. It may do the same on
    other qudits' drive lines, each at its own tone: every line it plays on
    starts and ends the window with its own, and the window is left alone
    when one of those lines is busy in it, when the fills of two windows
    drive one line in one of its idle stretches, or when it is that line's
    own window (another window's fill drives it there). Where the kernel
    holds the qudit's readout line, the fill may also read the qudit out,
    sync the lines it plays on, wait on the readout line and branch on what
    it read, and it may send requests to classical functions, whose answers
    it does not take; its readouts are readouts of the program. A fill
    that reads nothing out may also drive and wait on a coupling line that
    reaches its own qudit, at the line's tone (``tone=line.tone``), on the
    terms of another qudit's drive line: the line, and so each other qudit
    it reaches, idles over the whole window. A cat's fill keeps its pump on
    this way, with a drive of its buffer. *threshold* is the
    shortest idle that is a window, an ``int`` of clock cycles or a time
    (``100 * pulse.ns``); an idle of exactly that length is one. *qudits*
    keeps the rule to those qudits. The idle before a qudit's first
    operation and after its last is left alone unless *leading* or
    *trailing* is true. *align* places a fill shorter than its window in
    it, completed with waits: ``"center"``, ``"start"`` or ``"end"``; a fill
    longer than its window is a ``CompilationError``. A centred fill starts
    on a timestep of its line: the wait before it is half of what the fill
    leaves over, rounded down to the line's timestep, and the wait after it
    takes the rest, so the fill sits early by less than one timestep.

    *stagger* colours the qudits so that coupled ones differ, and traces
    each window's fill as ``fill(qudit, window, colour)``: fills whose
    flips toggle their qudits with orthogonal sign patterns (different
    Walsh functions), or one flip train offset by colour, keep little or
    none of the ZZ between coupled qudits whose windows coincide.
    ``stagger=True`` colours each qudit; groups, ``stagger=[(a, b), (c,
    d)]``, give each group one colour (its qudits flip alike). Two qudits,
    or groups, joined by a coupling of the quantum system or a
    ``ResidualZZ`` entry differ, unless their ZZ rate is under a
    millihertz: the rate of each pair is E11 - E10 - E01 + E00 of the
    pair's own Hamiltonian; one not known (a coupling of unknown strength)
    weighs as the largest known, and with none known every pair weighs
    alike. Only the qudits whose lines the program uses (those with idle
    windows) and the rule may fill are coloured. A window's ``result``
    names its colour, ``"filled by walsh(), colour 1 of 2"``. A staggered
    rule's *align* is ``"center"``.

    A rule is immutable; two rules are equal when they hold the same kernel
    and settings.
    """

    __slots__ = ("fill", "threshold", "qudits", "leading", "trailing", "align", "stagger")

    fill: Kernel[...] | None
    threshold: int | Time
    qudits: tuple[Qudit, ...] | None
    leading: bool
    trailing: bool
    align: str
    stagger: bool | tuple[tuple[Qudit, ...], ...]

    def __init__(
        self,
        fill: Kernel[...] | None,
        /,
        *,
        threshold: int | Time,
        qudits: Iterable[Qudit] | None = None,
        leading: bool = False,
        trailing: bool = False,
        align: str = "center",
        stagger: bool | Iterable[Iterable[Qudit]] = False,
    ) -> None:
        if align not in _ALIGNS:
            close = _closest(str(align), _ALIGNS)
            hint = "" if close is None else f" Did you mean {close!r}?"
            raise InvalidValueError(
                f"IdleReplacement(): unknown align {align!r}.{hint} Choose from: "
                f"{', '.join(_ALIGNS)}"
            )
        for name, flag in (("leading", leading), ("trailing", trailing)):
            if flag is not True and flag is not False:
                raise InvalidTypeError(f"IdleReplacement(): {name} is True or False, not {flag!r}")
        staggered = _stagger(stagger)
        if staggered:
            if fill is None:
                raise InvalidValueError(
                    "IdleReplacement(): stagger= colours the fills, and fill is None; give a "
                    "fill, or leave stagger out to list the windows"
                )
            if align != "center":
                raise InvalidValueError(
                    f"IdleReplacement(): align={align!r} with stagger=; a staggered fill is "
                    "centred in its window, and its colour sets where its pulses go"
                )
        fields = (
            _fill(fill, bool(staggered)),
            _threshold(threshold),
            _qudits(qudits),
            leading,
            trailing,
            align,
            staggered,
        )
        for name, value in zip(self.__slots__, fields, strict=True):
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("an IdleReplacement is immutable; make another one")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("an IdleReplacement is immutable; make another one")

    def _key(self) -> tuple[Any, ...]:
        # A time and a count of cycles are different thresholds even when
        # one clock makes them the same length.
        threshold = self.threshold
        return (
            id(self.fill),
            threshold.__class__,
            threshold,
            self.qudits,
            self.leading,
            self.trailing,
            self.align,
            self.stagger,
        )

    def __eq__(self, other: object) -> bool:
        return other.__class__ is IdleReplacement and other._key() == self._key()

    def __reduce__(self) -> tuple[Any, ...]:
        # With its fill, which pickles as a kernel does.
        return (_rebuilt, tuple(getattr(self, name) for name in self.__slots__))

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        fill = self.fill
        name = "None" if fill is None else f"{fill.__module__}.{fill.__qualname__}"
        threshold = self.threshold
        parts = [name, f"threshold={threshold!r}"]
        if self.qudits is not None:
            parts.append(f"qudits=({', '.join(str(q.index) for q in self.qudits)})")
        if self.leading:
            parts.append("leading=True")
        if self.trailing:
            parts.append("trailing=True")
        if self.align != "center":
            parts.append(f"align={self.align!r}")
        if self.stagger is True:
            parts.append("stagger=True")
        elif self.stagger:
            groups = ", ".join(repr(tuple(q.index for q in group)) for group in self.stagger)
            parts.append(f"stagger=[{groups}]")
        return f"IdleReplacement({', '.join(parts)})"


def _rebuilt(
    fill: Any,
    threshold: Any,
    qudits: Any,
    leading: bool,
    trailing: bool,
    align: str,
    stagger: Any = False,
) -> IdleReplacement:
    return IdleReplacement(
        fill,
        threshold=threshold,
        qudits=qudits,
        leading=leading,
        trailing=trailing,
        align=align,
        stagger=stagger,
    )


@dataclasses.dataclass(frozen=True, repr=False)
class _IdleOptions(CompileOptions):
    """The options of a compiled kernel whose idle windows are replaced:
    those it was compiled with, and the rule. Equal only to others with an
    equal rule, so its programs are traced and kept apart."""

    # Fields here: every way of copying options (dataclasses.replace, the
    # field-by-field copy of the unit warnings) keeps them.
    idle_replacement: IdleReplacement | _Rules | None = None
    units: bool = False
    max_traced_operations: int = MAX_TRACED_OPERATIONS

    def without_rule(self) -> CompileOptions:
        """The options of the same compilation with no idle replacement."""
        plain = CompileOptions(*(getattr(self, f.name) for f in dataclasses.fields(CompileOptions)))
        if self.units:
            from .kernel._unit_warnings import with_unit_warnings

            plain = with_unit_warnings(plain)
        if self.max_traced_operations != MAX_TRACED_OPERATIONS:
            from .kernel._trace_limit import limited

            return limited(plain, self.max_traced_operations)
        return plain

    def traced(self, sites: Sites | FillSites, keeps_schedule: bool = False) -> CompileOptions:
        """The options of one of the compilations an idle replacement makes
        of the program: no rule, and the record *sites* its trace keeps;
        with *keeps_schedule*, the schedule asap or alap gives, past a
        limit too."""
        return _SiteOptions(
            **{f.name: getattr(self, f.name) for f in dataclasses.fields(CompileOptions)},
            units=self.units,
            max_traced_operations=self.max_traced_operations,
            _sites=sites,
            keeps_schedule=keeps_schedule,
        )

    def __repr__(self) -> str:
        return f"{self.without_rule()!r} + {self.idle_replacement!r}"


@dataclasses.dataclass(frozen=True)
class _SiteOptions(CompileOptions):
    """Options of one of the compilations an idle replacement makes of a
    program: those of the program without the rule, with the record its
    trace keeps of the operations it emits. A record equals only itself,
    so no compilation is taken for another. Its ``unit_warnings`` is set,
    so that ``build`` traces with ``tracer``: a compilation without idle
    replacement runs none of this."""

    units: bool = False
    max_traced_operations: int = MAX_TRACED_OPERATIONS
    _sites: Sites | FillSites | None = None
    #: A compilation of the program with fills keeps the schedule asap or
    #: alap gives, past a limit too (compiler._placed_by_limits).
    keeps_schedule: bool = False

    unit_warnings = True

    def tracer(self, builder: Any, target: Any) -> Any:
        if self.max_traced_operations != MAX_TRACED_OPERATIONS:
            from .kernel._trace_limit import hold

            hold(builder, self.max_traced_operations)
        checked = CompileOptions.tracer(self, builder, target) if self.units else None
        # A waveform length that float arguments set is put in for each
        # value, as a static parameter, with the warning: the windows are
        # read from a schedule (_waits.WaveformLengthValue).
        builder.specializes_lengths = True
        assert self._sites is not None
        return self._sites.attach(builder, checked)


# The module of fills that do more than drive and wait.
_READS_MODULE = f"{__package__}._idle_reads"


class _IdleKernel:
    """*kernel*, as a dispatcher of a kernel whose idle windows are
    replaced sees it: each specialization is ``specialize``'s, or, once
    its fill was seen to read out (``_idle_reads._seen_reading``), the other way's
    (``_idle_fills._handed_over``), which gives ``specialize``'s program
    for a program where it reads nothing."""

    __slots__ = ("_kernel",)

    def __init__(self, kernel: Kernel[...]) -> None:
        object.__setattr__(self, "_kernel", kernel)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._kernel, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._kernel, name, value)

    def _specialize(self, values: tuple[Any, ...], target: Any, options: CompileOptions) -> _Entry:
        # Until a fill is found to do more than drive and wait, which loads
        # _idle_reads (its NotPlainError), nothing else is asked.
        raised = None
        if _READS_MODULE not in sys.modules:
            try:
                return specialize(self._kernel, values, target, options)
            except CompilationError as error:
                if _READS_MODULE not in sys.modules:
                    raise
                raised = error
        # Out of the handler: what the other way raises is not chained to
        # what specialize raised. The import waits for a module another
        # thread is still loading.
        from ._idle_reads import specialize_idle

        entry: _Entry = specialize_idle(self, values, target, options, raised)
        return entry


def _fill_of(rule: Any, qudit: int) -> Any:
    """The fill that fills *qudit*'s windows under *rule*."""
    per = getattr(rule, "per", None)
    return rule.fill if per is None else per[qudit][0].fill


class IdledKernel(CompiledKernel):  # type: ignore[type-arg]
    """``compiled.replace_idle(rule)``: *compiled*, whose programs have each
    idle window replaced as *rule* says. It lowers, calls, simulates and
    pickles as a compiled kernel; *compiled* is unchanged."""

    def __init__(self, compiled: CompiledKernel[...], *rules: IdleReplacement) -> None:
        if len(rules) == 1 and rules[0].__class__ is IdleReplacement:
            rule: IdleReplacement | _Rules = rules[0]
        else:
            from ._idle_rules import several

            rule = several(rules)
        if isinstance(compiled, IdledKernel):
            raise InvalidValueError(
                "replace_idle() is given a kernel whose idle windows are replaced already; "
                "call it on the compiled kernel"
            )
        base = compiled._dispatch.options
        options = _IdleOptions(
            **{f.name: getattr(base, f.name) for f in dataclasses.fields(CompileOptions)},
            idle_replacement=rule,
            units=bool(base.units),
            max_traced_operations=base.max_traced_operations,
        )
        kernel = compiled.kernel
        self.kernel = kernel
        self.quantum_system = compiled.quantum_system
        self._compiled = compiled
        self._rule = rule
        self._dispatch = kernel._dispatcher_type(_IdleKernel(kernel), options, None)  # type: ignore[arg-type]
        self._dispatch.pin = compiled.quantum_system

    def _view(self) -> Any:
        # As CompiledKernel builds at once: a pinned kernel without static
        # parameters is built when mlir(), schedule or metrics first look.
        kernel = self.kernel
        dispatch = self._dispatch
        if (
            dispatch.general is None
            and self.quantum_system is not None
            and not kernel._split[0]
            and not kernel._relocatable
        ):
            dispatch.general = dispatch.lookup((None,) * len(kernel._names)).lowered
        return super()._view()

    def __reduce__(self) -> tuple[Any, ...]:
        rule = self._rule
        rules = (rule,) if isinstance(rule, IdleReplacement) else rule.rules
        return (IdledKernel, (self._compiled, *rules))

    def __repr__(self) -> str:
        return f"{self._compiled!r}.replace_idle({self._rule!r})"


# The most windows the rcp fallback tries one at a time (one compilation each).
_TRIALS = 64


class _EmptyFillError(Exception):
    """The fill wrote nothing in the windows *windows* ((qudit, cycles)),
    or the windows in *reasons* ((qudit, end)) are left alone for what its
    fill does to other qudits' lines: they are planned again as left
    alone."""

    def __init__(
        self,
        windows: frozenset[tuple[int, int]],
        reasons: dict[tuple[int, int], str] | None = None,
    ) -> None:
        super().__init__()
        self.windows = windows
        self.reasons = reasons or {}


def _left_alone(empty: _EmptyFillError, busy: dict[tuple[int, int], str]) -> None:
    """Note the reasons of *empty* in *busy*; a plan made again with them
    must leave a window more alone than before."""
    if empty.reasons and empty.reasons.keys() <= busy.keys():
        key, reason = next(iter(empty.reasons.items()))
        raise CompilationError(
            f"idle replacement: the window of qudit {key[0]} that ends at cycle {key[1]} is "
            f"{reason.removeprefix('left alone: ')}, and it is planned where it cannot be "
            "left alone",
            code="timing",
        )
    busy.update(empty.reasons)


def _reached_moved(
    windows: IdleWindows, filling: Sites, rule: Any, error: CompilationError
) -> _EmptyFillError:
    """The windows to leave alone when the program with fills that drive
    other qudits' lines failed *error*'s timing check: each window whose
    fill does, with what moved."""
    assert rule.fill is not None
    moved = str(error.args[0]).split(" filled, ", 1)[-1]
    reasons = {
        (w.qudit, w.end): (
            f"left alone: {_fill_of(rule, w.qudit).__name__}() drives another qudit's drive "
            "line, and with "
            f"it filled {moved}"
        )
        for w in windows
        if w.filled and filling.reached.get((w.qudit, w.cycles))
    }
    return _EmptyFillError(frozenset(), reasons)


class _LaneGapError(Exception):
    """Under rcp or alap_rcp, the program with the fills failed a timing
    check (an operation of the kernel moved, a fill moved, or the program
    lengthened): the policy's drive lanes, not the fills, decide where
    pulses go, so the windows tried are left alone and the program
    compiles."""


def _float_wait(kernel: Kernel[...], entry: _Entry) -> CompilationError | None:
    """The error for a kernel one of whose waits has a length that its
    float parameters set, or None: such a length, and with it every idle
    window near it, exists only once a call gives the values."""
    waits = entry.lowered.waits
    if not waits:
        return None
    names: list[str] = []
    for wait in waits.waits:
        if wait.lowest is None:
            continue  # as long as an answer: a run-time length, not a float's
        for index in _ARGUMENT.findall(wait.source or ""):
            name = kernel._names[entry.runtime[int(index)]]
            if name not in names:
                names.append(name)
    if not names:
        return None
    one = len(names) == 1
    which = f"parameter {names[0]!r}" if one else "parameters " + ", ".join(map(repr, names))
    return CompilationError(
        f"idle replacement: the length of a wait in {kernel.__name__}() is computed from the "
        f"float {which}, so its idle windows differ at every call",
        fix=(
            f"annotate {names[0] if one else 'them'} as int to compile for each value, or "
            "compile without idle replacement"
        ),
        code="symbolic_parameter",
    )


def _reaching(lines: list[Any], options: _IdleOptions, module: Any) -> frozenset[int]:
    """The drive lines among *lines*, those of scheduled *module*, that
    reach qudits while a move carries them, as compile() checks the program
    with them (``_move_lines.reaching``): none in a program that moves no
    qudit."""
    if not any(entry[0] == "move" for entry in lines):
        return frozenset()
    from ._move_lines import reaching

    return reaching(lines, options.machine, module)


def _cycles(threshold: int | Time, clock_ghz: float) -> int:
    """*threshold* in clock cycles: the fewest that last at least a time."""
    if isinstance(threshold, int):
        return int(threshold)
    from ._units import in_cycles

    numerator, denominator = in_cycles(threshold, clock_ghz)
    return -(-numerator // denominator)


def _chosen(rule: IdleReplacement) -> frozenset[int] | None:
    """The indices of the qudits *rule* is restricted to, or None."""
    return None if rule.qudits is None else frozenset(q.index for q in rule.qudits)


def _traced(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: _IdleOptions,
    sites: Sites | FillSites,
) -> _Entry:
    """*kernel* compiled for *values* without the rule, its trace recorded
    in *sites*. An error is the one the program raises without the rule:
    the numbers the traced operations carry show in an error's text."""
    try:
        return kernel._specialize(values, target, options.traced(sites))
    except Exception as error:
        failed = error
    kernel._specialize(values, target, options.without_rule())
    raise failed


def specialize(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: CompileOptions,
    hand_over: bool = True,
) -> _Entry:
    """Compile *kernel* for *values* on *target* with the idle windows of
    its schedule replaced as the rule of *options* says.

    The program without the rule is compiled first, as any program: its
    schedule is where the windows are read from. A fill that does more
    than drive and wait raises ``NotPlainError`` (``_IdleKernel`` compiles
    it the other way), as does, with *hand_over*, one that does so in a
    window next to an arm of a branch.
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
    from ._idle_windows import Sites, gaps, plan, read, report

    rule: Any = options.idle_replacement
    assert rule is not None
    if not isinstance(rule, IdleReplacement):
        rule = rule.at(target.clock_ghz)
    grouped = () if rule.stagger is True or not rule.stagger else rule.stagger
    named = [("qudits=", q) for q in rule.qudits or ()]
    named += [("stagger=", q) for group in grouped for q in group]
    for keyword, qudit in named:
        if qudit.quantum_system.fingerprint != target.fingerprint:
            raise InvalidValueError(
                f"idle replacement: {keyword} names {qudit!r}, a qudit of another quantum "
                f"system than the one {kernel.__name__}() is compiled for ({target.name})"
            )
    sites = Sites()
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
    found = gaps(lines, items, _reaching(lines, options, module))
    # A line with a name is made by the control systems' module: until it
    # is imported (a program with no control system), no line has one.
    system_module = sys.modules.get(f"{__package__}._system")
    if system_module is not None and system_module._Line._named:
        from ._named_lines import crowded

        # A qudit two drive lines of the program reach idles on neither
        # alone: its windows are those of one line (gaps), so it has none.
        for crowded_qudit in crowded(lines, module, options.machine):
            found.pop(crowded_qudit, None)
    threshold, chosen = _cycles(rule.threshold, target.clock_ghz), _chosen(rule)
    made = None
    if rule.stagger:
        import functools

        from ._stagger import colours

        # The qudits the program drives are coloured, and every plan names
        # each window's colour.
        made = colours(target, rule, found)
        plan = functools.partial(plan, colours=made)
    if (
        hand_over
        and rule.fill is not None
        and any(gap.hi is not None and gap.hi.arms for listed in found.values() for gap in listed)
    ):
        # Next to a branch only a fill that reads out, syncs or branches is
        # written, which this way does not compile: the other way does.
        from ._idle_reads import hand_over_at_a_branch

        hand_over_at_a_branch(rule, found, threshold, made, target, options)
    forward = options.schedule in ("asap", "rcp")
    if rule.fill is None:
        windows = report(found, rule, sites.log, threshold, chosen, forward)
    else:
        planned, windows = plan(found, rule, sites.log, threshold, chosen, forward, _PADS)
        # The windows the fill writes nothing in, found by filling them, and
        # those left alone for what their fills do to other qudits' lines.
        nothing: frozenset[tuple[int, int]] = frozenset()
        busy: dict[tuple[int, int], str] = {}
        if planned.tiles and base.guard.impure:
            raise UnsupportedError(
                f"idle replacement: {kernel.__name__}() calls a function whose result can "
                "differ each time the kernel is traced (such as random.random()), and "
                "replacing its idle windows traces it twice"
            )
        while planned.tiles:
            try:
                return _filled(
                    kernel, values, target, options, planned, windows, lines, items, sites, lowered
                )
            except _LaneGapError:
                break
            except _EmptyFillError as empty:
                nothing |= empty.windows
                _left_alone(empty, busy)
                planned, windows = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _PADS,
                    nothing=nothing,
                    busy=busy,
                )
            except planned.uncompared:
                # The comparison that was not made (the plan names its
                # error: nothing here loads it for a program without one).
                break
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
                attempt, _ = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _PADS,
                    allowed,
                    nothing=nothing,
                    busy=busy,
                )
                try:
                    _filled(
                        kernel,
                        values,
                        target,
                        options,
                        attempt,
                        windows,
                        lines,
                        items,
                        sites,
                        lowered,
                    )
                except _LaneGapError:
                    left.append(window)
                    continue
                except _EmptyFillError as empty:
                    # At a length the full plan did not trace: left alone,
                    # and planned so from here on.
                    nothing |= empty.windows
                    _left_alone(empty, busy)
                    continue
                except planned.uncompared as unknown:
                    # Whether its fill moves an operation is not known: it
                    # is left alone and says so, and is not one of those
                    # the plan without any fill calls moved (in its place:
                    # what names no window).
                    earlier[window] = unknown.args[1]
                    ready[ready.index(window)] = (-1, -1)
                    continue
                kept.append(window)
            if planned.passed:
                # The plan of every window wrote stretches after the last
                # rounds of inner loops as rounds of a window. Where that
                # window is not kept they are windows of their own: each
                # is planned with the kept windows, and compiled when the
                # plan fills it, as those were. One that no plan fills
                # (*free*) stays a window of the plans that follow. Such
                # a plan is the plan of the kept windows when no stretch
                # follows it.
                from ._idle_windows import stretches

                free: list[tuple[int, int]] = []
                # Whether the last plan made is the plan of the kept
                # windows, and its program when that is compiled.
                current = False
                entry = None
                for stretch in stretches(planned.passed, kept)[:_TRIALS]:
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _PADS,
                        frozenset((*kept, *free, *stretch)),
                        frozenset(left),
                        earlier,
                        nothing,
                        busy,
                    )
                    current = True
                    entry = None
                    if planned.unwritten:
                        # The stretch has no statement to be written at
                        # and the gap after it is longer: what is left of
                        # that gap is planned whatever the windows chosen
                        # (``_idle_loops._after_unwritten``), so this is not the plan
                        # of the kept windows. The stretch says why it is
                        # left alone, and stays out of the plans to come.
                        earlier.update(
                            ((w.qudit, w.end), w.result)
                            for w in windows
                            if (w.qudit, w.end) in stretch
                        )
                        current = False
                        continue
                    if not planned.tiles:
                        # No window is filled: nothing to compile.
                        free += stretch
                        continue
                    listed = {(w.qudit, w.end): w for w in windows}
                    fills = [key for key in stretch if key in listed and listed[key].filled]
                    # What the plan leaves alone in the stretch says why,
                    # in any plan.
                    earlier.update(
                        (key, listed[key].result)
                        for key in stretch
                        if key in listed and key not in fills
                    )
                    if not fills:
                        # Nothing more to compile than without it.
                        free += stretch
                        continue
                    try:
                        entry = _filled(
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
                        )
                    except _LaneGapError:
                        left += fills
                    except _EmptyFillError as empty:
                        nothing |= empty.windows
                        _left_alone(empty, busy)
                    except planned.uncompared as unknown:
                        earlier.update(dict.fromkeys(fills, unknown.args[1]))
                    else:
                        kept += fills
                        continue
                    current = False
                if entry is not None:
                    # The last stretch was compiled with the kept windows.
                    return entry
                if not current:
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _PADS,
                        frozenset((*kept, *free)),
                        frozenset(left),
                        earlier,
                        nothing,
                        busy,
                    )
            else:
                planned, windows = plan(
                    found,
                    rule,
                    sites.log,
                    threshold,
                    chosen,
                    forward,
                    _PADS,
                    frozenset(kept),
                    frozenset(left),
                    earlier,
                    nothing,
                    busy,
                )
            while planned.tiles:
                try:
                    return _filled(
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
                    )
                except _EmptyFillError as empty:
                    nothing |= empty.windows
                    _left_alone(empty, busy)
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _PADS,
                        frozenset(kept),
                        frozenset(left),
                        earlier,
                        nothing,
                        busy,
                    )
                    continue
                except _LaneGapError:
                    # The kept fills together still move an operation: none
                    # (of those tried: the first plan's and the kept ones).
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _PADS,
                        frozenset(),
                        frozenset((*ready[:_TRIALS], *kept)),
                        earlier,
                        nothing,
                        busy,
                    )
                except planned.uncompared as unknown:
                    # The kept fills together were not compared: none, and
                    # each says so.
                    earlier.update(dict.fromkeys(kept, unknown.args[1]))
                    planned, windows = plan(
                        found,
                        rule,
                        sites.log,
                        threshold,
                        chosen,
                        forward,
                        _PADS,
                        frozenset(),
                        frozenset(left),
                        earlier,
                        nothing,
                        busy,
                    )
    # Nothing is replaced: the program is the one compiled without the rule.
    module.strip_sites()
    lowered.options = options.without_rule()
    lowered.metrics.idle_windows = windows  # type: ignore[attr-defined]
    if rule.fill is not None:
        _guard_fill(base, rule)
    return base


# For tests: write each fill as a wait of its window's length.
_PADS = False


def _filled(
    kernel: Kernel[...],
    values: tuple[Any, ...],
    target: Any,
    options: _IdleOptions,
    planned: Plan,
    windows: IdleWindows,
    lines: list[tuple[str, int]],
    items: list[Any],
    sites: Sites,
    plain: Any,
) -> _Entry:
    """*kernel* compiled again for *values* with *planned* written into
    it, checked against *plain*, the program without: *lines* and *items*
    are what was read of that one, *sites* its trace's record."""
    from ._idle_windows import Sites, prove

    rule: Any = options.idle_replacement
    assert rule is not None and rule.fill is not None
    if not isinstance(rule, IdleReplacement):
        rule = rule.at(target.clock_ghz)
    try:
        filling = Sites(planned, rule)
        filling.colours = planned.colours
        entry = kernel._specialize(values, target, options.traced(filling, keeps_schedule=True))
        filling.finish()
        if filling.nothing:
            raise _EmptyFillError(frozenset(filling.nothing))
        reaches = any(filling.reached.values())
        if reaches:
            from ._idle_reaching import reaching

            left = reaching(lines, items, windows, filling.reached, f"{rule.fill.__name__}()")
            if left:
                raise _EmptyFillError(frozenset(), left)
    except CompilationError as error:
        # The controller's limit error, or one derived from it, is told
        # by the violations it lists, which it sets itself: naming the
        # class would load the controller module, here or where a rule
        # is made, for programs that never see the error.
        if "violations" in error.__dict__:
            # The program without the fills fits: the fills' pulses do not,
            # as they count against the control system like any pulse. The
            # error keeps its type and what it lists, and says so.
            fix = (
                "fill fewer qudits (qudits=), use a fill with fewer pulses, or raise the "
                "control system's limit"
            )
            error.args = (
                f"idle replacement: with the idle windows of {kernel.__name__}() filled by "
                f"{rule.fill.__name__}(), {error.args[0]}; {fix}",
                *error.args[1:],
            )
            error.fix = fix
        raise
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
            _reaching(lines, options, plain._module),
        )
    except CompilationError as error:
        if error.code == "timing" and reaches:
            # A fill that drives another qudit's line moved an operation:
            # the windows whose fills do are left alone, and say why.
            raise _reached_moved(windows, filling, rule, error) from None
        if error.code == "timing" and options.schedule in ("rcp", "alap_rcp"):
            # Not an error under these policies: specialize() leaves the
            # windows whose fills move another operation unfilled.
            raise _LaneGapError() from None
        raise
    except planned.uncompared as unknown:
        if options.schedule in ("rcp", "alap_rcp"):
            # Not an error either: specialize() leaves the windows tried
            # unfilled, and they say that nothing was compared.
            raise
        raise CompilationError(unknown.args[0], code="timing") from None
    except planned.fault:
        # What is filled after a loop's unwritten last round plays
        # earlier than planned, where the qudit may be read out: held in
        # place by its wait it is not (``Plan.hold``).
        if planned.waits and planned.hold():
            try:
                return _filled(
                    kernel, values, target, options, planned, windows, lines, items, sites, plain
                )
            except Exception:
                planned.release()
        raise
    if lowered.duration != plain.duration:
        longer = CompilationError(
            f"idle replacement: with the idle windows of {kernel.__name__}() filled, the "
            f"program lasts {lowered.duration} instead of {plain.duration}",
            code="timing",
        )
        if reaches:
            raise _reached_moved(windows, filling, rule, longer)
        if options.schedule in ("rcp", "alap_rcp"):
            raise _LaneGapError()
        raise longer
    if planned.unwritten:
        # The cycles of a loop's last round that nothing is written in
        # are windows of this program. What it fills after them plays
        # earlier than planned: the program with the waits that hold it
        # in place is the one kept if it compiles too.
        from ._idle_windows import listed

        if planned.waits and planned.hold():
            try:
                return _filled(
                    kernel, values, target, options, planned, windows, lines, items, sites, plain
                )
            except Exception:
                planned.release()
        windows = listed(windows, planned.unwritten, planned.slid)
    module.strip_sites()
    lowered.options = options.without_rule()
    lowered.metrics.idle_windows = windows  # type: ignore[attr-defined]
    _guard_fill(entry, rule)
    if planned.colours is not None:
        _guard_colours(entry, target, rule, planned.colours)
    return entry


def _guard_colours(
    entry: Any, target: Any, rule: IdleReplacement, made: tuple[dict[int, int], int]
) -> None:
    """Keep *entry* while its colours hold too, on a quantum system whose
    couplings state their own operators: those may read values that
    change, and with them the ZZ rates and the colours."""
    from ._stagger import colours, operator_matrices, operator_reads, same_matrices

    used = tuple(made[0])
    reads = operator_reads(target, used)
    if not reads:
        return
    from .kernel._guard import Guard

    # What each operator gave at compile time: read once per operator and
    # orientation at each check, and the colours made again only when one
    # changed (a change that leaves them as they were is the new baseline).
    seen = [operator_matrices(reads)]

    def holds() -> bool:
        now = operator_matrices(reads)
        if same_matrices(seen[0], now):
            return True
        if colours(target, rule, used) != made:
            return False
        seen[0] = now
        return True

    host = entry.guard
    entry.guard = Guard(lambda: host.check() and holds(), host.reads, host.impure, (), 0)


def _guard_fill(entry: Any, rule: Any) -> None:
    """Keep *entry* while the kernel's reads and the fill's hold: what was
    filled, or left alone, depends on both."""
    from .kernel._guard import Guard, build_guard

    rules = getattr(rule, "rules", (rule,))
    for one in rules:
        assert one.fill is not None
        host, fill = entry.guard, build_guard(one.fill.__pulse_kernel_fn__)

        def check(host: Any = host, fill: Any = fill) -> bool:
            return bool(host.check() and fill.check())

        entry.guard = Guard(
            check,
            host.reads + fill.reads,
            host.impure,
            (),
            0,
        )
