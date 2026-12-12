# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement for fills that may do more than drive and wait: how a
fill is found to read out, sync, branch or send a request (it raises
``NotPlainError`` while it is traced, or a probe traces it alone into a
window, ``reads_at``), and what is kept of those answers by fill function.

A fill that only drives and waits, in a program with no window next to an
arm of a branch, never loads this module: ``_idle`` and ``_idle_windows``
import it where it is needed (``_idle`` asks ``sys.modules`` for it
otherwise), and ``_idle_fills`` imports it.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

from ._errors import CompilationError
from ._idle import _chosen, specialize
from ._idle_windows import Plan, Sites

if TYPE_CHECKING:
    from .compiler import CompileOptions
    from .kernel._emitter import PulseIREmitter


class NotPlainError(CompilationError):
    """Raised while a program is compiled as one whose fill only drives
    and waits on its qudit's drive line (``specialize``; ``Sites``,
    ``_Filling`` and ``_SiteTracer`` of ``_idle_windows``: what such a
    fill has always been compiled by), where that is not the case: the
    fill reads its qudit out, syncs, branches, waits on its readout line
    or a length given as a time, or sends a request. ``_IdleKernel`` then
    compiles the program the other way (``_idle_fills``), where such a
    fill is checked and placed, or refused by name. A fill that only
    drives and waits never gets there."""

    # Whether it was raised for a window next to an arm of a branch, which
    # ``specialize`` leaves alone, and not by a fill it traced.
    branch = False

    def __init__(self) -> None:
        super().__init__(
            "idle replacement: the fill does more than drive and wait on its qudit's drive line",
            code="unsupported_construct",
        )


# By fill function: the guard of what it read when a program of it was seen
# to read out, sync, branch or send a request (``_idle_fills._handed_over``).
# While the guard holds, its programs go the other way at once.
class _OnTheFill:
    """A map keyed by fill function whose values are kept on the function
    itself (in its ``__dict__``, under *name*): a dropped fill and what
    its value refers to (a guard holds the objects its trace read, which
    may refer back to the fill) are freed together, as a kernel's own
    cache is. The functions with a value are known weakly, to be cleared."""

    __slots__ = ("_name", "_keys")

    def __init__(self, name: str) -> None:
        self._name = name
        self._keys: weakref.WeakSet[Any] = weakref.WeakSet()

    def get(self, fn: Any, default: Any = None) -> Any:
        return fn.__dict__.get(self._name, default)

    def __setitem__(self, fn: Any, value: Any) -> None:
        fn.__dict__[self._name] = value
        self._keys.add(fn)

    def __getitem__(self, fn: Any) -> Any:
        return fn.__dict__[self._name]

    def pop(self, fn: Any, default: Any = None) -> Any:
        self._keys.discard(fn)
        return fn.__dict__.pop(self._name, default)

    def __contains__(self, fn: Any) -> bool:
        return self._name in fn.__dict__

    def __len__(self) -> int:
        return len(self._keys)

    def keys(self) -> list[Any]:
        return list(self._keys)

    def clear(self) -> None:
        for fn in list(self._keys):
            fn.__dict__.pop(self._name, None)
        self._keys.clear()


_READ_OUT = _OnTheFill("_pulse_idle_read_out")


def _fills_of(rule: Any) -> list[Any]:
    """The fill functions of *rule* (one rule, or several)."""
    rules = getattr(rule, "rules", (rule,))
    return [one.fill.__pulse_kernel_fn__ for one in rules if one.fill is not None]


def _seen_reading(options: CompileOptions) -> bool:
    """Whether a fill of the rule of *options* was seen to read out, and
    what it reads is unchanged since."""
    rule = getattr(options, "idle_replacement", None)
    if rule is None or not _READ_OUT:
        return False
    for fn in _fills_of(rule):
        guard = _READ_OUT.get(fn)
        if guard is not None:
            if guard.check():
                return True
            # Another thread may have dropped it already.
            _READ_OUT.pop(fn, None)
    return False


def _saw_reading(seen: Any, rule: Any, target: Any, options: Any) -> None:
    """Note that programs of the fill functions in *seen* (each with the
    qudit and window it read out in, and the colours given) read out
    (``_seen_reading``): while what its trace alone reads there holds
    (``reads_at``'s guard), so that a "yes" that changes is
    asked again. One whose trace alone reads nothing is not noted."""
    for fn, ((qudit, window), colours) in seen.items():
        if fn in _READ_OUT or qudit < 0:
            continue
        answer, guard = reads_at(rule, fn, target.qudits[qudit], window, colours, target, options)
        if answer:
            _READ_OUT[fn] = guard


# By fill function: whether its code reads its window's length, and by
# system, qudit, length, colour and alignment whether it does more than
# drive and wait there, with the guard that answer holds while
# (``_reads_at_a_branch``). Weak, so that it keeps no fill alive.
_READS = _OnTheFill("_pulse_idle_reads")


def _reads_window(fn: Any) -> bool:
    """Whether the code of fill function *fn* reads its second parameter,
    the window's length, anywhere (a function it defines included, which
    takes it as a cell), as the tracer decodes it: if not, its trace is
    the same at every length. Not knowing is reading."""
    from .kernel import _bytecode_normalize as bc

    code = fn.__code__
    if code.co_argcount < 2:
        return True
    name = code.co_varnames[1]
    if name in code.co_cellvars:
        return True
    return any(
        arg == name and op in (bc.LOAD_FAST, bc.LOAD_FAST_AND_CLEAR, bc.DELETE_FAST)
        for op, arg in bc.decode(code).instrs
    )


def _may_be_written(gap: Any) -> bool:
    """Whether the other way of compiling (``_idle_fills``) can write a
    fill into *gap*, which ends at an op in an arm of a branch (``gap.hi``
    has arms): only where nothing else of it is in an arm (as
    ``_idle_windows.kept`` says)."""
    lo = gap.lo
    if lo is not None and lo.arms:
        return False
    for event, _, _, _ in gap.inner:
        if event is not None and event.arms:
            return False
    return True


def _leading(gap: Any, part: tuple[int, int], rule: Any) -> bool:
    """Whether the idle part *part* of *gap* is before the qudit's first op
    and left alone for it by *rule* (``_idle_windows.kept``)."""
    from ._idle_windows import _ON_QUDIT

    return bool(
        gap.first
        and not rule.leading
        and not gap.repeats_op
        and not gap.read_before
        and not any(what in _ON_QUDIT and a < part[0] for _, a, _, what in gap.inner)
    )


def _reads_at_a_branch(
    rule: Any,
    found: dict[int, list[Any]],
    threshold: int,
    colours: tuple[dict[int, int], int] | None,
    target: Any,
    options: Any,
) -> bool:
    """Whether the fill of a qudit with a gap the other way of compiling
    can write (it ends at an op in an arm of a branch, ``_may_be_written``)
    does more than drive and wait in a window of that length: there only
    such a fill is written, by that way (``_idle_fills``). The fill is
    traced alone into such a window (``reads_at``; at one
    length for a fill that does not read its window's length). The answer
    is kept by the fill, the qudit, the length, the colour, the alignment
    and the system, while the guard it came with holds: for no, what that
    trace read, as a kernel's own guard."""
    per = getattr(rule, "per", None)
    chosen = _chosen(rule) if per is None else None
    system: Any = None
    for qudit, listed in found.items():
        if per is not None:
            if qudit not in per:
                continue
            own, cycles = per[qudit]
        elif chosen is not None and qudit not in chosen:
            continue
        else:
            own, cycles = rule, threshold
        fn = own.fill.__pulse_kernel_fn__
        entry = _READS.get(fn)
        if entry is None:
            entry = _READS[fn] = [_reads_window(fn), {}]
        by_length, known = entry
        if system is None:
            system = target.fingerprint
        colour = None if colours is None else colours[0].get(qudit)
        if not by_length:
            # One answer for every length of the qudit's windows.
            held = known.get((system, qudit, None, colour, own.align))
            if held is not None and held[0] is False and held[1].check():
                continue
        writable = [
            gap for gap in listed if gap.hi is not None and gap.hi.arms and _may_be_written(gap)
        ]
        if not writable:
            continue
        if by_length:
            lengths = {
                b - a
                for gap in writable
                for a, b in gap.idle()
                if b - a >= cycles and not _leading(gap, (a, b), own)
            }
            if not lengths:
                continue
        else:
            # Its trace is the same at every length: traced at the
            # threshold's, once for the qudit, where it has such a window
            # (a fill that only drives is not traced for a qudit without).
            if not any(
                b - a >= cycles and not _leading(gap, (a, b), own)
                for gap in writable
                for a, b in gap.idle()
            ):
                continue
            lengths = {cycles}
        for length in sorted(lengths):
            key = (system, qudit, length if by_length else None, colour, own.align)
            held = known.get(key)
            if held is None or not held[1].check():
                held = known[key] = reads_at(
                    rule, fn, target.qudits[qudit], length, colours, target, options
                )
            if held[0]:
                return True
    return False


class _ProbedError(Exception):
    """The trace of a probe (``reads_at``) has ended: nothing more of it
    is compiled."""


class _ProbeTracer:
    """Ends the probe's compilation once its trace, the fill written at its
    end included, is done."""

    __slots__ = ()

    def trace(self, prog: Any) -> Any:
        super().trace(prog)  # type: ignore[misc]
        raise _ProbedError


_PROBED: dict[type[Any], type[Any]] = {}


class _ProbeSites(Sites):
    """``Sites`` of a probe: its tracer stops once the trace is done, and
    the trace's builder is kept (``builder``), for what the trace read."""

    builder: Any = None

    def attach(self, builder: Any, tracer: type[PulseIREmitter] | None) -> type[PulseIREmitter]:
        self.builder = builder
        sited = super().attach(builder, tracer)
        probed = _PROBED.get(sited)
        if probed is None:
            probed = _PROBED[sited] = type(
                f"Probe{sited.__name__}", (_ProbeTracer, sited), {"__slots__": ()}
            )
        return probed


# The kernel a probe traces: the qudit's drive line, then the fill.
_PROBE_KERNEL: list[Any] = []


def _probe_kernel() -> Any:
    if not _PROBE_KERNEL:
        from .kernel.decorator import kernel
        from .ops import get_drive_line

        @kernel
        def idle_probe(qudit):  # type: ignore[no-untyped-def]
            get_drive_line(qudit)

        _PROBE_KERNEL.append(idle_probe)
    return _PROBE_KERNEL[0]


def reads_at(
    rule: Any,
    fn: Any,
    qudit: Any,
    window: int,
    colours: tuple[dict[int, int], int] | None,
    target: Any,
    options: Any,
) -> tuple[bool, Any]:
    """Whether *rule*'s fill (of function *fn*), traced alone into a window
    of *window* cycles on *qudit* (a qudit of *target*) as ``specialize``
    traces it, does more than drive and wait: it raises ``NotPlainError``
    exactly there. The trace is all that is made; an error of the fill
    there says nothing of more, and is the answer no. With the answer, the
    guard it holds while, built from what the trace read, as a kernel's
    own (an impure trace's never holds)."""
    from .kernel._guard import build_guard

    planned = Plan()
    planned.add("end", 0, qudit.index, [("fill", window)], ())
    sites = _ProbeSites(planned, rule)
    sites.colours = colours
    answer = False
    try:
        _probe_kernel()._specialize((qudit,), target, options.traced(sites))
    except NotPlainError:
        answer = True
    except Exception:  # noqa: BLE001 (the trace's own end, or an error of the fill)
        pass
    # Either answer is kept while what the trace read holds.
    builder = sites.builder
    if builder is None:
        return answer, build_guard(fn, impure=True)
    return answer, build_guard(
        fn,
        impure=builder.impure,
        dict_items=builder.dict_items,
        dict_whole=builder.dict_whole,
    )


def specialize_idle(
    wrapper: Any,
    values: tuple[Any, ...],
    target: Any,
    options: Any,
    raised: CompilationError | None = None,
) -> Any:
    """``_idle._IdleKernel._specialize`` once a fill was found to do more
    than drive and wait (this module is loaded): ``specialize``'s program,
    unless the fill was seen to read out (``_seen_reading``) or does so
    here (``NotPlainError``), where it is compiled the other way
    (``_idle_fills._handed_over``). *raised* is what ``specialize`` raised
    as this module was loaded: any other error is raised as it is."""
    if raised is not None:
        if raised.__class__ is not NotPlainError:
            raise raised
        branch = raised.branch
    elif _seen_reading(options):
        branch = True
    else:
        try:
            return specialize(wrapper._kernel, values, target, options)
        except NotPlainError as error:
            branch = error.branch
    # The fill does more than drive and wait: compiled the other way.
    from ._idle_fills import _handed_over

    return _handed_over(wrapper, values, target, options, branch)


def hand_over_at_a_branch(
    rule: Any,
    found: dict[int, list[Any]],
    threshold: int,
    colours: tuple[dict[int, int], int] | None,
    target: Any,
    options: Any,
) -> None:
    """Raise ``NotPlainError`` (``branch``) where the fill of a window next
    to an arm of a branch does more than drive and wait there
    (``_reads_at_a_branch``): ``specialize`` hands the program over."""
    if _reads_at_a_branch(rule, found, threshold, colours, target, options):
        at_a_branch = NotPlainError()
        at_a_branch.branch = True
        raise at_a_branch
