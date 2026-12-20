# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks of a module's variable lengths, which bind runs on every call's
values: its waits and its waveforms whose lengths floats set, and the sigmas
floats set. Only a kernel with such a length or sigma loads them."""

from __future__ import annotations

import functools
import marshal
import math
import re
from collections.abc import Sequence
from types import FunctionType
from typing import Any

from ._errors import InvalidValueError, _hide
from .kernel.ir_builder import MAX_CYCLES, _SymbolicNumber

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# Longest wait a call may ask for: lengths stay exact in a float.
_MAX_WAIT_CYCLES = MAX_CYCLES

# ``PulseModule.program_length()``, with the loops and ifs around the waits
# when one is in an if.
_Length = tuple[int, int, int, Sequence[int]] | tuple[int, int, int, Sequence[int], Sequence[int]]

# Python compiles a chain of ``+`` one level deeper per term, and fails with
# a RecursionError past some thousands of terms: a longer sum adds its terms
# in groups of this many.
_SUM_TERMS = 32


def _summed(terms: Sequence[str]) -> str:
    """The sum of *terms*, expressions of the call's values ``a``, added left
    to right as ``t0 + t1 + ...`` adds them, as an expression that nests no
    deeper with more terms: past ``_SUM_TERMS`` terms, each group after the
    first adds its terms to the sum so far, held in ``_s``."""
    if len(terms) <= _SUM_TERMS:
        return " + ".join(terms)
    more = _SUM_TERMS - 1
    groups = [" + ".join(terms[:_SUM_TERMS])]
    groups.extend(
        " + ".join(["_s", *terms[at : at + more]]) for at in range(_SUM_TERMS, len(terms), more)
    )
    return f"({', '.join(f'_s := {group}' for group in groups)})[-1]"


@functools.lru_cache(maxsize=1024)
def _computed(source: str) -> Any:
    """The length *source* computes from the call's values ``a``, compiled
    once for all its waits: every wait of one float has the same source."""
    return eval(f"lambda a: {source}", {"__builtins__": {}})


def note_sigma(builder: Any, name: str, value: Any) -> None:
    """Note on *builder* the sigma *value* of a *name* waveform, which float
    arguments set: each call checks that it is positive and finite. A value
    a measured if chose is each of its values, any of which a run may take.
    One that is not ``+ - * /`` of them specializes on them, as before."""
    from .kernel.ir_builder import Selection, is_arithmetic, is_symbolic

    if isinstance(value, Selection):
        note_sigma(builder, name, value.then)
        note_sigma(builder, name, value.other)
    elif is_symbolic(value) and is_arithmetic(value):
        sigmas = builder.sigmas
        if sigmas.__class__ is tuple:
            # The builder's first: a list of its own, added to in place.
            builder.sigmas = sigmas = []
        sigmas.append((name, value))


def _sigma_tests(
    kernel: str, sigmas: Sequence[tuple[str, Any]]
) -> tuple[tuple[str, str, str, str, tuple[int, ...]], ...]:
    """(kernel, waveform, text, source, the positions of the arguments it
    reads) of each of *sigmas*, once."""
    from .kernel.ir_builder import arithmetic_source, arithmetic_text

    tests = dict.fromkeys(
        (kernel, name, arithmetic_text(value), str(arithmetic_source(value)))
        for name, value in sigmas
    )
    return tuple(
        (*test, tuple(sorted({int(i) for i in re.findall(r"a\[(\d+)\]", test[3])})))
        for test in tests
    )


def _check_sigmas(
    sigmas: Sequence[tuple[str, str, str, str, tuple[int, ...]]], values: Sequence[float]
) -> None:
    """Raise ``InvalidValueError`` for the first of *sigmas* (a
    ``_WaitLengths``' tests) that *values* do not make positive and finite.
    Its own function: ``check``, which every call with variable lengths
    runs, holds no closure."""
    for kernel, name, text, source, positions in sigmas:
        try:
            sigma = _computed(source)(values)
        except ZeroDivisionError:
            sigma = math.nan
        # An infinite argument it reads is reported by name where the
        # module is used; any other gives no reason to pass it.
        if not 0 < sigma < math.inf and not any(math.isinf(values[i]) for i in positions):
            raise InvalidValueError(
                f"{kernel}(): {name} sigma must be positive and finite, got {text} = {sigma}"
            )


def sigma_positions(checks: Any) -> tuple[int, ...]:
    """The positions of the float arguments the sigmas of *checks* (a
    ``_WaitLengths``) are computed from."""
    return tuple(sorted({i for *_, positions in checks.sigmas for i in positions}))


class _WaitLength:
    """A wait whose length the module computes from its float arguments.

    The call's values give its length, rounded to the nearest cycle with ties
    up as the module rounds it, and checked against its bounds before the
    call runs. For a length that also takes answers of classical calls this
    is its float part, the length with its answers at 0, which *text* names:
    it has no lowest length (*lowest* is None) and must be finite and at most
    the highest, since the run clamps the whole length to the bounds.
    """

    __slots__ = ("source", "length", "lowest", "highest", "text", "kernel")

    def __init__(
        self,
        expression: Any,
        lowest: int | None,
        highest: int,
        kernel: str,
        text: str | None = None,
    ) -> None:
        from .kernel.ir_builder import arithmetic_source, arithmetic_text

        self.source = arithmetic_source(expression)
        self.length = _computed(self.source)
        self.lowest = lowest
        self.highest = None if highest < 0 else highest
        self.text = arithmetic_text(expression) if text is None else text
        self.kernel = kernel

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt_wait, (self.source, self.lowest, self.highest, self.text, self.kernel))

    def check(self, values: Sequence[float]) -> None:
        """Raise ``InvalidValueError`` saying why the length is not allowed."""
        try:
            x = self.length(values)
        except ZeroDivisionError:
            x = math.nan
        if not math.isfinite(x):
            raise InvalidValueError(
                f"{self.kernel}(): the wait length {self.text} is {x!r}; it must be a "
                "finite number of clock cycles"
            )
        cycles = math.floor(x + 0.5)
        if self.lowest is None:
            if self.highest is not None and cycles > self.highest:
                raise InvalidValueError(
                    f"{self.kernel}(): the wait length {self.text} = {x!r} rounds to "
                    f"{cycles} clock cycles, above its highest length {self.highest}"
                )
            return
        if cycles < 0 and self.lowest == 0:
            raise InvalidValueError(
                f"{self.kernel}(): the wait length {self.text} = {x!r} rounds to "
                f"{cycles} clock cycles; a wait cannot be negative"
            )
        highest = _MAX_WAIT_CYCLES if self.highest is None else self.highest
        if not self.lowest <= cycles <= highest:
            bounds = (self.lowest, self.highest)
            raise InvalidValueError(
                f"{self.kernel}(): the wait length {self.text} = {x!r} rounds to "
                f"{cycles} clock cycles, outside its bounds {bounds!r}"
            )


class WaveformLengthValue(_SymbolicNumber):
    """A length of a *name* waveform that the packed builder writes, as an
    integer operand of its op: its duration, or with *width* (a flat top)
    gaussian_square's edge, ``(duration - width) // 2``. Either may be
    computed from float arguments, or be an int.

    The builder takes its value id with ``length_vid``: rounded to the
    nearest cycle, as a wait's length is, and without specializing on the
    arguments, so the module is scheduled with each call's values, and each
    call checks the length as a compile with them would
    (``WaveformLength``). A length that is not ``+ - * /`` of float
    arguments and numbers specializes on them, as before."""

    __slots__ = ("duration", "name", "width")

    def __init__(self, name: str, duration: Any, width: Any = None) -> None:
        self.name = name
        self.duration = duration
        self.width = width

    # Any: a ParameterExpression in the base class, which this is not.
    def __sub__(self, width: Any) -> Any:
        # duration - width, of gaussian_square's edge: either one may be this.
        if width.__class__ is WaveformLengthValue:
            width = width.width
        return WaveformLengthValue(self.name, self.duration, width)

    def __rsub__(self, duration: Any) -> Any:
        return WaveformLengthValue(self.name, duration, self.width)

    def __floordiv__(self, two: Any) -> Any:
        return self

    def length_vid(self, builder: Any) -> int:
        from .kernel.ir_builder import ParameterExpression, is_arithmetic

        value, width = self.duration, self.width
        if vars(builder).get("specializes_lengths") or _spaces_updates(builder):
            # Idle replacement reads a schedule, and a controller that spaces
            # its updates spaces the compiled one: specialized, as before.
            value = value if width is None else (value - width) // 2
            return builder._get_numeric_vid(value, "i64")  # type: ignore[no-any-return]
        if width is None:
            if not is_arithmetic(value):
                return builder._get_numeric_vid(value, "i64")  # type: ignore[no-any-return]
        elif not (is_arithmetic(value) and is_arithmetic(width)):
            edge = (value - width) // 2
            return builder._get_numeric_vid(edge, "i64")  # type: ignore[no-any-return]
        # Computed in floats and rounded once, as a wait's length: an
        # integer operation of the arguments would specialize on them. Each
        # call checks that both lengths are whole cycles and differ by an
        # even number, so the edge rounds to their difference's half.
        cycles = value if width is None else (value - width) * 0.5
        rounded = ParameterExpression("cast", ParameterExpression("add", cycles, 0.5), dtype="i64")
        vid: int = builder._get_numeric_vid(rounded, "i64", specializes=False)
        builder.variable_waits.append(WaveformLength(self.name, value, width))
        builder.waveform_lengths = True
        if builder.wait_grids is not None:
            builder.wait_grids.append(1)
        return vid


def _spaces_updates(builder: Any) -> bool:
    """Whether a controller of *builder*'s control system spaces the updates
    of its buses (``Controller.space_updates``): compile spaces the schedule
    it makes, which a call's schedule would not be."""
    machine = getattr(builder, "machine", None)
    if machine is None:
        return False
    system = machine._system
    given = (machine.controller,) if system is None else system.controllers
    return any(c is not None and c.space_updates and c.update_buses for c in given)


# A waveform length within _WHOLE cycles of a whole number of them is that
# number: a time converts to cycles exactly when the kernel is compiled for
# a value, and in floats when the value is a call's. To _WHOLE is added what
# the float of a length that large may be off by (4 units in its last
# place, x * 2**-50), up to _ULPS_AT_MOST: never near half a cycle.
_WHOLE = 1e-9
_ULPS = 2.0**-50
_ULPS_AT_MOST = 1e-3


class WaveformLength:
    """A waveform whose length the module computes from its float
    arguments: *name*'s duration in cycles, and for gaussian_square its flat
    top *width* (an expression, or an int).

    The module rounds each to the nearest cycle and is scheduled with each
    call's values. A call is checked as a compile with its values would be:
    each length a whole number of cycles, the duration at least 1 cycle and
    at most 2**53, and gaussian_square's flat top shorter than its duration
    by an even number of cycles, so that its two edges are equal.
    """

    __slots__ = ("name", "source", "length", "text", "width", "width_text", "kernel")

    def __init__(self, name: str, duration: Any, width: Any = None) -> None:
        from .kernel.ir_builder import arithmetic_source, arithmetic_text

        def source(value: Any) -> str:
            # A length a number gives (an int), or one the arguments do.
            return repr(value) if value.__class__ is int else str(arithmetic_source(value))

        self.name = name
        self.source = source(duration)
        self.text = arithmetic_text(duration)
        self.width = None if width is None else source(width)
        self.width_text = None if width is None else arithmetic_text(width)
        self.length = _computed(f"({self.source}, {self.width or 0})")
        self.kernel = ""

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuilt_waveform,
            (self.name, self.source, self.text, self.width, self.width_text, self.kernel),
        )

    def test(self) -> str:
        """The test of ``_WaitLengths.ok`` for this length."""
        tests = [_whole_test(self.source, 1)]
        if self.width is not None:
            tests.append(_whole_test(self.width, 0))
            # An even difference of whole lengths, the flat top the shorter.
            duration = f"(({self.source}) + 0.5) // 1"
            width = f"(({self.width}) + 0.5) // 1"
            tests.append(f"{width} < {duration} and ({duration} - {width}) % 2 == 0")
        return " and ".join(tests)

    def check(self, values: Sequence[float]) -> None:
        """Raise ``InvalidValueError`` saying why the length is not allowed."""
        try:
            x, w = self.length(values)
        except ZeroDivisionError:
            x = w = math.nan
        duration = self._cycles(x, f"{self.name} length {self.text}", 1)
        if self.width_text is None:
            return
        width = self._cycles(w, f"{self.name} flat top {self.width_text}", 0)
        if width >= duration or (duration - width) % 2:
            rule = (
                "the flat top must be shorter than the length"
                if width >= duration
                else "their difference must be even, so that its two edges are equal"
            )
            top = self.width_text
            if top != str(width):
                top = f"{top} = {width}"
            raise InvalidValueError(
                f"{self.kernel}(): the {self.name} length {self.text} is {duration} clock "
                f"cycles and its flat top {top}; {rule}"
            )

    def _cycles(self, x: float, what: str, least: int) -> int:
        """*x*, the value of *what*, as a whole number of cycles from *least*
        to 2**53, or the error saying why it is not one."""
        if not math.isfinite(x):
            raise InvalidValueError(
                f"{self.kernel}(): the {what} is {x!r}; it must be a finite number of clock cycles"
            )
        cycles = math.floor(x + 0.5)
        if abs(x - cycles) > _WHOLE + min(abs(x) * _ULPS, _ULPS_AT_MOST):
            rule = "a waveform lasts a whole number of cycles"
        elif cycles < least:
            rule = "a waveform lasts at least 1 cycle" if least else "a flat top cannot be negative"
        elif cycles > MAX_CYCLES:
            rule = "a waveform lasts at most 2**53 cycles"
        else:
            return cycles
        raise InvalidValueError(f"{self.kernel}(): the {what} = {x!r} clock cycles; {rule}")


def _whole_test(source: str, least: int) -> str:
    """The test that *source* is a whole number of cycles from *least* to
    MAX_CYCLES, as ``WaveformLength._cycles`` takes it (NaN fails it)."""
    # No builtins: from -0.5 up, abs(x) * _ULPS is at most that of x + 1.
    x, cycles = f"({source})", f"(({source}) + 0.5) // 1"
    ulps = f"({x} + 1.0) * {_ULPS!r}"
    whole = f"({_WHOLE!r} + ({ulps} if {ulps} < {_ULPS_AT_MOST!r} else {_ULPS_AT_MOST!r}))"
    return f"{least} <= {cycles} <= {MAX_CYCLES} and -{whole} <= {x} - {cycles} <= {whole}"


def _rebuilt_waveform(
    name: str, source: str, text: str, width: str | None, width_text: str | None, kernel: str
) -> WaveformLength:
    shape = WaveformLength.__new__(WaveformLength)
    shape.name = name
    shape.source = source
    shape.text = text
    shape.width = width
    shape.width_text = width_text
    shape.length = _computed(f"({source}, {width or 0})")
    shape.kernel = kernel
    return shape


class _WaitLengths:
    """The variable waits of a module, checked together on every call, and
    with them the program's length: (its cycles op after op with each wait
    at its lowest length, the most it may last so, 1 if a controller's
    longest program sets that, how often each wait with a lowest length
    runs, and when one is in an if the loops and ifs around them), as
    ``PulseModule.program_length()`` gives it. Under a controller's longest
    program the most it may last op after op is that length times the lines
    the program takes: past it no schedule fits, and within it the schedule
    of each call is checked. With them, its waveforms whose lengths floats
    set (``shapes``), each checked as ``WaveformLength.check`` says; the
    program's length counts none of them, and each call's schedule its
    own. And the sigmas floats set (``sigmas``), each positive and finite:
    a module with such sigmas and no variable length has a
    ``_SigmaChecks``."""

    __slots__ = ("length", "ok", "shapes", "sigmas", "waits")

    # By wait, the steps of the lengths a controller with a coarser clock
    # than the program's can time (none: every length).
    grids: tuple[int, ...] = ()

    def __init__(
        self,
        waits: Sequence[tuple[Any, ...]],
        kernel: str,
        grids: Sequence[int] = (),
        length: _Length | None = None,
        shapes: Sequence[WaveformLength] = (),
        sigmas: Sequence[tuple[str, Any]] = (),
    ) -> None:
        self.sigmas = _sigma_tests(kernel, sigmas) if sigmas else ()
        self.waits = tuple(
            _WaitLength(wait[0], wait[1], wait[2], kernel, wait[3] if len(wait) > 3 else None)
            for wait in waits
        )
        self.length = length
        for shape in shapes:
            shape.kernel = kernel
        self.shapes = tuple(shapes)
        # The program's length within the most it may last, tested on its
        # own unless the waits' bounds already keep it there, or the one
        # wait it depends on has a highest length that does.
        highest = {id(w): _highest(w) for w in self.waits}
        # The program's length with the call's lengths, when it is tested.
        lasts = None
        timed = self._timed()
        if timed:
            assert length is not None
            cycles, most, _, repeats = length[:4]
            spare = most - cycles
            runs = [(w, w.lowest or 0, r) for w, r in zip(timed, repeats, strict=True) if r]
            if sum(r * (highest[id(w)] - lowest) for w, lowest, r in runs) > spare:
                if len(length) > 4:
                    lasts = _longer_in_ifs(timed, length[4], cycles)
                elif len(runs) == 1:
                    ((w, lowest, r),) = runs
                    highest[id(w)] = lowest + spare // r
                else:
                    lasts = _summed(
                        [str(cycles)]
                        + [
                            f"{r} * (({w.source} + 0.5) // 1 - {w.lowest})"
                            for w, r in zip(timed, repeats, strict=True)
                        ]
                    )
        # floor(x + 0.5) is in [lowest, highest] exactly when
        # lowest <= x + 0.5 < highest + 1, which NaN fails; without a lowest,
        # -1e400 (minus infinity) < x + 0.5 also fails for minus infinity.
        tests = [
            f"{'-1e400 <' if w.lowest is None else f'{w.lowest} <='} {w.source} + 0.5 < "
            f"{highest[id(w)] + 1}"
            for w in self.waits
        ]
        if grids:
            tests.extend(
                f"({w.source} + 0.5) // 1 % {grid} == 0"
                for w, grid in zip(self.waits, grids, strict=True)
                if w.lowest is not None and grid > 1
            )
        if lasts is not None:
            tests.append(f"{lasts} <= {most}")
        tests.extend(shape.test() for shape in self.shapes)
        # 1e400 is infinity; NaN fails the test.
        tests.extend(f"0 < ({sigma[3]}) < 1e400" for sigma in self.sigmas)
        # Each test once, where it first comes: waits of one length and
        # bounds pass or fail it together, so the others add nothing.
        self.ok = _computed(" and ".join(dict.fromkeys(tests)) or "True")

    def _timed(self) -> tuple[_WaitLength, ...]:
        """The waits the program's length counts at their lowest length."""
        if self.length is None or not self.length[3]:
            return ()
        return tuple(w for w in self.waits if w.lowest is not None)

    def __reduce__(self) -> tuple[Any, ...]:
        # The check as compiled: the stamp of the pickle names the Python
        # whose marshal format wrote it.
        check = marshal.dumps(self.ok.__code__)
        return (
            _rebuilt_wait_lengths,
            (type(self), self.waits, self.grids, check, self.length, self.shapes, self.sigmas),
        )

    def check(self, values: Sequence[float]) -> None:
        try:
            if self.ok(values):
                return
        except ZeroDivisionError:
            pass
        for shape in self.shapes:
            shape.check(values)
        for wait in self.waits:
            wait.check(values)
        if self.sigmas:
            _check_sigmas(self.sigmas, values)
        for wait, grid in zip(self.waits, self.grids, strict=False):
            cycles = math.floor(wait.length(values) + 0.5)
            if wait.lowest is not None and cycles % grid:
                lower = cycles // grid * grid
                raise InvalidValueError(
                    f"{wait.kernel}(): the wait length {wait.text} rounds to {cycles} clock "
                    f"cycles; its line moves in timesteps of {grid} cycles, and "
                    f"{cycles} cycles isn't a whole number of timesteps: the nearest "
                    f"lengths are {lower} and {lower + grid}"
                )
        timed = self._timed()
        if timed:
            assert self.length is not None
            cycles, most, controller, repeats = self.length[:4]
            if len(self.length) > 4:
                longer = _longer_in_ifs(timed, self.length[4])
                cycles += eval(f"lambda a: {longer}", {"__builtins__": {}})(values)
            else:
                for wait, runs in zip(timed, repeats, strict=False):
                    assert wait.lowest is not None
                    cycles += runs * (math.floor(wait.length(values) + 0.5) - wait.lowest)
            if cycles > most:
                kernel = timed[0].kernel
                if controller:
                    # No schedule of it fits: the call's schedule refuses
                    # it, in the words of every program past the limit.
                    return
                raise InvalidValueError(
                    f"{kernel}(): with these wait lengths the program lasts more than 2**60 "
                    "cycles, more than a schedule counts"
                )


class _SigmaChecks(_WaitLengths):
    """The ``waits`` of a module with sigmas that floats set and no
    variable length: bind checks the sigmas as it checks any waits, and it
    is false, as a module without variable lengths is to each reader that
    asks whether it has some (its calls are not scheduled again)."""

    __slots__ = ()

    def __bool__(self) -> bool:
        return False


class _GridWaitLengths(_WaitLengths):
    """Variable waits on lines that move in timesteps of more than one
    cycle (*grids*, by wait). Its own class keeps the grids off the waits of
    every module on one clock."""

    __slots__ = ("grids",)

    def __init__(
        self,
        waits: Sequence[tuple[Any, ...]],
        kernel: str,
        grids: Sequence[int],
        length: _Length | None = None,
        shapes: Sequence[WaveformLength] = (),
        sigmas: Sequence[tuple[str, Any]] = (),
    ) -> None:
        self.grids = tuple(grids)
        super().__init__(waits, kernel, self.grids, length, shapes, sigmas)


def _highest(wait: _WaitLength) -> int:
    return _MAX_WAIT_CYCLES if wait.highest is None else wait.highest


def _longer_in_ifs(
    timed: Sequence[_WaitLength], excess: Sequence[int], cycles: int | None = None
) -> str:
    """The cycles the lengths of *timed* add to the program's with each at
    its lowest, as an expression of the call's values ``a``, from the loops
    and ifs around them (``PulseModule.program_length()``): a loop adds its
    trips times its body's, an if what its longer arm lasts past the longer
    arm with the lowest lengths. Each region is a name assigned in turn, and
    each sum adds its terms in groups, so the expression nests no deeper
    with the program. With *cycles*, the program's length: *cycles* and
    those cycles, added in the order the length test adds them."""
    steps: list[str] = []
    at = 1

    def named(terms: list[str]) -> str:
        if not terms:
            return "0"
        k = len(steps)
        steps.append(f"(_v{k} := {_summed(terms)}) == _v{k}")
        return f"_v{k}"

    def body() -> list[str]:
        nonlocal at
        terms: list[str] = []
        while at < len(excess) and excess[at] not in (3, 4):
            kind = excess[at]
            if kind == 0:
                wait = timed[excess[at + 1]]
                at += 2
                terms.append(f"(({wait.source} + 0.5) // 1 - {wait.lowest})")
            elif kind == 1:
                trips = excess[at + 1]
                at += 2
                inner = named(body())
                at += 1
                terms.append(f"{trips} * {inner}")
            else:
                then, other = excess[at + 1], excess[at + 2]
                at += 3
                longer_then = named(body())
                longer_else = "0"
                if excess[at] == 4:
                    at += 1
                    longer_else = named(body())
                at += 1
                k = len(steps)
                steps.append(
                    f"(_t{k} := {then} + {longer_then}) == _t{k} and "
                    f"(_e{k} := {other} + {longer_else}) == _e{k}"
                )
                terms.append(f"(_t{k} if _t{k} >= _e{k} else _e{k}) - {max(then, other)}")
        return terms

    terms = body()
    if steps:
        longer = f"({' and '.join(steps)} and {_summed(terms) or '0'})"
        return longer if cycles is None else f"{cycles} + {longer}"
    if cycles is None:
        return _summed(terms) or "0"
    return _summed([str(cycles), *(terms or ["0"])])


def wait_lengths(
    waits: Sequence[Any],
    kernel: str,
    grid: int,
    grids: Sequence[int] | None = None,
    length: _Length | None = None,
    sigmas: Sequence[tuple[str, Any]] = (),
) -> _WaitLengths:
    """The checks of *waits*, each on *grid*, or on its own of *grids*, of
    the program's *length*, and of the *sigmas* floats set. Its waveform
    lengths (``WaveformLength``), which the trace lists with its waits, are
    checked on their own."""
    shapes = [wait for wait in waits if wait.__class__ is WaveformLength]
    if shapes:
        kept = [i for i, wait in enumerate(waits) if wait.__class__ is not WaveformLength]
        waits = [waits[i] for i in kept]
        if grids is not None:
            grids = [grids[i] for i in kept]
    if grids is not None:
        return _GridWaitLengths(waits, kernel, grids, length, shapes, sigmas)
    if grid == 1:
        return _WaitLengths(waits, kernel, (), length, shapes, sigmas)
    return _GridWaitLengths(waits, kernel, [grid] * len(waits), length, shapes, sigmas)


def _rebuilt_wait(
    source: str, lowest: int | None, highest: int | None, text: str, kernel: str
) -> _WaitLength:
    wait = _WaitLength.__new__(_WaitLength)
    wait.source = source
    wait.length = _computed(source)
    wait.lowest = lowest
    wait.highest = highest
    wait.text = text
    wait.kernel = kernel
    return wait


def _rebuilt_wait_lengths(
    cls: type[_WaitLengths],
    waits: tuple[_WaitLength, ...],
    grids: tuple[int, ...],
    check: bytes,
    length: _Length | None = None,
    shapes: tuple[WaveformLength, ...] = (),
    sigmas: tuple[tuple[str, str, str, str, tuple[int, ...]], ...] = (),
) -> _WaitLengths:
    lengths = cls.__new__(cls)
    lengths.waits = waits
    lengths.length = length
    lengths.shapes = shapes
    lengths.sigmas = sigmas
    if isinstance(lengths, _GridWaitLengths):
        lengths.grids = grids
    lengths.ok = FunctionType(marshal.loads(check), {"__builtins__": {}})
    return lengths
