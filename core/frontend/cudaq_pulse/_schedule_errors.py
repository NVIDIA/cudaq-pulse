# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The error for a schedule that cannot hold a limit its program declares.
Loaded when scheduling fails."""

import linecache
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from ._break_errors import WaitLines, refusals
from ._errors import CompilationError, Problem, TimingError, _hide
from ._units import Time, in_cycles
from .kernel._emitter import tracing_frames
from .kernel.packed_ir_builder import _RecordFinder

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# What scheduling says of each thing it refuses, after this heading: the
# place (ops built from a kernel have none), the message, and as notes the
# operation as the module holds it.
_HEADING = "pulse scheduling failed"
_PLACE = "  loc(unknown): "
_NOTE = "    note: "

_CYCLES = r"(-?\d+)"
# A call whose answer is due later than its function's reaction_deadline_ns
# allows.
_REACTION = re.compile(
    rf"^'(?P<symbol>[^']+)' cannot react in time: (?P<what>.*its answer is due {_CYCLES} cycles .*"
    rf"but reaction_deadline_ns allows {_CYCLES} \(slack -?\d+\)); (?P<fix>.*reaction_deadline_ns)$"
)
# A function whose answer is due later than its deadline_ns allows.
_DEADLINE = re.compile(
    rf"^'(?P<symbol>[^']+)' cannot meet its deadline: (?P<what>its answer is due {_CYCLES} cycles "
    rf"after the submission starts, but the deadline is {_CYCLES} \(slack -?\d+\)); "
    r"(?P<fix>raise deadline_ns)(?P<rest>, .*)$"
)
# A reaction_deadline_ns that nothing bounds.
_UNBOUNDED_REACTION = re.compile(
    r"^'(?P<symbol>[^']+)' (?P<what>has reaction_deadline_ns, but .*?); (?P<fix>.*)$"
)
# A kernel over its max_duration_cycles, or with a length nothing bounds.
_DURATION = re.compile(
    r"^(?P<what>(?:each call of )?kernel '[^']+' (?:takes|has) .*?max_duration_cycles=\d+.*?); "
    r"(?P<fix>.*)$"
)
# A loop that states its period (pulse.round_period) and cannot keep it, at
# its place: the kernel line that states the period, where it has one.
_PERIOD = re.compile(
    r"^  loc\((?:\"(?P<file>[^\"]*)\":(?P<line>\d+):\d+|unknown)\): "
    r"(?P<what>this loop states a period of \d+ cycles, and .*?)"
    r"(?:; (?P<fix>raise pulse\.period_cycles.*))?$"
)
# A request or an answer larger than a slot of its link.
_SLOT_BYTES = re.compile(
    r"^(?P<head>a request|an answer) of '(?P<symbol>[^']+)' (?P<what>takes \d+ bytes, but a slot "
    r"of link \d+ holds \d+)$"
)


def _diagnostics(text: str) -> list[str] | None:
    """The messages of *text*, the error of a failed schedule; ``None`` when
    it is not one, or not in the form the kernels' modules give."""
    lines = text.split("\n")
    if lines[0] != _HEADING or len(lines) < 2:
        return None
    messages: list[str] = []
    noted = False
    for line in lines[1:]:
        if line.startswith(_PLACE):
            messages.append(line[len(_PLACE) :])
            noted = False
        elif line.startswith(_NOTE) and messages:
            noted = True
        elif not noted:
            # Text that is neither a message nor the operation a note shows.
            return None
    return messages


def _reaction_cycles(ns: float, clock_ghz: float) -> int:
    """The cycles scheduling allows a ``reaction_deadline_ns`` of *ns*: the
    whole cycles within it."""
    return math.floor(ns * clock_ghz + 1e-9)


def _deadline_cycles(ns: float, clock_ghz: float) -> int:
    """The cycles scheduling allows a ``deadline_ns`` of *ns*: it ends with
    the cycle it falls in."""
    return max(0, math.ceil(ns * clock_ghz - 1e-9))


def _least_ns(due: int, clock_ghz: float, allowed: Any) -> str:
    """The least time in nanoseconds, in thousandths, that *allowed* gives
    *due* cycles or more."""
    low, high = 0, max(1, math.ceil(due / clock_ghz * 1000))
    while allowed(high / 1000, clock_ghz) < due:
        low, high = high, high * 2
    # *low* thousandths allow less than *due* (none allows no cycle).
    while high - low > 1:
        middle = (low + high) // 2
        if allowed(middle / 1000, clock_ghz) < due:
            low = middle
        else:
            high = middle
    return f"{high / 1000:.3f}".rstrip("0").rstrip(".")


class _CallSites(_RecordFinder):
    """Traces a kernel again to find where it submits the functions of
    ``symbols``: ``found`` has, by the name the module holds a function
    under, (file, line, the line's text) for each line that submits it."""

    symbols: frozenset[str] = frozenset()
    found: dict[str, list[tuple[str, int, str]]] | None = None

    def classical_submit(self, index: int, operands: list[int]) -> int:
        symbol = self.classical[index].name
        found = self.found
        if symbol in self.symbols and found is not None:
            frames = tracing_frames()
            if frames:
                prog, at = frames[0]
                filename, lineno, *_ = prog.location(at)
                if lineno:
                    site = (filename, lineno, linecache.getline(filename, lineno).strip())
                    sites = found.setdefault(symbol, [])
                    if site not in sites:
                        sites.append(site)
        return super().classical_submit(index, operands)


def _call_sites(
    symbols: set[str], fn: Any, trace_args: Sequence[Any], builder: Any
) -> tuple[dict[str, list[tuple[str, int, str]]], bool]:
    """Where the kernel submits each function of *symbols*: (file, line,
    the line's text), each line once, by the name the module holds the
    function under; and whether those are all its lines. Found by tracing
    the kernel again, without its host code: a trace that ends at host code,
    or with an error, has the lines before that only."""
    found: dict[str, list[tuple[str, int, str]]] = {}
    if not symbols:
        return found, True
    try:
        finder = builder.finder(-1, _CallSites)
        finder.symbols = frozenset(symbols)
        finder.found = found
        whole = finder.locate(fn, trace_args) and finder.host_frames is None
    except Exception:
        whole = False
    return found, whole


# A loop whose tone changes, made once their answers are in, cross the free
# time of their line with no block of rounds that repeats; or whose first
# rounds, taken off where a change is made elsewhere, are too many.
_CROSSING = re.compile(
    r"^the (?P<kind>shift_frequency|set_frequency|shift_phase|set_phase)"
    r"(?: of an answer of @(?P<symbol>\S+))?"
    r"(?P<loops>(?: in a loop (?:of \d+ rounds|whose rounds are known only as it runs))+), "
    r"(?P<what>made (?:once its value is in|where its tone is free), .*?): "
    r"(?P<fix>shorten the loop or restructure it)$"
)
# Each kind's op and the attribute that holds its value.
_RETUNE_KINDS = {
    "shift_frequency": ("pulse.shift_frequency", "freq_hz"),
    "set_frequency": ("pulse.set_frequency", "freq_hz"),
    "shift_phase": ("pulse.shift_phase", "phase_rad"),
    "set_phase": ("pulse.set_phase", "phase_rad"),
}
_RETUNE_VALUES = dict(_RETUNE_KINDS.values())


class _Retunes(_RecordFinder):
    """Traces a kernel again to find its tone changes whose value is
    known only as the program runs: ``found`` has, in the order the kernel
    makes them, each one's op kind, the function whose answer it takes
    (``None`` for a value computed from one), and its (file, line)."""

    found: list[tuple[str, str | None, str, int]] | None = None
    answers: dict[int, str] | None = None

    def classical_wait(
        self, index: int, future: int, dtypes: list[str], timeout_ns: float | None
    ) -> list[Any]:
        values = super().classical_wait(index, future, dtypes, timeout_ns)
        if self.answers is not None:
            for value in values:
                self.answers[value.vid] = self.classical[index].name
        return values

    def emit(
        self,
        kind: str,
        operands: tuple[Any, ...] = (),
        result_types: tuple[str, ...] = (),
        attrs: dict[str, Any] | None = None,
    ) -> Any:
        found = self.found
        if found is not None and kind in _RETUNE_VALUES:
            from .kernel.ir_builder import AnswerValue, is_symbolic

            value = (attrs or {}).get(_RETUNE_VALUES[kind])
            if is_symbolic(value):
                frames = tracing_frames()
                if frames:
                    prog, at = frames[0]
                    filename, lineno, *_ = prog.location(at)
                    symbol = None
                    if isinstance(value, AnswerValue) and self.answers is not None:
                        symbol = self.answers.get(value.vid)
                    found.append((kind, symbol, filename, lineno or 0))
        return super().emit(kind, operands, result_types, attrs)


def _crossing_problems(
    messages: list[str], fn: Any, trace_args: Sequence[Any], builder: Any
) -> dict[int, Problem]:
    """For each of *messages* (by its index) that refuses a loop whose tone
    changes cross the free time of their line: the problem, at the kernel
    line of its change, found by tracing the kernel again, where one line
    makes such a change of that kind and that function's answer."""
    matched = {at: m for at, message in enumerate(messages) if (m := _CROSSING.match(message))}
    if not matched:
        return {}
    names = {f.name: f.base_name for f in builder.classical}
    found: list[tuple[str, str | None, str, int]] = []
    try:
        finder = builder.finder(-1, _Retunes)
        finder.found = found
        finder.answers = {}
        finder.locate(fn, trace_args)
    except Exception:
        found = []
    problems: dict[int, Problem] = {}
    for at, match in matched.items():
        symbol = match["symbol"]
        called = names.get(symbol, symbol) if symbol else None
        what = (
            f"the {match['kind']}"
            + (f" of an answer of '{called}'" if called else "")
            + f"{match['loops']}, {match['what']}"
        )
        lines = {
            (file, line)
            for kind, by, file, line in found
            if line
            and kind == _RETUNE_KINDS[match["kind"]][0]
            and (symbol is None or by in (None, symbol))
        }
        problem = Problem(what, fix=match["fix"])
        if len(lines) == 1:
            ((file, line),) = lines
            problem = Problem(
                what,
                fix=match["fix"],
                file=file,
                line=line,
                source=linecache.getline(file, line).strip(),
            )
        problems[at] = problem
    return problems


def declared_limit_error(
    text: str,
    kernel: str,
    fn: Any,
    trace_args: Sequence[Any],
    builder: Any,
    clock_ghz: float,
) -> CompilationError | None:
    """The error for *text*, what scheduling *kernel* failed with, when every
    message of it is a limit the program declares and cannot hold: a
    ``TimingError`` for timings, a ``CompilationError`` for the size of a
    link's slots; a ``CompilationError`` too for a value of one round of a
    loop that the program reads after it. ``None`` for any other failure,
    which stays as it is."""
    if "does not dominate this use" in text:
        return _value_of_a_loop_round_error(kernel)
    periods = _stated_periods(text)
    if periods:
        return _stated_period_error(periods, kernel, clock_ghz)
    messages = _diagnostics(text)
    if not messages:
        return None
    # Each refusal of a loop whose tone changes cross is parsed on its own,
    # whatever else the schedule refuses with it.
    crossings = _crossing_problems(messages, fn, trace_args, builder)
    if len(crossings) == len(messages):
        unique: list[Problem] = []
        for problem in crossings.values():
            if problem not in unique:
                unique.append(problem)
        return CompilationError(
            f"kernel '{kernel}' cannot be scheduled", problems=unique, code="runtime_value"
        )
    names = {f.name: f.base_name for f in builder.classical}

    def called_as(symbol: str) -> str:
        return names.get(symbol) or symbol

    # The cycles the latest answer of each function is due after, by the
    # limit it misses: what fits that one fits every call of the function.
    # By the name the kernel calls it: the versions a function is compiled
    # to, one per size of its request, share its limit.
    latest: dict[tuple[str, Any], int] = {}
    for message in messages:
        for form, allowed in ((_REACTION, _reaction_cycles), (_DEADLINE, _deadline_cycles)):
            if found := form.match(message):
                key = (called_as(found["symbol"]), allowed)
                latest[key] = max(latest.get(key, 0), int(found[3]))
    parsed: list[tuple[str | None, str, str, bool]] = []
    operations: dict[str, str] | None = None
    waits = WaitLines(fn, trace_args, builder)
    places: dict[int, tuple[str, int]] = {}
    ready: dict[int, Problem] = {}
    for index, message in enumerate(messages):
        timing = True
        if index in crossings:
            ready[len(parsed)] = crossings[index]
            parsed.append((None, "", "", False))
            continue
        if found := _REACTION.match(message):
            due = latest[called_as(found["symbol"]), _reaction_cycles]
            least = _least_ns(due, clock_ghz, _reaction_cycles)
            what = f"cannot react in time: {found['what']}"
            fix = f"{found['fix']} to {least} or more"
        elif found := _DEADLINE.match(message):
            due = latest[called_as(found["symbol"]), _deadline_cycles]
            least = _least_ns(due, clock_ghz, _deadline_cycles)
            what = f"cannot meet its deadline: {found['what']}"
            fix = f"{found['fix']} to {least} or more{found['rest']}"
        elif found := _UNBOUNDED_REACTION.match(message):
            what, fix = found["what"], found["fix"]
        elif found := _DURATION.match(message):
            # A wait that nothing bounds names its kernel line.
            if operations is None:
                operations = dict(refusals(text) or ())
            place = waits.of(operations.get(message, ""))
            if place is not None:
                places[len(parsed)] = place
            parsed.append((None, found["what"], found["fix"], True))
            continue
        elif found := _SLOT_BYTES.match(message):
            what, fix, timing = f"{found['head']} of {{}} {found['what']}", "", False
        else:
            return None
        parsed.append((found["symbol"], what, fix, timing))
    sites, whole = _call_sites({symbol for symbol, *_ in parsed if symbol}, fn, trace_args, builder)
    problems: list[Problem] = []
    timings = 0
    for at, (symbol, what, fix, timing) in enumerate(parsed):
        timings += timing
        if at in ready:
            if ready[at] not in problems:
                problems.append(ready[at])
            continue
        if symbol is None:
            if at in places:
                file, line = places[at]
                source = linecache.getline(file, line).strip()
                problems.append(Problem(what, fix=fix, file=file, line=line, source=source))
            else:
                problems.append(Problem(what, fix=fix))
            continue
        called = names.get(symbol, symbol)
        if timing:
            message = f"'{called}' {what}"
        else:
            # The size is that of the version the kernel's call compiles to.
            version = "" if called == symbol else f" (compiled as '{symbol}')"
            message = what.format(f"'{called}'{version}")
        lines = sites.get(symbol, [])
        if len(lines) == 1 and whole:
            file, line, source = lines[0]
            problems.append(Problem(message, fix=fix, file=file, line=line, source=source))
            continue
        if lines:
            # Which of its calls the message is about is not known.
            where = ", ".join(str(line) for _, line, _ in lines)
            where = f"line {where}" if len(lines) == 1 else f"lines {where}"
            others = "" if whole else ", and may be called on others"
            message = f"{message} (it is called at {where}{others})"
        problems.append(Problem(message, fix=fix))
    if timings == len(problems):
        one = "a timing" if timings == 1 else f"{timings} timings"
        return TimingError(f"kernel '{kernel}' cannot meet {one} it declares", problems=problems)
    if ready:
        return CompilationError(
            f"kernel '{kernel}' cannot be scheduled", problems=problems, code="runtime_value"
        )
    what = (
        "cannot hold the limits it declares" if timings else "does not fit the slots of its links"
    )
    return CompilationError(f"kernel '{kernel}' {what}", problems=problems, code="control_system")


def _stated_periods(text: str) -> list[re.Match[str]] | None:
    """The messages of *text*, a failed schedule, when each is of a loop that
    cannot keep the period it states; ``None`` otherwise."""
    lines = text.split("\n")
    if lines[0] != _HEADING or len(lines) < 2:
        return None
    found: list[re.Match[str]] = []
    noted = False
    for line in lines[1:]:
        if line.startswith("  loc("):
            match = _PERIOD.match(line)
            if match is None:
                return None
            found.append(match)
            noted = False
        elif line.startswith(_NOTE) and found:
            noted = True
        elif not noted:
            return None
    return found


# The period a refusal names: what one round needs, or what the rounds come
# out at. A period at least that long; the lanes may ask for more.
_LEAST = re.compile(r"(?:needs|to|for) (\d+)(?: \(| cycles apart)")


def _longer_period(cycles: int, clock_ghz: float) -> str:
    """The fix for a loop whose round needs *cycles*: in ns where six digits
    are that period exactly, else in cycles, which ``pulse.round_period``
    takes as well."""
    ns = f"{cycles / clock_ghz:g}"
    least = f"{ns} ns"
    if in_cycles(Time(float(ns)), clock_ghz) != (cycles, 1):
        least = f"{cycles} cycles ({least})"
    return f"raise its pulse.round_period() to at least {least}, or shorten the round"


def _stated_period_error(
    periods: list[re.Match[str]], kernel: str, clock_ghz: float
) -> CompilationError:
    """The error for loops that state a period (``pulse.round_period``) and
    cannot keep it, each named by the kernel line that states it; the fix
    names a period it needs at least, in ns of the program clock (*clock_ghz*)."""
    problems: list[Problem] = []
    for found in periods:
        fix = ""
        if found["fix"]:
            least = _LEAST.search(found["what"])
            fix = (
                _longer_period(int(least[1]), clock_ghz)
                if least
                else "raise its pulse.round_period() or shorten the round"
            )
        file, line = found["file"], int(found["line"] or 0)
        if file and line:
            source = linecache.getline(file, line).strip()
            problems.append(Problem(found["what"], fix=fix, file=file, line=line, source=source))
        else:
            problems.append(Problem(found["what"], fix=fix))
    one = "the period a loop states" if len(problems) == 1 else "the periods its loops state"
    error = CompilationError(
        f"kernel '{kernel}' cannot keep {one}", problems=problems, code="timing"
    )
    error._stated_periods = [  # type: ignore[attr-defined]
        (found["file"], int(found["line"] or 0), int(stated[1]))
        for found in periods
        if (stated := _STATED.search(found["what"]))
        and (_LEAST.search(found["what"]) or "one period apart" in found["what"])
    ]
    return error


_STATED = re.compile(r"states a period of (\d+) cycles")
_MULTIPLE = re.compile(r"state a multiple of (\d+)")
_NEEDS = re.compile(r"one round of it needs (\d+) \(\d+ more\)")


def with_least_periods(
    error: CompilationError,
    accepts: Callable[
        [dict[tuple[str, int], int], dict[tuple[str, int], dict[int, int]]], Exception | None
    ],
    clock_ghz: float,
) -> CompilationError:
    """*error*, a loop's stated period refused (``_stated_period_error``),
    naming each loop that cannot keep its period with the least period the
    program compiles with: the program is built again (*accepts*: ``None``
    where it compiles at the periods given, by each loop's kernel line, else
    its error; it counts the loops each line states in its second argument),
    the other loops at the least found for them. A period is a whole number
    of steps of the grid of the loop's lines. Loops one kernel line states
    (a round_period in a Python loop) share their period: the least is the
    one they all take, and the error says so."""
    loops: dict[tuple[str, int], tuple[int, int, Problem]] = {}

    def note(refused: CompilationError) -> bool:
        stated = getattr(refused, "_stated_periods", None) or []
        if len(stated) != len(refused.problems):
            return False
        added = False
        for (file, line, period), problem in zip(stated, refused.problems, strict=True):
            if not file or not line or (file, line) in loops:
                continue
            found = _LEAST.search(problem.message)
            need = max(int(found[1]) if found else period + 1, period + 1)
            loops[(file, line)] = (period, need, problem)
            added = True
        return added

    if not note(error):
        return error
    least = {key: need for key, (_, need, _) in loops.items()}
    seen: dict[tuple[str, int], dict[int, int]] = {}
    # Every loop refused, found where the others are at their need.
    for _ in range(16):
        refused = accepts(least, seen)
        if not isinstance(refused, CompilationError) or not note(refused):
            break
        least = {key: least.get(key, need) for key, (_, need, _) in loops.items()}
    for key, (period, need, _) in loops.items():

        def text(cycles: int, key: tuple[str, int] = key) -> Exception | None:
            return accepts({**least, key: cycles}, {})

        step = 1
        probe = text(need + 1)
        multiple = _MULTIPLE.search(str(probe)) if probe is not None else None
        if multiple:
            step = int(multiple[1])
        high = least[key]
        for _ in range(12):
            if text(high) is None:
                break
            high = (2 * high + step - 1) // step * step
        else:
            continue
        low = period
        while high - low > step:
            mid = (low + (high - low) // 2 + step - 1) // step * step
            if mid >= high:
                break
            if text(mid) is None:
                high = mid
            else:
                low = mid
        least[key] = high
    seen.clear()
    accepts(least, seen)
    problems = []
    for key, (period, _, problem) in loops.items():
        cycles = least[key]
        what = (
            f"this loop states a period of {period} cycles, and one round of it needs "
            f"{cycles} ({cycles - period} more)"
        )
        loops_here = max(seen.get(key, {}).values(), default=1)
        if loops_here > 1:
            what += f", the least all {loops_here} loops this kernel line states take"
        problems.append(
            Problem(
                what,
                fix=_longer_period(cycles, clock_ghz),
                file=problem.file,
                line=problem.line,
                source=problem.source,
            )
        )
    one = "the period a loop states" if len(problems) == 1 else "the periods its loops state"
    kernel = error.args[0].split("'")[1] if error.args[0].count("'") >= 2 else "kernel"
    out = CompilationError(f"kernel '{kernel}' cannot keep {one}", problems=problems, code="timing")
    out._stated_periods = [  # type: ignore[attr-defined]
        (key[0], key[1], period) for key, (period, _, _) in loops.items()
    ]
    return out


def _value_of_a_loop_round_error(kernel: str) -> CompilationError:
    """The error for a schedule that failed because an op reads a value
    made where the op cannot see it: the program the tracer built reads,
    after a loop it kept as a loop, a value of a measurement result made in
    one round of the loop's body, which ``not result`` kept in a name is."""
    return CompilationError(
        f"{kernel}(): the kernel tests, after a for loop that is compiled as one loop, a "
        "value made from a measurement result of the loop's body (such as `c = not m`, kept "
        "in a name), which this compiler cannot carry out of the loop yet; make the value "
        "after the loop from the result itself (`if not m:`), or compile with an "
        "unroll_threshold above the loop's count, which writes the loop out round by round",
        code="unsupported_construct",
    )
