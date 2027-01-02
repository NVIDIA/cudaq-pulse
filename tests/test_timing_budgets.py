# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timing budgets: ``@kernel(max_duration_cycles=...)`` bounds every
execution of a kernel, and ``@classical(reaction_deadline_ns=...)`` bounds how long
after its readouts a call's answer is due."""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import pytest

from tests._handles import Q, ladder_target


def cycle_of(budget: int | None, **options):
    @pulse.kernel(schedule="asap", max_duration_cycles=budget, **options)
    def cycle(q):
        d = get_drive_line(q)
        drive(d, gaussian(40, 0.1, 10.0))
        drive(d, gaussian(40, 0.1, 10.0))

    return cycle


def repeated(cycle, rounds: int = 1000):
    @pulse.kernel
    def program(q):
        for _ in range(rounds):
            cycle(q)

    return program


# ── max_duration_cycles ─────────────────────────────────────────────────


def test_a_called_kernel_within_its_budget_compiles_as_without_one():
    with_budget = repeated(cycle_of(80)).lower(Q[0])
    without = repeated(cycle_of(None)).lower(Q[0])
    assert with_budget.schedule == without.schedule


def test_a_called_kernel_over_its_budget_names_the_kernel_and_the_fix():
    with pytest.raises(
        RuntimeError,
        match=r"each call of kernel 'cycle' takes 80 cycles, more than "
        r"max_duration_cycles=79; let its operations overlap, shorten them or raise",
    ):
        repeated(cycle_of(79)).lower(Q[0])


def test_a_budget_needs_a_kernel_with_its_own_schedule():
    @pulse.kernel(max_duration_cycles=100)
    def inlined(q):
        d = get_drive_line(q)
        drive(d, gaussian(40, 0.1, 10.0))

    with pytest.raises(pulse.CompilationError, match=r'give it schedule="asap" or schedule="alap"'):
        repeated(inlined).lower(Q[0])


def test_flattening_a_budgeted_kernel_is_an_error():
    program = repeated(cycle_of(80))
    with pytest.raises(pulse.CompilationError, match="compile without flatten_schedules") as raised:
        pulse.compile(program, flatten_schedules=True).lower(Q[0])
    assert raised.value.code is pulse.ErrorCode.SCHEDULE_BLOCK
    assert raised.value.fix == "compile without flatten_schedules"


def test_the_compiled_kernel_bounds_the_whole_program():
    def program(budget: int):
        @pulse.kernel(max_duration_cycles=budget)
        def run(q):
            d = get_drive_line(q)
            for _ in range(100):
                drive(d, gaussian(40, 0.1, 10.0))

        return run

    program(4000).lower(Q[0])
    pulse.compile(program(4000)).lower(Q[0])
    with pytest.raises(RuntimeError, match=r"kernel 'run' takes 4000 cycles, more than"):
        program(3999).lower(Q[0])


def test_a_budget_bounds_a_kernel_of_runtime_qudits():
    def program(budget: int):
        @pulse.kernel(max_duration_cycles=budget)
        def run(q: pulse.Qudit, amps: list[float]):
            d = get_drive_line(q)
            for a in amps:
                drive(d, gaussian(40, a, 10.0))

        return run

    program(80).lower(Q[0], [0.1, 0.2])
    with pytest.raises(RuntimeError, match=r"kernel 'run' takes 80 cycles, more than"):
        program(79).lower(Q[0], [0.1, 0.2])


def test_a_variable_wait_counts_at_its_highest_length():
    def program(budget: int):
        @pulse.kernel(max_duration_cycles=budget)
        def run(q, tau: float):
            d = get_drive_line(q)
            wait(d, tau, bounds=(0, 400))
            drive(d, gaussian(40, 0.1, 10.0))

        return run

    # The program compiles once for every length, so the budget holds for the
    # highest: 400 + 40.
    program(440).lower(Q[0], 10.0)
    with pytest.raises(RuntimeError, match=r"takes up to 440 cycles \(40 as scheduled"):
        program(439).lower(Q[0], 10.0)


def test_a_wait_without_a_highest_length_has_no_bound():
    @pulse.kernel(max_duration_cycles=1000)
    def run(q, tau: float):
        d = get_drive_line(q)
        wait(d, tau)
        drive(d, gaussian(40, 0.1, 10.0))

    with pytest.raises(RuntimeError, match=r"no highest length; bound it with wait\(\.\.\."):
        run.lower(Q[0], 10.0)


def test_a_blocking_answer_has_no_bound():
    @pulse.classical(max_latency_ns=100, latency_mode="blocking", name="block_bit")
    def bit() -> pulse.Bits:
        return [0]

    @pulse.kernel(max_duration_cycles=10_000)
    def run(q):
        d = get_drive_line(q)
        if bit.submit().result()[0]:
            drive(d, gaussian(40, 0.1, 10.0))

    with pytest.raises(RuntimeError, match=r'blocking classical function.*latency_mode="bounded"'):
        run.lower(Q[0])


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, pulse.InvalidValueError),
        (-3, pulse.InvalidValueError),
        (True, pulse.InvalidTypeError),
        ("80", pulse.InvalidTypeError),
        (200 * pulse.ns, pulse.InvalidTypeError),
    ],
)
def test_max_duration_cycles_is_a_positive_whole_number(value, error):
    with pytest.raises(error, match="max_duration_cycles must be a whole number of cycles"):
        pulse.kernel(max_duration_cycles=value)


@pytest.mark.parametrize(
    ("value", "whole"), [(2.5, "2 cycles"), (2000.0, "2000 cycles"), (1.0, "1 cycle")]
)
def test_a_float_max_duration_cycles_gets_the_float_duration_error(value, whole):
    with pytest.raises(pulse.CompilationError) as error:
        pulse.kernel(max_duration_cycles=value)
    cycles = whole.split()[0]
    assert str(error.value) == (
        f"kernel(): max_duration_cycles is a float ({value!r}); use an int number of "
        f"cycles:\n    @pulse.kernel(max_duration_cycles={cycles})    # {whole}"
    )


def test_a_program_without_budgets_keeps_its_module():
    text = repeated(cycle_of(None)).lower(Q[0]).mlir()
    assert "max_duration_cycles" not in text


# ── reaction_deadline_ns ─────────────────────────────────────────────────────────


def responder(reaction_deadline_ns: float, max_latency_ns: float = 400.0, name: str = "react"):
    @pulse.classical(
        max_latency_ns=max_latency_ns, reaction_deadline_ns=reaction_deadline_ns, name=name
    )
    def respond(m: pulse.Bits) -> pulse.Bits:
        return [m[0]]

    return respond


def reacting(respond, rounds: int = 1):
    @pulse.kernel(unroll_threshold=0)
    def run(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(rounds):
            m = readout(r, square(100, 0.05))
            if respond.submit([m]).result()[0]:
                drive(d, gaussian(40, 0.1, 10.0))

    return run


def test_a_call_within_its_reaction_time_compiles_as_without_one():
    lowered = reacting(responder(2000.0)).lower(Q[0])
    (call,) = lowered.classical_report()
    # Submitted as the readout ends, due 1 + 800 cycles later at 2 GHz.
    assert call.due_cycles - call.submit_cycles == 801


def test_a_call_over_its_reaction_time_names_the_slack_and_the_fix():
    with pytest.raises(
        RuntimeError,
        match=r"'react' cannot react in time: in iteration \(0\) its answer is due 801 "
        r"cycles after "
        r"the readouts it carries end, but reaction_deadline_ns allows 600 \(slack -201\); "
        r"submit it sooner, lower max_latency_ns",
    ):
        reacting(responder(300.0)).lower(Q[0])


def test_a_reaction_time_holds_in_every_iteration_of_a_loop():
    reacting(responder(2000.0), rounds=1000).lower(Q[0])
    with pytest.raises(RuntimeError, match="cannot react in time"):
        reacting(responder(300.0), rounds=1000).lower(Q[0])


def test_a_reaction_time_is_checked_once_per_call_not_once_per_iteration():
    reacting(responder(2000.0), rounds=20_000).lower(Q[0])
    with pytest.raises(RuntimeError) as error:
        reacting(responder(300.0), rounds=20_000).lower(Q[0])
    # One error for the call, at the worst corner of its loop.
    assert str(error.value).count("cannot react in time") == 1
    assert "in iteration (" in str(error.value)


def test_a_call_without_readouts_reacts_from_its_submission():
    @pulse.classical(max_latency_ns=400, reaction_deadline_ns=300, name="react_no_readout")
    def respond() -> pulse.Bits:
        return [0]

    @pulse.kernel
    def run(q):
        r = get_readout_line(q)
        readout(r, square(100, 0.05))
        respond.submit().result()

    with pytest.raises(RuntimeError, match="801 cycles after the submission starts"):
        run.lower(Q[0])


def test_a_bounded_wait_before_the_submission_counts_at_its_highest_length():
    respond = responder(600.0, max_latency_ns=200.0, name="react_after_wait")

    def program(highest: int):
        @pulse.kernel
        def run(q, tau: float):
            r = get_readout_line(q)
            m = readout(r, square(100, 0.05))
            wait(r, tau, bounds=(0, highest))
            respond.submit([m]).result()

        return run

    # 1 + 400 cycles to answer, plus the wait.
    program(799).lower(Q[0], 0.0)
    with pytest.raises(RuntimeError, match=r"due 1201 cycles after the readouts .* allows 1200"):
        program(800).lower(Q[0], 0.0)


@pytest.mark.parametrize("value", [0, -1.0, float("inf"), float("nan")])
def test_reaction_deadline_ns_is_a_positive_number(value):
    with pytest.raises(ValueError, match="reaction_deadline_ns must be a positive number"):
        responder(value)


def test_a_reaction_time_is_kept_on_the_function():
    assert responder(250).reaction_deadline_ns == 250.0
    assert responder(250, name="other").deadline_ns is None
    assert responder(0.25 * pulse.us, name="timed").reaction_deadline_ns == 250.0


# ── the errors ───────────────────────────────────────────────────────────────


def _is_clean(error: Exception) -> None:
    text = str(error)
    for internal in ("loc(", "note:", "classical.submit", "classical.callable", "func.func", "%"):
        assert internal not in text, text
    assert "pulse scheduling failed" not in text


def _names_the_line(problem: pulse.Problem, source: str) -> None:
    assert problem.file == __file__
    with open(__file__) as file:
        assert file.read().splitlines()[problem.line - 1].strip() == source
    assert problem.source == source


def test_a_missed_reaction_time_is_a_timing_error_naming_the_call_and_what_fits():
    with pytest.raises(pulse.TimingError) as raised:
        reacting(responder(300.0)).lower(Q[0])
    error = raised.value
    assert error.code is pulse.ErrorCode.TIMING
    _is_clean(error)
    (problem,) = error.problems
    assert problem.message == (
        "'react' cannot react in time: in iteration (0) its answer is due 801 cycles after the "
        "readouts it carries end, but reaction_deadline_ns allows 600 (slack -201)"
    )
    assert problem.fix == (
        "submit it sooner, lower max_latency_ns, use a faster link or raise "
        "reaction_deadline_ns to 400.5 or more"
    )
    _names_the_line(problem, "if respond.submit([m]).result()[0]:")
    assert error.location == problem
    assert str(error) == (
        f"kernel 'run' cannot meet a timing it declares:\n  {__file__}:{problem.line}: "
        f"{problem.message}; {problem.fix}"
    )
    # What the error says fits does, and less does not.
    reacting(responder(400.5)).lower(Q[0])
    with pytest.raises(pulse.TimingError):
        reacting(responder(400.4)).lower(Q[0])


def test_a_missed_deadline_is_a_timing_error_naming_what_fits():
    def program(deadline_ns: float):
        @pulse.classical(max_latency_ns=1000, deadline_ns=deadline_ns, name="tight")
        def tight(b: pulse.Bits) -> pulse.Bits:
            return b

        @pulse.kernel
        def run(q):
            r = get_readout_line(q)
            tight.submit([readout(r, square(100, 0.05))]).result()

        return run

    with pytest.raises(pulse.TimingError) as raised:
        program(800).lower(Q[0])
    error = raised.value
    assert error.code is pulse.ErrorCode.TIMING
    _is_clean(error)
    (problem,) = error.problems
    assert problem.message == (
        "'tight' cannot meet its deadline: its answer is due 2001 cycles after the submission "
        "starts, but the deadline is 1600 (slack -401)"
    )
    assert problem.fix == (
        "raise deadline_ns to 1000.001 or more, lower max_latency_ns or use a faster link"
    )
    _names_the_line(problem, "tight.submit([readout(r, square(100, 0.05))]).result()")
    # A deadline ends with the cycle it falls in: any time past 2000 cycles
    # allows 2001.
    program(1000.001).lower(Q[0])
    with pytest.raises(pulse.TimingError):
        program(1000.0).lower(Q[0])


def test_a_function_called_on_several_lines_names_them():
    respond = responder(300.0, name="react_twice")

    @pulse.kernel
    def run(a, b):
        ra, rb = get_readout_line(a), get_readout_line(b)
        first = respond.submit([readout(ra, square(100, 0.05))])
        second = respond.submit([readout(rb, square(100, 0.05))])
        first.result()
        second.result()

    with pytest.raises(pulse.TimingError, match="cannot meet 2 timings it declares") as raised:
        run.lower(Q[0], Q[1])
    _is_clean(raised.value)
    one, other = raised.value.problems
    assert one.line is None and other.line is None
    with open(__file__) as file:
        lines = file.read().splitlines()
    at = next(i for i, line in enumerate(lines, 1) if line.strip().startswith("first = respond"))
    assert one.message.endswith(f"(slack -201) (it is called at lines {at}, {at + 1})")


_NOTED: list[int] = []


def _note(value: int) -> int:
    _NOTED.append(value)
    return 0


def twice(reaction_deadline_ns: float, host: bool):
    """One function called on two lines, the second a cycle later than the
    first; with host code between them, if *host*."""

    @pulse.classical(max_latency_ns=400, reaction_deadline_ns=reaction_deadline_ns, name="again")
    def respond(m: pulse.Length[pulse.Bits, 1]) -> float:
        return 0.1

    @pulse.kernel
    def run(q):
        r, d = get_readout_line(q), get_drive_line(q)
        m = readout(r, square(100, 0.05))
        drive(d, square(16, respond.submit([m]).result()))  # the first call
        if host:
            _note(1)
        drive(d, square(16, respond.submit([m]).result()))  # the second call

    return run


def _line_of(text: str) -> int:
    with open(__file__) as file:
        return next(i for i, line in enumerate(file.read().splitlines(), 1) if text in line)


def test_a_call_before_host_code_is_not_taken_for_the_one_that_misses():
    first = _line_of("# the first call")
    # Only the second call misses 400.5 ns; the kernel's host code is not run
    # again to look for it, so the first is not known to be the only call.
    _NOTED.clear()
    with pytest.raises(pulse.TimingError) as raised:
        twice(400.5, host=True).lower(Q[0])
    assert _NOTED == [1]
    (problem,) = raised.value.problems
    assert (problem.file, problem.line, problem.source) == (None, None, "")
    assert problem.message.endswith(
        f"allows 801 (slack -1) (it is called at line {first}, and may be called on others)"
    )
    assert f":{first}:" not in str(raised.value)
    # Without host code both lines are found.
    with pytest.raises(pulse.TimingError) as raised:
        twice(400.5, host=False).lower(Q[0])
    (problem,) = raised.value.problems
    assert problem.line is None
    assert problem.message.endswith(f"(it is called at lines {first}, {first + 3})")


def test_calls_that_miss_by_different_times_name_the_one_value_that_fits_all():
    with pytest.raises(pulse.TimingError) as raised:
        twice(300.0, host=False).lower(Q[0])
    one, other = raised.value.problems
    assert "due 801 cycles" in one.message and "due 802 cycles" in other.message
    assert one.fix == other.fix
    assert one.fix.endswith("raise reaction_deadline_ns to 401 or more")
    twice(401.0, host=False).lower(Q[0])
    with pytest.raises(pulse.TimingError):
        twice(400.999, host=False).lower(Q[0])


def test_the_versions_of_a_function_name_the_one_value_that_fits_all():
    def sized(reaction_deadline_ns: float):
        @pulse.classical(
            max_latency_ns=400, reaction_deadline_ns=reaction_deadline_ns, name="sized"
        )
        def respond(b: pulse.Bits) -> float:
            return 0.1

        @pulse.kernel
        def run(q):
            r, d = get_readout_line(q), get_drive_line(q)
            m = readout(r, square(100, 0.05))
            # One version of the function per size of the request.
            drive(d, square(16, respond.submit([m]).result()))
            drive(d, square(16, respond.submit([m, m]).result()))
            drive(d, square(16, respond.submit([m, m, m]).result()))

        return run

    with pytest.raises(pulse.TimingError) as raised:
        sized(300.0).lower(Q[0])
    problems = raised.value.problems
    assert [re.search(r"due (\d+) cycles", p.message)[1] for p in problems] == ["801", "802", "803"]
    assert all(p.message.startswith("'sized' cannot react in time") for p in problems)
    assert {p.fix for p in problems} == {
        "submit it sooner, lower max_latency_ns, use a faster link or raise "
        "reaction_deadline_ns to 401.5 or more"
    }
    sized(401.5).lower(Q[0])
    with pytest.raises(pulse.TimingError):
        sized(401.499).lower(Q[0])


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["reaction_deadline_ns-0.3"])
@pytest.mark.parametrize("clock_ghz", [0.3, 1.0, 2.4, 3.0])
@pytest.mark.parametrize("limit", ["deadline_ns", "reaction_deadline_ns"])
def test_the_value_an_error_says_fits_is_the_least_that_does(limit, clock_ghz):
    system = ladder_target(4, clock_ghz=clock_ghz)

    def attempt(ns: float):
        @pulse.classical(max_latency_ns=1000, name="tight", **{limit: ns})
        def tight(b: pulse.Bits) -> pulse.Bits:
            return b

        @pulse.kernel
        def run(q):
            r = get_readout_line(q)
            tight.submit([readout(r, square(100, 0.05))]).result()

        pulse.compile(run, quantum_system=system).lower(system.qudits[0])

    with pytest.raises(pulse.TimingError) as raised:
        attempt(800.0)
    (problem,) = raised.value.problems
    said = re.search(rf"raise {limit} to ([0-9.]+?)\.? or more", problem.fix)
    assert said is not None, problem.fix
    least = float(said[1])
    attempt(least)
    # A thousandth of a nanosecond less does not fit.
    with pytest.raises(pulse.TimingError):
        attempt(round(least - 0.001, 3))


@pytest.mark.parametrize(
    ("budget", "arguments", "said"),
    [
        (3999, (), "kernel 'run' takes 4000 cycles, more than max_duration_cycles=3999"),
        (
            39,
            (10.0,),
            "kernel 'run' has max_duration_cycles=39, but this wait in it has no highest",
        ),
    ],
)
def test_a_kernel_over_its_budget_is_a_timing_error(budget, arguments, said):
    if arguments:

        @pulse.kernel(max_duration_cycles=budget)
        def run(q, tau: float):
            d = get_drive_line(q)
            wait(d, tau)
            drive(d, gaussian(40, 0.1, 10.0))

    else:

        @pulse.kernel(max_duration_cycles=budget)
        def run(q):
            d = get_drive_line(q)
            for _ in range(100):
                drive(d, gaussian(40, 0.1, 10.0))

    with pytest.raises(pulse.TimingError) as raised:
        run.lower(Q[0], *arguments)
    assert raised.value.code is pulse.ErrorCode.TIMING
    _is_clean(raised.value)
    (problem,) = raised.value.problems
    assert problem.message.startswith(said)
    assert problem.fix.endswith("max_duration_cycles")


def test_a_request_larger_than_a_slot_names_the_call():
    @pulse.classical(max_latency_ns=1, name="wide")
    def wide(b: pulse.Bits) -> None:
        return b

    @pulse.kernel
    def run(q):
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        wide.submit([m] * 16)

    machine = pulse.ControlSystem(links={"host": pulse.Link(slot_bytes=25)})
    with pytest.raises(pulse.CompilationError) as raised:
        pulse.compile(run, control_system=machine).lower(Q[0])
    error = raised.value
    assert type(error) is pulse.CompilationError
    assert error.code is pulse.ErrorCode.CONTROL_SYSTEM
    _is_clean(error)
    (problem,) = error.problems
    assert problem.message == (
        "a request of 'wide' (compiled as 'wide__16') takes 26 bytes, but a slot of link 0 holds 25"
    )
    _names_the_line(problem, "wide.submit([m] * 16)")
    assert str(error).startswith("kernel 'run' does not fit the slots of its links:\n")


def test_a_failed_schedule_that_misses_no_declared_limit_stays_as_it_is():
    from cudaq_pulse._schedule_errors import declared_limit_error

    class Traced:
        classical = ()

    def told(*messages: str):
        text = "pulse scheduling failed" + "".join(
            f"\n  loc(unknown): {m}\n    note: see current operation: %0 = op" for m in messages
        )
        return declared_limit_error(text, "run", None, (), Traced(), 2.0)

    over = (
        "kernel 'run' takes 80 cycles, more than max_duration_cycles=79; let its operations "
        "overlap, shorten them or raise max_duration_cycles"
    )
    order = (
        "submission on link 0 starts at 13, before the one before it in program order ends at 14"
    )
    assert type(told(over)) is pulse.TimingError
    # A schedule that breaks a rule of its own is not the program's doing.
    assert told(order) is None
    assert told(over, order) is None
    assert told("the answer of 'f' is taken at 3, before it is due at 5") is None
    assert declared_limit_error("MLIR pass pipeline failed", "run", None, (), Traced(), 2.0) is None
