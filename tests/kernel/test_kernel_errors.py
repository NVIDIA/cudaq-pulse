# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mistakes in a kernel are CompilationErrors that say what to write."""

from __future__ import annotations

import functools
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError

from tests._handles import Q
from tests._ir import python_ir

# ── Operands are checked when the op is emitted ──────────────────────


def test_swapped_line_and_tone_from_the_friction_log():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d.tone, gaussian(40, 0.1, 10.0), tone=d)

    message = (
        r"drive\(\): argument 1 must be a drive line, got a tone; "
        r"the line comes first and the tone by keyword: drive\(line, waveform\) "
        r"or drive\(line, waveform, tone=tone\)"
    )
    with pytest.raises(CompilationError, match=message):
        python_ir(k, Q[0])
    with pytest.raises(CompilationError, match=message):
        pulse.compile(k).lower(Q[0])


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("drive(d, 0.5)", r"drive\(\): argument 2 must be a waveform, got float 0.5; pass a"),
        ("drive(r, square(8, 0.1))", r"argument 1 must be a drive line, got a readout line"),
        ("readout(d, square(8, 0.1))", r"argument 1 must be a readout line, got a drive line"),
        (
            "drive(square(8, 0.1), d)",
            r"drive\(\): argument 1 must be a drive line, got a waveform; "
            r"the line comes first: drive\(line, waveform\)(\n|$)",
        ),
        (
            "readout(square(8, 0.1), r)",
            r"readout\(\): argument 1 must be a readout line, got a waveform; "
            r"the line comes first: readout\(line, waveform\)(\n|$)",
        ),
        (
            "wait(d.tone, 8)",
            r"wait\(\): argument 1 must be a drive line or readout line, got a tone",
        ),
        ("shift_phase(d, 0.1)", r"shift_phase\(\): argument 1 must be a tone, got a drive line"),
        ("get_drive_line(3)", r"argument 1 must be a qudit, got int 3; pass one of the kernel"),
        ("wf_add(square(8, 0.1), 0.2)", r"wf_add\(\): argument 2 must be a waveform, got float"),
    ],
)
def test_wrong_operands_name_the_argument(body, message):
    namespace: dict = {}
    exec(
        f"def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n    {body}\n",
        namespace,
    )
    kernel = pulse.kernel(namespace["k"])
    with pytest.raises(CompilationError, match=message):
        pulse.compile(kernel).lower(Q[0])


@pytest.mark.parametrize("fname", ["drive", "readout"])
def test_one_positional_argument_is_counted_in_the_singular(fname):
    getter = "get_drive_line" if fname == "drive" else "get_readout_line"
    namespace: dict = {}
    exec(f"def k(q):\n    {fname}({getter}(q))\n", namespace)
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])
    message = str(caught.value)
    assert message.startswith(f"{fname}() takes a line and a waveform, and a tone only by keyword")
    assert f"{fname}(line, waveform) runs on the line's own tone" in message
    assert message.endswith("; got 1 positional argument")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "gaussian(20 * pulse.ns, 0.1)",
            "gaussian(duration, amplitude, sigma) takes 3 arguments, got 2: sigma is missing",
        ),
        (
            "drag(20 * pulse.ns, 0.1, 5 * pulse.ns)",
            "drag(duration, amplitude, sigma, beta) takes 4 arguments, got 3: beta is missing",
        ),
        (
            "square(20 * pulse.ns)",
            "square(duration, amplitude) takes 2 arguments, got 1: amplitude is missing",
        ),
        ("square(20 * pulse.ns, 0.1, 0.2)", "square(duration, amplitude) takes 2 arguments, got 3"),
        (
            "gaussian(20 * pulse.ns, 0.1, sgima=5 * pulse.ns)",
            "gaussian() got an unexpected keyword argument 'sgima'; did you mean 'sigma'?",
        ),
    ],
    ids=["gaussian-2", "drag-3", "square-1", "square-3", "misspelled-keyword"],
)
def test_wrong_waveform_arguments_name_the_parameters(body, message):
    namespace: dict = {"pulse": pulse}
    exec(f"def k(q):\n    drive(get_drive_line(q), {body})\n", namespace)
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])
    assert str(caught.value) == message
    assert caught.value.code == "wrong_argument"


# A failed square should let tracing reach wait without a second error from drive.
def test_failed_square_reports_later_wait_without_drive_error():
    @pulse.kernel
    def k(q):
        dl = get_drive_line(q)
        drive(dl, square(20, 0.1, 3))
        drive(dl, square(20))
        wait(dl, 1.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(k).lower(Q[0])

    problems = caught.value.problems
    assert len(problems) == 3
    assert "square(duration, amplitude) takes 2 arguments, got 3" in problems[0].message
    assert "amplitude is missing" in problems[1].message
    assert "wait(): duration is a float" in problems[2].message

    assert problems[0].source == "drive(dl, square(20, 0.1, 3))"
    assert problems[2].source == "wait(dl, 1.5)"
    assert problems[1].source == "drive(dl, square(20))"


# Each failed waveform should produce one error and let tracing reach wait.
def test_other_waveform_arity_errors_reach_later_wait():
    @pulse.kernel
    def k(q):
        dl = get_drive_line(q)
        drive(dl, gaussian(20))
        drive(dl, drag(20))
        drive(dl, cosine(20))
        drive(dl, tanh_ramp(20))
        drive(dl, gaussian_square(20))
        wait(dl, 1.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(k).lower(Q[0])

    problems = caught.value.problems

    assert len(problems) == 6
    expected_names = ["gaussian", "drag", "cosine", "tanh_ramp", "gaussian_square"]
    for index, name in enumerate(expected_names):
        assert problems[index].message.startswith(f"{name}(")
        assert "missing" in problems[index].message

    assert "wait(): duration is a float" in problems[5].message


def test_waveform_keyword_errors_preserve_suggestions():
    @pulse.kernel
    def k(q):
        dl = get_drive_line(q)
        drive(dl, gaussian(20, 0.1, sgima=5))
        drive(dl, gaussian(20, 0.1, xyz=5))
        wait(dl, 1.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(k).lower(Q[0])

    problems = caught.value.problems
    assert len(problems) == 3

    assert "unexpected keyword argument 'sgima'" in problems[0].message
    assert "unexpected keyword argument 'xyz'" in problems[1].message
    assert "wait(): duration is a float" in problems[2].message

    assert problems[0].fix == "did you mean 'sigma'?"
    assert problems[1].fix == "its parameters are duration, amplitude, sigma, area, tone, qudit"

    assert problems[0].source == "drive(dl, gaussian(20, 0.1, sgima=5))"
    assert problems[1].source == "drive(dl, gaussian(20, 0.1, xyz=5))"
    assert problems[2].source == "wait(dl, 1.5)"


# An invalid waveform argument should not hide a later invalid wait.
@pytest.mark.parametrize(
    ("argument", "expected_type"),
    [
        pytest.param("dl", "a drive line", id="line"),
        pytest.param("0.5", "float", id="float"),
        pytest.param('"hello"', "str", id="string"),
    ],
)
def test_invalid_drive_waveform_reports_later_wait(argument, expected_type):
    namespace: dict = {}
    exec(
        f"def k(q):\n    dl = get_drive_line(q)\n    drive(dl, {argument})\n    wait(dl, 1.5)\n",
        namespace,
    )
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])

    problems = caught.value.problems

    assert len(problems) == 2
    assert f"drive(): argument 2 must be a waveform, got {expected_type}" in problems[0].message
    assert "wait(): duration is a float" in problems[1].message


# A rejected duration should skip the dependent drive and still report the later wait.
@pytest.mark.parametrize(
    ("duration", "expected_message"),
    [
        pytest.param("2.5", "duration is a float", id="bare-float"),
        pytest.param("1.25 * pulse.ns", "2.5 cycles", id="fractional-cycles"),
    ],
)
def test_invalid_waveform_duration_reports_later_wait(duration, expected_message):
    namespace: dict = {"pulse": pulse}
    exec(
        "def k(q):\n    dl = get_drive_line(q)\n"
        f"    drive(dl, square({duration}, 0.1))\n    wait(dl, 1.5)\n",
        namespace,
    )
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])

    problems = caught.value.problems

    assert len(problems) == 2
    assert problems[0].message.startswith("square()")
    assert expected_message in problems[0].message
    assert "wait(): duration is a float" in problems[1].message


# These keyword durations should behave like their positional equivalents.
@pytest.mark.parametrize(
    ("statement", "expected_op"),
    [
        pytest.param("wait(dl, duration=2.5)", "wait", id="wait"),
        pytest.param(
            "drive(dl, square(duration=2.5, amplitude=0.1))", "square", id="nested-square"
        ),
    ],
)
def test_keyword_duration_reports_later_wait(statement, expected_op):
    namespace: dict = {}
    exec(
        f"def k(q):\n    dl = get_drive_line(q)\n    {statement}\n    wait(dl, 1.5)\n",
        namespace,
    )
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])

    problems = caught.value.problems

    assert len(problems) == 2
    assert problems[0].message.startswith(f"{expected_op}()")
    assert "float (2.5)" in problems[0].message
    assert "wait(): duration is a float (1.5)" in problems[1].message


@pytest.mark.parametrize(
    ("statement", "expected_message"),
    [
        pytest.param("delay(dl, 2.5)", "wait(): duration is a float (2.5)", id="imported-wait"),
        pytest.param(
            "delay(dl, duration=2.5)", "wait(): duration is a float (2.5)", id="imported-keyword"
        ),
        pytest.param("play(dl, square(20))", "square(duration, amplitude)", id="imported-drive"),
        pytest.param(
            "drive(dl, 0.5, tone=dl.tone)", "drive(): argument 2 must be a waveform", id="tone"
        ),
    ],
)
def test_recovery_reaches_later_wait_for_imports_and_tone(statement, expected_message):
    from cudaq_pulse.ops import drive as play
    from cudaq_pulse.ops import wait as delay

    namespace = {"play": play, "delay": delay}
    exec(
        f"def k(q):\n    dl = get_drive_line(q)\n    {statement}\n    wait(dl, 1.5)\n",
        namespace,
    )
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])

    problems = caught.value.problems
    assert len(problems) == 2
    assert expected_message in problems[0].message
    assert "wait(): duration is a float (1.5)" in problems[1].message


# A stored result or an unsupported keyword should still stop tracing.
@pytest.mark.parametrize(
    ("statement", "expected_code", "expected_message"),
    [
        pytest.param(
            "_waveform = square(duration=2.5, amplitude=0.1)",
            "invalid_duration",
            "square(): duration is a float (2.5)",
            id="stored-square",
        ),
        pytest.param(
            "wait(dl, 2, duratioon=2.5)",
            "wrong_argument",
            "unexpected keyword argument 'duratioon'",
            id="unsupported-keyword",
        ),
    ],
)
def test_keyword_error_stops_before_later_wait(statement, expected_code, expected_message):
    namespace: dict = {}
    exec(
        f"def k(q):\n    dl = get_drive_line(q)\n    {statement}\n    wait(dl, 1.5)\n",
        namespace,
    )
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])

    error = caught.value

    assert len(error.problems) == 0
    assert expected_message in str(error)
    assert error.code == expected_code


# Storing a failed waveform would let later instructions reuse it.
def _store_failed_square(q):
    dl = get_drive_line(q)
    _waveform = square(20, 0.1, 3)
    wait(dl, 1.5)


# The tracer only knows how to skip a dependent drive call.
def _readout_failed_square(q):
    dl = get_drive_line(q)
    ro = get_readout_line(q)
    readout(ro, square(20, 0.1, 3))
    wait(dl, 1.5)


def _store_failed_gaussian(q):
    dl = get_drive_line(q)
    _waveform = gaussian(20, 0.1, sgima=5)
    wait(dl, 1.5)


def _readout_failed_gaussian(q):
    dl = get_drive_line(q)
    ro = get_readout_line(q)
    readout(ro, gaussian(20, 0.1, sgima=5))
    wait(dl, 1.5)


_SQUARE_ARITY_MESSAGE = "square(duration, amplitude) takes 2 arguments, got 3"
_GAUSSIAN_KEYWORD_MESSAGE = (
    "gaussian() got an unexpected keyword argument 'sgima'; did you mean 'sigma'?"
)


@pytest.mark.parametrize(
    ("fn", "expected_message"),
    [
        pytest.param(_store_failed_square, _SQUARE_ARITY_MESSAGE, id="stored-arity"),
        pytest.param(_readout_failed_square, _SQUARE_ARITY_MESSAGE, id="readout-arity"),
        pytest.param(
            _store_failed_gaussian,
            _GAUSSIAN_KEYWORD_MESSAGE,
            id="stored-keyword",
        ),
        pytest.param(
            _readout_failed_gaussian,
            _GAUSSIAN_KEYWORD_MESSAGE,
            id="readout-keyword",
        ),
    ],
)
def test_failed_waveform_stops_before_invalid_wait(fn, expected_message):
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(fn)).lower(Q[0])

    error = caught.value

    assert error.code == "wrong_argument"
    assert str(error) == expected_message
    assert len(error.problems) == 0


# Storing the failed waveform makes the third mistake fatal.
def _waits_before_stored_waveform(q):
    dl = get_drive_line(q)
    wait(dl, 2.5)
    wait(dl, 1.5)
    _waveform = square(20, 0.1, 3)
    wait(dl, 3.5)


# Passing False leaves duration unassigned and exercises the private error conversion.
def _waits_before_unassigned_name(q, enabled):
    dl = get_drive_line(q)
    wait(dl, 2.5)
    wait(dl, 1.5)
    if enabled:
        duration = 2
    wait(dl, duration)
    wait(dl, 3.5)


# Keep the earlier mistakes and stop at the first fatal one.
@pytest.mark.parametrize(
    ("fn", "args", "fatal_message", "expected_fix"),
    [
        pytest.param(_waits_before_stored_waveform, (), _SQUARE_ARITY_MESSAGE, "", id="stored"),
        pytest.param(
            _waits_before_unassigned_name,
            (False,),
            "'duration' is used before it is assigned",
            "assign it on every path",
            id="unassigned",
        ),
    ],
)
def test_fatal_error_preserves_earlier_wait_errors(fn, args, fatal_message, expected_fix):
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(fn)).lower(Q[0], *args)

    problems = caught.value.problems

    assert len(problems) == 3
    assert problems[0].source == "wait(dl, 2.5)"
    assert problems[1].source == "wait(dl, 1.5)"
    assert problems[2].message == fatal_message
    if expected_fix:
        assert expected_fix in problems[2].fix


# Acquiring the readout line after the invalid wait makes the rolled loop retry its body.
@pytest.mark.parametrize(
    "threshold",
    [pytest.param(0, id="rolled"), pytest.param(10**6, id="unrolled")],
)
def test_invalid_wait_in_loop_is_reported_once_at_its_line(threshold):
    def k(q):
        dl = get_drive_line(q)
        wait(dl, 1.5)
        for _ in range(3):
            wait(dl, 2.5)
            get_readout_line(q)
        wait(dl, 3.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(k), unroll_threshold=threshold).lower(Q[0])

    problems = caught.value.problems
    first_line = k.__code__.co_firstlineno

    assert len(problems) == 3
    assert problems[0].source == "wait(dl, 1.5)"
    assert problems[1].source == "wait(dl, 2.5)"
    assert problems[2].source == "wait(dl, 3.5)"

    assert problems[0].line == first_line + 2
    assert problems[1].line == first_line + 4
    assert problems[2].line == first_line + 6


# The measurement is unknown during tracing, so both branches must be checked.
def test_invalid_wait_in_each_measured_branch_is_reported_once():
    def k(q):
        dl = get_drive_line(q)
        r = get_readout_line(q)
        if readout(r, square(40, 0.05)):
            wait(dl, 1.5)
        else:
            wait(dl, 2.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(k)).lower(Q[0])

    error = caught.value
    problems = error.problems
    first_line = k.__code__.co_firstlineno

    assert error.code == "invalid_duration"
    assert len(problems) == 2
    assert problems[0].source == "wait(dl, 1.5)"
    assert problems[1].source == "wait(dl, 2.5)"

    assert problems[0].line == first_line + 4
    assert problems[1].line == first_line + 6


# Storing the failed waveform stops tracing before the last wait in the loop.
@pytest.mark.parametrize(
    "threshold",
    [pytest.param(0, id="rolled"), pytest.param(10**6, id="unrolled")],
)
def test_fatal_error_in_loop_preserves_earlier_wait(threshold):
    def k(q):
        dl = get_drive_line(q)
        for _ in range(3):
            wait(dl, 1.5)
            _waveform = square(20, 0.1, 3)
            wait(dl, 3.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(k), unroll_threshold=threshold).lower(Q[0])

    problems = caught.value.problems
    first_line = k.__code__.co_firstlineno

    assert len(problems) == 2
    assert problems[0].source == "wait(dl, 1.5)"
    assert problems[1].source == "_waveform = square(20, 0.1, 3)"
    assert problems[0].line == first_line + 3
    assert problems[1].line == first_line + 4
    assert problems[1].message == _SQUARE_ARITY_MESSAGE


# A single invalid wait should keep its original diagnostic and source line.
def _single_invalid_wait(q):
    dl = get_drive_line(q)
    wait(dl, 2.5)


def _single_invalid_drive_waveform(q):
    dl = get_drive_line(q)
    drive(dl, 0.5)


@pytest.mark.parametrize(
    ("fn", "statement", "expected_code", "expected_message"),
    [
        pytest.param(
            _single_invalid_wait,
            "wait(dl, 2.5)",
            "invalid_duration",
            "wait(): duration is a float (2.5). Durations are an int number of cycles, "
            "or a time with units:\n"
            "    wait(line, 2)                 # 2 cycles\n"
            "    wait(line, 2.5 * pulse.ns)    # 2.5 nanoseconds",
            id="wait-duration",
        ),
        pytest.param(
            _single_invalid_drive_waveform,
            "drive(dl, 0.5)",
            "wrong_argument",
            "drive(): argument 2 must be a waveform, got float 0.5; "
            "pass a waveform such as square(duration, amplitude)",
            id="drive-waveform",
        ),
    ],
)
def test_single_error_preserves_original_diagnostic(fn, statement, expected_code, expected_message):
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(fn)).lower(Q[0])

    error = caught.value

    assert error.code == expected_code
    assert str(error) == expected_message
    assert not error.problems
    assert error.location is not None
    assert error.location.source == statement


def test_eleven_invalid_waits_keep_all_problems_but_show_only_ten():
    @pulse.kernel
    def k(q):
        dl = get_drive_line(q)
        wait(dl, 1.5)
        wait(dl, 2.5)
        wait(dl, 3.5)
        wait(dl, 4.5)
        wait(dl, 5.5)
        wait(dl, 6.5)
        wait(dl, 7.5)
        wait(dl, 8.5)
        wait(dl, 9.5)
        wait(dl, 10.5)
        wait(dl, 11.5)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(k).lower(Q[0])

    error = caught.value
    problems = error.problems
    lines = str(error).splitlines()

    assert len(problems) == 11
    assert error.code == "invalid_duration"
    assert error.args[0] == problems[0].message

    first_line = problems[0].line
    assert first_line is not None
    for n, problem in enumerate(problems, start=1):
        assert problem.source == f"wait(dl, {n}.5)"
        assert problem.line == first_line + n - 1

    assert lines[0] == "11 problems in kernel 'k':"
    assert lines[-1].strip() == "... and 1 more"
    assert len(lines[1:-1]) == 10
    entries = lines[1:-1]
    for n, entry in enumerate(entries, start=1):
        assert f"duration is a float ({n}.5)" in entry


def test_an_unknown_keyword_names_the_argument_in_an_operation_or_kernel():
    @pulse.kernel
    def misspelled_drive(q):
        drive(get_drive_line(q), wavefrom=square(40, 0.1))

    @pulse.kernel
    def wait_by_line(q):
        wait(line=get_drive_line(q), duration=40)

    @pulse.kernel
    def misspelled_phase(q):
        shift_phase(get_drive_line(q).tone, angle=0.5)

    @pulse.kernel
    def inner(q, amp: float):
        drive(get_drive_line(q), square(40, amp))

    @pulse.kernel
    def outer(q):
        inner(q, ampl=0.1)

    for kernel, name, wrong, suggestion in [
        (misspelled_drive, "drive", "wavefrom", "waveform"),
        (wait_by_line, "wait", "line", None),
        (misspelled_phase, "shift_phase", "angle", "phase"),
        (outer, "inner", "ampl", "amp"),
    ]:
        with pytest.raises(CompilationError) as caught:
            kernel.lower(Q[0])
        error = caught.value
        assert f"{name}() got an unexpected keyword argument {wrong!r}" in str(error)
        assert error.code == "wrong_argument"
        assert error.did_you_mean == suggestion
        if suggestion is None:
            assert "its parameters are target, duration, bounds" in str(error)
        else:
            assert error.fix == f"did you mean {suggestion!r}?"
            assert error.location.value == wrong


def test_accepted_keywords_keep_the_missing_argument_error():
    @pulse.kernel
    def missing_waveform(q):
        drive(line=get_drive_line(q))

    def helper(q, amp, **options):
        drive(get_drive_line(q), square(options["duration"], amp))

    @pulse.kernel
    def missing_amplitude(q):
        helper(q, duration=40)

    for kernel, missing in [(missing_waveform, "waveform"), (missing_amplitude, "amp")]:
        with pytest.raises(CompilationError, match=f"missing a required argument: {missing!r}"):
            kernel.lower(Q[0])


@pytest.mark.parametrize(
    ("name", "form", "missing"),
    [
        ("gaussian", "gaussian(duration, amplitude, sigma)", "amplitude and sigma are"),
        ("square", "square(duration, amplitude)", "amplitude is"),
        ("drag", "drag(duration, amplitude, sigma, beta)", "amplitude, sigma and beta are"),
        ("cosine", "cosine(duration, amplitude)", "amplitude is"),
        ("tanh_ramp", "tanh_ramp(duration, amplitude, sigma)", "amplitude and sigma are"),
        (
            "gaussian_square",
            "gaussian_square(duration, amplitude, sigma, width)",
            "amplitude, sigma and width are",
        ),
    ],
)
def test_each_waveform_constructor_names_its_missing_parameters(name, form, missing):
    namespace: dict = {"pulse": pulse}
    exec(f"def k(q):\n    drive(get_drive_line(q), {name}(20 * pulse.ns))\n", namespace)
    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])
    count = form.count(",") + 1
    assert str(caught.value) == f"{form} takes {count} arguments, got 1: {missing} missing"


def test_correct_operands_still_compile():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        wait(d, 8)
        wait(r, 8)
        drive(d, wf_scale(square(8, 0.1), 0.5))
        readout(r, square(8, 0.1))

    pulse.compile(k).lower(Q[0])


# ── sync() takes lines, or lists and tuples of them ──────────────────


def test_sync_flattens_lists_and_tuples_from_the_friction_log():
    @pulse.kernel
    def k(q0, q1, q2):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        d2 = get_drive_line(q2)
        sync([d0, d1])
        sync((d0, d1), d2)
        lines = [d0, [d1, d2]]
        sync(lines)
        drive(d2, square(8, 0.1))

    syncs = [op for op in python_ir(k, Q[0], Q[1], Q[2]).ops if op.kind == "pulse.sync"]
    assert [len(op.operands) for op in syncs] == [2, 3, 3]
    pulse.compile(k).lower(Q[0], Q[1], Q[2])


# Their IR, without a pulse.sync, is checked in test/Python/sync_one_line.py.
@pytest.mark.parametrize("call", ["sync(d0)", "sync([d0])", "sync((d0,))", "sync(*[d0])"])
def test_sync_of_one_line_does_nothing(call):
    namespace: dict = {}
    exec(
        "def k(q0):\n    d0 = get_drive_line(q0)\n    drive(d0, square(8, 0.1))\n"
        f"    {call}\n    drive(d0, square(8, 0.1))\n",
        namespace,
    )
    pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])


def test_sync_of_each_qudit_drive_line_works_for_one_qudit():
    @pulse.kernel
    def k(*qs):
        for q in qs:
            drive(get_drive_line(q), square(8, 0.1))
        sync(*[get_drive_line(q) for q in qs])
        for q in qs:
            drive(get_drive_line(q), square(8, 0.1))

    k.lower(Q[0])
    k.lower(Q[0], Q[1])


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("sync(d0, d0.tone)", r"sync\(\): argument 2 must be a line, got a tone"),
        ("sync([d0, 3])", r"sync\(\): argument 1\[1\] must be a line, got int 3"),
        ("sync([d0, d0.tone])", r"argument 1\[1\] must be a line, got a tone; pass the"),
        ("sync()", r"sync\(\) got no lines; it aligns one or more lines, as in sync\(d, r\)"),
        ("sync([])", r"sync\(\) got no lines"),
        ("sync([d0], d0)", r"sync\(\): lines 1 and 2 are the same line; a line is in step"),
        ("sync([d0, d1, d0])", r"sync\(\): lines 1 and 3 are the same line"),
    ],
)
def test_sync_rejects_anything_but_lines(body, message):
    namespace: dict = {}
    exec(
        f"def k(q0, q1):\n    d0 = get_drive_line(q0)\n    d1 = get_drive_line(q1)\n    {body}\n",
        namespace,
    )
    with pytest.raises(CompilationError, match=message):
        python_ir(pulse.kernel(namespace["k"]), Q[0], Q[1])


@pytest.mark.each_value
@pytest.mark.parametrize(
    ("body", "places", "line"),
    [
        (["sync(d0, d0)"], "1 and 2", 5),
        (["sync(d0, d1, d0)"], "1 and 3", 5),
        (["drive(d0, square(8, 0.1))", "sync(d1, d0, r0, d1)"], "1 and 4", 6),
        (["both = [d0, d1]", "sync(*both, *both[1:])"], "2 and 3", 6),
        # The tracer loses track of the repeated line: the next drive on it
        # failed with "argument 3 must be a tone, got NoneType None".
        (["sync(d0, d1, d0)", "drive(d0, square(8, 0.1))"], "1 and 3", 5),
        (
            ["for _ in range(20):", "    drive(d0, square(8, 0.1))", "    sync(d1, d1)"],
            "1 and 2",
            7,
        ),
    ],
)
@pytest.mark.parametrize("passes", [None, ()])
def test_a_line_passed_to_one_sync_twice_is_an_error_at_the_call(body, places, line, passes):
    # Without the verify pass these compiled, and the sync was lost; with it
    # they failed in the pass pipeline, with no kernel line.
    namespace: dict = {"pulse": pulse}
    source = (
        "@pulse.kernel\n"
        "def k(q0, q1):\n"
        "    d0 = get_drive_line(q0)\n"
        "    d1, r0 = get_drive_line(q1), get_readout_line(q0)\n"
    )
    exec(source + "".join(f"    {text}\n" for text in body), namespace)  # noqa: S102
    options = {} if passes is None else {"passes": passes}
    with pytest.raises(CompilationError) as raised:
        pulse.compile(namespace["k"], **options).lower(Q[0], Q[1])
    assert str(raised.value).startswith(
        f"sync(): lines {places} are the same line; a line is in step with itself, so pass it once"
    )
    assert raised.value.code == pulse.ErrorCode.WRONG_ARGUMENT
    assert raised.value.location.line == line


# Kept as one body, each of these failed with another error than the sync's:
# the loop carried one of the two values the sync gave the line.
_REPEATED_IN_A_LOOP = {
    # RuntimeError: packed: SSA value not found (#1345)
    "through a list and a dict": """\
    nn = [[d0, d0], [d1, d0]]
    dd = {"a": d0, "b": d1}
    for _ in range(2):
        dd = {"a": nn[1][1], "b": dd["a"]}
        sync(d0, nn[0][1])
""",
    # drive(): argument 3 must be a tone, got NoneType None (#1347)
    "through nested lists, driven after the loop": """\
    nn = [[d0, d0], [d0, d0]]
    for _ in range(2):
        sync(nn[1][-2], nn[1][0])
        nn = [[nn[1][0], d0], [nn[0][1], nn[0][-2]]]
        dd = {"a": nn[1][1], "b": d0}
    drive(dd["a"], square(16, 0.45))
""",
    "among three lines": """\
    nn = [[d0, d1], [d0, d1]]
    for _ in range(3):
        sync(nn[0][0], nn[0][1], nn[1][0])
        nn = [[nn[1][0], d1], [nn[0][0], d1]]
    drive(nn[0][0], square(16, 0.45))
""",
}


@pytest.mark.parametrize("threshold", [0, None, 10**6])
@pytest.mark.parametrize("case", list(_REPEATED_IN_A_LOOP))
def test_a_line_passed_to_one_sync_twice_in_a_loop_is_the_same_error_kept(case, threshold):
    source = (
        "def k(q0, q1):\n    d0, d1 = get_drive_line(q0), get_drive_line(q1)\n"
        + _REPEATED_IN_A_LOOP[case]
    )
    namespace: dict = {}
    exec(source, dict(vars(pulse.ops)), namespace)
    with pytest.raises(CompilationError) as raised:
        pulse.compile(pulse.kernel(namespace["k"]), unroll_threshold=threshold).lower(Q[0], Q[1])
    places = "1 and 3" if case == "among three lines" else "1 and 2"
    assert str(raised.value).startswith(f"sync(): lines {places} are the same line")
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "sync(" in text)
    assert raised.value.location.line == line


def test_lines_passed_once_each_sync_as_before():
    @pulse.kernel
    def k(q0, q1):
        lines = [get_drive_line(q0), get_drive_line(q1)]
        probe = get_readout_line(q0)
        drive(lines[0], square(40, 0.1))
        sync(*lines, probe)
        sync(lines[1], lines[0])
        sync(lines)
        drive(lines[1], square(8, 0.1))

    program = pulse.compile(k).lower(Q[0], Q[1])
    assert [(e.kind, e.qudit, e.start, e.end) for e in program.schedule] == [
        ("drive", 0, 0, 40),
        ("drive", 1, 40, 48),
    ]


# ── Errors point at the kernel's source ──────────────────────────────


def _note(excinfo) -> str:
    return "\n".join(getattr(excinfo.value, "__notes__", ()))


def _drive_swapped(d):
    drive(d.tone, square(8, 0.1), tone=d)


def test_a_misspelled_op_from_the_friction_log_names_the_file_and_line():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drvie(d, gaussian(40, 0.1, 10.0))  # pyright: ignore[reportUndefinedVariable]  # noqa: F821

    with pytest.raises(
        CompilationError, match=r"unknown pulse op: drvie; did you mean drive\(\)\?"
    ) as e:
        pulse.compile(k).lower(Q[0])
    note = _note(e)
    assert f'File "{__file__}", line {k.__wrapped__.__code__.co_firstlineno + 3}, in k' in note
    assert "drvie(d, gaussian(40, 0.1, 10.0))" in note


def test_an_error_in_a_helper_shows_the_kernel_line_then_the_helper_line():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        _drive_swapped(d)

    with pytest.raises(CompilationError, match="argument 1 must be a drive line") as e:
        python_ir(k, Q[0])
    note = _note(e)
    assert note.index("_drive_swapped(d)") < note.index("drive(d.tone, square(8, 0.1), tone=d)")
    assert "in _drive_swapped" in note


# A single recovered wait should retain both callers in the source note.
def _invalid_delay(dl):
    wait(dl, 2.5)


def _delay_from_helper(dl):
    _invalid_delay(dl)


# Each written call should report the shared helper's mistake once across all rounds.
def test_separate_helper_calls_in_unrolled_loop_each_report_once():
    def k(q):
        dl = get_drive_line(q)
        for _ in range(3):
            _delay_from_helper(dl)
            _delay_from_helper(dl)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(pulse.kernel(k), unroll_threshold=10**6).lower(Q[0])

    problems = caught.value.problems
    helper_line = _invalid_delay.__code__.co_firstlineno + 1

    assert len(problems) == 2
    for problem in problems:
        assert problem.source == "wait(dl, 2.5)"
        assert problem.line == helper_line


def test_single_invalid_wait_preserves_nested_callers():
    @pulse.kernel
    def k(q):
        dl = get_drive_line(q)
        _delay_from_helper(dl)

    with pytest.raises(CompilationError) as caught:
        pulse.compile(k).lower(Q[0])

    error = caught.value
    note = _note(caught)

    assert error.code == "invalid_duration"
    assert len(error.problems) == 0
    assert error.location is not None
    assert error.location.source == "wait(dl, 2.5)"

    assert note.count("_delay_from_helper(dl)") == 1
    assert note.count("_invalid_delay(dl)") == 1
    assert note.count("wait(dl, 2.5)") == 1

    assert (
        note.index("_delay_from_helper(dl)")
        < note.index("_invalid_delay(dl)")
        < note.index("wait(dl, 2.5)")
    )


def test_an_unknown_name_far_from_any_suggests_nothing():
    @pulse.kernel
    def k(q):
        zzzzqqq(q)  # pyright: ignore[reportUndefinedVariable]  # noqa: F821

    with pytest.raises(CompilationError) as e:
        python_ir(k, Q[0])
    assert str(e.value) == "unknown pulse op: zzzzqqq"


# A global the kernels below read under a close name; none reads it.
use_echoes = True


def _gated(qudit):
    if use_echo:  # pyright: ignore[reportUndefinedVariable]  # noqa: F821
        drive(get_drive_line(qudit), square(40, 0.1))


def _padded(qudit):
    wait(get_drive_line(qudit), pad_cycles + 4)  # pyright: ignore[reportUndefinedVariable]  # noqa: F821


def _plain(qudit):
    wait(get_drive_line(qudit), pad_cycles)  # pyright: ignore[reportUndefinedVariable]  # noqa: F821


@pytest.mark.parametrize(
    "body, message",
    [
        (_gated, r"^name 'use_echo' is not defined; did you mean 'use_echoes'\?\n"),
        (_padded, r"^name 'pad_cycles' is not defined\n"),
        (_plain, r"^name 'pad_cycles' is not defined\n"),
    ],
    ids=["if", "arithmetic", "op_argument"],
)
def test_reading_an_undefined_name_fails_at_the_name(body, message):
    k = pulse.kernel(body)
    with pytest.raises(CompilationError, match=message) as e:
        pulse.compile(k).lower(Q[0])
    assert e.value.code == "unknown_name"
    line = body.__code__.co_firstlineno + 1
    assert f'File "{__file__}", line {line}, in {body.__name__}' in _note(e)


@pytest.mark.parametrize(
    "statement",
    [
        "if undefined_name == 1: wait(d, 4)",
        "wait(d, 4 * undefined_name)",
        "wait(d, -undefined_name)",
        "wait(d, int(undefined_name))",
        "wait(d, [4][undefined_name])",
        "drive(d, square(8, 0.1), tone=undefined_name)",
    ],
)
def test_each_read_of_an_undefined_name_is_refused(statement):
    namespace: dict = {}
    exec(f"def k(q):\n    d = get_drive_line(q)\n    {statement}\n", namespace)
    with pytest.raises(CompilationError, match=r"^name 'undefined_name' is not defined\n"):
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])


def _apply(op, line, waveform):
    op(line, waveform)


def test_ops_by_their_bare_names_still_compile():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(8, 0.1), tone=d.tone)
        wait(d, 4)
        for _ in range(2):
            drive(d, gaussian(40, 0.1, 10.0))

    python_ir(k, Q[0])

    # An op kept or passed by its bare name is called later.
    @pulse.kernel
    def late(q):
        d = get_drive_line(q)
        send = drive
        send(d, square(8, 0.1))
        _apply(drive, d, square(8, 0.1))

    @pulse.kernel
    def direct(q):
        d = get_drive_line(q)
        drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))

    def body(k):
        return pulse.compile(k).lower(Q[0]).mlir().split("\n", 1)[1]

    assert body(late) == body(direct)


def test_pulse_dot_drive_from_the_friction_log_points_at_ops():
    @pulse.kernel
    def k(q):
        d = pulse.get_drive_line(q)
        pulse.drive(d, pulse.gaussian(40, 0.1, 10.0))

    message = (
        r"module 'cudaq_pulse' has no attribute 'get_drive_line': the kernel language is in "
        r"cudaq_pulse.ops; write get_drive_line\(...\) or cudaq_pulse.ops.get_drive_line\(...\)"
    )
    with pytest.raises(CompilationError, match=message):
        python_ir(k, Q[0])

    @pulse.kernel
    def works(q):
        d = pulse.ops.get_drive_line(q)
        pulse.ops.drive(d, pulse.ops.gaussian(40, 0.1, 10.0))

    python_ir(works, Q[0])


def test_a_misspelled_attribute_suggests_the_right_one():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        pulse.ops.drvie(d, square(8, 0.1), d.tone)

    with pytest.raises(
        CompilationError, match=r"on module 'cudaq_pulse.ops'; did you mean 'drive'\?"
    ):
        python_ir(k, Q[0])


# ── assert ───────────────────────────────────────────────────────────


def _unrewritten(source: str):
    """A kernel from *source*, outside pytest's rewriting of assert."""
    namespace: dict = {}
    exec(source, namespace)
    return pulse.kernel(namespace["k"])


def test_assert_with_a_message_from_the_friction_log():
    k = _unrewritten(
        "def k(q, round_count: int):\n"
        "    assert round_count > 0, 'boom'\n"
        "    d = get_drive_line(q)\n"
        "    drive(d, square(8 * round_count, 0.1))\n"
    )
    python_ir(k, Q[0], 2)
    with pytest.raises(CompilationError) as e:
        python_ir(k, Q[0], 0)
    assert str(e.value) == "assertion failed in kernel: boom"


def test_assert_messages_built_with_calls_and_bare_asserts():
    formatted = _unrewritten(
        "def k(n: int):\n    assert n > 0, f'{n} rounds, need {len([1, 2])}'\n"
    )
    bare = _unrewritten("def k(n: int):\n    assert n > 0\n")
    with pytest.raises(CompilationError) as e:
        python_ir(formatted, 0)
    assert str(e.value) == "assertion failed in kernel: 0 rounds, need 2"
    with pytest.raises(CompilationError) as e:
        python_ir(bare, 0)
    assert str(e.value) == "assertion failed in kernel"


def test_raise_still_names_the_exception():
    @pulse.kernel
    def k(n: int):
        if n < 1:
            raise ValueError("n must be positive")

    with pytest.raises(CompilationError, match=r"kernel raised ValueError\('n must be positive'\)"):
        python_ir(k, 0)


# ── Python's own refusal of a computation names the kernel line ──────


class _Refusing:
    """An operand whose operators raise, for the tests below."""

    def __init__(self, error, text=None):
        self.error, self.text = error, text

    def __radd__(self, other):
        raise self.error

    def __neg__(self):
        raise self.error

    def __gt__(self, other):
        raise self.error

    def __repr__(self):
        if self.text is None:
            raise RuntimeError("repr failed")
        return self.text


def _python_says(operation):
    """What Python says when *operation* fails. Python words its own errors
    differently from one version to the next, so a test that expects such a
    text takes it from the Python that runs it."""
    with pytest.raises(Exception) as e:  # noqa: PT011
        operation()
    return str(e.value)


def _refused(body, **scope):
    namespace: dict = {"pulse": pulse, **scope}
    source = f"def k(q, a: float):\n    d = get_drive_line(q)\n    {body}\n"
    exec(compile(source, "<refused>", "exec"), namespace)
    return pulse.compile(pulse.kernel(namespace["k"]))


@pytest.mark.parametrize(
    ("body", "written", "operation"),
    [
        ("drive(d, square(8, 1 / 0))", "1 / 0", lambda: 1 / 0),
        ("wait(d, 8 // 0)", "8 // 0", lambda: 8 // 0),
        ("wait(d, 8 % 0)", "8 % 0", lambda: 8 % 0),
        ("drive(d, square(8, 10.0**400))", "10.0 ** 400", lambda: 10.0**400),
        ("drive(d, square(8, 0**-1))", "0 ** -1", lambda: 0**-1),
        ("wait(d, 1 << -1)", "1 << -1", lambda: 1 << -1),
        (
            "drive(d, square(8, 10**400 * 0.5))",
            "10000000... (401 digits) * 0.5",
            lambda: 10**400 * 0.5,
        ),
        ("drive(d, square(8, a % 0))", "0.5 % 0", lambda: 0.5 % 0),
        ("x = 1\n    x /= 0", "1 /= 0", lambda: 1 / 0),
        ("x = 8\n    x <<= -1", "8 <<= -1", lambda: 8 << -1),
    ],
)
@pytest.mark.filterwarnings("ignore:pulse kernel k")
def test_an_operator_python_refuses_is_a_python_error_at_its_line(body, written, operation):
    with pytest.raises(CompilationError) as e:
        _refused(body).lower(Q[0], 0.5)
    # The operation as written, then Python's own words for refusing it.
    assert str(e.value) == f"failed to evaluate {written}: {_python_says(operation)}"
    assert str(e.value.__cause__) == _python_says(operation)
    assert isinstance(e.value.__cause__, (ArithmeticError, ValueError))
    assert e.value.code == "python_error"
    assert 'File "<refused>", line' in _note(e) and ", in k" in _note(e)


def test_an_operator_of_a_time_that_the_library_refuses_is_a_python_error_too():
    with pytest.raises(CompilationError) as e:
        _refused("wait(d, 8 * pulse.ns / 0)").lower(Q[0], 0.5)
    # The text after the colon is the library's own ZeroDivisionError.
    assert str(e.value) == "failed to evaluate 8 ns / 0: 8 ns / 0 divides a time by zero"
    assert type(e.value.__cause__) is ZeroDivisionError
    assert e.value.code == "python_error"


@pytest.mark.parametrize(
    ("body", "error", "message"),
    [
        ("wait(d, 8 + o)", ValueError("no offset"), "failed to evaluate 8 + <o>: no offset"),
        ("wait(d, -o)", ValueError("mine"), "failed to evaluate -<o>: mine"),
        ("x = 8 < o", ArithmeticError("no order"), "failed to evaluate 8 < <o>: no order"),
    ],
)
def test_an_operator_of_an_object_that_raises_names_the_operation(body, error, message):
    with pytest.raises(CompilationError) as e:
        _refused(body, o=_Refusing(error, "<o>")).lower(Q[0], 0.5)
    assert str(e.value) == message
    assert e.value.__cause__ is error
    assert e.value.code == "python_error"


def test_an_operand_is_named_in_a_bounded_text_and_naming_it_never_raises():
    inner = ValueError("inner")
    with pytest.raises(CompilationError) as e:
        _refused("wait(d, ('a' * 100000) + o)", o=_Refusing(inner, "<o>")).lower(Q[0], 0.5)
    assert str(e.value) == (
        "failed to evaluate 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa... (100002 characters) "
        "+ <o>: inner"
    )
    # An operand whose repr raises is named by its type: the error stays Python's.
    with pytest.raises(CompilationError) as e:
        _refused("wait(d, 8 + o)", o=_Refusing(inner)).lower(Q[0], 0.5)
    assert str(e.value) == "failed to evaluate 8 + <_Refusing>: inner"
    assert e.value.__cause__ is inner


@pytest.mark.parametrize(
    ("body", "kind", "message"),
    [
        # An error cudaq-pulse raises from an operator is its own, as it is.
        ("wait(d, 10**400 * pulse.ns)", pulse.InvalidValueError, "a time is at most"),
        # Any other class an operator raises is not Python refusing a number.
        ("wait(d, 8 + o)", RuntimeError, "not arithmetic"),
        ("wait(d, 8 + 'a')", TypeError, lambda: 8 + "a"),
        # A ValueError of an instruction that is no operator is not an operator's.
        ("x = f'{1.5:d}'", ValueError, lambda: format(1.5, "d")),
    ],
)
def test_only_an_arithmetic_error_of_an_operator_is_relabelled(body, kind, message):
    with pytest.raises(kind) as e:
        _refused(body, o=_Refusing(RuntimeError("not arithmetic"), "<o>")).lower(Q[0], 0.5)
    assert type(e.value) is kind
    # A text of the library or of the test, or Python's own for the operation.
    assert str(e.value).startswith(message if isinstance(message, str) else _python_says(message))
    assert "failed to evaluate" not in str(e.value)
    assert 'File "<refused>", line 3, in k' in _note(e)


def test_a_failing_call_keeps_the_call_form():
    def helper(x):
        return 8 // x

    with pytest.raises(CompilationError) as e:
        _refused("wait(d, divmod(8, 0)[0])").lower(Q[0], 0.5)
    says = _python_says(lambda: divmod(8, 0))
    assert str(e.value) == f"failed to evaluate divmod(8, 0): {says}"
    # So does a function Python runs: the operator in it is not the trace's.
    with pytest.raises(CompilationError) as e:
        _refused("wait(d, helper(0))", helper=helper).lower(Q[0], 0.5)
    assert str(e.value) == f"failed to evaluate helper(0): {_python_says(lambda: 8 // 0)}"


@pytest.mark.parametrize(
    ("body", "argument"),
    [
        ("drive(d, square(8, 10**400))", "square amplitude"),
        ("drive(d, square(8, amplitude=10**400))", "square amplitude"),
        ("drive(d, gaussian(32, 0.1, 10**400))", "gaussian sigma"),
        ("drive(d, gaussian(32, 0.1, sigma=10**400))", "gaussian sigma"),
        ("drive(d, gaussian(32, 10**400, 8))", "gaussian amplitude"),
        ("drive(d, drag(32, 0.1, 8, 10**400))", "drag beta"),
        ("drive(d, custom_samples([10**400, 0.0]))", "custom_samples() samples"),
        ("shift_phase(d.tone, 10**400)", "shift_phase phase"),
        ("set_phase(d.tone, 10**400)", "set_phase phase"),
        ("shift_frequency(d.tone, 10**400)", "shift_frequency frequency"),
        ("set_frequency(d.tone, 10**400)", "set_frequency frequency"),
        ("set_frequency(d.tone, frequency=10**400)", "set_frequency frequency"),
        ("drive(d, square(8, a * 10**400))", "a pulse op operand"),
        ("wait(d, a * 10**400)", "a pulse op operand"),
    ],
)
def test_a_number_no_float_holds_names_the_argument_it_was_given_as(body, argument):
    with pytest.raises(CompilationError) as e:
        _refused(body).lower(Q[0], 0.5)
    assert (
        str(e.value) == f"{argument} must be a number a float holds, got 10000000... (401 digits)"
    )
    assert e.value.code == "wrong_argument"
    assert type(e.value.__cause__) is OverflowError
    assert 'File "<refused>", line 3, in k' in _note(e)


def test_a_list_amplitude_no_float_holds_is_named_too():
    with pytest.raises(
        CompilationError, match="square amplitude must be a number a float holds, got "
    ) as e:
        _refused("drive(d, square(8, [10**400, 0]))").lower(Q[0], 0.5)
    assert len(str(e.value)) < 120


# ── Unsupported constructs are named, with what to write instead ─────


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("match (1, 2):\n        case (a, b):\n            pass", "match statements with sequence"),
        ("match {1: 2}:\n        case {1: v}:\n            pass", "use if/elif with =="),
        ("global G\n    G = 1", r"assignments to globals are not supported.*keep the value"),
        ("d.name = 'x'", r"attribute assignments \(obj.x = ...\) are not supported"),
        ("class C:\n        pass", "class definitions are not supported.*module level"),
        ("n = 0\n    while n < 2:\n        n += 1", "while loops are not supported"),
    ],
)
def test_unsupported_constructs_say_what_they_are(body, message):
    namespace: dict = {}
    exec(f"def k(q):\n    d = get_drive_line(q)\n    {body}\n", namespace)
    with pytest.raises(CompilationError, match=message) as e:
        python_ir(pulse.kernel(namespace["k"]), Q[0])
    assert "bytecode" not in str(e.value)


def test_an_unsupported_try_points_to_the_try_line():
    @pulse.kernel
    def k(q):
        try:
            # Pick the first amplitude.
            amps = [0.1, 0.2]
            drive(get_drive_line(q), square(16, amps[0]))
        except IndexError:
            pass

    with pytest.raises(CompilationError, match="try and with statements") as e:
        python_ir(k, Q[0])
    assert e.value.location.line == k.__wrapped__.__code__.co_firstlineno + 2
    assert "try:" in _note(e)


def _enclosed(body, call="k"):
    """A kernel over a function ``k(q)`` of *body*, defined where ``n`` is 3."""
    namespace: dict = {}
    exec(
        f"def make():\n    n = 3\n    def k(q):\n        {body}\n    return k, lambda: n\n"
        "k, n = make()\ndef calls_k(q):\n    k(q)\n",
        namespace,
    )
    return pulse.kernel(namespace[call]), namespace["n"]


@pytest.mark.parametrize("call", ["k", "calls_k"])
@pytest.mark.parametrize(
    "body",
    [
        "nonlocal n; n = 1",
        "nonlocal n; n += 1",
        "nonlocal n; del n",
        "nonlocal n; xs = [(n := x) for x in (1, 2)]",
    ],
)
def test_an_assignment_to_a_nonlocal_variable_is_refused(body, call):
    k, n = _enclosed(f"{body}; wait(get_drive_line(q), 8)", call)
    with pytest.raises(
        CompilationError, match=r"assignments to nonlocal variables are not supported.*keep the"
    ) as e:
        k.lower(Q[0])
    assert e.value.code == "unsupported_construct"
    assert "line 4, in k" in _note(e)
    assert n() == 3


@pytest.mark.parametrize(
    ("body", "cycles"),
    [
        # A comprehension's own variable, which a generator expression closes
        # over, with the name of a variable read from the enclosing scope.
        ("t = n + sum([sum(n * x for x in (1, 2)) for n in (1, 2)])", 12),
        # A name a generator expression binds in the kernel, for itself.
        ("t = sum(y for x in (1, 2, 3) if (y := x * x) > 1)", 13),
        ("t = 1; t += 1; u = sum(t * x for x in (1, 2)); t = u", 6),
    ],
)
def test_a_kernels_own_closed_over_names_may_be_assigned(body, cycles):
    k, _ = _enclosed(f"{body}; drive(get_drive_line(q), square(t, 0.1))")
    assert [e.duration_cycles for e in k.lower(Q[0]).schedule] == [cycles]


# ── A pulse value in a message is named by what it is ────────────────

_INTERNAL_NAME = re.compile(r"%v\d|IRValue|_NotMeasurement|UndecidableComparison|_Choice")
# Where the message is Python's own, Python words the class of what it got.
_IR_NAME = re.compile(r"%v\d")
_RUNS = "a measurement result is known only when the program runs"


def _named(body, **scope):
    namespace: dict = {"pulse": pulse, **scope}
    exec(
        "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
        "    s0 = readout(r, square(200, 0.05))\n    s1 = readout(r, square(200, 0.05))\n"
        f"    {body}\n",
        namespace,
    )
    return pulse.compile(pulse.kernel(namespace["k"]))


@pytest.mark.level1
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("x = sum([s0, s1])", "cannot trace sum() of a measurement result"),
        ("x = max((s0, s1))", "cannot trace"),
        (
            "outcomes = [readout(r, square(200, 0.05)) for _ in range(3)]\n    x = sum(outcomes)",
            "cannot trace sum() of a measurement result",
        ),
        ("x = max([s0, 1], 1)", "cannot trace max() of a measurement result"),
    ],
)
def test_a_call_with_measurement_results_in_a_container_names_the_runtime_value(body, message):
    with pytest.raises(CompilationError) as e:
        _named(body).lower(Q[0])
    assert str(e.value).startswith(message)
    assert "known only when the program runs" in str(e.value)
    assert "branch on it directly" in str(e.value)
    assert e.value.code == "runtime_value"
    assert not _INTERNAL_NAME.search(str(e.value))


@pytest.mark.parametrize(
    ("body", "message", "code"),
    [
        # A function of one number given a pulse value alone: the error is the value's.
        ("x = int(not s0)", f"cannot trace int() of (not measurement): {_RUNS}", "python_error"),
        ("x = float(not s0)", f"cannot trace float() of (not measurement): {_RUNS}", None),
        ("x = int(s0 == 1)", f"cannot trace int() of (measurement == 1): {_RUNS}", None),
        ("x = int(s0 != s1)", "cannot trace int() of (measurement != measurement): ", None),
        (
            "import math\n    x = math.sqrt(not s0)",
            "cannot trace sqrt() of (not measurement)",
            None,
        ),
        ("x = int(d)", "cannot trace int() of a drive line: a drive line is not a number", None),
        ("x = float(d.tone)", "cannot trace float() of a tone: a tone is not a number", None),
        ("x = abs(square(8, 0.1))", "cannot trace abs() of a waveform: a waveform is not", None),
        ("x = int(s0)", "cannot trace int() of a measurement result: it is", "runtime_value"),
        # A list, tuple or string indexed by one.
        ("x = [0.1, 0.2][s0]", f"cannot trace list[measurement]: {_RUNS}, so it", "python_error"),
        ("x = [0.1, 0.2][not s0]", "cannot trace list[(not measurement)]: ", "python_error"),
        ("x = [0.1, 0.2][s0:]", f"cannot trace list[measurement:]: {_RUNS}", "python_error"),
        ("x = (1, 2)[d]", "cannot trace tuple[drive line]: a drive line is not an index", None),
        ("a = [0, 1]\n    a[s0] = 2", "cannot trace list[measurement]: ", "python_error"),
        ("a = [0, 1]\n    del a[s0]", "cannot trace list[measurement]: ", "python_error"),
        # A pulse value indexed itself: read, assigned or deleted.
        ("x = d[0]", "cannot trace (drive line)[0]: a drive line is not indexed", "python_error"),
        ("d[0] = 1", "cannot trace (drive line)[0]: a drive line is not indexed", "python_error"),
        ("del d[0]", "cannot trace (drive line)[0]: a drive line is not indexed", "python_error"),
        (
            "x = square(8, 0.1)[0]",
            "cannot trace (waveform)[0]: a waveform is not indexed; read its samples with "
            "pulse.controller.sample_waveform after compiling",
            "python_error",
        ),
        ("x = square(8, 0.1)[:4]", "cannot trace (waveform)[:4]: a waveform is not", None),
        ("x = d[s0]", "cannot trace (drive line)[measurement]: a drive line is not indexed", None),
        ("x = s0[0]", "cannot trace (measurement)[0]: a measurement result is not indexed", None),
        ("x = (not s0)[0]", "cannot trace (not measurement)[0]: `not` of a measurement", None),
        # Arguments of pulse operations.
        (
            "wait(d, s0)",
            "wait duration must be an integer number of clock cycles, got a meas",
            None,
        ),
        ("wait(d, not s0)", "clock cycles, got `not` of a measurement result", "invalid_duration"),
        ("wait(d, s0 == 1)", "clock cycles, got (measurement == 1)", None),
        ("wait(d, r)", "clock cycles, got a readout line", None),
        ("drive(d, square(s0, 0.1))", "square duration must be an integer number of clock", None),
        ("drive(d, square(8, s0))", "or [re, im], got a measurement result", "wrong_argument"),
        ("drive(d, square(8, [s0, 0.0]))", "or [re, im], got [measurement, 0.0]", None),
        (
            "drive(d, gaussian(32, 0.1, s0))",
            "gaussian sigma must be a real number, got a meas",
            None,
        ),
        (
            "drive(d, custom_samples([d, 0.0]))",
            "samples must be real numbers, got a drive line",
            None,
        ),
        ("shift_phase(d.tone, s0)", "shift_phase phase must be a real number, got a meas", None),
        ("wait(d, 10, bounds=(s0, 20))", "the lowest length of a wait must be an integer", None),
        ("drive(s0 == 1, square(8, 0.1))", "got the comparison (measurement == 1)", None),
        ("sync(d, s0 == 1)", "must be a line, got the comparison (measurement == 1)", None),
        (
            "x = pulse.round_duration(s0, 3)",
            "round_duration() takes a line from get_drive_line or get_readout_line, got a meas",
            "wrong_argument",
        ),
        (
            "x = pulse.round_duration(d, s0)",
            "round_duration() takes a finite, non-negative number of cycles, got a measurement",
            "invalid_duration",
        ),
        (
            "x = pulse.round_duration(d, 8, s0)",
            "round_duration() direction must be one of up, down, nearest, got a measurement",
            "invalid_duration",
        ),
        ("for _ in range(s0):\n        pass", "got (a measurement result)", "wrong_argument"),
        # Comparisons and operators.
        (
            "if d == 1:\n        pass",
            "cannot compare a pulse value at trace time (drive line == 1)",
            None,
        ),
        ("x = d & 1", "cannot trace drive line & 1: a drive line is not a", "runtime_value"),
        ("x = d + 1", "cannot trace (drive line + 1): a drive line is not a number", None),
        ("x = d\n    x += 1", "cannot trace (drive line += 1): a drive line is not a number", None),
        ("x = square(8, 0.1) * s0", "cannot trace (waveform * measurement): ", None),
        ("x = -(not s0)", "cannot trace `-` of a pulse value", "runtime_value"),
        ("s0()", "cannot call a measurement result in a kernel", "unsupported_construct"),
        ("x = bool(d)", "cannot decide a drive line at trace time", "runtime_value"),
    ],
)
def test_a_pulse_value_in_a_message_is_named_by_what_it_is(body, message, code):
    with pytest.raises(CompilationError) as e:
        _named(body).lower(Q[0])
    assert message in str(e.value)
    assert not _INTERNAL_NAME.search(str(e.value)), str(e.value)
    assert code is None or e.value.code == code


@pytest.mark.parametrize(
    ("body", "expression"),
    [
        ("x = square(8, 0.1) + 0.5", "(waveform + 0.5)"),
        ("x = 0.5 - square(8, 0.1)", "(0.5 - waveform)"),
        ("x = 2 / square(8, 0.1)", "(2 / waveform)"),
        ("x = square(8, 0.1) / square(8, 0.1)", "(waveform / waveform)"),
        ("x = square(8, 0.1) ** 2", "(waveform ** 2)"),
        ("x = square(8, 0.1) * d", "(waveform * drive line)"),
    ],
)
def test_an_operator_a_waveform_has_no_function_for_is_refused(body, expression):
    with pytest.raises(CompilationError) as e:
        _named(body).lower(Q[0])
    assert str(e.value).startswith(f"cannot trace {expression}: a waveform takes no `")
    takes = "a waveform takes + and - with a waveform, * with a waveform or a number"
    assert takes in str(e.value)


class _Fails:
    """A callable Python runs as it is, which fails for its own reason."""

    def __init__(self, error):
        self.error = error

    def __call__(self, *args):
        raise self.error


class _OwnError(ValueError):
    pass


def _raise_own(value):
    raise ValueError("own reason")


# A function of the math module, as the tracer tells one, that Python runs.
_of_math = functools.partial(_raise_own)
_of_math.__module__ = "math"  # type: ignore[attr-defined]
_of_math.__name__ = "of_math"  # type: ignore[attr-defined]


class _Shown:
    """A value Python prints as *text*, where the library names a pulse value."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


@pytest.mark.parametrize(
    ("body", "written", "says"),
    [
        # The cause is the argument count, a keyword, another argument: Python's
        # words, taken from the same call on plain values.
        (
            "L = []\n    L.append(d, r)",
            "failed to evaluate append(drive line, readout line)",
            lambda: [].append(1, 2),
        ),
        (
            "L = []\n    L.insert(d)",
            "failed to evaluate insert(drive line)",
            lambda: [].insert(1),
        ),
        (
            "x = isinstance(d, 5)",
            "failed to evaluate isinstance(drive line, 5)",
            lambda: isinstance(1, 5),
        ),
        (
            "x = sorted([d], key=5)",
            "failed to evaluate sorted([drive line], key=5)",
            lambda: sorted([1], key=5),
        ),
        (
            "x = int(d, base=2)",
            "failed to evaluate int(drive line, base=2)",
            lambda: int(1.5, base=2),
        ),
        (
            "L = [1]\n    x = L.index([d])",
            "failed to evaluate index([drive line])",
            lambda: [1].index([_Shown("drive line")]),
        ),
        # Not a list, tuple or string: the TypeError is the dict's, of an unhashable key.
        (
            "x = {0: 1}[[d]]",
            "subscript failed: dict[[drive line]]",
            lambda: {0: 1}[[1]],
        ),
        (
            "x = {0: 1}[[s0]]",
            "subscript failed: dict[[measurement]]",
            lambda: {0: 1}[[1]],
        ),
        # The library's own words for a key that is not there.
        ("x = {0: 1}[s0]", "subscript failed: dict[measurement]", "measurement"),
        # A callable that fails for its own reason, whatever it was given.
        ("x = fails(not s0)", "((not measurement))", "division by zero"),
        ("x = missing(not s0)", "((not measurement))", lambda: {}["nokey"]),
        ("x = own(not s0)", "((not measurement))", "mine in helper"),
        ("x = fails([d, r])", "([drive line, readout line])", "division by zero"),
        # A function of one number that fails with another class than TypeError.
        ("x = of_math(d)", "of_math(drive line)", "own reason"),
        ("x = of_math(not s0)", "of_math((not measurement))", "own reason"),
    ],
)
def test_an_error_that_is_not_the_pulse_values_keeps_pythons_message(body, written, says):
    scope = {
        "fails": _Fails(ZeroDivisionError("division by zero")),
        "missing": _Fails(KeyError("nokey")),
        "own": _Fails(_OwnError("mine in helper")),
        "of_math": _of_math,
    }
    with pytest.raises(CompilationError) as e:
        _named(body, **scope).lower(Q[0])
    # What was written, then the reason: the test's own text, or Python's own
    # for the same call.
    reason = says if isinstance(says, str) else _python_says(says)
    assert str(e.value).endswith(f"{written}: {reason}")
    assert e.value.code == "python_error"
    assert "known only when the program runs" not in str(e.value)
    assert "is not a number" not in str(e.value) and "is not an index" not in str(e.value)
    assert not _IR_NAME.search(str(e.value)), str(e.value)


@pytest.mark.parametrize(
    ("body", "written", "operation"),
    [
        ("x = int('a')", "failed to evaluate int('a')", lambda: int("a")),
        (
            "x = int('x', base=16)",
            "failed to evaluate int('x', base=16)",
            lambda: int("x", base=16),
        ),
        ("x = [1, 2][5]", "subscript failed: list[5]", lambda: [1, 2][5]),
        ("x = {0: 1}['k']", "subscript failed: dict['k']", lambda: {0: 1}["k"]),
        ("x = [None][0][0]", "subscript failed: NoneType[0]", lambda: [None][0][0]),
        (
            "a = [1]\n    a[3] = 0",
            "assignment failed: list[3] = ...",
            lambda: [1].__setitem__(3, 0),
        ),
        ("a = [1]\n    del a[3]", "del failed: list[3]", lambda: [1].__delitem__(3)),
        (
            "x = [1, 2]['a':]",
            "subscript failed: list[slice('a', None, None)]",
            lambda: [1, 2]["a":],
        ),
    ],
)
def test_python_errors_about_plain_values_read_as_before(body, written, operation):
    with pytest.raises(CompilationError) as e:
        _named(body).lower(Q[0])
    assert str(e.value) == f"{written}: {_python_says(operation)}"
    assert e.value.code == "python_error"


@pytest.mark.parametrize(
    ("body", "message", "code"),
    [
        (
            "wait(d, 'a')",
            r"wait duration must be an integer .* cycles, got 'a'",
            "invalid_duration",
        ),
        ("wait(d, None)", r"wait duration must be an integer .* cycles, got None", None),
        (
            "drive(d, square(8, 'a'))",
            r"square amplitude must be a number or \[re, im\], got 'a'",
            None,
        ),
        ("for _ in range('a'):\n        pass", r"range\(\) bounds must be .* got \(str\)", None),
        (
            "x = pulse.round_duration(d, -1)",
            r"finite, non-negative number of cycles, got -1",
            "invalid_duration",
        ),
        (
            "x = pulse.round_duration(d, 8, 'x')",
            r"direction must be one of .*, got 'x'",
            "invalid_duration",
        ),
    ],
)
def test_messages_about_plain_values_read_as_before(body, message, code):
    with pytest.raises(CompilationError, match=message) as e:
        _named(body).lower(Q[0])
    assert code is None or e.value.code == code
