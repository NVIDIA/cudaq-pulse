# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A float parameter that tracing makes static warns once."""

from __future__ import annotations

import math
import threading
import warnings

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import square

from tests._handles import Q


def _lower_three(
    kernel, *args: float, step: float = 0.01
) -> tuple[list[warnings.WarningMessage], int]:
    compiled = pulse.compile(kernel, unroll_threshold=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(3):
            compiled.lower(Q[0], *[a + step * i for a in args])
    return _specializations(caught), compiled.cache_info().compiled


def _specializations(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in caught if issubclass(w.category, RuntimeWarning)]


def _exec_kernel(source: str, **names):
    namespace: dict = {"math": math, **names}
    exec(source, namespace)
    return pulse.kernel(namespace["k"])


def test_a_wait_length_from_the_friction_log_compiles_once_without_a_warning():
    @pulse.kernel
    def t1_shot(q, wait_ns: float):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        wait(d, wait_ns)

    caught, compiled = _lower_three(t1_shot, 2000.0, step=40.0)
    assert caught == []
    assert compiled == 1
    assert t1_shot.runtime_parameters == ("wait_ns",)


def test_a_waveform_duration_compiles_once_without_a_warning():
    @pulse.kernel
    def k(q, width: float):
        d = get_drive_line(q)
        drive(d, square(width, 0.1))

    caught, compiled = _lower_three(k, 40.0, step=8.0)
    assert caught == []
    assert compiled == 1
    assert k.runtime_parameters == ("width",)


@pytest.mark.parametrize(
    ("signed", "plain"), [("+x", "x"), ("-+x", "-x"), ("+(2 * x + 0.1)", "2 * x + 0.1")]
)
def test_a_unary_plus_keeps_the_argument_a_runtime_parameter(signed, plain):
    source = (
        "def k(q, x: float):\n"
        "    d = get_drive_line(q)\n"
        "    shift_phase(d.tone, {})\n"
        "    drive(d, square(40, 0.1))\n"
    )
    k = _exec_kernel(source.format(signed))
    assert _lower_three(k, 0.1) == ([], 1)
    assert k.runtime_parameters == ("x",)
    expected = _exec_kernel(source.format(plain))
    assert k.lower(Q[0], 0.1).mlir() == expected.lower(Q[0], 0.1).mlir()


def test_a_waveform_duration_through_floor_division_still_warns_once():
    @pulse.kernel
    def k(q, width: float):
        d = get_drive_line(q)
        drive(d, square(width // 2, 0.1))

    caught, compiled = _lower_three(k, 40.0, step=8.0)
    assert compiled == 3
    (w,) = caught
    message = str(w.message)
    assert "k(): float argument 'width'" in message
    assert "must be an integer, such as a waveform duration" in message
    assert "compiled again for every new value of 'width'" in message
    line = k.__wrapped__.__code__.co_firstlineno + 3
    assert f"such as a waveform duration at line {line}," in message
    assert w.filename == __file__


def test_a_wait_length_through_floor_division_still_warns():
    @pulse.kernel
    def k(q, tau: float):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        wait(d, tau // 2)

    caught, compiled = _lower_three(k, 400.0, step=4.0)
    assert compiled == 3
    (w,) = caught
    assert "float argument 'tau'" in str(w.message)


@pytest.mark.parametrize(
    ("expression", "operation"),
    [
        ("abs(amp)", "abs()"),
        ("min(amp, 0.5)", "min()"),
        ("math.sin(amp)", "sin()"),
        ("0.1 if amp < 0.5 else 0.2", "the comparison <"),
        ("0.1 * (amp < 0.5)", "the comparison <"),
        ("0.3 - (amp > 0.05) / 5", "the comparison >"),
        ("sum([amp > 0.05, amp < 0.5]) / 10", "the comparison >"),
        ("amp // 0.03 * 0.01", "the operator //"),
        ("amp % 0.03", "the operator %"),
        ("amp ** 2", "the operator **"),
        ("len({amp, 0.5}) / 10", "a set or a dict key"),
        ("{amp: 0.2}[amp]", "a set or a dict key"),
    ],
)
def test_nonlinear_uses_name_the_operation_and_line(expression, operation):
    k = _exec_kernel(
        "def k(q, amp: float):\n"
        "    d = get_drive_line(q)\n"
        f"    drive(d, square(10, {expression}))\n"
    )
    caught, compiled = _lower_three(k, 0.1)
    assert compiled == 3
    (w,) = caught
    assert f"float argument 'amp' is used in {operation} at line 3," in str(w.message)


@pytest.mark.parametrize("theta", [3.7, -9.2, 6.0])
@pytest.mark.parametrize(
    "expression",
    [
        "theta % (2 * math.pi)",
        "7.5 % theta",
        "(theta + 0.3) % 2",
        "theta // 0.5 * 0.5",
        "theta ** 2",
        "2 ** theta",
        "0.5 * (theta > 4)",
        "(theta < 4) + 0.25 - (theta > 0) / 2",
        "-abs(theta < 4)",
    ],
)
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_floor_division_remainder_and_power_give_pythons_value(expression, theta):
    source = (
        "def k(q{}):\n"
        "    d = get_drive_line(q)\n"
        "    shift_phase(d.tone, {})\n"
        "    drive(d, square(40, 0.1))\n"
    )
    value = eval(expression, {"math": math, "theta": theta})
    computed = _exec_kernel(source.format(", theta: float", expression))
    expected = _exec_kernel(source.format("", repr(value)))
    assert computed.lower(Q[0], theta).mlir() == expected.lower(Q[0]).mlir()


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("expression", ["amp * on", "on * amp", "amp + on", "amp - on", "on - amp"])
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_static_argument_computes_with_a_bool_as_a_runtime_one_does(expression, on):
    source = (
        "def k(q{}):\n"
        "    d = get_drive_line(q)\n"
        "    shift_phase(d.tone, {})\n"
        "    drive(d, square({}, 0.1))\n"
    )
    runtime = _exec_kernel(source.format(", amp: float, on: bool", expression, "40"))
    runtime.lower(Q[0], 0.1, on)
    assert runtime.runtime_parameters == ("amp",)
    static = _exec_kernel(
        source.format(", amp: float, on: bool", expression, "40 if amp < 0.5 else 80")
    )
    value = eval(expression, {"amp": 0.1, "on": on})
    expected = _exec_kernel(source.format("", repr(value), "40"))
    assert static.lower(Q[0], 0.1, on).mlir() == expected.lower(Q[0]).mlir()
    assert static.runtime_parameters == ()


def test_a_structural_use_names_the_line_and_suggests_int_or_a_fixed_value():
    k = _exec_kernel(
        "def k(q, n: float):\n"
        "    d = get_drive_line(q)\n"
        "    for _ in range(int(n)):\n"
        "        drive(d, square(40, 0.1))\n"
    )
    caught, compiled = _lower_three(k, 2.0, step=1.0)
    assert compiled == 3
    (w,) = caught
    message = str(w.message)
    assert "k(): float argument 'n' is used in a range() bound at line 3," in message
    assert "annotate it as int, or give it a fixed value," in message
    assert issubclass(w.category, pulse.PulseWarning)
    assert issubclass(w.category, RuntimeWarning)


@pytest.mark.parametrize("amps", [[0.1, 0.3], [0.1, 0.15]])
@pytest.mark.parametrize("test", ["any(a > 0.2 for a in amps)", "all(a < 0.2 for a in amps)"])
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_any_and_all_take_a_generator_of_comparisons_of_arguments(test, amps):
    source = (
        "def k(q{}):\n    d = get_drive_line(q)\n    drive(d, square(40, 0.4 if {} else 0.5))\n"
    )
    computed = _exec_kernel(source.format(", amps: list[float]", test))
    expected = _exec_kernel(source.format("", eval(test, {"amps": amps})))
    assert computed.lower(Q[0], amps).mlir() == expected.lower(Q[0]).mlir()


def test_the_warning_follows_filters_on_pulse_warnings_and_runtime_warnings():
    source = "def k(q, n: float):\n    d = get_drive_line(q)\n    drive(d, square(int(n), 0.1))\n"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=pulse.PulseWarning)
        with pytest.raises(pulse.PulseWarning, match="float argument 'n'"):
            pulse.compile(_exec_kernel(source)).lower(Q[0], 8.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        pulse.compile(_exec_kernel(source)).lower(Q[0], 8.0)
    assert not _specializations(caught)


def test_a_use_in_a_helper_names_the_kernel_line_and_the_helper_line():
    k = _exec_kernel(
        "def pulse_of(width):\n"
        "    return square(width // 2, 0.1)\n"
        "def k(q, width: float):\n"
        "    d = get_drive_line(q)\n"
        "    drive(d, pulse_of(width))\n",
        square=square,
    )
    caught, _ = _lower_three(k, 40.0, step=8.0)
    (w,) = caught
    assert "argument 'width' is used in " in str(w.message)
    assert " at line 5 (in pulse_of(), line 2)," in str(w.message)


@pytest.mark.parametrize(
    "expression",
    [
        "float(f'{amp}')",
        "float(f'{amp:.2f}')",
        "float('%s' % amp)",
        "{'0.123 V': 0.3}[f'{amp} V']",
        "len(f'{amp > 0.1}') / 10",
    ],
)
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_string_holds_the_arguments_value(expression):
    source = "def k(q{}):\n    d = get_drive_line(q)\n    drive(d, square(40, {}))\n"
    computed = _exec_kernel(source.format(", amp: float", expression))
    expected = _exec_kernel(source.format("", eval(expression, {"amp": 0.123})))
    assert computed.lower(Q[0], 0.123).mlir() == expected.lower(Q[0]).mlir()


def test_the_warning_is_once_per_kernel_and_parameter_not_per_call():
    k = _exec_kernel(
        "def k(q, width: float, amp: float):\n"
        "    d = get_drive_line(q)\n"
        "    drive(d, square(width // 2, 0.1))\n"
        "    drive(d, square(40, abs(amp)))\n"
    )
    first, second = pulse.compile(k), pulse.compile(k)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for compiled in (first, second, first):
            for width in (40.0, 48.0, 40.0):
                compiled.lower(Q[0], width, 0.2)
                compiled.lower(Q[0], width, 0.2)
                k.lower(Q[0], width, 0.3)
    caught = _specializations(caught)
    assert sorted(_parameter(w) for w in caught) == ["'amp'", "'width'"]
    assert first.cache_info().compiled == 2


def _parameter(w: warnings.WarningMessage) -> str:
    return str(w.message).split("float argument ", 1)[1].split(" ", 1)[0]


@pytest.mark.parametrize(
    "expression",
    [
        "[0.1, 0.2][amp > 0.5]",
        "(0.1, 0.2)[amp == 0.7]",
        "np.array([0.1, 0.2])[int(2 * amp)]",
        "{0.5: 0.1, 0.7: 0.2}[amp]",
        "dict(zip([amp / 2, amp], [0.1, 0.2]))[0.7]",
    ],
)
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_subscript_reads_by_the_arguments_value(expression):
    source = "def k(q{}):\n    d = get_drive_line(q)\n    drive(d, square(40, {}))\n"
    computed = _exec_kernel(source.format(", amp: float", expression), np=np)
    assert (
        computed.lower(Q[0], 0.7).mlir() == _exec_kernel(source.format("", 0.2)).lower(Q[0]).mlir()
    )


@pytest.mark.parametrize(
    "expression",
    [
        "len(set(xs)) / 10",
        "len({xs[0] * 1, 0.1, 0.2}) / 10",
        "len({(xs[0], 1), (0.1, 1), (0.1, 2)}) / 10",
        "{0.1: 0.3, xs[0]: 0.2}[0.1]",
        "sum({xs[0]: 0.1, xs[2]: 0.1, 0.1: 0.1}.values())",
        "0.2 if 0.1 in {xs[0]: 1} else 0.3",
        "0.2 if {xs[0]} == {0.1} else 0.3",
    ],
)
@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_set_and_a_dict_hold_equal_arguments_once(expression):
    source = "def k(q{}):\n    d = get_drive_line(q)\n    drive(d, square(40, {}))\n"
    computed = _exec_kernel(source.format(", xs: list[float]", expression))
    assert eval(expression, {"xs": [0.1, 0.1, 0.2]}) == 0.2
    assert (
        computed.lower(Q[0], [0.1, 0.1, 0.2]).mlir()
        == _exec_kernel(source.format("", 0.2)).lower(Q[0]).mlir()
    )


@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_missing_key_is_named_by_the_arguments_value():
    k = _exec_kernel(
        "def k(q, amp: float):\n    drive(get_drive_line(q), square(40, {0.5: 0.1}[amp]))\n"
    )
    with pytest.raises(pulse.CompilationError, match=r"subscript failed: dict\[0\.7\]"):
        k.lower(Q[0], 0.7)


def test_compiles_tracing_at_once_warn_once():
    barrier = threading.Barrier(2, timeout=30)

    def meet():
        barrier.wait()

    @pulse.kernel
    def k(q, width: float):
        d = get_drive_line(q)
        meet()
        drive(d, square(width // 2, 0.1))

    compiled = [pulse.compile(k), pulse.compile(k)]
    errors: list[BaseException] = []

    def lower(c):
        try:
            c.lower(Q[0], 40.0)
        except BaseException as e:
            errors.append(e)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        threads = [threading.Thread(target=lower, args=(c,)) for c in compiled]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    assert errors == []
    assert len(_specializations(caught)) == 1


def test_linear_uses_stay_runtime_parameters_and_do_not_warn():
    @pulse.kernel
    def k(q, amp: float, phase: float):
        d = get_drive_line(q)
        shift_phase(d.tone, -phase / 2)
        drive(d, square(10, 2 * amp - 0.1))

    caught, compiled = _lower_three(k, 0.1, 0.2)
    assert caught == []
    assert compiled == 1


@pytest.mark.parametrize(
    "expression",
    [
        "np.mean([amp, 0.1])",
        "np.average((amp, 0.1))",
        "np.var(a=[amp, 2 * amp])",
        "np.array([[amp, 0.1], [0.2, amp]]).mean()",
        "np.linalg.det([[amp, 0.1], [0.1, amp]])",
        "np.fft.fft([amp, 0.1])[0].real",
    ],
)
def test_a_numpy_call_takes_arguments_in_a_list_or_an_array_by_their_values(expression):
    source = "def k(q{}):\n    drive(get_drive_line(q), square(40, {}))\n"
    k = _exec_kernel(source.format(", amp: float", expression), np=np)
    caught, compiled = _lower_three(k, 0.3)
    assert compiled == 3
    (w,) = caught
    assert "float argument 'amp' is used in" in str(w.message)
    value = float(eval(expression, {"np": np, "amp": 0.3}))
    expected = _exec_kernel(source.format("", repr(value)))
    assert k.lower(Q[0], 0.3).mlir() == expected.lower(Q[0]).mlir()


@pytest.mark.parametrize("expression", ["amp * {}", "{} * amp", "amp + {}", "amp - {}", "amp / {}"])
def test_an_argument_computes_with_an_array_item_by_item(expression):
    source = (
        "def k(q, amp: float):\n"
        "    d = get_drive_line(q)\n"
        "    a = np.array([0.5, 0.8])\n"
        "    for x in {}:\n"
        "        drive(d, square(40, x))\n"
    )
    items = f"[{expression.format(0.5)}, {expression.format(0.8)}]"
    computed = _exec_kernel(source.format(expression.format("a")), np=np)
    expected = _exec_kernel(source.format(items), np=np)
    assert computed.lower(Q[0], 0.1).mlir() == expected.lower(Q[0], 0.1).mlir()
    assert computed.runtime_parameters == ("amp",)


@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_an_array_changes_in_place_by_the_arguments_value():
    source = (
        "def k(q{}):\n"
        "    a = np.array([0.1, 0.2])\n"
        "    a += {}\n"
        "    a[1:] *= {}\n"
        "    drive(get_drive_line(q), square(40, a[1]))\n"
    )
    computed = _exec_kernel(source.format(", amp: float", "amp", "amp"), np=np)
    expected = _exec_kernel(source.format("", 0.5, 0.5), np=np)
    assert computed.lower(Q[0], 0.5).mlir() == expected.lower(Q[0]).mlir()


@pytest.mark.filterwarnings("ignore::cudaq_pulse.PulseWarning")
def test_a_numpy_call_that_refuses_the_values_says_so_with_them():
    source = (
        "def k(q, amp: float):\n    drive(get_drive_line(q), square(40, np.mean([amp, None])))\n"
    )
    k = _exec_kernel(source, np=np)
    with pytest.raises(pulse.CompilationError, match=r"evaluate mean\(\[\[0\.3, None\]\]\)"):
        k.lower(Q[0], 0.3)
