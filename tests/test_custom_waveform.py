# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""custom(duration, f) samples f while tracing, once per clock cycle."""

import functools
import math
import re
import warnings

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem

from tests._handles import Q

DURATION, AMPLITUDE, SIGMA = 64, 0.05, 16.0


def gaussian_envelope(t):
    return AMPLITUDE * math.exp(-((t - DURATION / 2) ** 2) / (2 * SIGMA**2))


def cosine_envelope(t):
    return AMPLITUDE * 0.5 * (1 - math.cos(2 * math.pi * t / DURATION))


@pulse.kernel
def with_custom(q):
    line = get_drive_line(q)
    drive(line, custom(DURATION, gaussian_envelope))


@pulse.kernel
def with_gaussian(q):
    line = get_drive_line(q)
    drive(line, gaussian(DURATION, AMPLITUDE, SIGMA))


@pulse.kernel
def with_custom_cosine(q):
    line = get_drive_line(q)
    drive(line, custom(DURATION, cosine_envelope))


@pulse.kernel
def with_cosine(q):
    line = get_drive_line(q)
    drive(line, cosine(DURATION, AMPLITUDE))


@pytest.fixture
def qudit():
    return pulse.quantum_system("transmon_surface17").qudits[0]


def _ops(mlir):
    return re.findall(r"\b(pulse\.[a-z_]+)\b(?! =)", mlir.split("func.func", 1)[1])


def _samples(mlir):
    match = re.search(r"pulse\.custom_samples\b.*?\[([^\]]*)\]", mlir)
    assert match, mlir
    return [float(v) for v in match.group(1).split(",")]


def test_the_envelope_is_sampled_at_the_middle_of_each_cycle(qudit):
    mlir = pulse.compile(with_custom, passes=()).lower(qudit).mlir()
    samples = _samples(mlir)
    assert len(samples) == DURATION
    assert samples == pytest.approx([gaussian_envelope(k + 0.5) for k in range(DURATION)])


def test_it_compiles_to_as_many_ops_as_a_built_in_envelope(qudit):
    custom_ops = _ops(with_custom.lower(qudit).mlir())
    builtin_ops = _ops(with_gaussian.lower(qudit).mlir())
    # The ops themselves are checked in test/Python/custom_waveform_samples.py.
    assert len(custom_ops) == len(builtin_ops)
    assert with_custom.lower(qudit).schedule == with_gaussian.lower(qudit).schedule


@pytest.mark.parametrize(
    "sampled, builtin", [(with_custom, with_gaussian), (with_custom_cosine, with_cosine)]
)
def test_it_simulates_like_the_equivalent_built_in_envelope(qudit, sampled, builtin):
    rho_sampled = pulse.simulate(sampled.lower(qudit), levels=3).density_matrix
    rho_builtin = pulse.simulate(builtin.lower(qudit), levels=3).density_matrix
    assert rho_builtin[1, 1].real > 0.1
    np.testing.assert_allclose(rho_sampled, rho_builtin, atol=1e-3)


def test_a_parameter_scales_a_sampled_envelope_without_recompiling(qudit):
    @pulse.kernel
    def scaled(q, amplitude: float):
        line = get_drive_line(q)
        drive(line, wf_scale(custom(DURATION, gaussian_envelope), amplitude))

    compiled = pulse.compile(scaled)
    small = pulse.simulate(compiled.lower(qudit, 0.5)).density_matrix[1, 1].real
    large = pulse.simulate(compiled.lower(qudit, 1.0)).density_matrix[1, 1].real
    assert compiled.cache_info().compiled == 1
    assert 0 < small < large


def test_an_int_argument_sets_the_sampled_duration(qudit):
    @pulse.kernel
    def sized(q, n: int):
        line = get_drive_line(q)
        drive(line, custom(n, cosine_envelope))

    assert len(_samples(sized.lower(qudit, 12).mlir())) == 12
    assert sized.lower(qudit, 12).schedule[0].duration_cycles == 12


def test_the_longest_envelope_is_252_cycles(qudit):
    @pulse.kernel
    def sized(q, n: int):
        line = get_drive_line(q)
        drive(line, custom(n, cosine_envelope))

    assert len(_samples(sized.lower(qudit, 252).mlir())) == 252
    with pytest.raises(CompilationError, match="253 clock cycles is over the limit of 252"):
        sized.lower(qudit, 253)
    with pytest.raises(CompilationError, match="at most 252 samples"):
        pulse.compile(samples_253, passes=()).lower(qudit)


@pulse.kernel
def samples_253(q):
    line = get_drive_line(q)
    drive(line, custom_samples([0.01] * 253))


def _complex_envelope(t):
    return 0.01j


def _numpy_complex_envelope(t):
    return 0.1 * np.exp(1j * np.pi * t / 40)


def _symbol_envelope(t):
    return "high"


def _infinite_envelope(t):
    return math.inf


@pytest.mark.parametrize(
    "envelope, message",
    [
        ("calibrated_envelope", "got the name 'calibrated_envelope'; pass a callable"),
        (3.0, "argument 2 must be a callable"),
        (_complex_envelope, "complex envelopes are not supported yet"),
        (_numpy_complex_envelope, "complex envelopes are not supported yet"),
        (_symbol_envelope, "not a number"),
        (_infinite_envelope, "returned inf at t=0.5"),
    ],
)
def test_an_unusable_envelope_is_rejected_while_tracing(qudit, envelope, message):
    @pulse.kernel
    def bad(q):
        line = get_drive_line(q)
        drive(line, custom(8, envelope))

    with pytest.raises(CompilationError, match=re.escape(message)):
        bad.lower(qudit)


def test_a_numpy_complex_envelope_is_rejected_without_a_complex_warning(qudit):
    @pulse.kernel
    def bad(q):
        line = get_drive_line(q)
        drive(line, custom(8, _numpy_complex_envelope))

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(
            CompilationError, match=r"at t=0\.5; complex envelopes are not supported yet"
        ):
            bad.lower(qudit)


@pytest.mark.parametrize(
    "envelope",
    [lambda t: np.float64(0.01), lambda t: np.complex128(0.01 + 0j)],
    ids=["float64", "complex128-real"],
)
def test_a_real_numpy_envelope_compiles(qudit, envelope):
    @pulse.kernel
    def good(q):
        line = get_drive_line(q)
        drive(line, custom(8, envelope))

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        good.lower(qudit)


@pytest.mark.parametrize("as_given", [np.asarray, np.ndarray.tolist], ids=["array", "list"])
def test_complex_samples_are_rejected_without_a_complex_warning(qudit, as_given):
    samples = as_given(0.1 * np.exp(1j * np.linspace(0, np.pi, 40)))

    @pulse.kernel
    def bad(q):
        line = get_drive_line(q)
        drive(line, custom_samples(samples))

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(CompilationError, match="complex custom samples are not supported yet"):
            bad.lower(qudit)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_real_samples_in_a_numpy_array_compile_as_a_list_does(qudit, dtype):
    values = [0.1, 0.2, 0.3, 0.2]

    def compiled(samples):
        @pulse.kernel
        def good(q):
            line = get_drive_line(q)
            drive(line, custom_samples(samples))

        return good.lower(qudit).mlir()

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        assert compiled(np.array(values, dtype=dtype)) == compiled(values)


@pytest.mark.parametrize(
    "duration, message",
    [
        (0, "duration is 0 cycles; a waveform lasts at least 1 cycle"),
        (2.5, r"duration is a float \(2.5\)"),
    ],
)
def test_an_unusable_duration_is_rejected(qudit, duration, message):
    @pulse.kernel
    def bad(q):
        line = get_drive_line(q)
        drive(line, custom(duration, cosine_envelope))

    with pytest.raises(CompilationError, match=message):
        bad.lower(qudit)


def _divides_by_zero(t, at):
    return 1 / (t - at)


class _Divides:
    def __call__(self, t):
        return _divides_by_zero(t, 2.5)


def test_an_envelope_that_raises_is_named_with_the_time(qudit):
    def ramp(t):
        return t / (40 - t - 0.5)

    @pulse.kernel
    def bad(q):
        drive(get_drive_line(q), custom(40, ramp))

    with pytest.raises(CompilationError) as info:
        bad.lower(qudit)
    cause = info.value.__cause__
    assert isinstance(cause, ZeroDivisionError)
    # Python words the cause itself, and 3.14 changed the words.
    assert str(info.value) == (
        f"custom(): the envelope ramp raised ZeroDivisionError at t=39.5: {cause}"
    )
    assert info.value.code == "invalid_waveform"


@pytest.mark.parametrize(
    "envelope, name",
    [
        (functools.partial(_divides_by_zero, at=2.5), "partial"),
        (_Divides(), "_Divides"),
        (lambda t: _divides_by_zero(t, 2.5), "<lambda>"),
    ],
)
def test_a_raising_envelope_without_a_function_name_is_still_named(qudit, envelope, name):
    @pulse.kernel
    def bad(q):
        drive(get_drive_line(q), custom(8, envelope))

    with pytest.raises(CompilationError, match=re.escape(f"the envelope {name} raised")):
        bad.lower(qudit)


def test_a_raising_envelope_is_reported_in_cycles_at_the_lines_rate(qudit):
    def late(t):
        return _divides_by_zero(t, 39)

    @pulse.kernel
    def bad(q):
        drive(get_drive_line(q), custom(40, late))

    # One sample every two cycles: t = 1, 3, ..., 39.
    machine = ControlSystem(controllers=[Controller(clock_ghz=1.0)])
    with pytest.raises(CompilationError, match=r"the envelope late raised .* at t=39\.0:"):
        pulse.compile(bad, control_system=machine).lower(qudit)


@pytest.mark.parametrize("error", [pulse.InvalidValueError("its own"), KeyboardInterrupt()])
def test_an_envelope_passes_on_what_is_not_wrapped(qudit, error):
    def envelope(t):
        raise error

    @pulse.kernel
    def bad(q):
        drive(get_drive_line(q), custom(8, envelope))

    with pytest.raises(type(error)) as info:
        bad.lower(qudit)
    assert info.value is error


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("threshold", [0, 10**6])
def test_waveforms_scaled_from_each_other_keep_their_length_in_loops_and_blocks(
    schedule, threshold
):
    # Each drive plays a waveform computed from another and lasts what that
    # one lasts (40 then 24 cycles in each trip, 56 in the called kernel, 64
    # for the readout): in a loop kept rolled or written out, after a readout
    # on a waveform scaled twice, and (under asap and alap, which place one)
    # in a kernel with its own schedule.
    with_block = schedule in ("asap", "alap")

    @pulse.kernel(schedule="asap")
    def burst(q):
        d = get_drive_line(q)
        w = wf_scale(square(56, 0.2), 0.9)
        drive(d, w)
        w = wf_scale(w, 0.9)
        drive(d, w)
        w = wf_mul(w, wf_scale(w, 0.9))
        drive(d, w)

    @pulse.kernel(unroll_threshold=threshold)
    def scaled(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        readout(r, wf_scale(wf_scale(square(64, 0.05), 0.5), 0.5))
        for _ in range(6):
            w = wf_scale(square(40, 0.2), 0.9)
            drive(d, w)
            sync(d, r)
            v = wf_scale(wf_neg(wf_scale(square(24, 0.2), 0.5)), 0.5)
            drive(d, wf_add(v, v))
        if with_block:
            burst(q)

    lowered = pulse.compile(scaled, schedule=schedule).lower(Q[0])
    drives = sorted(
        (e.start_cycles, e.duration_cycles) for e in lowered.schedule if e.kind == "drive"
    )
    assert [duration for _, duration in drives] == [40, 24] * 6 + [56] * (3 if with_block else 0)
    assert [e.duration_cycles for e in lowered.schedule if e.kind == "readout"] == [64]
    assert all(
        later >= start + duration
        for (start, duration), (later, _) in zip(drives, drives[1:], strict=False)
    )
