# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property tests of the shapes of a sweep.

Hypothesis draws a kernel of one to three ``float`` parameters, or of a
``list[float]`` and a ``float``, and for each parameter a number, a list, a
tuple or an array of up to three axes of length 1 to 3. Where the shapes
broadcast, the sweep has the shape NumPy gives, and each member is
``simulate`` of the values at its index alone. Where they do not, the call is
refused, naming each swept parameter with its shape.

The values at an index are found here by NumPy's rule written out
(``_at``), not with ``np.broadcast_to``, which the sweep itself uses. The
values of a parameter are all different, so a member that took another's
would not match."""

from __future__ import annotations

import dataclasses
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.property_settings import examples
from tests.runtime.test_sweeps import _ROUNDING, _assert_members, _qubit

# ── Kernels ──────────────────────────────────────────────────────────────────


@pulse.kernel
def one(qudit, amplitude: float):
    drive(get_drive_line(qudit), gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


@pulse.kernel
def two(qudit, amplitude: float, detuning_hz: float):
    line = get_drive_line(qudit)
    shift_frequency(line.tone, detuning_hz)
    drive(line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


@pulse.kernel
def three(qudit, amplitude: float, detuning_hz: float, phase: float):
    # The phase is between two pulses, where it changes the populations.
    line = get_drive_line(qudit)
    shift_frequency(line.tone, detuning_hz)
    drive(line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))
    shift_phase(line.tone, phase)
    drive(line, gaussian(32 * pulse.ns, 0.08, 8 * pulse.ns))


@pulse.kernel
def listed(qudit, amplitudes: list[float], detuning_hz: float):
    line = get_drive_line(qudit)
    shift_frequency(line.tone, detuning_hz)
    for amplitude in amplitudes:
        drive(line, gaussian(16 * pulse.ns, amplitude, 4 * pulse.ns))


# The range each parameter's values are drawn from.
_RANGES = {
    "amplitude": (0.01, 0.16),
    "amplitudes": (0.01, 0.16),
    "detuning_hz": (-5e6, 5e6),
    "phase": (-1.5, 1.5),
}
_KERNELS = {
    one: ("amplitude",),
    two: ("amplitude", "detuning_hz"),
    three: ("amplitude", "detuning_hz", "phase"),
    listed: ("amplitudes", "detuning_hz"),
}

# ── Arguments ────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _Argument:
    """What a parameter is given, and its values as an array: *shape* is what
    it sweeps, and the axis after it, for a ``list[float]``, each list."""

    name: str
    given: Any
    values: np.ndarray
    shape: tuple[int, ...]


@st.composite
def _arguments(draw, name: str, shape: tuple[int, ...]) -> _Argument:
    held = (*shape, draw(st.integers(1, 3))) if name == "amplitudes" else shape
    count = int(np.prod(held, dtype=int))
    steps = draw(st.lists(st.integers(0, 1000), min_size=count, max_size=count, unique=True))
    low, high = _RANGES[name]
    # asarray: arithmetic on an array of no dimensions gives a NumPy number.
    values = np.asarray(low + (high - low) * np.array(steps, dtype=float).reshape(held) / 1000)
    if name == "amplitudes":
        # An array of lists sweeps; a list of lists is refused.
        forms = [values] if shape else [values, values.tolist(), tuple(values.tolist())]
    elif shape:
        forms = [values, values.tolist(), tuple(values.tolist())]
    else:
        forms = [float(values), np.float64(values), values]
    return _Argument(name, draw(st.sampled_from(forms)), values, shape)


# Mostly two and three axes of length 2 and 3, where a wrong axis shows: a list
# strategy draws no axes, or one, most of the time.
_shapes = st.sampled_from((0, 1, 2, 2, 3, 3)).flatmap(
    lambda rank: st.tuples(*[st.sampled_from((2, 2, 3, 3, 1))] * rank)
)


@st.composite
def _broadcastable(draw) -> tuple[Any, list[_Argument]]:
    """A kernel and arguments that broadcast: each takes the last axes of one
    shape (one of them, all its axes), some of them of length 1."""
    kernel = draw(st.sampled_from(list(_KERNELS)))
    whole = draw(_shapes)
    names = _KERNELS[kernel]
    full = draw(st.sampled_from(names))
    arguments = []
    for name in names:
        axes = whole if name == full else whole[draw(st.integers(0, len(whole))) :]
        shape = tuple(draw(st.sampled_from((n, n, 1))) for n in axes)
        arguments.append(draw(_arguments(name, shape)))
    return kernel, arguments


@st.composite
def _not_broadcastable(draw) -> tuple[Any, list[_Argument]]:
    """A kernel of two parameters or more, and arguments of which two have the
    lengths 2 and 3 on one axis, counted from the last."""
    kernel = draw(st.sampled_from([k for k, names in _KERNELS.items() if len(names) > 1]))
    names = _KERNELS[kernel]
    shapes = [list(draw(_shapes)) for _ in names]
    axis = draw(st.integers(1, 3))
    clash = draw(st.permutations(range(len(names))))[:2]
    for k, length in zip(clash, (2, 3), strict=True):
        shapes[k] = [1] * (axis - len(shapes[k])) + shapes[k]
        shapes[k][-axis] = length
    return kernel, [
        draw(_arguments(name, tuple(shape))) for name, shape in zip(names, shapes, strict=True)
    ]


def _at(argument: _Argument, index: tuple[int, ...]) -> Any:
    """The value *argument* gives the member at *index*: its axes are the last
    of the sweep's, and an axis of length 1 gives its one value to all."""
    last = index[len(index) - len(argument.shape) :]
    own = tuple(0 if n == 1 else i for i, n in zip(last, argument.shape, strict=True))
    return argument.values[own].tolist()


# ── Properties ───────────────────────────────────────────────────────────────


@given(drawn=_broadcastable())
@settings(max_examples=examples(100))
def test_a_sweep_has_numpy_s_shape_and_each_member_is_its_own_call(drawn):
    kernel, arguments = drawn
    q = _qubit()
    result = pulse.simulate(kernel, q, *(a.given for a in arguments), levels=2)
    if not any(a.shape for a in arguments):
        assert type(result) is pulse.SimulationResult
        alone = pulse.simulate(kernel, q, *(_at(a, ()) for a in arguments), levels=2)
        assert np.abs(result.density_matrix - alone.density_matrix).max() <= _ROUNDING
        return
    assert isinstance(result, pulse.SweepResult)
    assert result.shape == np.broadcast_shapes(*(a.shape for a in arguments))
    members = list(np.ndindex(result.shape))
    alone = [
        pulse.simulate(kernel, q, *(_at(a, index) for a in arguments), levels=2)
        for index in members
    ]
    _assert_members(result, alone)
    population = result.level_population(1)
    assert population.shape == result.shape
    for index, single in zip(members, alone, strict=True):
        expected = pytest.approx(single.level_population(1), abs=_ROUNDING)
        assert result[index].level_population(1) == expected
        assert population[index] == expected


@given(drawn=_not_broadcastable())
@settings(max_examples=examples(100))
def test_shapes_that_do_not_broadcast_are_refused_naming_the_parameters(drawn):
    kernel, arguments = drawn
    with pytest.raises(pulse.InvalidValueError, match="do not broadcast together") as caught:
        pulse.simulate(kernel, _qubit(), *(a.given for a in arguments), levels=2)
    for a in arguments:
        assert (f"{a.name} {a.shape}" in str(caught.value)) == bool(a.shape)
