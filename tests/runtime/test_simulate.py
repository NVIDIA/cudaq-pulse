# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement and feedback simulation against analytic results.

Every test runs the CPU reference; the GPU-marked tests check that the
cuDensityMat backend agrees with it.
"""

from __future__ import annotations

import builtins
import math
import re
import warnings

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit

from tests._handles import Q
from tests._work import python_work
from tests.runtime._lowering import on

# 40 virtual units at 2 GHz is 20 ns; with H = amp X / 2 these amplitudes
# rotate by pi and pi / 2.
_PI = math.pi / 20.0
_HALF_PI = math.pi / 40.0


def _target(n=1, t1_us=0.0):
    return pulse.quantum_system(
        name="simulate-test",
        qudits={
            q: PhysicalQudit(
                index=q,
                frequency_hz=5.0e9 + 0.1e9 * q,
                anharmonicity_hz=-200.0e6,
                t1_us=t1_us,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q in range(n)
        },
    )


def _active_reset(prepare):
    @pulse.kernel
    def reset(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        drive(d0, square(40, prepare))
        sync(d0, r0)
        bit = readout(r0, square(200, 0.05))
        if bit:
            drive(d0, square(40, _PI))

    return reset


@pulse.kernel
def conditional_flip(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    sync(d0, r0)
    bit = readout(r0, square(200, 0.05))
    if bit:
        drive(d1, square(40, _PI))


@pulse.kernel
def measure(q0):
    r0 = get_readout_line(q0)
    readout(r0, square(200, 0.05))


def _run(kernel, n=1, target=None, levels=2, **kwargs):
    """Simulate *kernel* with two levels per qudit unless *levels* says
    otherwise: the checks compare with two-level formulas."""
    lowered = on(target or _target(n), kernel, *[Q[i] for i in range(n)])
    return pulse.simulate(lowered, levels=levels, **kwargs)


def _rabi(amplitude):
    @pulse.kernel
    def rabi(q0):
        d0 = get_drive_line(q0)
        drive(d0, square(40, amplitude))

    return rabi


def test_rabi_matches_the_analytic_rotation():
    for amplitude in (_HALF_PI, _PI, 0.03):
        rho = _run(_rabi(amplitude)).density_matrix
        assert rho[1, 1].real == pytest.approx(math.sin(amplitude * 20.0 / 2) ** 2, abs=1e-8)


def test_simulate_takes_the_kernel_and_its_arguments():
    @pulse.kernel
    def rabi(q0, amplitude: float):
        d0 = get_drive_line(q0)
        drive(d0, square(40, amplitude))

    dev = _target()
    q = dev.qudits[0]
    expected = pulse.simulate(rabi.lower(q, _PI), levels=2).density_matrix
    np.testing.assert_array_equal(pulse.simulate(rabi, q, _PI, levels=2).density_matrix, expected)
    compiled = pulse.compile(rabi)
    np.testing.assert_array_equal(
        pulse.simulate(compiled, q, _PI, shots_count=2, seed=1, levels=2).density_matrix, expected
    )
    with pytest.raises(pulse.InvalidTypeError, match="module of a call, which has its arguments"):
        pulse.simulate(rabi.lower(q, _PI), q, levels=2)
    with pytest.raises(
        pulse.InvalidTypeError, match=r"expects a kernel and its arguments.*got str"
    ):
        pulse.simulate("rabi", q, levels=2)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("initial_state", "error", "message"),
    [
        ("ground", pulse.InvalidTypeError, "initial_state"),
        ([["ground", 0], [0, 1]], pulse.InvalidTypeError, "initial_state"),
        ([math.nan, 0], pulse.InvalidValueError, "finite"),
        ([[1, 0], [0, math.inf]], pulse.InvalidValueError, "finite"),
        ([2, 0], pulse.InvalidValueError, r"norm 2"),
        ([0, 0], pulse.InvalidValueError, r"norm 0"),
        ([[2, 0], [0, 0]], pulse.InvalidValueError, r"trace.*2"),
        ([[0, 0], [0, 0]], pulse.InvalidValueError, r"trace.*0"),
        ([[0.5, 0.2], [0.0, 0.5]], pulse.InvalidValueError, "Hermitian"),
        ([[1.01, 0.0], [0.0, -0.01]], pulse.InvalidValueError, r"eigenvalue -0\.01;"),
        ([[0.5, 0.51], [0.51, 0.5]], pulse.InvalidValueError, r"eigenvalue -0\.01;"),
    ],
)
def test_simulate_rejects_an_invalid_initial_state(initial_state, error, message):
    with pytest.raises(error, match=message):
        _run(measure, levels=2, initial_state=initial_state)


@pytest.mark.parametrize(
    "initial_state",
    [
        np.array([1.0, 1j]) / math.sqrt(2.0),
        np.outer(np.array([1.0, 1j]) / math.sqrt(2.0), np.array([1.0, -1j]) / math.sqrt(2.0)),
        np.diag([0.5, 0.5]),
        # An eigenvalue above -1e-3, as a simulation's own result can have.
        np.diag([1.0005, -0.0005]),
    ],
)
def test_simulate_preserves_a_normalized_initial_state(initial_state):
    result = _run(_rabi(0.0), levels=2, initial_state=initial_state)
    expected = (
        initial_state if initial_state.ndim == 2 else np.outer(initial_state, initial_state.conj())
    )
    np.testing.assert_allclose(result.density_matrix, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("seed", "error"),
    [
        (-1, pulse.InvalidValueError),
        (np.int64(-1), pulse.InvalidValueError),
        (1.5, pulse.InvalidTypeError),
        (np.float32(1.5), pulse.InvalidTypeError),
        (True, pulse.InvalidTypeError),
        (np.bool_(True), pulse.InvalidTypeError),
        ("4", pulse.InvalidTypeError),
        (np.str_("4"), pulse.InvalidTypeError),
        ([4, 5], pulse.InvalidTypeError),
    ],
)
def test_simulate_rejects_invalid_seeds(seed, error):
    with pytest.raises(error, match=re.escape(f"seed must be a non-negative int, got {seed!r}")):
        _run(measure, shots_count=2, seed=seed)


def test_simulate_rejects_an_invalid_seed_before_lowering(monkeypatch):
    def unexpected_lower(*args, **kwargs):
        pytest.fail("simulate lowered the kernel before checking the seed")

    monkeypatch.setattr(type(measure), "lower", unexpected_lower)
    with pytest.raises(pulse.InvalidValueError, match="seed must be a non-negative int, got -1"):
        pulse.simulate(measure, Q[0], seed=-1)


@pytest.mark.parametrize("t_end", [-5, -5 * pulse.ns], ids=["number", "time"])
def test_simulate_rejects_a_negative_t_end_before_scheduling(t_end):
    with pytest.raises(pulse.InvalidValueError) as caught:
        pulse.simulate(_rabi(_PI), Q[0], t_end=t_end)
    message = str(caught.value)
    assert message == f"t_end must be a time of 0 or more, got {t_end:g} ns"
    assert "t_start" not in message


def test_simulate_accepts_a_zero_t_end():
    result = pulse.simulate(_rabi(_PI), Q[0], t_end=0)
    assert result.times_ns == (0.0, 0.0)


# An option of the wrong type or value, refused before the kernel is
# lowered: the class and a fragment of the message.
_WRONG_OPTIONS = {
    "integrator-on-cpu": (
        {"integrator": "magnus"},
        pulse.InvalidValueError,
        "integrator='magnus' is for backend='gpu': the CPU backend integrates with RK4",
    ),
    "integrator-not-a-string": (
        {"integrator": 4},
        pulse.InvalidTypeError,
        "integrator must be 'crank_nicolson', 'magnus', 'rk1', 'rk2' or 'rk4', got 4",
    ),
    "backend-not-a-string": (
        {"backend": 3},
        pulse.InvalidTypeError,
        "backend must be 'cpu' or 'gpu', got 3",
    ),
    "dephasing-not-a-string": (
        {"dephasing": 1},
        pulse.InvalidTypeError,
        "dephasing must be 't2_star' or 't2_echo', got 1",
    ),
    "branches-not-a-string": (
        {"branches": 2},
        pulse.InvalidTypeError,
        "branches must be 'all' or 'sampled', got 2",
    ),
    "handlers-not-a-mapping": (
        {"handlers": [1]},
        pulse.InvalidTypeError,
        "handlers must be a mapping from classical function names to callables, got [1]",
    ),
    "latency_branching-not-a-bool": (
        {"latency_branching": "no"},
        pulse.InvalidTypeError,
        "latency_branching must be a bool, got 'no'",
    ),
    "seed-negative": (
        {"shots_count": 3, "seed": -1},
        pulse.InvalidValueError,
        "seed must be a non-negative int, got -1",
    ),
}


@pytest.mark.parametrize("option", list(_WRONG_OPTIONS))
def test_simulate_checks_each_option_before_lowering(option, monkeypatch):
    options, error, message = _WRONG_OPTIONS[option]

    def unexpected_lower(*args, **kwargs):
        pytest.fail(f"simulate lowered the kernel before checking {option}")

    monkeypatch.setattr(type(measure), "lower", unexpected_lower)
    with pytest.raises(error, match=re.escape(message)):
        pulse.simulate(measure, Q[0], **options)


def test_simulate_takes_the_default_and_numpy_forms_of_its_options():
    lowered = on(_target(), measure, Q[0])
    pulse.simulate(lowered, levels=2, integrator="rk4", handlers={}, latency_branching=False)
    pulse.simulate(
        lowered,
        levels=2,
        backend=np.str_("cpu"),
        dephasing=np.str_("t2_star"),
        latency_branching=np.bool_(True),
        shots_count=2,
        seed=np.int64(3),
        branches=pulse.BranchCoverage.SAMPLED,
    )


def test_a_plain_seed_adds_no_call_and_a_compiled_program_names_no_kernel_class(monkeypatch):
    lowered = on(_target(), _rabi(0.0), Q[0])
    # The lines run and the calls made are those of a run without a seed.
    with_seed = python_work(lambda: pulse.simulate(lowered, levels=2, seed=0))
    assert with_seed == python_work(lambda: pulse.simulate(lowered, levels=2))
    # A program compiled already is not compared with the kernel classes,
    # so simulate() imports nothing to name them.
    imported = []
    builtin_import = builtins.__import__

    def recording(name, *args, **kwargs):
        imported.append(name)
        return builtin_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", recording)
    pulse.simulate(lowered, levels=2, seed=0)
    monkeypatch.undo()
    assert "kernel._kernel" not in imported, imported


@pytest.mark.parametrize("seed", [None, 1 << 128, np.int64(4), np.uint64(4)])
def test_simulate_accepts_valid_seeds(seed):
    result = _run(measure, shots_count=2, seed=seed)
    assert result.records is not None
    assert result.records.shape == (2, 1)


@pulse.kernel
def _rabi_with_amplitude(q0, amplitude: float):
    d0 = get_drive_line(q0)
    drive(d0, square(40, amplitude))


@pytest.mark.parametrize("kind", ["kernel", "compiled", "with_parameters", "bound", "call"])
def test_simulate_takes_a_kernel_or_a_program_compiled_already(kind):
    dev = _target()
    q = dev.qudits[0]
    compiled = pulse.compile(_rabi_with_amplitude)
    generic = compiled.lower(q, _PI).generic
    assert generic is not None and generic.parameters == ("amplitude",)
    program, args = {
        "kernel": (_rabi_with_amplitude, (q, _PI)),
        "compiled": (compiled, (q, _PI)),
        "with_parameters": (generic, (_PI,)),
        "bound": (generic.bind([_PI]), ()),
        "call": (compiled.lower(q, _PI), ()),
    }[kind]
    rho = pulse.simulate(program, *args, levels=2).density_matrix
    assert rho[1, 1].real == pytest.approx(math.sin(_PI * 20.0 / 2) ** 2, abs=1e-8)


def test_simulate_binds_a_program_s_parameters_as_bind_does():
    @pulse.kernel
    def wait_for(q0, gap: float):
        d0 = get_drive_line(q0)
        wait(d0, gap, bounds=(0, 100))
        drive(d0, square(40, _PI))

    dev = _target()
    q = dev.qudits[0]
    generic = pulse.compile(wait_for).lower(q, 10.0).generic
    assert generic is not None
    with pytest.raises(pulse.InvalidValueError, match=r"float parameters \(gap\); pass their"):
        pulse.simulate(generic, levels=2)
    with pytest.raises(ValueError, match="bounds") as from_bind:
        generic.bind([500.0])
    with pytest.raises(type(from_bind.value), match="bounds"):
        pulse.simulate(generic, 500.0, levels=2)
    with pytest.raises(pulse.InvalidTypeError, match="module of a call, which has its arguments"):
        pulse.simulate(generic.bind([10.0]), 10.0, levels=2)


def test_active_reset_returns_the_excited_state_to_ground():
    result = _run(_active_reset(_PI), shots_count=200, seed=1)
    np.testing.assert_allclose(result.density_matrix, np.diag([1.0, 0.0]), atol=1e-7)
    assert result.records is not None and (result.records[:, 0] == 1).all()


def test_active_reset_of_a_superposition():
    result = _run(_active_reset(_HALF_PI), shots_count=4000, seed=2)
    # Either outcome ends in |0>: the ensemble is pure.
    np.testing.assert_allclose(result.density_matrix, np.diag([1.0, 0.0]), atol=1e-7)
    probabilities = {b.levels: b.probability for b in result.branches}
    assert probabilities[(0,)] == pytest.approx(0.5, abs=1e-8)
    assert probabilities[(1,)] == pytest.approx(0.5, abs=1e-8)
    ones = result.records[:, 0].mean()
    assert abs(ones - 0.5) < 4 * math.sqrt(0.25 / 4000)


def test_conditional_flip_correlates_the_qudits():
    result = _run(conditional_flip, 2, shots_count=1000, seed=3)
    expected = np.zeros((4, 4))
    expected[0, 0] = expected[3, 3] = 0.5  # |00> and |11>, qubit 0 least significant
    np.testing.assert_allclose(result.density_matrix, expected, atol=1e-7)
    assert sorted((b.levels, b.probability) for b in result.branches) == [
        ((0,), pytest.approx(0.5)),
        ((1,), pytest.approx(0.5)),
    ]


def test_decay_during_the_readout_sets_the_outcome_probability():
    t1_us = 0.5
    result = _run(measure, target=_target(1, t1_us), initial_state=[0.0, 1.0])
    # The readout is 100 ns; the measurement completes at its end.
    p1 = math.exp(-100.0 / (t1_us * 1e3))
    assert {b.levels: b.probability for b in result.branches}[(1,)] == pytest.approx(p1, rel=1e-6)
    np.testing.assert_allclose(np.diag(result.density_matrix).real, [1 - p1, p1], atol=1e-7)


def test_measuring_a_qutrit_dephases_all_three_levels():
    psi = np.ones(3) / math.sqrt(3)
    result = _run(measure, levels=3, initial_state=psi, shots_count=3000, seed=4)
    np.testing.assert_allclose(result.density_matrix, np.eye(3) / 3, atol=1e-8)
    assert {b.levels[0]: b.probability for b in result.branches} == pytest.approx(
        {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
    )
    counts = np.bincount(result.records[:, 0], minlength=3) / 3000
    assert np.all(np.abs(counts - 1 / 3) < 4 * math.sqrt(2 / 9 / 3000))


@pulse.kernel
def repeated_reset(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    for _ in range(3):
        sync(d0, r0)
        bit = readout(r0, square(200, 0.05))
        if bit:
            drive(d0, square(40, _PI))


def test_resets_in_a_retained_loop():
    result = _run(repeated_reset, shots_count=500, seed=5)
    np.testing.assert_allclose(result.density_matrix, np.diag([1.0, 0.0]), atol=1e-7)
    # Three measurements, one per iteration; after the first reset every
    # later one reads 0.
    assert [m.iteration for m in result.measurements] == [(0,), (1,), (2,)]
    likely = sorted(b.levels for b in result.branches if b.probability > 1e-9)
    assert likely == [(0, 0, 0), (1, 0, 0)]
    assert (result.records[:, 1:] == 0).all()


def test_a_retained_loop_simulates_like_its_unrolling():
    @pulse.kernel
    def rolled(q0):
        d0 = get_drive_line(q0)
        for _ in range(4):
            drive(d0, square(40, 0.02))
            shift_phase(d0.tone, 0.7)

    @pulse.kernel
    def unrolled(q0):
        d0 = get_drive_line(q0)
        for i in range(4):
            drive(d0, square(40, 0.02 + 0 * i))
            shift_phase(d0.tone, 0.7)

    a = _run(rolled).density_matrix
    b = _run(unrolled).density_matrix
    np.testing.assert_allclose(a, b, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kernel, n", [(_active_reset(_HALF_PI), 1), (conditional_flip, 2)], ids=["reset", "flip"]
)
def test_gpu_backend_matches_the_reference(kernel, n):
    cpu = _run(kernel, n)
    gpu = _run(kernel, n, backend="gpu")
    np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-6)
    assert [b.levels for b in gpu.branches] == [b.levels for b in cpu.branches]


def test_each_qudit_has_its_model_s_levels_unless_simulate_sets_them():
    from cudaq_pulse.quantum_systems import TransmonModel

    lowered = on(_target(1), measure, Q[0])
    assert pulse.simulate(lowered).dims == (TransmonModel.levels,) == (3,)
    target = pulse.quantum_system(
        name="simulate-test", qudits=_target(2).physical_qudits, model=TransmonModel(levels={1: 4})
    )
    lowered = on(target, conditional_flip, Q[0], Q[1])
    assert pulse.simulate(lowered).dims == (3, 4)
    assert pulse.simulate(lowered, levels=2).dims == (2, 2)
    assert pulse.simulate(lowered, levels={0: 2}).dims == (2, 4)


@pytest.mark.parametrize(
    ("levels", "message"),
    [
        (2.0, "got 2.0"),
        (2.9, "got 2.9"),
        (True, "got True"),
        ("3", "got '3'"),
        ([2, 3], "got [2, 3]"),
        ({0: 2.0}, "got 2.0 for qudit 0"),
        ({0: 2, 1: False}, "got False for qudit 1"),
        ({1: "3"}, "got '3' for qudit 1"),
    ],
    ids=["float", "fractional", "bool", "str", "list", "dict-float", "dict-bool", "dict-str"],
)
def test_levels_that_are_not_ints_are_refused(levels, message):
    lowered = on(_target(2), conditional_flip, Q[0], Q[1])
    with pytest.raises(pulse.InvalidTypeError) as caught:
        pulse.simulate(lowered, levels=levels)
    assert str(caught.value) == (
        f"levels must be an int or a dict of ints by qudit index, {message}"
    )


@pytest.mark.parametrize(
    ("levels", "dims"),
    [
        (2, (2, 2)),
        (np.int64(3), (3, 3)),
        ({0: 2, 1: 3}, (2, 3)),
        ({0: np.int32(3)}, (3, 3)),
    ],
    ids=["int", "numpy-int", "dict-int", "dict-numpy-int"],
)
def test_levels_that_are_ints_are_accepted(levels, dims):
    lowered = on(_target(2), conditional_flip, Q[0], Q[1])
    assert pulse.simulate(lowered, levels=levels).dims == dims


def test_a_qudit_handle_as_a_levels_key_sets_that_qudit_s_levels():
    lowered = on(_target(2), conditional_flip, Q[0], Q[1])
    q1 = lowered.quantum_system.qudits[1]
    by_handle = pulse.simulate(lowered, levels={q1: 4})
    by_index = pulse.simulate(lowered, levels={1: 4})
    assert by_handle.dims == (3, 4)
    np.testing.assert_array_equal(by_handle.density_matrix, by_index.density_matrix)


@pytest.mark.parametrize(
    ("key", "error", "message"),
    [
        ("D1", pulse.InvalidTypeError, "levels takes qudit indices or handles as keys, got 'D1'"),
        (0.0, pulse.InvalidTypeError, "levels takes qudit indices or handles as keys, got 0.0"),
        (99, pulse.InvalidValueError, "levels names qudit 99, which quantum system"),
        (-1, pulse.InvalidValueError, "levels names qudit -1, which quantum system"),
        (_target(3).qudits[0], pulse.InvalidValueError, "levels names <Qudit 0"),
    ],
    ids=["str", "float", "out-of-range", "negative", "other-system"],
)
def test_a_levels_key_that_names_no_qudit_of_the_system_is_refused(key, error, message):
    lowered = on(_target(2), conditional_flip, Q[0], Q[1])
    with pytest.raises(error) as caught:
        pulse.simulate(lowered, levels={key: 3})
    text = str(caught.value)
    assert text.startswith(message) and text.endswith(" has qudits 0..1")


def test_a_levels_key_of_a_qudit_the_program_does_not_use_is_ignored():
    lowered = on(_target(3), conditional_flip, Q[0], Q[1])
    assert pulse.simulate(lowered, levels={2: 4}).dims == (3, 3)


def test_the_process_map_takes_a_qudit_handle_and_refuses_an_unknown_qudit():
    lowered = on(_target(1), measure, Q[0])
    q0 = lowered.quantum_system.qudits[0]
    assert pulse.simulate(lowered, levels={q0: 2})._process_map().levels == (2,)
    with pytest.raises(pulse.InvalidValueError, match="^levels names qudit 99, "):
        pulse.simulate(lowered, levels={99: 2})


def test_levels_below_two_are_still_refused_as_values():
    with pytest.raises(pulse.InvalidValueError) as caught:
        _run(_rabi(_HALF_PI), levels=1)
    assert str(caught.value) == "qudit 0 has 1 level; every qudit needs at least two"


def test_level_populations_are_the_diagonal_of_a_qudit_s_reduced_state():
    one = _run(_rabi(_HALF_PI), levels=3)
    rho = one.density_matrix
    assert one.level_populations() == [float(rho[k, k].real) for k in range(3)]
    assert one.level_population(1) == float(rho[1, 1].real)
    assert one.level_population(1, qudit=0) == one.level_population(1, qudit=Q[0])

    two = _run(conditional_flip, 2, levels={0: 2, 1: 3})
    assert two.dims == (2, 3)
    diagonal = np.real(np.diagonal(two.density_matrix)).reshape(3, 2)
    assert two.level_populations(qudit=0) == pytest.approx(list(diagonal.sum(axis=0)), abs=1e-15)
    assert two.level_populations(qudit=1) == pytest.approx(list(diagonal.sum(axis=1)), abs=1e-15)
    assert sum(two.level_populations(1)) == pytest.approx(1.0)


def test_level_populations_take_numpy_integers_for_the_qudit_and_the_level():
    result = _run(conditional_flip, 2, levels={0: 2, 1: 3})
    assert result.level_populations(np.int64(1)) == result.level_populations(1)
    assert result.level_population(np.int64(2), qudit=1) == result.level_population(2, qudit=1)
    assert result.level_population(1, qudit=np.int32(0)) == result.level_population(1, qudit=0)
    assert result.level_population(np.int64(1), np.int64(0)) == result.level_population(1, 0)
    one = _run(_rabi(_HALF_PI), levels=3)
    assert [one.level_population(k) for k in np.arange(3)] == one.level_populations()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda r: r.level_population(np.int64(3), qudit=1), r"; got level np\.int64\(3\)$"),
    ],
    ids=["numpy-level-out-of-range"],
)
def test_bools_floats_and_out_of_range_numpy_levels_are_still_refused(call, message):
    result = _run(conditional_flip, 2, levels={0: 2, 1: 3})
    with pytest.raises(pulse.InvalidValueError, match=message):
        call(result)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda r: r.level_populations(), r"the result models qudits \[0, 1\]; pass qudit="),
        (lambda r: r.level_population(1), r"models qudits \[0, 1\]; pass qudit="),
        (lambda r: r.level_population(1, qudit=5), r"qudit 5 is not in the result; it models "),
        (lambda r: r.level_population(2, qudit=0), r"qudit 0 has levels 0 to 1 .*got level 2"),
        (lambda r: r.level_population(-1, qudit=1), r"qudit 1 has levels 0 to 2 .*got level -1"),
    ],
)
def test_level_population_names_the_qudits_and_levels_it_has(call, message):
    result = _run(conditional_flip, 2, levels={0: 2, 1: 3})
    with pytest.raises(pulse.InvalidValueError, match=message):
        call(result)


_NOT_A_QUDIT = r"^a qudit is a quantum system index or a qudit handle, got "
_NOT_A_LEVEL = r"^a level is an integer, got "


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        # A value of the wrong type names no qudit or level: a type error that
        # still names what the result has.
        (
            lambda r: r.level_populations(True),
            pulse.InvalidTypeError,
            _NOT_A_QUDIT + r"bool True; ",
        ),
        (
            lambda r: r.level_populations(qudit="q1"),
            pulse.InvalidTypeError,
            _NOT_A_QUDIT + "str 'q1'; ",
        ),
        (
            lambda r: r.level_population(1.0, qudit=1),
            pulse.InvalidTypeError,
            _NOT_A_LEVEL + "float 1.0; ",
        ),
        (
            lambda r: r.level_population(True, qudit=1),
            pulse.InvalidTypeError,
            _NOT_A_LEVEL + "bool True; ",
        ),
    ],
    ids=["bool-qudit", "str-qudit", "float-level", "bool-level"],
)
def test_a_qudit_or_level_of_the_wrong_type_is_a_type_error(call, error, message):
    result = _run(conditional_flip, 2, levels={0: 2, 1: 3})
    with pytest.raises(error, match=message) as caught:
        call(result)
    assert "the result models qudits [0, 1]" in str(caught.value) or "qudit 1 has levels" in str(
        caught.value
    )


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda r: r.level_populations("D1"), pulse.InvalidTypeError),
        (lambda r: r.level_populations(1.5), pulse.InvalidTypeError),
        (lambda r: r.level_populations(Q[1]), pulse.InvalidValueError),
        (lambda r: r.level_population("1"), pulse.InvalidTypeError),
        (lambda r: r.level_population(1.0), pulse.InvalidTypeError),
        (lambda r: r.level_population(5), pulse.InvalidValueError),
    ],
    ids=["str-qudit", "float-qudit", "handle-not-modelled", "str-level", "float-level", "level-5"],
)
def test_the_accessors_tell_a_wrong_type_from_a_wrong_value(call, error):
    # The six calls of #886, on a result of one qudit: a value of the wrong
    # type is a type error, a qudit or level of the right type that the
    # result does not have is a value error, and each names what it has.
    result = _run(_rabi(_HALF_PI), levels=3)
    with pytest.raises(error) as caught:
        call(result)
    assert type(caught.value) is error
    assert "qudits [0]" in str(caught.value) or "qudit 0 has levels 0 to 2" in str(caught.value)


@pulse.kernel
def _shaped(q0):
    d0 = get_drive_line(q0)
    drive(d0, gaussian(400, 1e-6, 80.0))


# Levels 0 and 2 in equal parts: their coherence turns at the anharmonicity.
_ZERO_TWO = np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)


def test_a_step_too_coarse_for_the_anharmonicity_warns_at_the_caller():
    with pytest.warns(pulse.PulseWarning) as caught:
        coarse = _run(_shaped, levels=3, initial_state=_ZERO_TWO, dt_ns=0.5)
    (warning,) = caught
    assert issubclass(warning.category, RuntimeWarning)
    assert warning.filename == __file__
    message = str(warning.message)
    assert message.startswith(
        "simulate(dt_ns=0.5): qudit 0 has 3 levels, and in its frame the coherence of "
        "levels 0 and 2 turns at 200 MHz, so a step of 0.5 ns takes 10 steps per period"
    )
    assert "Pass dt_ns=0.25 or less (2 steps per 0.5 ns clock cycle" in message
    # The coarse step damps the coherence the warning names; the step it
    # suggests keeps it.
    assert abs(coarse.density_matrix[0, 2]) < 0.45
    fine = _run(_shaped, levels=3, initial_state=_ZERO_TWO, dt_ns=0.25)
    assert abs(fine.density_matrix[0, 2]) == pytest.approx(0.5, abs=5e-3)


@pytest.mark.parametrize(
    "options",
    [
        {"levels": 3},  # the default step
        {"levels": 3, "dt_ns": 0.25},  # 20 steps per period
        {"levels": 2, "dt_ns": 2.0},  # two levels turn together in the frame
    ],
)
def test_a_step_that_resolves_the_simulation_does_not_warn(options, recwarn):
    _run(_shaped, **options)
    assert not [w for w in recwarn if issubclass(w.category, pulse.PulseWarning)]


def test_the_check_follows_the_model_s_levels_not_a_transmon_s():
    # Evenly spaced levels (no anharmonicity) all turn with the frame.
    harmonic = pulse.quantum_system(
        name="harmonic",
        qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=0.0)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        _run(_shaped, target=harmonic, levels=4, dt_ns=2.0)
    # With four levels, the fastest coherence is of levels 0 and 3, at 3 alpha.
    with pytest.warns(pulse.PulseWarning, match=r"levels 0 and 3 turns at 600 MHz"):
        _run(_shaped, levels=4, dt_ns=0.25)


@pytest.mark.parametrize(
    ("levels", "step"),
    # Transmon level k sits k (k - 1) / 2 alpha off the frame: at -200 MHz,
    # 4 levels spread over 600 MHz, 5 over 1.2 GHz and 6 over 2 GHz.
    [(2, 0.05), (3, 0.05), (4, 0.05), (5, 0.5 / 12), (6, 0.025)],
)
def test_the_default_step_takes_20_steps_per_period_of_the_levels_spread(levels, step):
    from cudaq_pulse.runtime.simulate import _default_step

    target = _target()
    lowered = on(target, _shaped, Q[0])
    assert _default_step(lowered, target._description, levels) == step
    assert _default_step(lowered, target._description, {0: levels}) == step


@pytest.mark.parametrize("levels", [3, {0: 3}])
def test_a_step_too_coarse_warns_at_every_call_not_only_the_first(levels):
    lowered = on(_target(), _shaped, Q[0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pulse.PulseWarning)
        for _ in range(3):
            pulse.simulate(lowered, levels=levels, dt_ns=0.5)
            pulse.simulate(lowered, levels=levels, dt_ns=0.25)
    assert [str(w.message)[:20] for w in caught] == ["simulate(dt_ns=0.5):"] * 3


@pulse.kernel
def _short_shaped(q0):
    d0 = get_drive_line(q0)
    drive(d0, gaussian(80, 1e-6, 16.0))


def test_the_default_step_resolves_six_levels_where_0_05_ns_did_not(recwarn):
    zero_five = np.zeros(6)
    zero_five[0] = zero_five[5] = 1 / math.sqrt(2.0)
    options = {"levels": 6, "initial_state": zero_five}
    default = _run(_short_shaped, **options).density_matrix
    assert not [w for w in recwarn if issubclass(w.category, pulse.PulseWarning)]
    with pytest.warns(pulse.PulseWarning, match=r"levels 0 and 5 turns at 2 GHz"):
        coarse = _run(_short_shaped, dt_ns=0.05, **options).density_matrix
    fine = _run(_short_shaped, dt_ns=0.025 / 8, **options).density_matrix
    assert np.abs(default - fine).max() < np.abs(coarse - fine).max() / 4


@pytest.mark.parametrize(
    ("levels", "spread", "steps", "suggested"),
    [
        # Four levels hold one RK4 map per stretch, checked as it is built.
        (4, "levels 0 and 3 turns at 600 MHz", "1.67", "dt_ns=0.0833 or less"),
        # Five step the state itself, checked at the end of the stretch.
        (5, "levels 0 and 4 turns at 1.2 GHz", "0.833", "dt_ns=0.0385 or less"),
    ],
)
def test_a_step_that_diverges_raises_naming_the_qudit_and_a_step_that_works(
    levels, spread, steps, suggested
):
    with pytest.warns(pulse.PulseWarning), pytest.raises(pulse.ExecutionError) as caught:
        _run(_shaped, levels=levels, dt_ns=1.0)
    message = str(caught.value)
    assert message.startswith(
        "simulate(dt_ns=1): the integrator diverged: with a step of 1 ns its state grew "
        f"without bound, so there is no result. Qudit 0 has {levels} levels, and in its "
        f"frame the coherence of {spread}, and a step of 1 ns takes {steps} steps per period"
    )
    assert f"Pass {suggested}" in message
    # One note: the suite runs with CUDAQ_PULSE_TRACEBACK=full (conftest).
    (note,) = caught.value.__notes__
    assert note.startswith(f'simulate was called at File "{__file__}", line ')
    assert caught.value.__cause__ is None
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        result = _run(_shaped, levels=levels, dt_ns=float(suggested.split("=")[1].split()[0]))
    assert np.isfinite(result.density_matrix).all()


@pulse.kernel
def _strong(q0):
    d0 = get_drive_line(q0)
    drive(d0, gaussian(40, 40.0, 8.0))


def test_a_drive_too_fast_for_the_step_raises_rather_than_returning_nan():
    # Two levels turn with the frame, so the step resolves every frequency
    # of the qudit; a 40 rad/ns drive is what diverges.
    with pytest.raises(pulse.ExecutionError) as caught:
        _run(_strong, dt_ns=0.5)
    assert str(caught.value) == (
        "simulate(dt_ns=0.5): the integrator diverged: with a step of 0.5 ns its state grew "
        "without bound, so there is no result. The step resolves every frequency of the "
        "qudits' levels and couplings, so a drive or decay rate is too fast for it: pass a "
        "smaller dt_ns, such as dt_ns=0.05."
    )
    assert np.isfinite(_run(_strong, dt_ns=0.005).density_matrix).all()


def test_a_gpu_result_that_is_not_finite_raises(monkeypatch):
    from cudaq_pulse.runtime import simulate as simulate_module

    backend = simulate_module._GpuBackend

    def init(self, module, dims, dt_ns, base, lock, integrator):
        simulate_module._Backend.__init__(self, module, dims, dt_ns, base, lock)
        self.dissipative = True

    monkeypatch.setattr(backend, "__init__", init)
    monkeypatch.setattr(
        backend, "_execute", lambda self, text, states, mixed: [s * np.nan for s in states]
    )
    with pytest.raises(pulse.ExecutionError, match=r"^simulate\(\): the integrator diverged"):
        _run(_shaped, levels=3, backend="gpu")


def test_a_step_too_coarse_for_coupled_qudits_names_their_detuning():
    pair = pulse.quantum_system(
        name="pair",
        qudits={
            q: PhysicalQudit(q, 5.0e9 + 2.0e9 * q, 0.0, 0.0, anharmonicity_hz=-200.0e6)
            for q in range(2)
        },
        couplings=[Coupling((0, 1), 5.0e6)],
    )
    with pytest.warns(
        pulse.PulseWarning,
        match=r"the exchange coupling of qudits 0 and 1 turns at their detuning, 2 GHz, "
        r"so a step of 0\.05 ns takes 10 steps per period",
    ):
        _run(conditional_flip, 2, target=pair, dt_ns=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        _run(conditional_flip, 2, target=pair, dt_ns=0.025)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_the_default_end_of_a_loop_kept_as_a_loop_is_that_of_its_events(schedule, monkeypatch):
    """Without ``t_end`` a simulation runs to the latest end of the
    program's events. A long loop kept as a loop gives it from its last
    iteration, without listing an event per iteration: the same end, and
    the same state, as listing them gives."""
    from cudaq_pulse._native._cudaq_pulse_native import PulseModule
    from cudaq_pulse.runtime import simulate as simulate_module

    @pulse.kernel
    def rounds(q0, q1):
        d = get_drive_line(q0)
        e = get_drive_line(q1)
        drive(d, square(8, 0.1))
        for _ in range(4):
            drive(d, square(8, 0.05))
            wait(d, 6)
        drive(d, square(4, 0.2))
        # The other line's loop ends after the first line's last pulse.
        for _ in range(5):
            wait(e, 10)
            drive(e, square(8, 0.05))

    lowered = pulse.compile(rounds, schedule=schedule, unroll_threshold=0).lower(Q[0], Q[1])
    end = float(lowered.duration)
    event_tree = PulseModule.event_tree
    made: list[object] = []
    forms: list[type] = []

    def listing(self, limit):
        events = event_tree(self, limit)
        forms.append(type(events))
        return events

    def run():
        return pulse.simulate(lowered, levels=2, dt_ns=0.5, seed=0)

    monkeypatch.setattr(PulseModule, "event_tree", listing)
    monkeypatch.setattr(
        simulate_module, "ScheduledEvent", lambda *event: made.append(event) or event
    )
    listed = run()
    assert forms == [list]
    monkeypatch.setattr(simulate_module, "_LISTED_EVENTS", 3)
    rolled = run()
    assert forms == [list, tuple]
    # Neither builds an event to read its end.
    assert made == []
    assert listed.times_ns == rolled.times_ns == (0.0, end)
    assert np.array_equal(listed.density_matrix, rolled.density_matrix)
    given = pulse.simulate(lowered, levels=2, dt_ns=0.5, seed=0, t_end=end)
    assert np.array_equal(given.density_matrix, rolled.density_matrix)


def test_the_latest_timed_end_of_a_schedule_is_that_of_its_timed_events():
    from cudaq_pulse._loops import Schedule
    from cudaq_pulse.compiler import ScheduledEvent

    nodes = [
        ("drive", 0, 0, 5, 8, []),
        ("wait", 0, 0, None, None, []),
        (
            3,
            [
                ("wait", 0, 0, None, 4, []),
                ("drive", 0, 0, 20, 4, [10]),
                # Later in each outer iteration, earlier in each inner one.
                (2, [("drive", 1, 1, 30, 6, [10, -3]), ("readout", 1, 1, 33, 2, [12, 5])]),
                # No iteration: none of its events is one.
                (0, [("drive", 0, 0, 10**6, 1, [10, 1])]),
            ],
        ),
        ("answer", 2, -1, 40, 0, []),
    ]
    schedule = Schedule(nodes, ScheduledEvent)
    ends = [
        e.start_cycles + e.duration_cycles
        for e in schedule
        if e.start_cycles is not None and e.duration_cycles is not None
    ]
    assert len(schedule) == 2 + 3 * (2 + 2 * 2) + 1 and len(ends) == len(schedule) - 4
    assert schedule.latest_end(timed_only=True) == max(ends) == 33 + 2 * 12 + 5 + 2
    assert schedule.latest_end() is None
    assert Schedule([("wait", 0, 0, None, None, [])], ScheduledEvent).latest_end(True) == 0


def test_a_simulation_result_prints_on_one_line():
    result = _run(_rabi(_PI))
    assert repr(result) == (
        "<SimulationResult qudits (0,), dims (2,), 0 measurements, 1 branch, no records, "
        "0.0 to 20.0 ns>"
    )
    shot = _run(_active_reset(_HALF_PI), shots_count=4, seed=2)
    start, end = shot.times_ns
    assert repr(shot) == (
        "<SimulationResult qudits (0,), dims (2,), 1 measurement, 2 branches, 4 records, "
        f"{start} to {end} ns>"
    )
    kept = shot.postselect(lambda b: b.levels[0] == 0)
    n = len(kept.records)
    records = f"{n} record" if n == 1 else f"{n} records"
    assert repr(kept) == (
        f"<SimulationResult qudits (0,), dims (2,), 1 measurement, 1 branch, {records}, "
        f"{start} to {end} ns, acceptance 0.5>"
    )


@pulse.kernel
def _x90_beside_readout(data, ancilla):
    data_drive = get_drive_line(data)
    ancilla_readout = get_readout_line(ancilla)
    drive(data_drive, data_drive.get_calibration(pulse.gates.X90))
    sync(data_drive, ancilla_readout)
    readout(ancilla_readout, ancilla_readout.get_calibration(pulse.gates.READOUT))


@pytest.mark.parametrize(
    "numpy_floats",
    [{"t_end": np.float64(45.0)}, {"t_end": 45.0, "dt_ns": np.float64(0.02)}],
    ids=["t_end", "dt_ns"],
)
def test_a_numpy_t_end_or_dt_ns_simulates_as_a_python_float_without_warning(numpy_floats):
    # A drive term that plays throughout ends at sys.float_info.max; with a
    # NumPy t_end its range of steps overflowed with "overflow encountered in
    # scalar divide", once per such term (#642). The step is t_end over a
    # whole number of steps, so a NumPy dt_ns is checked too.
    system = pulse.quantum_system("transmon_surface17")
    d5, z2 = system.qudit("D5"), system.qudit("Z2")
    python_floats = {key: float(value) for key, value in numpy_floats.items()}
    expected = pulse.simulate(_x90_beside_readout, d5, z2, **python_floats)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = pulse.simulate(_x90_beside_readout, d5, z2, **numpy_floats)
    assert np.array_equal(result.density_matrix, expected.density_matrix)


def test_branch_calls_are_call_records():
    from cudaq_pulse import classical
    from cudaq_pulse.runtime.simulate import CallRecord

    coin = classical.random_index(2)

    @pulse.kernel
    def flip(q):
        if coin.submit().result() == 1:  # noqa: F821
            drive(get_drive_line(q), square(20 * pulse.ns, 0.1))  # noqa: F821

    qs = pulse.quantum_system("transmon_surface17")
    result = pulse.simulate(flip, qs.qudits[0])
    assert len(result.branches) == 2
    for expected_answer, branch in enumerate(result.branches):
        assert len(branch.calls) == 1
        call = branch.calls[0]
        assert isinstance(call, CallRecord)
        assert call.function == "random_index"
        assert call.compiled_name == "random_index"
        assert call.start_ns == 0.0
        assert call.inputs == ()
        assert call.answer == expected_answer
        assert call.in_time is True


def test_simulation_result_and_branch_answers_docstring_examples():
    from cudaq_pulse import classical

    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def half_pi(q):
        d = get_drive_line(q)  # noqa: F821
        drive(d, d.get_calibration(pulse.gates.X90))  # noqa: F821
        r = get_readout_line(q)  # noqa: F821
        readout(r, r.get_calibration(pulse.gates.READOUT))  # noqa: F821

    @pulse.kernel
    def two_qudit(q0, q1):
        d0 = get_drive_line(q0)  # noqa: F821
        drive(d0, d0.get_calibration(pulse.gates.X90))  # noqa: F821
        r1 = get_readout_line(q1)  # noqa: F821
        readout(r1, r1.get_calibration(pulse.gates.READOUT))  # noqa: F821

    one = pulse.simulate(half_pi, qs.qudits[0])
    assert [round(p, 3) for p in one.level_populations()] == [0.5, 0.499, 0.0]
    assert round(one.level_population(1), 3) == 0.499

    two = pulse.simulate(two_qudit, qs.qudits[0], qs.qudits[1])
    assert [round(p, 3) for p in two.level_populations(qudit=0)] == [0.5, 0.499, 0.0]

    kept = one.postselect(lambda b: b.levels[0] == 0)
    assert round(kept.acceptance, 3) == 0.5
    assert [round(p, 3) for p in kept.level_populations()] == [1.0, 0.0, 0.0]

    coin = classical.random_index(2)

    @pulse.kernel
    def flip(q):
        if coin.submit().result() == 1:  # noqa: F821
            drive(get_drive_line(q), square(20 * pulse.ns, 0.1))  # noqa: F821

    result = pulse.simulate(flip, qs.qudits[0])
    assert result.branches[1].answers("random_index") == [1]


@pulse.kernel
def _x_pulse(qudit):
    drive(get_drive_line(qudit), gaussian(40 * pulse.ns, 0.1, 10 * pulse.ns))


@pytest.mark.parametrize(
    "option, close, meant, far, listed",
    [
        pytest.param("backend", "CPU", "cpu", "fpga", "'cpu' or 'gpu'", id="backend"),
        pytest.param(
            "integrator",
            "RK4",
            "rk4",
            "euler",
            "crank_nicolson, magnus, rk1, rk2 or rk4",
            id="integrator",
        ),
        pytest.param(
            "dephasing", "t2star", "t2_star", "t1", "'t2_star' or 't2_echo'", id="dephasing"
        ),
        pytest.param("branches", "sample", "sampled", "some", "'all' or 'sampled'", id="branches"),
        pytest.param(
            "readout",
            "modell",  # codespell:ignore modell
            "model",
            "zzz",
            "'ideal', 'model' or 'model_with_decay', or give",
            id="readout",
        ),
    ],
)
def test_simulate_suggests_the_close_name_of_an_unknown_option(option, close, meant, far, listed):
    """A name close to one simulate takes gets "did you mean", as compile(schedule=)
    does; a name with nothing close keeps the list alone. Both stay InvalidValueError."""
    qs = pulse.quantum_system("transmon_surface17")
    extra = {"shots_count": 1} if option == "branches" else {}
    with pytest.raises(
        pulse.InvalidValueError,
        match=rf"^unknown {option} {close!r}; did you mean {meant!r}\? choose {re.escape(listed)}",
    ):
        pulse.simulate(_x_pulse, qs.qudits[0], **{option: close}, **extra)
    with pytest.raises(
        pulse.InvalidValueError, match=rf"^unknown {option} {far!r}; choose {re.escape(listed)}"
    ):
        pulse.simulate(_x_pulse, qs.qudits[0], **{option: far}, **extra)
