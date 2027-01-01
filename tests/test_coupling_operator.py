# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``Coupling(..., operator=...)``: a coupling that states its own operator.

What it is (fields, equality, copies, pickles, the fingerprint), what is
refused (a system file, a coupling half simulated, an operator of the
wrong shape, the GPU path), and that a coupling given none is the plain
coupling it always was.
"""

import copy
import inspect
import math
import pickle
import sys
import threading

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import (
    InvalidTypeError,
    InvalidValueError,
    QuantumSystemDefinitionError,
    UnsupportedError,
)
from cudaq_pulse.quantum_systems import (
    Coupling,
    FluxCZ,
    Offset,
    OscillatorModel,
    PhysicalQudit,
    TransmonModel,
)

from tests.physics._sim import PASSES


def two_photon(a, b):
    return a @ a @ b.conj().T


def hopping(a, b):
    return a.conj().T @ b


def _ladder(d):
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1)


def _system(operator=two_photon, *, model=None, f_buffer=8.0e9, couplings=None):
    return pulse.quantum_system(
        name="operated",
        qudits={
            0: PhysicalQudit(0, 4.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, f_buffer, 0.01, 0.02, anharmonicity_hz=None),
            2: PhysicalQudit(2, 6.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
        },
        couplings=couplings or [Coupling((0, 1), 2.0e6, operator=operator)],
        model=model or OscillatorModel(),
    )


@pulse.kernel
def idle_pair(s, b):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    wait(ds, 40)
    wait(db, 40)


@pulse.kernel
def idle_storage(s):
    wait(get_drive_line(s), 40)


def test_a_coupling_given_no_operator_is_a_plain_coupling():
    for c in (
        Coupling((0, 1), 3.0e6),
        Coupling([0, 1], 3.0e6, {}),
        Coupling((0, 1), 3.0e6, operator=None),
    ):
        assert type(c) is Coupling
        assert c.operator is None
        assert c == Coupling((0, 1), 3.0e6)
        assert repr(c) == "Coupling(qudits=(0, 1), strength_hz=3000000.0, calibrations={})"
    assert Coupling.operator is None


def test_the_operator_is_a_field_of_the_coupling():
    c = Coupling((0, 1), 2.0e6, operator=two_photon)
    assert isinstance(c, Coupling)
    assert c.operator is two_photon
    assert (c.qudits, c.strength_hz) == ((0, 1), 2.0e6)
    assert repr(c) == (
        "Coupling(qudits=(0, 1), strength_hz=2000000.0, calibrations={}, operator=two_photon)"
    )
    match c:
        case Coupling((0, 1), strength):
            assert strength == 2.0e6
    with pytest.raises(AttributeError):
        c.operator = hopping


def test_equal_by_the_operator_object():
    c = Coupling((0, 1), 2.0e6, operator=two_photon)
    assert c == Coupling((0, 1), 2.0e6, operator=two_photon)
    assert hash(c) == hash(Coupling((0, 1), 2.0e6, operator=two_photon))
    assert c != Coupling((0, 1), 2.0e6, operator=hopping)
    assert c != Coupling((0, 1), 2.0e6)
    assert Coupling((0, 1), 2.0e6) != c
    # Two lambdas of one text are two operators.
    assert Coupling((0, 1), 1.0, operator=lambda a, b: a) != Coupling(
        (0, 1), 1.0, operator=lambda a, b: a
    )


def test_one_class_per_operator_whatever_was_made_between():
    first = Coupling((0, 1), 2.0e6, operator=two_photon)
    Coupling((0, 1), 2.0e6, operator=hopping)
    again = Coupling((0, 1), 2.0e6, operator=two_photon)
    assert type(again) is type(first) and again == first


def test_the_class_of_a_coupling_with_an_operator_makes_a_plain_one_without():
    made = type(Coupling((0, 1), 2.0e6, operator=two_photon))
    plain = made((0, 1), 2.0e6, operator=None)
    assert type(plain) is Coupling and plain == Coupling((0, 1), 2.0e6)
    assert type(made([0, 1], 2.0e6)) is Coupling
    assert made((0, 1), 2.0e6, operator=hopping).operator is hopping


def test_replace_keeps_or_changes_the_operator():
    cz = FluxCZ(duration_ns=40.0)
    c = Coupling((0, 1), 2.0e6, operator=two_photon)
    assert c.replace(strength_hz=1.0e6) == Coupling((0, 1), 1.0e6, operator=two_photon)
    calibrated = c.replace(calibrations={pulse.gates.CZ: cz})
    assert calibrated.operator is two_photon
    assert calibrated.get_calibration(pulse.gates.CZ) == cz
    assert c.replace(operator=hopping).operator is hopping
    plain = c.replace(operator=None)
    assert type(plain) is Coupling and plain == Coupling((0, 1), 2.0e6)


def exchange_hz(amplitude):
    return 2.0e6 + 1.0e6 * amplitude


def test_the_operator_comes_fourth_by_position_before_the_control():
    assert Coupling((0, 1), 2.0e6, {}, two_photon).operator is two_photon
    controlled = Coupling([0, 1], 2.0e6, {}, None, exchange_hz)
    assert controlled.operator is None and controlled.control is exchange_hz
    assert controlled == Coupling((0, 1), 2.0e6, control=exchange_hz)
    charged = Coupling((0, 1), 2.0e6, {}, None, None, 3.0e6)
    assert charged.operator is None and charged.charge_coupling_hz == 3.0e6


@pytest.mark.parametrize(
    "keywords",
    [{"charge_coupling_hz": 3.0e6}, {"control": exchange_hz, "charge_coupling_hz": 3.0e6}],
)
def test_an_operator_with_a_charge_coupling_is_refused(keywords):
    message = r"qudits \(0, 1\) is given an operator and a charge coupling; .* own control"
    with pytest.raises(InvalidValueError, match=message):
        Coupling([0, 1], 2.0e6, operator=two_photon, **keywords)
    with pytest.raises(InvalidValueError, match=message):
        Coupling((0, 1), 2.0e6, operator=two_photon).replace(**keywords)
    if len(keywords) == 1:
        with pytest.raises(InvalidValueError, match=message):
            Coupling((0, 1), 2.0e6, **keywords).replace(operator=two_photon)


def test_an_operator_and_a_control_make_one_coupling_of_both():
    both = Coupling([0, 1], 2.0e6, operator=two_photon, control=exchange_hz)
    assert both.operator is two_photon and both.control is exchange_hz
    assert both.qudits == (0, 1) and both.charge_coupling_hz is None
    assert type(both).__name__ == "Coupling" and isinstance(both, Coupling)
    assert repr(both) == (
        "Coupling(qudits=(0, 1), strength_hz=2000000.0, calibrations={}, "
        f"operator=two_photon, control={exchange_hz!r})"
    )
    again = Coupling((0, 1), 2.0e6, {}, two_photon, exchange_hz)
    assert again == both and hash(again) == hash(both)
    # Not equal to a coupling of the operator alone or of the control alone,
    # either way round, nor to one of another operator.
    for other in (
        Coupling((0, 1), 2.0e6, operator=two_photon),
        Coupling((0, 1), 2.0e6, control=exchange_hz),
        Coupling((0, 1), 2.0e6, operator=hopping, control=exchange_hz),
    ):
        assert both != other and other != both
    assert both.replace(control=None) == Coupling((0, 1), 2.0e6, operator=two_photon)
    assert both.replace(operator=None) == Coupling((0, 1), 2.0e6, control=exchange_hz)
    assert both.replace(operator=hopping).operator is hopping
    assert both.replace(operator=hopping).control is exchange_hz
    assert Coupling((0, 1), 2.0e6, operator=two_photon).replace(control=exchange_hz) == both
    assert Coupling((0, 1), 2.0e6, control=exchange_hz).replace(operator=two_photon) == both
    assert copy.copy(both) is both and copy.deepcopy(both) is both
    back = pickle.loads(pickle.dumps(both))
    assert back == both and back.operator is two_photon and back.control is exchange_hz
    with pytest.raises(pickle.PicklingError, match=r"control of the coupling of qudits 0 and 1"):
        pickle.dumps(Coupling((0, 1), 2.0e6, operator=two_photon, control=lambda a: 2.0e6))
    made = type(both)
    assert made((0, 1), 2.0e6, operator=two_photon) == Coupling((0, 1), 2.0e6, operator=two_photon)


def test_a_coupling_of_both_has_a_fingerprint_of_both():
    def built(coupling):
        return pulse.quantum_system(
            name="pair",
            qudits={
                0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
                1: PhysicalQudit(1, 8.0e9, 0.0, 0.0, anharmonicity_hz=None),
            },
            couplings=[coupling],
            model=OscillatorModel(),
        )

    both = built(Coupling((0, 1), 2.0e6, operator=two_photon, control=exchange_hz))
    alone = built(Coupling((0, 1), 2.0e6, operator=two_photon))
    controlled = built(Coupling((0, 1), 2.0e6, control=exchange_hz))
    assert len({both.fingerprint, alone.fingerprint, controlled.fingerprint}) == 3
    assert both.couplings[0].control is exchange_hz
    with pytest.raises(QuantumSystemDefinitionError, match=r"couplings\[0\].control"):
        built(Coupling((0, 1), 1.0e6, operator=two_photon, control=exchange_hz))


def test_a_control_or_charge_coupling_given_none_takes_an_operator():
    for keywords in ({"control": exchange_hz}, {"charge_coupling_hz": 3.0e6}):
        made = Coupling((0, 1), 2.0e6, **keywords).replace(
            operator=two_photon, control=None, charge_coupling_hz=None
        )
        assert made == Coupling((0, 1), 2.0e6, operator=two_photon)
        assert (made.control, made.charge_coupling_hz) == (None, None)
    operated = Coupling([0, 1], 2.0e6, {}, two_photon, None, None)
    assert operated.qudits == (0, 1) and operated.operator is two_photon
    controlled = Coupling((0, 1), 2.0e6, operator=two_photon).replace(
        operator=None, control=exchange_hz
    )
    assert controlled == Coupling((0, 1), 2.0e6, control=exchange_hz)
    assert controlled.operator is None
    made = type(Coupling((0, 1), 2.0e6, operator=two_photon))
    assert made((0, 1), 2.0e6, control=exchange_hz) == controlled


@pytest.mark.parametrize("given", [3, "a @ b"])
def test_an_operator_that_is_not_callable_is_refused(given):
    with pytest.raises(InvalidTypeError, match=r"callable of the two qudits' lowering operators"):
        Coupling((0, 1), 2.0e6, operator=given)


def test_a_module_function_pickles_and_a_lambda_is_refused_naming_the_coupling():
    c = Coupling((0, 1), 2.0e6, operator=two_photon)
    back = pickle.loads(pickle.dumps(c))
    assert back == c and back.operator is two_photon
    qs = _system()
    again = pickle.loads(pickle.dumps(qs))
    assert again.fingerprint == qs.fingerprint
    assert again.couplings[0].operator is two_photon
    with pytest.raises(pickle.PicklingError, match=r"coupling of qudits 0 and 1 .* lambda"):
        pickle.dumps(Coupling((0, 1), 2.0e6, operator=lambda a, b: a @ b))


def test_the_fingerprint_takes_the_operator():
    assert _system().fingerprint == _system().fingerprint
    assert _system().fingerprint != _system(hopping).fingerprint
    plain = _system(couplings=[Coupling((0, 1), 2.0e6)])
    assert plain.fingerprint != _system().fingerprint
    assert _system().coupling(_system().qudits[0], _system().qudits[1]).operator is two_photon


def test_a_system_file_cannot_hold_an_operator():
    qs = _system(model=TransmonModel(levels={0: 2, 1: 2}))
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        qs.as_dict()
    assert raised.value.problems[0].path == "couplings[0].operator"
    assert "is a function (two_photon), which a system file cannot hold" in str(raised.value)


def test_an_operator_coupling_does_not_dress_its_qudits():
    qs = _system(hopping, f_buffer=4.1e9)
    assert qs.frequencies[0] == 4.0e9
    assert qs.frequencies[1] == 4.1e9
    plain = _system(couplings=[Coupling((0, 1), 2.0e6)], f_buffer=4.1e9)
    assert plain.frequencies[0] != qs.frequencies[0]
    assert plain.frequencies[1] != qs.frequencies[1]


def _lowered(qs, kernel, *qudits):
    return pulse.compile(kernel, passes=PASSES).lower(*(qs.qudits[i] for i in qudits))


def test_a_coupling_with_one_qudit_simulated_is_refused_by_name():
    qs = _system()
    with pytest.raises(UnsupportedError, match=r"couplings\[0\] \(qudits 0 and 1\).*qudit 1"):
        pulse.simulate(_lowered(qs, idle_storage, 0), levels={0: 4})


@pytest.mark.parametrize(
    ("operator", "message"),
    [
        (lambda a, b: a[:2], r"gives a 2 x 12 matrix; .* 4 and 3 levels, so it is 12 x 12"),
        (lambda a, b: a * np.nan, r"gives a matrix with a non-finite entry at 4 and 3 levels"),
        (lambda a, b: 1 / 0, r"raised ZeroDivisionError"),
    ],
)
def test_an_operator_that_gives_no_matrix_of_the_levels_is_refused(operator, message):
    qs = _system(operator)
    with pytest.raises(
        InvalidValueError, match=r"the operator of the coupling of qudits 0 and 1 " + message
    ):
        pulse.simulate(_lowered(qs, idle_pair, 0, 1), levels={0: 4, 1: 3})


@pytest.mark.parametrize(("operator", "refused"), [(two_photon, True), (hopping, False)])
def test_offsets_from_a_shared_reference_refuse_a_part_that_changes_the_total_level(
    operator, refused
):
    qs = pulse.quantum_system(
        name="offsets",
        qudits={
            0: PhysicalQudit(0, Offset(1.0e8), 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, Offset(2.0e8), 0.01, 0.02, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 2.0e6, operator=operator)],
        model=OscillatorModel(),
    )
    lowered = _lowered(qs, idle_pair, 0, 1)
    if refused:
        with pytest.raises(UnsupportedError, match=r"by \(-2, 1\).*shared reference"):
            pulse.simulate(lowered, levels={0: 4, 1: 3})
    else:
        assert pulse.simulate(lowered, levels={0: 4, 1: 3}).density_matrix.shape == (12, 12)


def test_an_operator_coupling_of_no_strength_is_refused():
    qs = _system(couplings=[Coupling((0, 1), None, operator=two_photon)])
    with pytest.raises(InvalidValueError, match=r"couplings\[0\].*strength"):
        pulse.simulate(_lowered(qs, idle_pair, 0, 1), levels={0: 4, 1: 3}, dt_ns=0.05)


@pytest.mark.parametrize(("f_buffer", "turns_hz"), [(5.0e9, 3.0e9), (8.0e9, 0.0), (8.5e9, 0.5e9)])
def test_the_default_step_holds_the_operators_rotation(f_buffer, turns_hz):
    """a^2 b^dagger turns at 2 f_a - f_b, not at the qudits' detuning."""
    from cudaq_pulse.runtime.simulate import _default_step, _fastest

    qs = _system(f_buffer=f_buffer)
    lowered = _lowered(qs, idle_pair, 0, 1)
    fastest, source = _fastest(qs._description, (0, 1), {0: 4, 1: 3})
    assert fastest == pytest.approx(turns_hz)
    if turns_hz:
        assert source == ("operator", 0, 1)
    step = _default_step(lowered, qs._description, {0: 4, 1: 3})
    bound = 0.05 if not turns_hz else min(0.05, 1e9 / (20 * turns_hz))
    cycle = 1.0 / qs.clock_ghz
    assert step == cycle / math.ceil(cycle / bound - 1e-9)


def test_an_operator_coupling_at_strength_0_sets_no_step():
    """A static term of strength 0 is no term: the default step is that of
    the frequencies the simulation holds, not 20 per period of the 3 GHz
    the operator would turn at, and a coarse step passed does not warn of
    it."""
    import warnings

    from cudaq_pulse.runtime.simulate import _default_step, _fastest

    qs = _system(f_buffer=5.0e9, couplings=[Coupling((0, 1), 0.0, operator=two_photon)])
    lowered = _lowered(qs, idle_pair, 0, 1)
    levels = {0: 4, 1: 3}
    fastest, source = _fastest(qs._description, (0, 1), levels)
    assert source[0] != "operator"
    real = 1e9 / (20 * fastest) if fastest else math.inf
    step = _default_step(lowered, qs._description, levels)
    cycle = 1.0 / qs.clock_ghz
    assert step == cycle / math.ceil(cycle / min(0.05, real) - 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        pulse.simulate(lowered, levels=levels, dt_ns=1.0)


@pulse.kernel
def _pumped_hold(storage, buffer, pump: float, buffer_drive: float, duration):
    sl, bl = get_drive_line(storage), get_drive_line(buffer)
    pl = get_coupling_line(storage, buffer)
    sync(sl, bl, pl)
    drive(pl, square(duration, pump), tone=pl.tone)
    drive(bl, square(duration, buffer_drive))


def test_a_pumped_cat_takes_the_step_of_its_real_rates():
    """cat_chain:1 holds its cat with the pump on its coupling line: the
    static two-photon term is of strength 0, and the pump's half that the
    simulation keeps turns at the pump's detuning. Nothing turns at the 1
    GHz of 2 f_s - f_b: the default step is no smaller than the fastest
    rate the simulation holds sets, a step of 1 ns does not warn, and its
    state is the default step's to rounding."""
    import warnings

    from cudaq_pulse.quantum_systems.cat import CatModel
    from cudaq_pulse.runtime.simulate import _default_step, _fastest

    one = pulse.quantum_system("cat_chain:1")
    levels = {0: 10, 1: 3}
    qs = one.replace(model=CatModel(cats={0: 1}, photons=2.0, levels=levels))
    storage, buffer = qs.qudit("C0"), qs.qudit("B0")
    lowered = pulse.compile(_pumped_hold, quantum_system=qs).lower(
        storage, buffer, 1.0, -0.2, 40 * pulse.ns
    )
    fastest, source = _fastest(qs._description, (0, 1), None)
    assert source[0] == "levels"
    step = _default_step(lowered, qs._description)
    real = 1e9 / (20 * fastest)
    cycle = 1.0 / qs.clock_ghz
    assert step == cycle / math.ceil(cycle / min(0.05, real) - 1e-9)
    reference = np.asarray(pulse.simulate(lowered).density_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        coarse = np.asarray(pulse.simulate(lowered, dt_ns=1.0).density_matrix)
    np.testing.assert_allclose(coarse, reference, rtol=0, atol=1e-8)


def test_a_step_given_to_an_eliminated_buffer_does_not_warn_of_the_pumps_rate():
    """With the buffer eliminated, the elimination bounds its own steps and
    takes a given step only as a further bound: neither the default step
    nor 1 ns counts the pump's 1 GHz against the left-out buffer, and 1 ns
    gives the default step's result, without a warning."""
    import warnings

    from cudaq_pulse.quantum_systems.cat import CatModel
    from cudaq_pulse.runtime.simulate import _fastest

    one = pulse.quantum_system("cat_chain:1")
    model = CatModel(cats={0: 1}, photons=2.0, levels={0: 10, 1: 3}, buffer="eliminated")
    qs = one.replace(model=model)
    assert _fastest(qs._description, (0, 1), None)[1][0] != "operator"
    lowered = pulse.compile(_pumped_hold, quantum_system=qs).lower(
        qs.qudit("C0"), qs.qudit("B0"), 0.2, -0.2, 20 * pulse.ns
    )
    default = np.asarray(pulse.simulate(lowered).density_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        given = np.asarray(pulse.simulate(lowered, dt_ns=1.0).density_matrix)
    np.testing.assert_allclose(given, default, atol=1e-8)


@pytest.mark.gpu
def test_the_gpu_path_matches_the_cpu():
    lowered = _lowered(_system(), idle_pair, 0, 1)
    cpu = pulse.simulate(lowered, levels={0: 4, 1: 3})
    gpu = pulse.simulate(lowered, levels={0: 4, 1: 3}, backend="gpu")
    np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-6)


def test_the_operator_is_called_at_each_simulation():
    calls = []

    def counted(a, b):
        calls.append((a.shape, b.shape))
        return a @ a @ b.conj().T

    qs = _system(counted)
    lowered = _lowered(qs, idle_pair, 0, 1)
    seen = []
    for levels in ({0: 4, 1: 3}, {0: 5, 1: 3}, {0: 4, 1: 3}):
        del calls[:]
        pulse.simulate(lowered, levels=levels)
        seen.append(set(calls))
    assert seen == [{((12, 12), (12, 12))}, {((15, 15), (15, 15))}, {((12, 12), (12, 12))}]
    # Once per simulation: the step and the terms take the same matrix.
    assert len(calls) == 1


class _Scaled:
    """An operator that reads a parameter of its own."""

    def __init__(self):
        self.scale = 1.0

    def __call__(self, a, b):
        return self.scale * (a @ a @ b.conj().T)


def test_a_parameter_the_operator_reads_is_read_at_each_simulation():
    scaled = _Scaled()
    # Storage in |2>, buffer in vacuum (storage the fastest digit).
    psi0 = np.kron(np.eye(3)[0], np.eye(4)[2]).astype(complex)

    def kept(qs):
        rho = pulse.simulate(
            _lowered(qs, idle_pair, 0, 1), levels={0: 4, 1: 3}, initial_state=psi0
        ).density_matrix
        return float(np.real(rho[2, 2]))

    qs = _system(scaled)
    assert kept(qs) < 0.95
    scaled.scale = 0.0
    assert kept(qs) == pytest.approx(1.0, abs=1e-12)
    assert kept(_system(scaled)) == pytest.approx(1.0, abs=1e-12)


def _kept_in_two(program, levels):
    psi0 = np.zeros(int(np.prod(list(levels.values()))), dtype=complex)
    psi0[2] = 1.0  # storage in |2>, buffer in vacuum (storage the fastest digit)
    rho = pulse.simulate(program, levels=levels, initial_state=psi0).density_matrix
    return float(np.real(rho[2, 2]))


def test_a_reused_program_keeps_no_terms_an_operator_no_longer_gives():
    scaled = _Scaled()
    qs = _system(scaled)
    program = _lowered(qs, idle_pair, 0, 1)
    levels = {0: 4, 1: 3}
    assert _kept_in_two(program, levels) < 0.95
    scaled.scale = 0.0
    assert _kept_in_two(program, levels) == pytest.approx(1.0, abs=1e-12)
    scaled.scale = 0.5
    assert _kept_in_two(program, levels) == _kept_in_two(_lowered(qs, idle_pair, 0, 1), levels)


def test_a_reused_program_at_fewer_levels_keeps_no_terms_of_more():
    qs = _system()
    program = _lowered(qs, idle_pair, 0, 1)
    pulse.simulate(program, levels={0: 4, 1: 3})
    # At two levels a^2 is zero: the operator gives no term.
    np.testing.assert_allclose(
        pulse.simulate(program, levels=2).density_matrix,
        pulse.simulate(_lowered(qs, idle_pair, 0, 1), levels=2).density_matrix,
        rtol=0,
        atol=1e-12,
    )


class _EveryOtherCall:
    """An operator with state: two-photon exchange at its odd calls, none at
    its even ones."""

    def __init__(self):
        self.calls = 0

    def __call__(self, a, b):
        self.calls += 1
        return (self.calls % 2) * (a @ a @ b.conj().T)


def test_the_step_and_the_terms_take_one_call_of_the_operator():
    stateful = _EveryOtherCall()
    stateful_program = _lowered(_system(stateful), idle_pair, 0, 1)
    levels = {0: 4, 1: 3}
    first = _kept_in_two(stateful_program, levels)
    assert stateful.calls == 1
    assert first == _kept_in_two(_lowered(_system(), idle_pair, 0, 1), levels) < 0.95
    assert _kept_in_two(stateful_program, levels) == pytest.approx(1.0, abs=1e-12)
    assert stateful.calls == 2


def test_a_step_taken_from_an_operator_is_not_kept():
    from cudaq_pulse.runtime.simulate import _STEPS

    qs = _system(hopping, model=TransmonModel(levels={0: 2, 1: 2}))
    lowered = _lowered(qs, idle_pair, 0, 1)
    pulse.simulate(lowered)
    ids = {id(lowered.quantum_system._description), id(qs._description)}
    assert not [key for key in _STEPS if ids & set(key[:2])]


def test_a_simulated_system_takes_the_step_of_its_own_operator():
    """With quantum_system=, the default step comes from the couplings of
    the simulated system, whose terms the simulation holds: its operator is
    called once, and the step is that of a program compiled for it."""
    from cudaq_pulse.runtime.simulate import _STEPS, _default_step

    calls = []

    def compiled_operator(a, b):
        calls.append("compiled")
        return a @ a @ b.conj().T

    def simulated_operator(a, b):
        calls.append("simulated")
        return a @ a @ b.conj().T

    # a^2 b^dagger turns at 2 f_a - f_b: not at all with the buffer at 8 GHz, at 3 GHz at 5 GHz.
    compiled = _system(compiled_operator, f_buffer=8.0e9)
    simulated = _system(simulated_operator, f_buffer=5.0e9)
    levels = {0: 4, 1: 3}
    psi0 = np.zeros(12, dtype=complex)
    psi0[2] = 1.0
    program = _lowered(compiled, idle_pair, 0, 1)
    del calls[:]
    rho = pulse.simulate(
        program, levels=levels, initial_state=psi0, quantum_system=simulated
    ).density_matrix
    assert calls == ["simulated"]
    ids = {id(compiled._description), id(simulated._description)}
    assert not [key for key in _STEPS if ids & set(key[:2])]
    fresh = pulse.simulate(
        _lowered(simulated, idle_pair, 0, 1), levels=levels, initial_state=psi0
    ).density_matrix
    np.testing.assert_allclose(rho, fresh, rtol=0, atol=1e-12)
    # The step of a program compiled for the simulated system: 20 per period
    # of 3 GHz, not the 0.05 ns of the compiled system's still operator.
    assert _default_step(program, simulated._description, levels) == _default_step(
        _lowered(simulated, idle_pair, 0, 1), simulated._description, levels
    )


def test_a_copy_of_a_coupling_with_an_operator_is_itself():
    c = Coupling((0, 1), 2.0e6, operator=lambda a, b: a @ b)
    assert copy.copy(c) is c
    assert copy.deepcopy(c) is c
    assert copy.deepcopy([c])[0] is c
    qs = _system(lambda a, b: a @ b)
    assert copy.deepcopy(qs) == qs


def test_an_operator_that_is_a_class_is_kept():
    assert inspect.signature(Coupling).parameters["operator"].default is None
    c = Coupling((0, 1), 1.0, {}, operator=dict)
    assert c.operator is dict
    assert Coupling((0, 1), 1.0, operator=None).operator is None


def _redefined():
    def op(a, b):
        return a.conj().T @ b

    return op


def test_two_functions_of_one_name_are_two_fingerprints():
    first, second = _redefined(), _redefined()
    assert (first.__module__, first.__qualname__) == (second.__module__, second.__qualname__)
    assert _system(first).fingerprint != _system(second).fingerprint
    assert _system(first).fingerprint == _system(first).fingerprint


def test_a_weak_part_is_kept_and_a_part_below_the_threshold_is_left_out():
    from cudaq_pulse.runtime._operator_terms import groups

    def weak(a, b):
        return a.conj().T @ b + 1e-6 * (a @ a @ b.conj().T @ b.conj().T) + 1e-14 * (a @ b)

    found = groups(Coupling((0, 1), 1.0, operator=weak), 4, 3)
    assert set(found) == {(1, -1), (-2, 2)}
    [(x, y)] = found[-2, 2]
    assert np.linalg.norm(np.kron(x, y)) == pytest.approx(
        1e-6 * np.linalg.norm(np.kron(_ladder(4) @ _ladder(4), _ladder(3).T @ _ladder(3).T))
    )


def test_simulations_from_several_threads_agree():
    qs = _system()
    lowered = _lowered(qs, idle_pair, 0, 1)
    expected = pulse.simulate(lowered, levels={0: 5, 1: 3}).density_matrix
    results = []
    errors = []

    def run():
        try:
            for _ in range(3):
                results.append(pulse.simulate(lowered, levels={0: 5, 1: 3}).density_matrix)
                pickle.loads(pickle.dumps(Coupling((0, 1), 1.0, operator=two_photon)))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(results) == 24
    assert all(np.array_equal(r, expected) for r in results)


def test_no_module_of_the_operator_loads_without_one():
    import subprocess

    code = (
        "import sys, cudaq_pulse as pulse\n"
        "from cudaq_pulse.quantum_systems import Coupling\n"
        "Coupling((0, 1), 1.0)\n"
        "print(sorted(m for m in sys.modules if 'operator' in m and 'cudaq_pulse' in m))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
