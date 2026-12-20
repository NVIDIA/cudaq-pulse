# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pulse at baseband on the coupling line of a coupling that states its
own operator (``Coupling(..., operator=f, control=c)``), simulated, against
a reference.

The REFERENCE is a small numpy model written here, independent of the
simulator: the operator built from the lowering operators, the term
``2 pi (c(A) - c(0)) (O(t) + O(t)^dagger)`` with ``O(t)`` the operator in
the qudits' rotating references (each element turning at its level
changes times the qudits' frequencies), and the state stepped by exact
exponentials, finely enough for the turning parts.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import InvalidValueError
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

_DS, _DB = 4, 3


def two_photon(a, b):
    return a @ a @ b.conj().T


def cross_kerr(a, b):
    return a.conj().T @ a @ b.conj().T @ b


def pump(amplitude):
    return 2.0e6 * amplitude


def bent(amplitude):
    # Not linear: the reference evaluates it as the simulator must.
    return 1.0e6 * amplitude + 3.0e6 * amplitude**2


def _system(operator, control=pump, fb=10.0e9, strength_hz=0.0):
    return pulse.quantum_system(
        name="operator_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), strength_hz, operator=operator, control=control)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )


@pulse.kernel
def pulsed(s, b, amplitude: float, length: int):
    get_drive_line(s)
    get_drive_line(b)
    drive(get_coupling_line(s, b), square(length, amplitude))


@pulse.kernel
def shaped(s, b, amplitude: float, length: int):
    get_drive_line(s)
    get_drive_line(b)
    drive(get_coupling_line(b, s), gaussian(length, amplitude, length / 5))


def _ladder(d):
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)


def _reference(operator, rate_hz, fs, fb, psi0, steps=4000):
    """The state after the pulse: *rate_hz* gives c(A) - c(0) at each step's
    time, in Hz; the joint index is s + ds * b, qudit 0 fastest."""
    a = np.kron(np.eye(_DB), _ladder(_DS))
    b = np.kron(_ladder(_DB), np.eye(_DS))
    o = operator(a, b)
    level_s = np.tile(np.arange(_DS), _DB)
    level_b = np.repeat(np.arange(_DB), _DS)
    turn = (level_s[:, None] - level_s[None, :]) * fs + (level_b[:, None] - level_b[None, :]) * fb
    psi = psi0.astype(complex)
    times, dt = rate_hz
    for k, g in enumerate(times):
        t = (k + 0.5) * dt
        ot = o * np.exp(2j * math.pi * turn * t * 1.0e-9)
        h = 2.0 * math.pi * 1.0e-9 * g * (ot + ot.conj().T)
        energies, vectors = np.linalg.eigh(h)
        psi = (vectors * np.exp(-1j * energies * dt)) @ (vectors.conj().T @ psi)
    return psi


def _simulated(kernel, qs, amplitude, length, psi0):
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(kernel, quantum_system=qs).lower(s, b, amplitude, length)
    rho0 = np.outer(psi0, psi0.conj())
    return np.asarray(pulse.simulate(lowered, initial_state=rho0).density_matrix)


def _fock(s, b):
    psi = np.zeros(_DS * _DB, complex)
    psi[s + _DS * b] = 1.0
    return psi


def test_a_resonant_two_photon_pulse_converts_as_the_analytic_rabi():
    # O |2, 0> = sqrt(2) |0, 1>: populations sin^2 and cos^2 of
    # sqrt(2) 2 pi g T, g = pump(0.5) - pump(0) = 1 MHz.
    rho = _simulated(pulsed, _system(two_photon), 0.5, 400, _fock(2, 0))
    expected = math.sin(math.sqrt(2.0) * 2.0 * math.pi * 1.0e6 * 200.0e-9) ** 2
    assert rho[_DS, _DS].real == pytest.approx(expected, abs=1e-6)
    assert rho[2, 2].real == pytest.approx(1.0 - expected, abs=1e-6)


@pytest.mark.parametrize("detuning_hz", [1.0e6, -2.5e6])
def test_a_detuned_two_photon_pulse_matches_the_turning_reference(detuning_hz):
    fb = 10.0e9 + detuning_hz
    rho = _simulated(pulsed, _system(two_photon, fb=fb), 0.5, 400, _fock(2, 0))
    steps = 4000
    psi = _reference(two_photon, ([1.0e6] * steps, 200.0 / steps), 5.0e9, fb, _fock(2, 0))
    assert rho[_DS, _DS].real == pytest.approx(abs(psi[_DS]) ** 2, abs=2e-4)
    assert rho[2, 2].real == pytest.approx(abs(psi[2]) ** 2, abs=2e-4)
    # The phase the conversion takes, against the reference's.
    assert np.angle(rho[_DS, 2]) == pytest.approx(np.angle(psi[_DS] * psi[2].conj()), abs=2e-3)


def test_a_shaped_pulse_takes_its_control_at_each_cycle():
    # A Gaussian through a control that is not linear: the reference takes
    # the control of the envelope at each step, as the simulator must at each
    # cycle (2 GHz, so the envelope at the middle of each 0.5 ns cycle).
    qs = _system(two_photon, control=bent)
    rho = _simulated(shaped, qs, 0.6, 400, _fock(2, 0))
    cycles = 400
    sigma = cycles / 5
    middle = (np.arange(cycles) + 0.5) - cycles / 2
    envelope = 0.6 * np.exp(-0.5 * middle**2 / sigma**2)
    rates = bent(envelope) - bent(0.0)
    psi = _reference(two_photon, (rates, 0.5), 5.0e9, 10.0e9, _fock(2, 0))
    assert rho[_DS, _DS].real == pytest.approx(abs(psi[_DS]) ** 2, abs=1e-6)


def test_a_cross_kerr_pulse_turns_the_phase_of_both_excited():
    # O = n_s n_b, Hermitian: the term is 2 g n_s n_b, so |1, 1> turns by
    # 2 pi 2 g T against |0, 0>, and the populations stay.
    psi0 = (_fock(0, 0) + _fock(1, 1)) / math.sqrt(2.0)
    rho = _simulated(pulsed, _system(cross_kerr, fb=7.3e9), 0.25, 300, psi0)
    phase = -2.0 * math.pi * 2.0 * pump(0.25) * 150.0e-9
    assert rho[1 + _DS, 0] == pytest.approx(0.5 * np.exp(1j * phase), abs=1e-6)
    assert rho[0, 0].real == pytest.approx(0.5, abs=1e-9)


def test_a_static_strength_stays_and_the_pulse_adds_its_change():
    # strength 1 MHz always on, the pulse adds pump(0.25) - pump(0) on top:
    # 1.5 MHz for the pulse's 100 ns, then 1 MHz for nothing else.
    qs = _system(two_photon, control=lambda a: 1.0e6 + 2.0e6 * a, strength_hz=1.0e6)
    rho = _simulated(pulsed, qs, 0.25, 200, _fock(2, 0))
    expected = math.sin(math.sqrt(2.0) * 2.0 * math.pi * 1.5e6 * 100.0e-9) ** 2
    assert rho[_DS, _DS].real == pytest.approx(expected, abs=1e-6)


def test_a_complex_rate_at_baseband_is_refused_by_name():
    qs = _system(two_photon, control=lambda a: 2.0e6 * a * (1.0 + 0.5j))
    with pytest.raises(InvalidValueError, match=r"complex rate for a real amplitude .* tone"):
        _simulated(pulsed, qs, 0.5, 40, _fock(2, 0))


@pytest.mark.parametrize("dt_ns", [None, 0.5])
def test_a_pulse_on_a_coupling_of_strength_0_takes_steps_that_resolve_its_turning(dt_ns):
    # 2 f_s - f_b = 2 GHz: the static term of strength 0 sets no step, and
    # the pulse's term turns at 2 GHz. A step of one 0.5 ns cycle would
    # see it at one phase, as if resonant, and convert ~40 %; the step is
    # shortened where the pulse plays, and the conversion stays off resonance.
    qs = _system(two_photon, fb=8.0e9)
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(pulsed, quantum_system=qs).lower(s, b, 1.0, 80)
    psi0 = _fock(2, 0)
    options = {} if dt_ns is None else {"dt_ns": dt_ns}
    rho = np.asarray(
        pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj()), **options).density_matrix
    )
    steps = 8000
    psi = _reference(two_photon, ([2.0e6] * steps, 40.0 / steps), 5.0e9, 8.0e9, psi0)
    assert abs(psi[_DS]) ** 2 < 1e-4
    assert rho[_DS, _DS].real == pytest.approx(abs(psi[_DS]) ** 2, abs=1e-6)
    assert rho[2, 2].real == pytest.approx(abs(psi[2]) ** 2, abs=1e-6)
