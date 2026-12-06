# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A coupling that states its own operator, simulated by trajectories.

The programs of tests/physics/test_coupling_operator.py (the two-photon
exchange of a storage and a lossy buffer, detuned and not, and the limit
where the buffer is eliminated) on a model that simulates every register
by trajectories: every level population of both qudits is within its
stated error of the dense stepper's, which is the numpy Lindblad
reference's, at the fewest trajectories the program takes and at many.
"""

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel, _TrajectoryResult

from tests.physics._sim import PASSES, cycles
from tests.physics.test_coupling_operator import (
    ALPHA,
    F_STORAGE_HZ,
    G_HZ,
    KAPPA_B,
    T_NS,
    _coherent,
    _fock,
    _idle,
    _reference,
    _start,
    _two_photons_left,
    two_photon,
)
from tests.runtime.test_trajectories import _agree

DENSE = 10**6


def _system(kappa_b, delta_hz, dense_up_to, operator=two_photon):
    """Storage (qudit 0, no loss) and buffer (qudit 1, T1 = 1 / kappa_b ns),
    the buffer at 2 f_a + delta."""
    t1_us = 1.0e-3 / kappa_b
    return pulse.quantum_system(
        name="two-photon",
        qudits={
            0: PhysicalQudit(0, F_STORAGE_HZ, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(
                1, 2 * F_STORAGE_HZ + delta_hz, t1_us, 2 * t1_us, anharmonicity_hz=None
            ),
        },
        couplings=[Coupling((0, 1), G_HZ, operator=operator)],
        model=_TrajectoryOscillatorModel(dense_up_to=dense_up_to),
    )


def _run(qs, t_ns, ds, db, psi0, **options):
    lowered = pulse.compile(_idle(cycles(t_ns)), passes=PASSES).lower(*qs.qudits)
    return pulse.simulate(lowered, levels={0: ds, 1: db}, initial_state=psi0, **options)


def _needed(qs, t_ns, ds, db, psi0):
    """The number of trajectories the program asks for, from its refusal of 30."""
    with pytest.raises(pulse.InvalidValueError) as refused:
        _run(qs, t_ns, ds, db, psi0, shots_count=30, seed=1)
    return int(str(refused.value).split("use at least ")[1].split(",")[0])


def _populations(rho, ds, db):
    """The level populations of the storage and of the buffer."""
    full = rho.reshape(db, ds, db, ds)
    return (
        np.real(np.diagonal(np.trace(full, axis1=0, axis2=2))),
        np.real(np.diagonal(np.trace(full, axis1=1, axis2=3))),
    )


def _both(kappa_b, delta_hz, t_ns, ds, db, storage, more):
    """The dense result, checked against the reference, and trajectory
    results at the fewest trajectories the program takes and at *more*
    (only the fewest when *more* is None)."""
    psi0 = _start(storage, db)
    dense = _run(_system(kappa_b, delta_hz, DENSE), t_ns, ds, db, psi0)
    assert type(dense) is pulse.SimulationResult
    expected = _populations(_reference(G_HZ, kappa_b, delta_hz, ds, db, storage, t_ns), ds, db)
    for q in (0, 1):
        assert np.abs(np.array(dense.level_populations(q)) - expected[q]).max() < 1e-8
    qs = _system(kappa_b, delta_hz, 0)
    traced = []
    fewest = _needed(qs, t_ns, ds, db, psi0)
    for n in (fewest,) if more is None else (fewest, more):
        result = _run(qs, t_ns, ds, db, psi0, shots_count=n, seed=3)
        assert type(result) is _TrajectoryResult
        _agree(dense, result)
        traced.append(result)
    return dense, traced


def _photons_lost(traced, ds):
    """The storage's mean photon number from trajectories, and its error."""
    means, errors, _ = traced._level_populations_with_errors(0)
    levels = np.arange(ds)
    return float(levels @ np.array(means)), float(levels @ np.array(errors))


@pytest.mark.parametrize("more", [2000, pytest.param(20000, marks=pytest.mark.level2)])
def test_the_two_photon_exchange_with_a_lossy_buffer_equals_the_dense_stepper(more):
    ds, db = 8, 3
    _, (_, many) = _both(KAPPA_B, 0.0, T_NS, ds, db, _coherent(ALPHA, ds), more)
    # Photons were lost: the term is not left out.
    n, error = _photons_lost(many, ds)
    assert n + error < ALPHA**2 - 0.2, (n, error)


@pytest.mark.parametrize(
    ("delta_hz", "more"),
    [
        (3.0e6, None),
        (-5.0e6, None),
        pytest.param(3.0e6, 2000, marks=pytest.mark.level2),
        pytest.param(-5.0e6, 2000, marks=pytest.mark.level2),
        pytest.param(3.0e6, 20000, marks=pytest.mark.level2),
        pytest.param(-5.0e6, 20000, marks=pytest.mark.level2),
    ],
)
def test_a_detuned_operator_equals_the_dense_stepper(delta_hz, more):
    """The operator turns at its detuning: every step is an RK4 step, so
    only the fewest trajectories run at level 1."""
    ds, db = 8, 3
    _both(KAPPA_B, delta_hz, T_NS, ds, db, _coherent(ALPHA, ds), more)


@pytest.mark.parametrize("kappa_b", [0.4, pytest.param(0.8, marks=pytest.mark.level2)])
def test_the_eliminated_limit_holds_through_trajectories(kappa_b):
    """From |2, 0> the storage's level 2 is the population of |2, 0> (the
    evolution keeps a + 2 b and loses b): its trajectory mean is within its
    error of the closed form, and the eliminated exp(-2 kappa_2 t) within
    the limit's bound eps / 2 and that error."""
    g = 2 * math.pi * G_HZ * 1e-9
    eps = 32 * g**2 / kappa_b**2
    kappa_2 = 4 * g**2 / kappa_b
    ds, db = 4, 3
    for t_ns in (50.0, 150.0, 400.0):
        _, (_, many) = _both(kappa_b, 0.0, t_ns, ds, db, _fock(2, ds), 20000)
        means, errors, _ = many._level_populations_with_errors(0)
        exact = _two_photons_left(G_HZ, kappa_b, t_ns)
        assert abs(means[2] - exact) <= errors[2], (t_ns, means[2], exact, errors[2])
        limit = math.exp(-2 * kappa_2 * t_ns)
        assert abs(means[2] - limit) <= eps / 2 + errors[2], (t_ns, means[2], limit)


def test_a_static_operator_without_loss_is_the_unitary_in_every_trajectory():
    """O = n_a n_b + n_a^2 and no decay: no trajectory jumps, and the state
    is the dense stepper's."""
    ds, db = 5, 4

    def system(dense_up_to):
        return pulse.quantum_system(
            name="kerr",
            qudits={
                0: PhysicalQudit(0, 4.0e9, 0.0, 0.0, anharmonicity_hz=None),
                1: PhysicalQudit(1, 7.0e9, 0.0, 0.0, anharmonicity_hz=None),
            },
            couplings=[
                Coupling(
                    (0, 1),
                    1.0e6,
                    operator=lambda a, b: (
                        a.conj().T @ a @ b.conj().T @ b + a.conj().T @ a @ a.conj().T @ a
                    ),
                )
            ],
            model=_TrajectoryOscillatorModel(dense_up_to=dense_up_to),
        )

    psi0 = np.kron(_coherent(0.8, db), _coherent(0.9, ds))
    dense = _run(system(DENSE), 80.0, ds, db, psi0)
    traced = _run(system(0), 80.0, ds, db, psi0, shots_count=4, seed=1)
    assert type(traced) is _TrajectoryResult
    assert not any(traced._jumps)
    assert float(np.abs(traced.density_matrix - dense.density_matrix).max()) < 1e-8
