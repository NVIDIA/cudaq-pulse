# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qudits that give their own levels and drive operator: ``energies_hz``,
``Drive(operator=)``, ``PhysicalQudit.from_spectrum`` and couplings given as
two matrices (``Coupling(..., operator=(Xa, Xb))``).

The circuits here are small stand-ins with the two methods
``from_spectrum`` asks for, holding numbers that scqubits 5.0 gave
(``scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30)`` and the rest named at
each); nothing here imports scqubits. Each simulation is checked against
the same Hamiltonian built and propagated by hand: in the frame that turns
level k at k f01, in the rotating-wave approximation, the basis flattened
with qudit 0 fastest."""

from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
import types

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import UnsupportedError
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import (
    Coupling,
    Drive,
    MicrowaveDrive,
    PhysicalQudit,
    TransmonModel,
)

# scqubits 5.0: Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30), eigenvals less
# the ground level (GHz) and matrixelement_table("n_operator").
TRANSMON_GHZ = (0.0, 6.0634693379907905, 11.849552852263013, 17.334049466442355, 22.48285714453042)
TRANSMON_N = (
    (0.0, 1.23104129876969, 0.0, 0.033973468716654, -0.0),
    (1.23104129876969, 0.0, 1.700233040345369, 0.0, 0.072583186130716),
    (0.0, 1.700233040345369, -0.0, 2.026249233357874, 0.0),
    (0.033973468716654, 0.0, 2.026249233357874, -0.0, 2.264817779611074),
    (0.0, 0.072583186130716, 0.0, 2.264817779611074, 0.0),
)
# scqubits 5.0: Transmon(EJ=17.0, EC=0.24, ng=0.0, ncut=30).
TRANSMON_B_GHZ = (0.0, 5.461740467864583, 10.655092215701071, 15.554452989465952)
TRANSMON_B_N = (
    (0.0, 1.192430124366405, -0.0, 0.035295003619926),
    (1.192430124366405, 0.0, -1.643900761958398, 0.0),
    (-0.0, -1.643900761958398, -0.0, -1.954223741167998),
    (0.035295003619926, 0.0, -1.954223741167998, 0.0),
)
# scqubits 5.0: Fluxonium(EJ=8.9, EC=2.5, EL=0.5, flux=0.5, cutoff=110),
# matrixelement_table("phi_operator").
FLUXONIUM_GHZ = (0.0, 0.36342136720062557, 9.386348966424165)
FLUXONIUM_PHI = (
    (6e-15, 2.860681687918218, 2e-15),
    (2.860681687918216, -3e-15, -1.171827049113233),
    (2e-15, -1.171827049113234, -1.1e-14),
)
# scqubits 5.0: HilbertSpace of the two transmons at 4 levels each, with
# add_interaction(g_strength=0.004, op1=n_operator, op2=n_operator): the ZZ
# E11 - E10 - E01 + E00 of energy_by_bare_index, GHz.
ZZ_GHZ = -0.00012707781376519733


class _Circuit:
    """A stand-in for a user's circuit object: the two methods
    ``from_spectrum`` asks for, and a T1 of its own."""

    def __init__(self, energies, tables, t1=None):
        self.energies, self.tables, self.t1 = energies, tables, t1

    def eigenvals(self, evals_count):
        return np.asarray(self.energies[:evals_count]) + 3.5  # any ground energy

    def matrixelement_table(self, operator, evals_count):
        return np.asarray(self.tables[operator])[:evals_count, :evals_count]

    def __getattr__(self, name):
        if name == "t1_effective" and self.t1 is not None:
            return lambda: self.t1
        raise AttributeError(name)


def _transmon(**kw):
    return _Circuit(TRANSMON_GHZ, {"n_operator": TRANSMON_N}, **kw)


@pulse.kernel
def _square(q, amp: float):
    d = get_drive_line(q)  # noqa: F821
    drive(d, square(200, amp))  # noqa: F821


@pulse.kernel
def _square_for(q, length_ns: float, amp: float):
    drive(get_drive_line(q), square(length_ns * pulse.ns, amp))  # noqa: F821


@pulse.kernel
def _idle(q, p):
    d = get_drive_line(q)  # noqa: F821
    e = get_drive_line(p)  # noqa: F821
    wait(d, 400)  # noqa: F821
    wait(e, 400)  # noqa: F821


def _expm(h, t):
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * w * t)) @ v.conj().T


def _neighbours(operator, levels):
    d = np.asarray(operator)
    return np.diag(np.abs(np.diag(d, 1)[: levels - 1]) / abs(d[0, 1]), 1)


def _driven(qudit, levels, amp=0.03):
    """The simulated state of *qudit* after ``_square`` from |0>, and the
    same by hand: offsets E_k - k f01 and the drive (amp / 2) (A + A^dagger)."""
    qs = pulse.quantum_system(
        name="one", qudits={0: qudit}, model=TransmonModel(levels={0: levels})
    )
    r = pulse.simulate(_square.lower(qs.qudits[0], amp))
    t = r.times_ns[1] - r.times_ns[0]
    energies = np.asarray(qudit.energies_hz[:levels])
    a = _neighbours(qudit.drive.operator, levels)
    h = np.diag(2e-9 * math.pi * (energies - np.arange(levels) * energies[1]))
    h = h + 0.5 * amp * (a + a.T)
    psi = _expm(h, t)[:, 0]
    return r.density_matrix, np.outer(psi, psi.conj())


def test_from_spectrum_asks_the_circuit_and_records_where_each_value_came_from():
    q = PhysicalQudit.from_spectrum(0, _transmon(t1=26062.5), levels=4, t2_star_us=60.0)
    assert q.energies_hz == pytest.approx([e * 1e9 for e in TRANSMON_GHZ[:4]], rel=1e-15)
    assert q.frequency_hz == q.energies_hz[1]
    assert q.anharmonicity_hz == pytest.approx(q.energies_hz[2] - 2 * q.energies_hz[1])
    assert type(q.drive) is MicrowaveDrive
    assert np.allclose(q.drive.operator, np.asarray(TRANSMON_N)[:4, :4])
    # t1_effective() is in the circuit's time unit, ns for GHz.
    assert q.t1_us == pytest.approx(26.0625) and q.t2_star_us == 60.0
    record = q.metadata["from_spectrum"]
    assert record["drive_operator"] == "matrixelement_table('n_operator')"
    assert (record["t1_us"], record["t2_star_us"], record["energy_unit"]) == (
        "t1_effective()",
        "given",
        "GHz",
    )
    # No T2 of its own and none given: no decay, said so.
    assert (
        "0 (no decay)"
        in PhysicalQudit.from_spectrum(0, _transmon(), levels=3).metadata["from_spectrum"][
            "t2_star_us"
        ]
    )


def test_the_energy_unit_is_read_from_a_package_the_caller_has_loaded(monkeypatch):
    package = types.ModuleType("spectrum_stand_in")
    package.get_units = lambda: "MHz"
    monkeypatch.setitem(sys.modules, "spectrum_stand_in", package)
    circuit = type("Mode", (_Circuit,), {"__module__": "spectrum_stand_in.modes"})(
        (0.0, 6000.0, 11800.0), {"n_operator": TRANSMON_N}
    )
    q = PhysicalQudit.from_spectrum(0, circuit, levels=3)
    assert q.energies_hz == (0.0, 6.0e9, 11.8e9)
    assert q.metadata["from_spectrum"]["energy_unit"] == "MHz"


def test_a_drive_operator_may_be_any_matrix_or_an_object_with_full():
    held = types.SimpleNamespace(full=lambda: np.asarray(FLUXONIUM_PHI))
    q = PhysicalQudit.from_spectrum(
        0, _Circuit(FLUXONIUM_GHZ, {}), levels=3, drive=held, t1_us=0.0, t2_star_us=0.0
    )
    assert q.metadata["from_spectrum"]["drive_operator"] == "given"
    with pytest.raises(pulse.InvalidValueError, match="Hermitian"):
        Drive(operator=[[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(pulse.InvalidValueError, match="0-1 element is 0"):
        q.replace(drive=Drive(operator=np.diag([0.0, 1.0, 2.0]))).drive.rabi_rate_rad_per_ns(
            1.0, q.replace(drive=Drive(operator=np.diag([0.0, 1.0, 2.0])))
        )


def test_spectrum_energies_must_be_in_the_same_order_as_the_operator_basis():
    circuit = _Circuit([5.0, 0.0, 9.5], {"n_operator": TRANSMON_N})
    with pytest.raises(pulse.InvalidValueError, match="eigenvals.*ascending order"):
        PhysicalQudit.from_spectrum(0, circuit, levels=3)


def test_a_failed_eigenbasis_table_does_not_substitute_the_raw_operator():
    class Circuit(_Circuit):
        def matrixelement_table(self, operator, evals_count):
            raise RuntimeError("eigensolver did not converge")

        def n_operator(self):
            return np.asarray(TRANSMON_N)

    circuit = Circuit(TRANSMON_GHZ, {})
    with pytest.raises(pulse.InvalidValueError, match="matrixelement_table.*did not converge"):
        PhysicalQudit.from_spectrum(0, circuit, levels=3, drive="n_operator")


def test_a_missing_eigenbasis_table_uses_the_eigenvectors_to_transform_the_operator():
    class Circuit(_Circuit):
        def matrixelement_table(self, operator, evals_count):
            raise NotImplementedError

        def n_operator(self):
            return np.array([[0.0, 2.0, 3.0], [2.0, 0.0, 5.0], [3.0, 5.0, 0.0]])

        def eigensys(self, evals_count):
            return self.eigenvals(evals_count), np.eye(3)[:, (2, 0, 1)]

    circuit = Circuit(TRANSMON_GHZ, {})
    qudit = PhysicalQudit.from_spectrum(0, circuit, levels=3, drive="n_operator")
    np.testing.assert_array_equal(
        qudit.drive.operator, [[0.0, 3.0, 5.0], [3.0, 0.0, 2.0], [5.0, 2.0, 0.0]]
    )
    with pytest.raises(pulse.InvalidValueError, match="3-dimensional native basis"):
        PhysicalQudit.from_spectrum(0, circuit, levels=4, drive="n_operator")


def test_a_sparse_drive_in_the_eigenbasis_becomes_a_small_operator_table():
    sparse = pytest.importorskip("scipy.sparse")
    drive = sparse.csc_matrix(np.asarray(TRANSMON_N)[:3, :3])
    qudit = PhysicalQudit.from_spectrum(0, _transmon(), levels=3, drive=drive)
    np.testing.assert_array_equal(qudit.drive.operator, drive.toarray())


@pytest.mark.parametrize("levels", [4, 5])
def test_a_transmon_of_its_own_levels_is_driven_through_its_own_elements(levels):
    q = PhysicalQudit.from_spectrum(0, _transmon(), levels=levels, t1_us=0.0, t2_star_us=0.0)
    simulated, by_hand = _driven(q, levels)
    assert np.abs(simulated - by_hand).max() < 1e-10
    # The 1-2 transition's Rabi rate is its own element, not sqrt(2).
    assert q.drive.rabi_rate_rad_per_ns(1.0, q, (1, 2)) == pytest.approx(
        TRANSMON_N[1][2] / TRANSMON_N[0][1]
    )


def test_a_fluxonium_at_its_sweet_spot_is_driven_on_its_0_1_transition():
    q = PhysicalQudit.from_spectrum(
        0, _Circuit(FLUXONIUM_GHZ, {"phi_operator": FLUXONIUM_PHI}), levels=3,
        drive="phi_operator", t1_us=0.0, t2_star_us=0.0,
    )  # fmt: skip
    simulated, by_hand = _driven(q, 3)
    assert np.abs(simulated - by_hand).max() < 1e-10
    assert simulated[1, 1].real > 0.99


def test_swept_pulse_lengths_keep_imported_levels_and_drive_operators():
    qudit = PhysicalQudit.from_spectrum(0, _transmon(), levels=4)
    system = pulse.quantum_system(
        name="swept spectrum", qudits={0: qudit}, model=TransmonModel(levels={0: 4})
    )
    target = system.qudits[0]
    lengths = [24.0, 36.0, 24.0]
    amplitudes = [0.04, 0.06, 0.10]
    sweep = pulse.simulate(_square_for, target, lengths, amplitudes, dt_ns=0.05)
    alone = [
        pulse.simulate(_square_for, target, length, amp, dt_ns=0.05).density_matrix
        for length, amp in zip(lengths, amplitudes, strict=True)
    ]
    np.testing.assert_allclose(sweep.density_matrix, alone, rtol=0.0, atol=1e-10)


def test_a_qudit_that_gives_the_ladder_as_its_own_simulates_as_the_ladder():
    f, alpha, levels = 5.0e9, -2.5e8, 4
    ladder = PhysicalQudit(0, f, 0.0, 0.0, anharmonicity_hz=alpha)
    x = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    own = ladder.replace(
        energies_hz=[k * f + k * (k - 1) / 2 * alpha for k in range(levels)],
        # A level's sign is a choice of basis: the simulator takes the one
        # with positive neighbouring elements.
        drive=Drive(operator=-(x + x.T)),
    )
    results = [
        pulse.simulate(
            _square.lower(
                pulse.quantum_system(
                    name="l", qudits={0: q}, model=TransmonModel(levels={0: levels})
                ).qudits[0],
                0.03,
            )
        ).density_matrix
        for q in (ladder, own)
    ]
    assert np.abs(results[0] - results[1]).max() < 1e-15


def _pair(coupling):
    qa = PhysicalQudit.from_spectrum(0, _transmon(), levels=4, t1_us=0.0, t2_star_us=0.0)
    qb = PhysicalQudit.from_spectrum(
        1, _Circuit(TRANSMON_B_GHZ, {"n_operator": TRANSMON_B_N}), levels=4,
        t1_us=0.0, t2_star_us=0.0,
    )  # fmt: skip
    return pulse.quantum_system(
        name="pair",
        qudits={0: qa, 1: qb},
        couplings=[coupling],
        model=TransmonModel(levels={0: 4, 1: 4}),
    )


def _phases(operator):
    """The level phases with positive neighbouring elements."""
    d = np.asarray(operator, dtype=complex)
    u = np.ones(len(d), dtype=complex)
    for k in range(len(d) - 1):
        e = d[k, k + 1]
        u[k + 1] = u[k] * (np.conj(e) / abs(e) if abs(e) else 1.0)
    return u


def _pair_by_hand(qs, interaction, b):
    """Each state of ``_idle`` from (|0> + |1>)_0 |b>_1, simulated and by hand."""
    v = np.zeros(16, complex)
    v[4 * b] = v[4 * b + 1] = 1 / math.sqrt(2)
    r = pulse.simulate(_idle.lower(qs.qudits[0], qs.qudits[1]), initial_state=v)
    t = r.times_ns[1] - r.times_ns[0]
    ea = np.asarray(qs.physical_qudits[0].energies_hz)
    eb = np.asarray(qs.physical_qudits[1].energies_hz)
    one = np.eye(4)
    h = np.kron(one, np.diag(ea)) + np.kron(np.diag(eb), one) + interaction
    ones = np.ones(4)
    frame = np.kron(ones, np.arange(4) * ea[1]) + np.kron(np.arange(4) * eb[1], ones)
    psi = np.exp(2j * math.pi * 1e-9 * t * frame) * (_expm(2e-9 * math.pi * h, t) @ v)
    return r.density_matrix, np.outer(psi, psi.conj()), t


def test_an_exchange_between_qudits_of_their_own_runs_through_their_own_elements():
    g = 5.0e6
    qs = _pair(Coupling((0, 1), g))
    a = np.kron(np.eye(4), _neighbours(TRANSMON_N, 4))
    b = np.kron(_neighbours(TRANSMON_B_N, 4), np.eye(4))
    for level in (0, 1):
        simulated, by_hand, _ = _pair_by_hand(qs, g * (a.T @ b + a @ b.T), level)
        assert np.abs(simulated - by_hand).max() < 1e-10


def test_a_coupling_of_two_operator_tables_is_g_xa_xb_and_gives_scqubits_zz():
    g = 0.004e9
    qs = _pair(Coupling((0, 1), g, operator=(TRANSMON_N, TRANSMON_B_N)))
    na = np.asarray(TRANSMON_N)[:4, :4]
    nb = np.asarray(TRANSMON_B_N)
    ua, ub = _phases(na), _phases(nb)
    interaction = g * np.kron(ub.conj()[:, None] * nb * ub, ua.conj()[:, None] * na * ua)
    turned = []
    for level in (0, 1):
        simulated, by_hand, t = _pair_by_hand(qs, interaction, level)
        assert np.abs(simulated - by_hand).max() < 1e-10
        turned.append(np.angle(simulated[4 * level + 1, 4 * level]))
    zz_hz = -((turned[1] - turned[0] + math.pi) % (2 * math.pi) - math.pi) / (2e-9 * math.pi * t)
    # The bare states are not quite the dressed ones: within 1%.
    assert zz_hz == pytest.approx(ZZ_GHZ * 1e9, rel=1e-2)


def test_spectrum_qudits_and_matrix_couplings_compare_pickle_and_round_trip_a_file():
    qs = _pair(Coupling((0, 1), 4.0e6, operator=(TRANSMON_N, TRANSMON_B_N)))
    again = _pair(Coupling((0, 1), 4.0e6, operator=(TRANSMON_N, TRANSMON_B_N)))
    assert again == qs and again.fingerprint == qs.fingerprint
    other = _pair(Coupling((0, 1), 4.0e6, operator=(TRANSMON_N, -np.asarray(TRANSMON_B_N))))
    assert other.fingerprint != qs.fingerprint
    q = qs.physical_qudits[0]
    assert pickle.loads(pickle.dumps(q)) == q
    c = qs.couplings[0]
    assert pickle.loads(pickle.dumps(c)) == c
    data = json.loads(json.dumps(qs.as_dict()))
    assert data["qudits"][0]["energies_hz"] == list(q.energies_hz)
    assert data["qudits"][0]["drive"]["operator"][0][1] == TRANSMON_N[0][1]
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs and read.fingerprint == qs.fingerprint


def test_a_complex_drive_operator_is_written_as_its_real_and_imaginary_parts():
    n = np.array([[0, -0.052j, 0], [0.052j, 0, 0.53j], [0, -0.53j, 0]])
    q = PhysicalQudit(
        0, FLUXONIUM_GHZ[1] * 1e9, 0.0, 0.0, energies_hz=[e * 1e9 for e in FLUXONIUM_GHZ],
        anharmonicity_hz=None, drive=Drive(operator=n),
    )  # fmt: skip
    qs = pulse.quantum_system(name="c", qudits={0: q})
    data = json.loads(json.dumps(qs.as_dict()))
    assert set(data["qudits"][0]["drive"]["operator"]) == {"real", "imag"}
    assert pulse.QuantumSystem.from_dict(data) == qs


def test_a_frequency_that_is_not_level_1_is_a_definition_error():
    q = PhysicalQudit.from_spectrum(0, _transmon(), levels=3)
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="energies_hz"):
        pulse.quantum_system(name="bad", qudits={0: q.replace(frequency_hz=6.1e9)})


def test_more_levels_than_given_and_the_gpu_path_are_refused():
    q = PhysicalQudit.from_spectrum(0, _transmon(), levels=3, t1_us=0.0, t2_star_us=0.0)
    qs = pulse.quantum_system(name="r", qudits={0: q}, model=TransmonModel(levels={0: 4}))
    with pytest.raises(pulse.InvalidValueError, match="energies of 3 levels"):
        pulse.simulate(_square.lower(qs.qudits[0], 0.03))
    qs = pulse.quantum_system(name="r", qudits={0: q})
    with pytest.raises(UnsupportedError, match="GPU path"):
        pulse.simulate(_square.lower(qs.qudits[0], 0.03), backend="gpu")


class _Term:
    """A stand-in for an interaction ``g Xa Xb``: its ``operator_list`` of
    (subsystem index, operator) and ``g_strength``."""

    def __init__(self, g, *operators, add_hc=False):
        self.g_strength, self.operator_list, self.add_hc = g, list(operators), add_hc


class _Space:
    """A stand-in for a device: ``subsystem_list`` and ``interaction_list``."""

    def __init__(self, subsystems, interactions):
        self.subsystem_list, self.interaction_list = subsystems, interactions


def _resonator(ghz=7.5, levels=4):
    x = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    return _Circuit(tuple(ghz * k for k in range(levels)), {"n_operator": x + x.T})


def _chip(g_res=0.05):
    return _Space(
        [_transmon(), _Circuit(TRANSMON_B_GHZ, {"n_operator": TRANSMON_B_N}), _resonator()],
        [_Term(0.004, (0, "n_operator"), (1, "n_operator")),
         _Term(g_res, (0, "n_operator"), (2, "n_operator"))],
    )  # fmt: skip


def test_a_native_basis_sparse_interaction_is_projected_without_densifying_it():
    sparse = pytest.importorskip("scipy.sparse")

    class SparseOperator(sparse.csc_matrix):
        def toarray(self, *args, **kwargs):
            pytest.fail("The native-basis operator must stay sparse until it is projected")

    class Circuit(_Circuit):
        def eigensys(self, evals_count):
            return self.eigenvals(evals_count), np.eye(4)[:, (2, 0, 1)][:, :evals_count]

    circuit = Circuit(TRANSMON_GHZ, {"n_operator": TRANSMON_N})
    native = SparseOperator(
        [[0.0, 2.0, 3.0, 0.0], [2.0, 0.0, 5.0, 0.0],
         [3.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )  # fmt: skip
    space = _Space([circuit, _transmon()], [_Term(0.01, (0, native), (1, "n_operator"))])
    qs = pulse.QuantumSystem.from_spectrum(space, name="sparse", levels=3)
    np.testing.assert_array_equal(
        qs.couplings[0].operator[0], [[0.0, 3.0, 5.0], [3.0, 0.0, 2.0], [5.0, 2.0, 0.0]]
    )


def _dispersive_by_hand(g_hz, levels=4, *, additional_term=0.0):
    eq = np.asarray(TRANSMON_GHZ[:levels]) * 1e9
    er = np.arange(levels) * 7.5e9
    x = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    h = np.kron(np.diag(eq), np.eye(levels)) + np.kron(np.eye(levels), np.diag(er))
    charge = np.kron(np.asarray(TRANSMON_N)[:levels, :levels], x + x.T)
    w, v = np.linalg.eigh(h + g_hz * charge + additional_term)
    e = {(i, j): w[np.argmax(np.abs(v[levels * i + j]))] for i in range(levels) for j in (0, 1)}
    return e[0, 1] - e[0, 0], e[1, 1] - e[1, 0], [e[i, 0] - e[0, 0] for i in range(levels)]


def test_a_whole_device_becomes_qudits_couplings_and_readout_resonators():
    qs = pulse.QuantumSystem.from_spectrum(
        _chip(), name="chip", levels=4, t1_us=0.0, t2_star_us=0.0
    )
    assert sorted(qs.physical_qudits) == [0, 1]
    q0, q1 = qs.physical_qudits[0], qs.physical_qudits[1]
    frequency_0, frequency_1, dressed = _dispersive_by_hand(0.05e9)
    # Qudit 0's levels are those its resonator dresses: lower, by about
    # g^2 / detuning (61.5 MHz against 1.44 GHz).
    assert q0.energies_hz == pytest.approx(dressed, abs=1e-3)
    assert -3.5e6 < q0.frequency_hz - TRANSMON_GHZ[1] * 1e9 < -2.5e6
    assert q1.readout is None
    center, chi = q0.readout.frequency_hz, q0.readout.dispersive_shift_hz
    assert center - chi == pytest.approx(frequency_0, rel=0, abs=1e-3)
    assert center + chi == pytest.approx(frequency_1, rel=0, abs=1e-3)
    assert "dressed by its readout resonator" in q0.metadata["from_spectrum"]["energies_hz"]
    assert q0.metadata["subsystem"] == 0
    (coupling,) = qs.couplings
    charge = np.asarray(TRANSMON_N)[:4, :4]
    lower = np.diag(np.sqrt(np.arange(1.0, 4)), 1)
    pair_h = np.kron(np.diag(np.asarray(TRANSMON_GHZ[:4]) * 1e9), np.eye(4))
    pair_h += np.kron(np.eye(4), np.diag(np.arange(4) * 7.5e9))
    pair_h += 0.05e9 * np.kron(charge, lower + lower.T)
    _, states = np.linalg.eigh(pair_h)
    rows = np.arange(0, 16, 4)
    columns = np.abs(states[rows]).argmax(axis=1)
    retained = states[:, columns] * np.sign(states[rows, columns])
    projected = retained.T @ np.kron(charge, np.eye(4)) @ retained
    assert coupling.qudits == (0, 1) and coupling.strength_hz == 0.004e9
    assert not np.allclose(projected, charge)
    np.testing.assert_allclose(q0.drive.operator, projected, atol=1e-12)
    np.testing.assert_allclose(coupling.operator[0], projected, atol=1e-12)
    np.testing.assert_array_equal(coupling.operator[1], TRANSMON_B_N)
    # The pair alone, as given by hand, simulates the same.
    chip = _chip()
    alone = _Space(chip.subsystem_list[:2], chip.interaction_list[:1])
    qs = pulse.QuantumSystem.from_spectrum(alone, name="pair", levels=4, t1_us=0.0, t2_star_us=0.0)
    pair = _pair(Coupling((0, 1), 0.004e9, operator=(TRANSMON_N, TRANSMON_B_N)))
    v = np.zeros(16, complex)
    v[0] = v[1] = 1 / math.sqrt(2)
    rho = [
        pulse.simulate(_idle.lower(s.qudits[0], s.qudits[1]), initial_state=v).density_matrix
        for s in (qs, pair)
    ]
    assert np.abs(rho[0] - rho[1]).max() < 1e-12
    # A program on qudit 0 alone takes qudit 1 in at second order, but for
    # qudit 0's level 3, 23 MHz from its level 2 with qudit 1 in 1.
    with pytest.raises(UnsupportedError, match=r"levels=\{0: 3\}\)\), which leaves level 3 out"):
        pulse.simulate(_square.lower(qs.qudits[0], 0.03))
    r = pulse.simulate(_square.lower(qs.qudits[0], 0.03), levels={0: 3})
    assert r.density_matrix.shape == (3, 3)


def test_a_folded_resonator_dresses_the_qudit_with_all_interaction_terms():
    q, r = _transmon(), _resonator()
    number = np.diag(np.arange(4.0))
    q.tables["number_operator"] = r.tables["number_operator"] = number
    charge = _Term(0.05, (0, "n_operator"), (1, "n_operator"))
    cross_kerr = _Term(-0.004, (1, "number_operator"), (0, "number_operator"))
    f0, f1, energies = _dispersive_by_hand(
        0.05e9, additional_term=-0.004e9 * np.kron(number, number)
    )
    for terms in ([charge, cross_kerr], [cross_kerr, charge]):
        qs = pulse.QuantumSystem.from_spectrum(_Space([q, r], terms), name="pair", levels=4)
        assert list(qs.physical_qudits) == [0]
        assert not qs.couplings
        imported = qs.physical_qudits[0]
        assert imported.energies_hz == pytest.approx(energies, rel=0, abs=1e-3)
        center, chi = imported.readout.frequency_hz, imported.readout.dispersive_shift_hz
        assert center - chi == pytest.approx(f0, rel=0, abs=1e-3)
        assert center + chi == pytest.approx(f1, rel=0, abs=1e-3)


def test_a_readout_uses_one_eigensystem_for_its_drive_and_every_interaction():
    class Circuit(_Circuit):
        solves = 0

        def eigensys(self, evals_count):
            self.solves += 1
            vectors = np.eye(evals_count)
            vectors[:, 1::2] *= -1 if self.solves % 2 else 1
            return self.eigenvals(evals_count), vectors

        def matrixelement_table(self, operator, evals_count, evecs=None):
            if evecs is None:
                _, evecs = self.eigensys(evals_count)
            matrix = super().matrixelement_table(operator, evals_count)
            return evecs.conj().T @ matrix @ evecs

    circuit = Circuit(TRANSMON_GHZ, {"n_operator": TRANSMON_N})
    term = _Term(0.05, (0, "n_operator"), (1, "n_operator"))
    space = _Space([circuit, _resonator()], [term, term])
    system = pulse.QuantumSystem.from_spectrum(space, name="shared-basis", levels=4)
    assert circuit.solves == 1
    f0, f1, energies = _dispersive_by_hand(0.1e9)
    qudit = system.physical_qudits[0]
    assert qudit.energies_hz == pytest.approx(energies)
    assert qudit.readout.dispersive_shift_hz == pytest.approx((f1 - f0) / 2)


def test_scqubits_sweep_import_requires_and_verifies_a_detached_snapshot(monkeypatch):
    scqubits = pytest.importorskip("scqubits")
    monkeypatch.setattr(scqubits.settings, "PROGRESSBAR_DISABLED", True)

    def make_transmon(flux):
        return scqubits.TunableTransmon(
            EJmax=20.0, EC=0.25, d=0.1, flux=flux, ng=0, ncut=18, truncated_dim=3
        )

    live = make_transmon(0.0)
    space = scqubits.HilbertSpace([live])

    def update(sweep, flux):
        sweep.hilbertspace[0].flux = flux

    sweep = scqubits.ParameterSweep(
        space, {"flux": np.array([0.0, 0.3])}, update, evals_count=3, num_cpus=1
    )
    assert live.flux == 0.3
    select = {"name": "selected-flux", "levels": 3, "t1_us": 0.0, "t2_star_us": 0.0}
    with pytest.raises(pulse.InvalidValueError, match="parameter_indices"):
        pulse.QuantumSystem.from_spectrum(sweep[0], **select)
    with pytest.raises(pulse.InvalidValueError, match="detached"):
        pulse.QuantumSystem.from_spectrum(
            sweep, parameter_indices=(0,), snapshot=lambda _: space, **select
        )
    with pytest.raises(pulse.InvalidValueError, match="does not match the selected sweep point"):
        pulse.QuantumSystem.from_spectrum(
            sweep, parameter_indices=(0,), snapshot=lambda _: make_transmon(0.3), **select
        )
    selected = pulse.QuantumSystem.from_spectrum(
        sweep, parameter_indices=(0,), snapshot=lambda p: make_transmon(p["flux"]), **select
    )
    qudit = selected.physical_qudits[0]
    assert qudit.frequency_hz == pytest.approx(6.06346933799075e9)
    assert qudit.metadata["from_spectrum"]["sweep_point"]["parameters"] == {"flux": 0.0}
    assert live.flux == 0.3


def test_a_sweep_snapshot_records_parameter_order_and_uses_explicit_indices():
    class Sweep:
        param_info = {"flux": [0.0, 0.3], "bias": [2, 3]}

        def __init__(self):
            self.hilbertspace = _Space([_transmon()], [])

        def bare_eigenvals(self, **kwargs):
            pytest.fail("Read stored data directly without altering sweep preslicing")

        def __getitem__(self, key):
            assert key == "bare_evals"
            return [
                np.array([[[0.0, 4.0, 8.0], [0.0, 5.0, 9.0]], [[0.0, 6.0, 10.0], [0.0, 7.0, 11.0]]])
            ]

    def snapshot(parameters):
        assert parameters == {"flux": 0.3, "bias": 2}
        return _Circuit([0.0, 6.0, 10.0], {"n_operator": TRANSMON_N})

    sweep = Sweep()
    settings = {"name": "sweep-point", "levels": 3, "snapshot": snapshot}
    with pytest.raises(pulse.InvalidValueError, match="Parameter 'flux' needs an index"):
        pulse.QuantumSystem.from_spectrum(sweep, parameter_indices=(True, 0), **settings)
    system = pulse.QuantumSystem.from_spectrum(sweep, parameter_indices=(1, 0), **settings)
    qudit = system.physical_qudits[0]
    point = qudit.metadata["from_spectrum"]["sweep_point"]
    assert tuple(point["parameter_order"]) == ("flux", "bias")
    assert tuple(point["parameter_indices"]) == (1, 0)
    assert qudit.energies_hz == (0.0, 6.0e9, 10.0e9)


def test_scqubits_hybridized_readout_preserves_the_explicit_mode():
    scqubits = pytest.importorskip("scqubits")
    qudit = scqubits.Transmon(EJ=20.0, EC=0.25, ng=0, ncut=18, truncated_dim=4)
    resonator = scqubits.Oscillator(E_osc=5.759325842696629, truncated_dim=4)
    space = scqubits.HilbertSpace([qudit, resonator])
    space.add_interaction(
        g=0.05,
        op1=qudit.n_operator,
        op2=(resonator.creation_operator() + resonator.annihilation_operator(), resonator),
        check_validity=False,
    )
    settings = {"name": "hybridized", "levels": 4, "t1_us": 0.0, "t2_star_us": 0.0}
    system = pulse.QuantumSystem.from_spectrum(space, **settings)
    assert list(system.physical_qudits) == [0, 1]
    assert system.physical_qudits[0].readout is None
    assert len(system.couplings) == 1
    with pytest.raises(pulse.InvalidValueError, match="Cannot identify distinct dispersive states"):
        pulse.QuantumSystem.from_spectrum(space, readouts={1: 0}, **settings)


def test_scqubits_phase_choices_do_not_cancel_identical_interactions():
    scqubits = pytest.importorskip("scqubits")
    solves = 0

    def alternating_phase(hamiltonian, levels):
        nonlocal solves
        solves += 1
        energies, vectors = np.linalg.eigh(hamiltonian)
        vectors[:, 1::2] *= -1 if solves % 2 else 1
        return energies[:levels], vectors[:, :levels]

    def import_pair(method):
        qudit = scqubits.Transmon(
            EJ=20.0, EC=0.25, ng=0, ncut=18, truncated_dim=4, esys_method=method
        )
        resonator = scqubits.Oscillator(E_osc=7.5, truncated_dim=4)
        space = scqubits.HilbertSpace([qudit, resonator])
        for _ in range(2):
            space.add_interaction(
                g=0.05,
                op1=qudit.n_operator,
                op2=(resonator.creation_operator() + resonator.annihilation_operator(), resonator),
                check_validity=False,
            )
        return pulse.QuantumSystem.from_spectrum(
            space, name="same-physical-device", levels=4, t1_us=0.0, t2_star_us=0.0
        ).physical_qudits[0]

    ordinary = import_pair(None)
    phased = import_pair(alternating_phase)
    assert solves == 1
    assert phased.energies_hz == pytest.approx(ordinary.energies_hz, rel=0, abs=1e-3)
    assert phased.readout.dispersive_shift_hz == pytest.approx(
        ordinary.readout.dispersive_shift_hz, rel=0, abs=1e-3
    )


def test_readout_inference_picks_dispersive_contrast_instead_of_pair_creation():
    first, second, resonator = _transmon(), _transmon(), _resonator()
    first.tables["number_operator"] = resonator.tables["number_operator"] = np.diag(np.arange(4))
    space = _Space(
        [first, second, resonator],
        [
            _Term(0.08, (0, "number_operator"), (2, "number_operator")),
            _Term(0.001, (1, "n_operator"), (2, "n_operator")),
        ],
    )
    system = pulse.QuantumSystem.from_spectrum(space, name="dispersive", levels=4)
    assert system.physical_qudits[0].readout.dispersive_shift_hz == pytest.approx(40e6)
    assert system.physical_qudits[1].readout is None
    assert list(system.physical_qudits) == [0, 1, 2]


def test_folding_preserves_subsystem_ids_for_layout_wiring_and_simulation():
    space = _Space(
        [_transmon(), _resonator(), _Circuit(TRANSMON_B_GHZ, {"n_operator": TRANSMON_B_N})],
        [_Term(0.05, (0, "n_operator"), (1, "n_operator")),
         _Term(0.004, (0, "n_operator"), (2, "n_operator"))],
    )  # fmt: skip
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[DriveLine(0), DriveLine(2)])]
    )
    system = pulse.QuantumSystem.from_spectrum(
        space, name="sparse", layout=[2, 0], control_system=control, levels=3
    )
    assert list(system.physical_qudits) == [0, 2]
    assert system.qudits[0].index == 2
    assert system.control_system is control
    assert system.couplings[0].qudits == (0, 2)
    program = _idle.lower(system.qudits[0], system.qudits[1])
    assert {event.qudit for event in program.schedule} == {0, 2}
    assert pulse.simulate(program).density_matrix.shape == (9, 9)
    round_trip = pulse.QuantumSystem.from_dict(system.as_dict())
    assert round_trip.qudits[0].index == 2
    assert round_trip.control_system == control


@pytest.mark.parametrize("source_levels", [2, 3])
def test_two_level_models_infer_readout_roles_only_when_the_source_can(source_levels):
    q = _Circuit(TRANSMON_GHZ[:source_levels], {"n_operator": TRANSMON_N})
    r = _resonator(levels=source_levels)
    space = _Space([q, r], [_Term(0.05, (0, "n_operator"), (1, "n_operator"))])
    inferred = pulse.QuantumSystem.from_spectrum(space, name="inferred", levels=2)
    if source_levels == 2:
        assert list(inferred.physical_qudits) == [0, 1]
        assert inferred.physical_qudits[0].readout is None
    else:
        assert list(inferred.physical_qudits) == [0]
        assert len(inferred.physical_qudits[0].energies_hz) == 2
        assert inferred.physical_qudits[0].readout is not None
    specified = pulse.QuantumSystem.from_spectrum(
        space, name="specified", levels=2, readouts={1: 0}
    )
    assert list(specified.physical_qudits) == [0]
    assert len(specified.physical_qudits[0].energies_hz) == 2
    assert specified.physical_qudits[0].readout is not None


def test_a_device_may_keep_its_modes_and_come_from_a_sweep():
    kept = pulse.QuantumSystem.from_spectrum(
        _chip(), name="chip", levels=4, resonators={2: "mode"}, t1_us=0.0, t2_star_us=0.0
    )
    assert sorted(kept.physical_qudits) == [0, 1, 2]
    assert kept.physical_qudits[0].readout is None and len(kept.couplings) == 2
    # A linear mode coupled to nothing is a qudit of its own.
    alone = _Space([_transmon(), _resonator()], [])
    qs = pulse.QuantumSystem.from_spectrum(alone, name="c", levels=3, t1_us=0.0, t2_star_us=0.0)
    assert sorted(qs.physical_qudits) == [0, 1] and qs.physical_qudits[0].readout is None
    analysis = types.SimpleNamespace(add_interaction=_chip)
    made = pulse.QuantumSystem.from_spectrum(
        analysis, name="chip", levels=4, t1_us=0.0, t2_star_us=0.0
    )
    assert sorted(made.physical_qudits) == [0, 1]
    sweep = types.SimpleNamespace(hilbertspace=_chip())
    again = pulse.QuantumSystem.from_spectrum(
        sweep, name="chip", levels=4, t1_us=0.0, t2_star_us=0.0
    )
    assert (
        again.fingerprint
        == pulse.QuantumSystem.from_spectrum(
            _chip(), name="chip", levels=4, t1_us=0.0, t2_star_us=0.0
        ).fingerprint
    )


@pytest.mark.parametrize(
    ("space", "words"),
    [
        (_Space([_transmon(), _transmon()], [_Term(0.01, (0, "n_operator"))]), "two subsystems"),
        (
            _Space(
                [_transmon(), _transmon()],
                [_Term(0.01, (0, "n_operator"), (1, "n_operator"), add_hc=True)],
            ),
            "add_hc",
        ),
        (
            _Space(
                [_transmon(), _resonator()],
                [_Term(0.01 + 0.02j, (0, "n_operator"), (1, "n_operator"))],
            ),
            "g_strength must give a finite real strength",
        ),
        (
            _Space(
                [_transmon(), _transmon()],
                [_Term(math.inf, (0, "n_operator"), (1, "n_operator"))],
            ),
            "g_strength must give a finite real strength",
        ),
        (_Space([_transmon(), _transmon(), _resonator()], []), "coupled to no qudit"),
    ],
)  # fmt: skip
def test_a_device_term_that_is_not_g_xa_xb_is_refused(space, words):
    with pytest.raises(pulse.InvalidValueError, match=words):
        pulse.QuantumSystem.from_spectrum(
            space, name="c", levels=3, resonators={2: "readout"}, t1_us=0.0, t2_star_us=0.0
        )


def _crossed_chip(g_cross=0.01):
    """Two transmons, each with its own resonator, and resonator 2 coupled
    to transmon 1 as well (weaker), as a layout's capacitance gives."""
    return _Space(
        [_transmon(), _Circuit(TRANSMON_B_GHZ, {"n_operator": TRANSMON_B_N}),
         _resonator(), _resonator(7.2)],
        [_Term(0.004, (0, "n_operator"), (1, "n_operator")),
         _Term(0.05, (0, "n_operator"), (2, "n_operator")),
         _Term(0.05, (1, "n_operator"), (3, "n_operator")),
         _Term(g_cross, (1, "n_operator"), (2, "n_operator"))],
    )  # fmt: skip


def test_a_resonator_coupled_to_many_reads_its_strongest_and_keeps_every_coupling():
    qs = pulse.QuantumSystem.from_spectrum(
        _crossed_chip(), name="c", levels=3, t1_us=0.0, t2_star_us=0.0
    )
    # Resonator 2 reads transmon 0 and stays a qudit with both its
    # couplings; resonator 3 couples to transmon 1 alone and is folded in.
    assert sorted(qs.physical_qudits) == [0, 1, 2]
    q0, q1, r2 = (qs.physical_qudits[i] for i in range(3))
    f0, f1, _ = _dispersive_by_hand(0.05e9, levels=3)
    center, chi = q0.readout.frequency_hz, q0.readout.dispersive_shift_hz
    assert center - chi == pytest.approx(f0, rel=0, abs=1e-3)
    assert center + chi == pytest.approx(f1, rel=0, abs=1e-3)
    assert q1.readout.frequency_hz == pytest.approx(7.2e9, abs=5e6)
    assert "through subsystem 2" in q0.metadata["from_spectrum"]["readout"]
    assert q0.energies_hz[1] == pytest.approx(TRANSMON_GHZ[1] * 1e9)  # not dressed: r2 is simulated
    assert r2.readout is None and len(qs.couplings) == 3
    assert {c.qudits for c in qs.couplings} == {(0, 1), (0, 2), (1, 2)}
    # By hand: resonator 2 reads transmon 1 instead; resonator 3, which then
    # finds transmon 1 taken, reads nothing and stays a mode.
    by_hand = pulse.QuantumSystem.from_spectrum(
        _crossed_chip(), name="c", levels=3, readouts={2: 1}, t1_us=0.0, t2_star_us=0.0
    )
    assert by_hand.physical_qudits[1].readout.frequency_hz == pytest.approx(7.5e9, abs=5e6)
    assert by_hand.physical_qudits[0].readout is None and len(by_hand.physical_qudits) == 4
    assert len(by_hand.couplings) == 4


def test_a_dedicated_readout_resonator_wins_its_qudit_over_a_bus():
    # The bus couples to qudit 0 more strongly than qudit 0's own resonator
    # does, and to qudit 1: the resonator coupled to qudit 0 alone reads it,
    # and the bus reads nothing, a qudit of its own.
    space = _Space(
        [_transmon(), _Circuit(TRANSMON_B_GHZ, {"n_operator": TRANSMON_B_N}), _resonator(),
         _resonator(6.8)],
        [_Term(0.03, (0, "n_operator"), (2, "n_operator")),
         _Term(0.08, (0, "n_operator"), (3, "n_operator")),
         _Term(0.05, (1, "n_operator"), (3, "n_operator"))],
    )  # fmt: skip
    qs = pulse.QuantumSystem.from_spectrum(space, name="c", levels=3, t1_us=0.0, t2_star_us=0.0)
    assert sorted(qs.physical_qudits) == [0, 1, 3]
    assert qs.physical_qudits[0].readout.frequency_hz == pytest.approx(7.5e9, abs=5e6)
    assert qs.physical_qudits[1].readout is None and qs.physical_qudits[3].readout is None
    assert len(qs.couplings) == 2


@pytest.mark.parametrize(
    ("kwargs", "words"),
    [
        (dict(readouts={2: 3}), "does not couple"),
        (dict(readouts={0: 1}), "no linear mode"),
        (dict(readouts={2: 1}, resonators={2: "mode"}), "one of the two"),
        (dict(readouts={2: 1}, resonators={3: "readout"}), "pair them by hand"),
    ],
)
def test_a_readout_pairing_that_cannot_be_is_refused(kwargs, words):
    with pytest.raises(pulse.InvalidValueError, match=words):
        pulse.QuantumSystem.from_spectrum(
            _crossed_chip(), name="c", levels=3, t1_us=0.0, t2_star_us=0.0, **kwargs
        )


class _Tunable:
    """A stand-in for an asymmetric-SQUID transmon that states its circuit
    (EJmax, EC, d, flux, ng): its levels, by the Cooper-pair box in the
    charge basis, numpy's."""

    EJmax, EC, d, ng = 30.0, 0.25, 0.3, 0.0

    def __init__(self, flux):
        self.flux = flux
        n = np.arange(-30, 31)
        ej = self.EJmax * math.sqrt(
            math.cos(math.pi * flux) ** 2 + (self.d * math.sin(math.pi * flux)) ** 2
        )
        h = np.diag(4 * self.EC * n**2.0) - 0.5 * ej * (np.eye(61, k=1) + np.eye(61, k=-1))
        self._w, self._v = np.linalg.eigh(h)
        self._n = np.diag(n.astype(float))

    def eigenvals(self, evals_count):
        return self._w[:evals_count]

    def matrixelement_table(self, operator, evals_count):
        v = self._v[:, :evals_count]
        return v.T @ self._n @ v


@pulse.kernel
def _flux_step(q, a: float):
    drive(get_coupling_line(q), square(400, a))  # noqa: F821


def test_a_circuit_that_states_its_squid_is_tuned_by_its_coupling_line():
    q = PhysicalQudit.from_spectrum(0, _Tunable(0.1), levels=4, t1_us=0.0, t2_star_us=0.0)
    assert q.tuning.asymmetry == 0.3 and q.tuning.idle_flux == pytest.approx(0.1)
    assert q.metadata["from_spectrum"]["tuning"] == "_Tunable: EJmax, EC, d, flux"
    assert q.tuning(0.0)[0] == pytest.approx(q.frequency_hz, abs=1.0)
    # Flux -0.9 is flux 0.1 again: the circuit is periodic and even.
    assert PhysicalQudit.from_spectrum(
        0, _Tunable(-0.9), levels=4, t1_us=0.0, t2_star_us=0.0
    ).tuning.idle_flux == pytest.approx(0.1)
    qs = pulse.quantum_system(name="one", qudits={0: q}, model=TransmonModel(levels={0: 4}))
    for a in (0.02, 0.05):
        moved = np.diff(_Tunable(0.1 + a).eigenvals(3)) - np.diff(_Tunable(0.1).eigenvals(3))
        for low, shift_ghz in enumerate(moved):
            v = np.zeros(4, complex)
            v[low] = v[low + 1] = 1 / math.sqrt(2)
            rho = pulse.simulate(_flux_step.lower(qs.qudits[0], a), initial_state=v).density_matrix
            still = pulse.simulate(_idle_one.lower(qs.qudits[0]), initial_state=v).density_matrix
            turned = np.angle(rho[low + 1, low] / still[low + 1, low])
            # 200 ns at the moved transition, against 200 ns at rest.
            expected = np.angle(np.exp(-2j * math.pi * shift_ghz * 200.0))
            assert turned == pytest.approx(expected, abs=2e-3)


@pulse.kernel
def _idle_one(q):
    wait(get_drive_line(q), 400)  # noqa: F821


@pulse.kernel
def _idle_three(q, p, r):
    d = get_drive_line(q)  # noqa: F821
    e = get_drive_line(p)  # noqa: F821
    f = get_drive_line(r)  # noqa: F821
    wait(d, 400)  # noqa: F821
    wait(e, 400)  # noqa: F821
    wait(f, 400)  # noqa: F821


def _coupled_chip(coupler_ghz=7.5, g=0.01):
    """Two transmons each joined to a transmon coupler (the first transmon's
    levels scaled to *coupler_ghz*) by g n n."""
    scale = coupler_ghz / TRANSMON_GHZ[1]
    coupler = _Circuit(tuple(e * scale for e in TRANSMON_GHZ), {"n_operator": TRANSMON_N})
    # The second transmon 150 MHz below the first.
    near = 5.9134693379907905 / TRANSMON_B_GHZ[1]
    b = _Circuit(tuple(e * near for e in TRANSMON_B_GHZ), {"n_operator": TRANSMON_B_N})
    return pulse.QuantumSystem.from_spectrum(
        _Space(
            [_transmon(), b, coupler],
            [_Term(g, (0, "n_operator"), (2, "n_operator")),
             _Term(g, (1, "n_operator"), (2, "n_operator"))],
        ),
        name="coupled", levels=4, t1_us=0.0, t2_star_us=0.0,
    )  # fmt: skip


def _turned(kernel, qs, qudits, dims, b=0):
    """The phase qudit 0's coherence turns by over *kernel* from
    (|0> + |1>)_0 |b>_1, the others in |0>."""
    v = np.zeros(int(np.prod(dims)), complex)
    v[dims[0] * b] = v[dims[0] * b + 1] = 1 / math.sqrt(2)
    r = pulse.simulate(kernel.lower(*(qs.qudits[q] for q in qudits)), initial_state=v)
    rho = r.density_matrix.reshape(*reversed(dims), *reversed(dims))
    # Qudit 0 is the last axis of each half; the others at b and 0.
    rest = (0,) * (len(dims) - 2) + ((b,) if len(dims) > 1 else ())
    return np.angle(rho[(*rest, 1, *rest, 0)]), r.times_ns[1] - r.times_ns[0]


def test_a_left_out_qudit_is_taken_in_at_second_order_as_its_full_simulation():
    qs = _coupled_chip()
    folded, t = _turned(_idle_one, qs, (0,), [4])
    full, _ = _turned(_idle, qs, (0, 2), [4, 4])
    # The shift of the full simulation is the two qudits' own, found by
    # diagonalising them.
    eq = np.asarray(TRANSMON_GHZ[:4]) * 1e9
    ec = eq * 7.5 / TRANSMON_GHZ[1]
    n = np.asarray(TRANSMON_N)[:4, :4]
    w, v = np.linalg.eigh(
        np.kron(np.diag(eq), np.eye(4)) + np.kron(np.eye(4), np.diag(ec)) + 0.01e9 * np.kron(n, n)
    )
    dressed = [w[np.argmax(np.abs(v[i * 4]))] for i in (0, 1)]
    shift_hz = -full / (2 * math.pi * t * 1e-9)
    assert shift_hz == pytest.approx(dressed[1] - dressed[0] - eq[1], rel=1e-3)
    assert abs(folded - full) < 1e-3 * abs(full)
    # The coupling through it: the ZZ of qudits 0 and 1.
    zz = []
    for kernel, qudits, dims in ((_idle, (0, 1), [4, 4]), (_idle_three, (0, 1, 2), [4, 4, 4])):
        zz.append(_turned(kernel, qs, qudits, dims, 1)[0] - _turned(kernel, qs, qudits, dims, 0)[0])
    # The ZZ comes at fourth order in g, of which second order gives all but
    # about 1%.
    assert zz[1] != 0.0 and abs(zz[0] - zz[1]) < 0.03 * abs(zz[1])


def test_a_left_out_qudit_too_close_for_second_order_is_refused():
    qs = _coupled_chip(coupler_ghz=6.15, g=0.03)
    with pytest.raises(UnsupportedError, match=r"taken in at second order; .* give qudit 2 a line"):
        pulse.simulate(_idle_one.lower(qs.qudits[0]))


def test_spectator_offsets_keep_the_ladder_anharmonicity():
    alpha = -201.125e6
    f_qudit, f_spectator, g = 5e9, 7e9, 2e6
    qudits = {
        0: PhysicalQudit(0, f_qudit, 0.0, 0.0, anharmonicity_hz=alpha),
        1: PhysicalQudit(1, f_spectator, 0.0, 0.0, anharmonicity_hz=-200e6),
    }
    system = pulse.quantum_system(
        name="ordinary ladder with spectator",
        qudits=qudits,
        model=TransmonModel(levels={0: 3, 1: 2}),
        couplings=[Coupling((0, 1), g, operator=lambda a, b: a @ b.conj().T)],
    )
    initial = np.array([0.0, 1.0, 1.0]) / math.sqrt(2)
    result = pulse.simulate(_idle_one.lower(system.qudits[0]), initial_state=initial)
    shift_one = g**2 / (f_qudit - f_spectator)
    shift_two = 2 * g**2 / (f_qudit + alpha - f_spectator)
    duration_s = (result.times_ns[-1] - result.times_ns[0]) * 1e-9
    expected = 0.5 * np.exp(-2j * math.pi * duration_s * (alpha + shift_two - shift_one))
    assert result.density_matrix[2, 1] == pytest.approx(expected, abs=1e-5)


def test_a_ladder_system_is_unchanged():
    q = PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)
    assert "energies_hz" not in repr(q) and "operator" not in repr(MicrowaveDrive())
    assert MicrowaveDrive()._values == (None,)


def test_explicit_spectrum_units_override_the_model_packages_units(monkeypatch):
    package = types.ModuleType("metal_spectrum_stand_in")
    package.get_units = lambda: "GHz"
    monkeypatch.setitem(sys.modules, package.__name__, package)
    model_class = type("Mode", (_Circuit,), {"__module__": f"{package.__name__}.modes"})
    first = type(
        "TunableMode",
        (_Tunable,),
        {"__module__": f"{package.__name__}.modes", "EJmax": 30000.0, "EC": 250.0},
    )(0.1)
    second = model_class((0.0, 5100.0, 10000.0), {"n_operator": TRANSMON_N})
    model = types.SimpleNamespace(
        add_interaction=lambda: _Space(
            [first, second], [_Term(4.0, (0, "n_operator"), (1, "n_operator"))]
        )
    )

    nominal = _Tunable(0.1).eigenvals(3)
    energy_hz = (nominal - nominal[0]) * 1e9
    qudit = PhysicalQudit.from_spectrum(0, first, levels=3, energy_unit="MHz")
    assert qudit.energies_hz == pytest.approx(energy_hz)
    assert qudit.metadata["from_spectrum"]["energy_unit"] == "MHz"

    chip = pulse.QuantumSystem.from_spectrum(model, name="chip", energy_unit="MHz")
    assert chip.physical_qudits[0].frequency_hz == pytest.approx(energy_hz[1])
    assert chip.physical_qudits[1].frequency_hz == 5.1e9
    assert chip.couplings[0].strength_hz == 4e6

    chip = pulse.QuantumSystem.from_spectrum(
        model, name="chip", energy_unit="MHz", coupling_unit="kHz"
    )
    assert chip.physical_qudits[1].frequency_hz == 5.1e9
    assert chip.couplings[0].strength_hz == 4e3
    tuning = chip.physical_qudits[0].tuning
    assert tuning.ej_max_hz == 30e9 and tuning.ec_hz == 250e6
    assert tuning(0.0)[0] == pytest.approx(energy_hz[1], abs=1.0)
    assert package.get_units() == "GHz"


def test_spectrum_unit_arguments_validate_names():
    with pytest.raises(pulse.InvalidValueError, match="energy_unit.*GHz.*THz"):
        PhysicalQudit.from_spectrum(0, _transmon(), levels=3, energy_unit="THz")
    with pytest.raises(pulse.InvalidValueError, match="coupling_unit.*GHz.*THz"):
        pulse.QuantumSystem.from_spectrum(_chip(), name="chip", coupling_unit="THz")


def test_importing_and_using_spectra_loads_no_circuit_package():
    code = (
        "import sys, numpy as np, cudaq_pulse as pulse\n"
        "from cudaq_pulse.quantum_systems import PhysicalQudit, Coupling\n"
        "class C:\n"
        "    def eigenvals(self, evals_count): return np.arange(evals_count) * 5.0\n"
        "    def matrixelement_table(self, op, evals_count):\n"
        "        x = np.diag(np.sqrt(np.arange(1.0, evals_count)), 1); return x + x.T\n"
        "q = PhysicalQudit.from_spectrum(0, C(), levels=3, t1_us=0.0, t2_star_us=0.0)\n"
        "pulse.quantum_system(name='s', qudits={0: q})\n"
        "print(sorted(m for m in ('scqubits', 'qutip', 'qiskit_metal', 'quantum_metal')"
        " if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
