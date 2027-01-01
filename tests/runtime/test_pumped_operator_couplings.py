# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pump, ``drive(line, waveform, tone=line.tone)`` on the coupling line of
a coupling whose operator turns, simulated in the rotating-wave form, against
a reference.

The REFERENCE is a small numpy model written here, independent of the
simulator: in the qudits' rotating references a pulse of complex amplitude
``A`` at a tone of frequency ``|w| + d`` and phase ``theta(t)`` is the real
modulation ``2 Re(G e^{-i theta(t)})``, ``G = c(A) - c(0)`` the coupling's
control; on the operator's part ``O`` that turns at ``w < 0`` its kept half
is ``2 pi (conj(G) e^{i theta(t)} e^{i w t} O + h.c.)``, which turns at
``d``. With ``n`` the number operator ``O`` raises by one, that is ``V(t)
H_0 V(t)^dagger``, ``V(t) = e^{i 2 pi d t n}``, so the state after a
stretch of constant ``G`` is ``V(t_1) e^{-i (H_0 + 2 pi d n) (t_1 - t_0)}
V(t_0)^dagger`` of the state before it: exact exponentials, no stepping.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.quantum_systems.cat import CatModel
from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel, _TrajectoryResult

_DS, _DB = 6, 3
_FS, _FB = 5.0e9, 8.0e9
_RADIANS = 2.0 * math.pi * 1.0e-9


def two_photon(a, b):
    return a @ a @ b.conj().T


def two_photon_up(a, b):
    # The same process written the other way: its part turns at +2 GHz.
    return a.conj().T @ a.conj().T @ b


def pump(amplitude):
    return 2.0e6 * amplitude


def bent(amplitude):
    # A rate whose phase depends on the amplitude's modulus (complex Hz).
    return 2.0e6 * amplitude * np.exp(0.5j * np.abs(amplitude))


def _system(operator=two_photon, control=pump, fb=_FB):
    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, _FS, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )


@pulse.kernel
def pumped(s, b, phi: float, detuning: float, amplitude, length: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_phase(p.tone, phi)
    shift_frequency(p.tone, detuning)
    drive(p, square(length, amplitude), tone=p.tone)


@pulse.kernel
def shaped(s, b, amplitude: float, turned, length: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    envelope = wf_mul(gaussian(length, amplitude, length / 5), square(length, turned))
    drive(p, envelope, tone=p.tone)


@pulse.kernel
def rounds_of_pumps(s, b, step: float, detuning: float, rounds: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_frequency(p.tone, detuning)
    for _ in range(rounds):
        drive(p, square(40, 1.0), tone=p.tone)
        shift_phase(p.tone, step)


@pulse.kernel
def gauged(s, b, theta: float, undone: float):
    # A virtual Z on the storage before everything, then a displacement, the
    # pump and a displacement. *undone* takes the pump's following back by
    # hand.
    ds = get_drive_line(s)
    get_drive_line(b)
    shift_phase(ds.tone, theta)
    drive(ds, square(6, 1.0))
    p = get_coupling_line(s, b)
    shift_phase(p.tone, undone)
    drive(p, square(400, 1.0), tone=p.tone)
    drive(ds, square(6, 1.0j))


def _ladder(d):
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)


def _fock(s, b):
    psi = np.zeros(_DS * _DB, complex)
    psi[s + _DS * b] = 1.0
    return psi


def _reference(stretches, detuning_hz, psi0):
    """The rotating-wave state after *stretches*, each ``(c, ns)``: ``c``
    the kept coefficient (Hz, complex) of ``O = a^2 b^dagger`` at t = 0's
    turn, constant over the stretch. The joint index is s + ds * b."""
    a = np.kron(np.eye(_DB), _ladder(_DS))
    b = np.kron(_ladder(_DB), np.eye(_DS))
    o = a @ a @ b.conj().T
    n_b = np.diag(np.repeat(np.arange(_DB), _DS)).astype(complex)
    turn = _RADIANS * detuning_hz
    psi, t = psi0.astype(complex), 0.0
    for c, ns in stretches:
        h0 = _RADIANS * (c * o + np.conj(c) * o.conj().T)
        energies, vectors = np.linalg.eigh(h0 + turn * n_b)
        psi = np.exp(-1j * turn * t * np.diag(n_b)) * psi
        psi = (vectors * np.exp(-1j * energies * ns)) @ (vectors.conj().T @ psi)
        t += ns
        psi = np.exp(1j * turn * t * np.diag(n_b)) * psi
    return psi


def _simulated(kernel, qs, *args, psi0, **options):
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(kernel, quantum_system=qs, **options).lower(s, b, *args)
    rho = pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj())).density_matrix
    return np.asarray(rho), lowered


def _close(rho, psi, atol):
    return np.abs(rho - np.outer(psi, psi.conj())).max() < atol


@pytest.mark.parametrize("phi", [0.0, 0.3])
def test_a_resonant_pump_converts_as_the_rotating_wave_reference(phi):
    # The design's case: g2 = 2 MHz for 200 ns from |2, 0>: |0, 1> holds
    # 0.160879 in the rotating-wave form.
    rho, _ = _simulated(pumped, _system(), phi, 0.0, 1.0, 400, psi0=_fock(2, 0))
    psi = _reference([(2.0e6 * np.exp(1j * phi), 200.0)], 0.0, _fock(2, 0))
    assert rho[_DS, _DS].real == pytest.approx(0.160879, abs=1e-6)
    assert _close(rho, psi, 1e-8)


def test_a_part_turning_the_other_way_keeps_the_other_half():
    # (a^dagger)^2 b turns at +2 GHz: the kept half is G e^{-i theta} on it,
    # the conjugate of the same conversion.
    rho, _ = _simulated(pumped, _system(two_photon_up), 0.3, 0.0, 1.0, 400, psi0=_fock(0, 1))
    psi = _reference([(2.0e6 * np.exp(1j * 0.3), 200.0)], 0.0, _fock(0, 1))
    assert rho[2, 2].real == pytest.approx(0.160879, abs=1e-6)
    assert _close(rho, psi, 1e-8)


@pytest.mark.parametrize("detuning_hz", [1.0e6, -2.5e6])
def test_a_detuned_pump_turns_as_the_reference(detuning_hz):
    psi0 = (_fock(2, 0) + _fock(1, 0)) / math.sqrt(2.0)
    rho, _ = _simulated(pumped, _system(), 0.2, detuning_hz, 1.0, 400, psi0=psi0)
    psi = _reference([(2.0e6 * np.exp(0.2j), 200.0)], detuning_hz, psi0)
    assert _close(rho, psi, 1e-8)
    # The detuning shows: the resonant pump's state is far from it.
    resonant = _reference([(2.0e6 * np.exp(0.2j), 200.0)], 0.0, psi0)
    assert not _close(rho, resonant, 1e-3)


def test_a_pump_far_off_its_part_takes_steps_that_resolve_its_kept_half():
    # The pump's tone 1.5 GHz off the part's 2 GHz: its kept half turns at
    # 1.5 GHz, which a step of one 0.5 ns cycle sees at a fixed phase. The
    # coupling's static strength is not 0 (a negligible 1 mHz), so the static
    # term is counted, at 2 GHz; the kept half is shortened for where the
    # pump plays all the same.
    import warnings

    qs = pulse.quantum_system(
        name="pumped_pair_static",
        qudits={
            0: PhysicalQudit(0, _FS, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, _FB, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 1.0e-3, operator=two_photon, control=pump)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )
    psi0 = _fock(2, 0)
    lowered = pulse.compile(pumped, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.0, 1.5e9, 1.0, 80
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pulse.PulseWarning)
        rho = pulse.simulate(
            lowered, initial_state=np.outer(psi0, psi0.conj()), dt_ns=0.5
        ).density_matrix
    psi = _reference([(2.0e6, 40.0)], 1.5e9, psi0)
    assert _close(np.asarray(rho), psi, 1e-6)


def test_a_complex_amplitude_turns_against_the_tones_phase():
    # A drive line's convention: the envelope's phase enters with the
    # opposite sign of the tone's, so e^{0.3 i} is shift_phase(-0.3).
    amplitude = complex(np.exp(0.3j))
    rho, _ = _simulated(pumped, _system(), 0.0, 0.0, amplitude, 400, psi0=_fock(2, 0))
    psi = _reference([(2.0e6 * np.exp(-0.3j), 200.0)], 0.0, _fock(2, 0))
    assert _close(rho, psi, 1e-8)


def test_a_shaped_complex_amplitude_goes_through_a_complex_control():
    # A Gaussian of complex amplitude through a control whose phase depends
    # on the amplitude: the reference takes c at each cycle's middle.
    turned = complex(np.exp(0.7j))
    amplitude = 0.8 * turned
    rho, _ = _simulated(shaped, _system(control=bent), 0.8, turned, 400, psi0=_fock(2, 0))
    cycles = 400
    middle = (np.arange(cycles) + 0.5) - cycles / 2
    envelope = amplitude * np.exp(-0.5 * middle**2 / (cycles / 5) ** 2)
    changes = bent(envelope) - bent(0.0)
    psi = _reference([(np.conj(g), 0.5) for g in changes], 0.0, _fock(2, 0))
    assert rho[_DS, _DS].real > 1e-3
    assert _close(rho, psi, 1e-8)


@pytest.mark.parametrize("detuning_hz", [0.0, 1.5e6])
def test_a_kept_loop_of_pumps_is_the_reference_and_its_rounds_written_out(detuning_hz):
    qs, rounds, step = _system(), 10, 0.25
    psi0 = _fock(2, 0)
    kept, _ = _simulated(
        rounds_of_pumps, qs, step, detuning_hz, rounds, psi0=psi0, unroll_threshold=0
    )
    written, _ = _simulated(
        rounds_of_pumps, qs, step, detuning_hz, rounds, psi0=psi0, unroll_threshold=1000
    )
    stretches = [(2.0e6 * np.exp(1j * step * k), 20.0) for k in range(rounds)]
    psi = _reference(stretches, detuning_hz, psi0)
    assert _close(kept, psi, 1e-8)
    assert np.abs(kept - written).max() < 1e-10


def test_a_pump_on_the_exchanges_line_swaps_as_the_reference():
    # Qudits at 5.0 and 5.3 GHz: the line's tone is at 300 MHz. From |1, 0>
    # the kept half 2 pi (conj(G) e^{i theta} a^dagger b + h.c.) swaps the
    # excitation: |0, 1> = sin^2(2 pi g T), its amplitude -i e^{-i phi}.
    qs = pulse.quantum_system(
        name="pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
            1: PhysicalQudit(1, 5.3e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
        },
        couplings=[Coupling((0, 1), 0.0, control=pump)],
    )
    psi0 = np.zeros(9, complex)
    psi0[1] = 1.0
    rho, _ = _simulated(pumped, qs, 0.4, 0.0, 0.5, 400, psi0=psi0)
    angle = 2.0 * math.pi * 1.0e6 * 200.0e-9
    psi = np.zeros(9, complex)
    psi[1] = math.cos(angle)
    psi[3] = -1j * np.exp(-0.4j) * math.sin(angle)
    assert rho[3, 3].real == pytest.approx(math.sin(angle) ** 2, abs=1e-8)
    assert _close(rho, psi, 1e-8)


@pytest.mark.parametrize("detuning_hz", [0.0, 1.3e6])
def test_a_storage_below_half_the_buffer_turns_the_other_way(detuning_hz):
    # f_b = 12 GHz: a^2 b^dagger turns at w = +2 GHz, so the kept half is
    # G e^{-i theta} on it, which turns at -d: the reference's c = G e^{-i
    # phi} at detuning -d.
    psi0 = (_fock(2, 0) + _fock(1, 0)) / math.sqrt(2.0)
    qs = _system(fb=12.0e9)
    rho, _ = _simulated(pumped, qs, 0.3, detuning_hz, 1.0, 400, psi0=psi0)
    psi = _reference([(2.0e6 * np.exp(-0.3j), 200.0)], -detuning_hz, psi0)
    assert rho[_DS, _DS].real > 1e-2
    assert _close(rho, psi, 1e-8)
    # The other orientation's phase is not this one's.
    other = _reference([(2.0e6 * np.exp(0.3j), 200.0)], detuning_hz, psi0)
    assert not _close(rho, other, 1e-3)


@pytest.mark.parametrize("fb", [_FB, 12.0e9])
def test_a_virtual_z_on_the_storage_is_followed_in_either_orientation(fb):
    # Every pulse after the storage's Z is the plain program's in the
    # storage's turned reference when the pump follows it: the state is the
    # plain one turned by e^{-i x n_s}. The pump follows with 2 x where the
    # operator turns at w < 0 (f_b = 8 GHz) and -2 x at w > 0 (12 GHz);
    # taking that back by hand, or the other sign, is a different state.
    qs, x = _system(fb=fb), 0.7
    scale = 2.0 if fb == _FB else -2.0
    psi0 = _fock(0, 0)
    plain, _ = _simulated(gauged, qs, 0.0, 0.0, psi0=psi0)
    turned, _ = _simulated(gauged, qs, x, 0.0, psi0=psi0)
    n_s = np.tile(np.arange(_DS), _DB)
    turn = np.exp(-1j * x * n_s)
    expected = turn[:, None] * plain * turn.conj()[None, :]
    assert abs(plain[_DS, _DS]) > 1e-4
    assert np.abs(turned - expected).max() < 1e-9
    for undone in (-scale * x, -2.0 * scale * x):
        wrong, _ = _simulated(gauged, qs, x, undone, psi0=psi0)
        assert np.abs(wrong - expected).max() > 1e-3


def _traced_system(dense_up_to, t1_us=0.0, operator=two_photon, control=pump, fb=_FB):
    """The pumped pair on the model that simulates a register larger than
    *dense_up_to* by trajectories; the buffer decays with T1 *t1_us*."""
    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, _FS, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, t1_us, 2.0 * t1_us, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=_TrajectoryOscillatorModel(levels={0: _DS, 1: _DB}, dense_up_to=dense_up_to),
    )


@pytest.mark.parametrize("detuning_hz", [0.0, 1.0e6])
def test_trajectories_of_a_closed_pump_are_the_reference(detuning_hz):
    # Without decay every trajectory is the reference's state.
    qs = _traced_system(0)
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(pumped, quantum_system=qs).lower(s, b, 0.2, detuning_hz, 1.0, 400)
    psi0 = (_fock(2, 0) + _fock(1, 0)) / math.sqrt(2.0)
    traced = pulse.simulate(lowered, initial_state=psi0, shots_count=4, seed=1)
    assert type(traced) is _TrajectoryResult
    psi = _reference([(2.0e6 * np.exp(0.2j), 200.0)], detuning_hz, psi0)
    assert _close(np.asarray(traced.density_matrix), psi, 1e-8)


_MIXED = (_fock(2, 0) + _fock(1, 0)) / math.sqrt(2.0)

# The density-matrix cases above, each as (kernel, system, arguments, start,
# compile options): a trajectory of each without decay is the state the
# density matrix holds.
_CASES = {
    "resonant": (pumped, {}, (0.3, 0.0, 1.0, 400), _fock(2, 0), {}),
    "operator turning the other way": (
        pumped,
        {"operator": two_photon_up},
        (0.3, 0.0, 1.0, 400),
        _fock(0, 1),
        {},
    ),
    "detuned": (pumped, {}, (0.2, -2.5e6, 1.0, 400), _MIXED, {}),
    "complex amplitude": (pumped, {}, (0.0, 0.0, complex(np.exp(0.3j)), 400), _fock(2, 0), {}),
    "shaped through a complex control": (
        shaped,
        {"control": bent},
        (0.8, complex(np.exp(0.7j)), 400),
        _fock(2, 0),
        {},
    ),
    "kept loop": (rounds_of_pumps, {}, (0.25, 1.5e6, 10), _fock(2, 0), {"unroll_threshold": 0}),
    "storage below half the buffer": (
        pumped,
        {"fb": 12.0e9},
        (0.3, 1.3e6, 1.0, 400),
        _MIXED,
        {},
    ),
    "storage below half the buffer, resonant": (
        pumped,
        {"fb": 12.0e9},
        (0.3, 0.0, 1.0, 400),
        _MIXED,
        {},
    ),
    "virtual Z followed, w < 0": (gauged, {}, (0.7, 0.0), _fock(0, 0), {}),
    "virtual Z followed, w > 0": (gauged, {"fb": 12.0e9}, (0.7, 0.0), _fock(0, 0), {}),
}


def _both(name, t1_us, shots, seed, **simulated):
    """Case *name* simulated as a density matrix on the dense model and by
    *shots* trajectories, the buffer's T1 *t1_us*; *simulated* goes to
    both simulations."""
    kernel, system, arguments, psi0, options = _CASES[name]
    results = []
    for dense_up_to, count in ((10**6, None), (0, shots)):
        qs = _traced_system(dense_up_to, t1_us=t1_us, **system)
        s, b = qs.qudits[0], qs.qudits[1]
        lowered = pulse.compile(kernel, quantum_system=qs, **options).lower(s, b, *arguments)
        results.append(
            pulse.simulate(lowered, initial_state=psi0, shots_count=count, seed=seed, **simulated)
        )
    dense, traced = results
    assert type(dense) is pulse.SimulationResult and type(traced) is _TrajectoryResult
    return dense, traced


@pytest.mark.parametrize("name", list(_CASES))
def test_trajectories_of_each_closed_case_are_the_density_matrix(name):
    # The two steppers differ by 1.6e-7 on the virtual Z's strong 6 ns
    # displacements at the default step and agree as the step shrinks
    # (4e-9 at 0.01 ns): those cases take the shorter step.
    simulated = {"dt_ns": 0.01} if _CASES[name][0] is gauged else {}
    dense, traced = _both(name, 0.0, 2, 1, **simulated)
    rho = np.asarray(dense.density_matrix)
    assert np.abs(np.asarray(traced.density_matrix) - rho).max() < 1e-8


def test_trajectories_follow_a_virtual_z_in_either_orientation():
    # The trajectory path follows the storage's Z as the density matrix
    # does: the state is the plain one turned by e^{-i x n_s}.
    x = 0.7
    n_s = np.tile(np.arange(_DS), _DB)
    turn = np.exp(-1j * x * n_s)
    for fb in (_FB, 12.0e9):
        states = []
        for theta in (0.0, x):
            qs = _traced_system(0, fb=fb)
            s, b = qs.qudits[0], qs.qudits[1]
            lowered = pulse.compile(gauged, quantum_system=qs).lower(s, b, theta, 0.0)
            traced = pulse.simulate(lowered, initial_state=_fock(0, 0), shots_count=2, seed=1)
            states.append(np.asarray(traced.density_matrix))
        plain, turned = states
        assert abs(plain[_DS, _DS]) > 1e-4
        expected = turn[:, None] * plain * turn.conj()[None, :]
        assert np.abs(turned - expected).max() < 1e-9


@pytest.mark.parametrize(
    "name",
    [
        "resonant",
        "storage below half the buffer, resonant",
        pytest.param("storage below half the buffer", marks=pytest.mark.level2),
        "virtual Z followed, w < 0",
        "virtual Z followed, w > 0",
    ],
)
def test_trajectories_of_a_pump_on_a_lossy_buffer_agree_with_the_density_matrix(name):
    # The buffer decays (T1 = 0.1 us): each level population of both qudits
    # is within its stated error of the density matrix's.
    dense, traced = _both(name, 0.1, 2000, 3)
    assert max(dense.level_populations(1)[1:]) > 1e-2
    for q in dense.qudits:
        means, errors, _ = traced._level_populations_with_errors(q)
        for p, m, e in zip(dense.level_populations(q), means, errors, strict=True):
            # A level no trajectory reaches holds rounding alone.
            assert abs(m - p) <= e + 1e-12, (q, p, m, e)


# ``expectation()`` in a program that holds a coupling line.


def _photons(a):
    return a.conj().T @ a


@pulse.kernel
def watched(s, b, amplitude: float):
    # The syncs hold each statement between the pumps, under every policy.
    ds, db, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)
    sync(ds, db, p)
    before = expectation(s, _photons)
    sync(ds, db, p)
    drive(p, square(200, amplitude), tone=p.tone)
    sync(ds, db, p)
    halfway = expectation(s, _photons)
    converting = expectation((s, b), two_photon)
    sync(ds, db, p)
    drive(p, square(200, amplitude), tone=p.tone)
    sync(ds, db, p)
    return before, halfway, converting, expectation(b, _photons)


@pulse.kernel
def unwatched(s, b, amplitude: float):
    ds, db, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)
    sync(ds, db, p)
    drive(p, square(400, amplitude), tone=p.tone)


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("dense_up_to, shots", [(10**6, None), (0, 4)])
def test_expectations_of_a_closed_pump_are_the_reference(dense_up_to, shots, policy):
    qs = _traced_system(dense_up_to)
    s, b = qs.qudits[0], qs.qudits[1]
    compiled = pulse.compile(watched, quantum_system=qs, schedule=policy)
    # The amplitude is a value given to the call, and the pump's own.
    lowered = compiled.lower(s, b, 0.4)
    result = pulse.simulate(lowered, initial_state=_MIXED, shots_count=shots, seed=1)
    assert (type(result) is _TrajectoryResult) is (dense_up_to == 0)

    n_s = np.tile(np.arange(_DS), _DB)
    n_b = np.repeat(np.arange(_DB), _DS)
    a, lowers_b = np.kron(np.eye(_DB), _ladder(_DS)), np.kron(_ladder(_DB), np.eye(_DS))
    halfway = _reference([(0.8e6, 100.0)], 0.0, _MIXED)
    end = _reference([(0.8e6, 200.0)], 0.0, _MIXED)
    expected = (
        n_s @ np.abs(_MIXED) ** 2,
        n_s @ np.abs(halfway) ** 2,
        halfway.conj() @ two_photon(a, lowers_b) @ halfway,
        n_b @ np.abs(end) ** 2,
    )
    assert expected[0] - expected[1] > 0.1 and abs(expected[2]) > 0.1 and expected[3] > 0.1
    assert np.abs(np.array(result.returned) - np.array(expected)).max() < 1e-8


def test_expectations_of_a_lossy_pump_are_those_of_the_state():
    # The buffer decays: the density matrix gives the value its populations
    # give, and the trajectories give it within their stated error.
    qs = _traced_system(10**6, t1_us=0.1)
    s, b = qs.qudits[0], qs.qudits[1]
    end = pulse.simulate(unwatched, s, b, 1.0, initial_state=_fock(2, 0))
    dense = pulse.simulate(watched, s, b, 1.0, initial_state=_fock(2, 0))
    populations = end.level_populations(b)
    assert dense.returned[3] == pytest.approx(populations @ np.arange(_DB), abs=1e-8)
    assert np.abs(np.asarray(dense.density_matrix) - np.asarray(end.density_matrix)).max() < 1e-8

    qs = _traced_system(0, t1_us=0.1)
    s, b = qs.qudits[0], qs.qudits[1]
    traced = pulse.simulate(watched, s, b, 1.0, initial_state=_fock(2, 0), shots_count=2000, seed=3)
    for exact, mean, error in zip(dense.returned, traced.returned, traced.errors, strict=True):
        # The error of a complex mean bounds each of its parts.
        off, bound = complex(mean - exact), complex(error)
        assert abs(off.real) <= bound.real + 1e-8
        assert abs(off.imag) <= bound.imag + 1e-8


def test_a_measurement_after_a_pump_splits_its_expectation_by_branch():
    @pulse.kernel
    def read(s, b):
        ds, rb, p = get_drive_line(s), get_readout_line(b), get_coupling_line(s, b)
        sync(ds, rb, p)
        drive(p, square(200, 1.0), tone=p.tone)
        sync(ds, rb, p)
        level = readout(rb, square(20, 0.1))
        sync(ds, rb, p)
        return level, expectation(s, _photons)

    qs = _system()
    result = pulse.simulate(read, qs.qudits[0], qs.qudits[1], initial_state=_fock(2, 0))
    # Two storage photons made each photon the buffer is read to hold.
    values = {branch.levels[0]: branch.values[0] for branch in result.branches}
    assert values == pytest.approx({0: 2.0, 1: 0.0}, abs=1e-8)


def test_an_expectation_beside_a_coupling_line_refuses_an_eliminated_buffer_by_name():
    qs = pulse.quantum_system("cat_chain:2")
    left_out = qs.replace(model=CatModel(cats={0: 1, 2: 3}, photons=4.0, buffer="eliminated"))
    with pytest.raises(pulse.UnsupportedError, match='with CatModel\\(buffer="eliminated"\\) yet'):
        pulse.simulate(watched, left_out.qudit("C0"), left_out.qudit("B0"), 1.0)


@pytest.mark.gpu
def test_a_stated_coupling_operator_on_the_gpu_matches_the_cpu():
    from cudaq_pulse.ops import drive, get_drive_line, square, sync

    system = pulse.quantum_system("cat_chain:2")

    @pulse.kernel
    def buffer_driven(s, b):
        d = get_drive_line(b)
        sync(get_drive_line(s), d)
        drive(d, square(200, 0.5))

    qudits = system.qudit("C0"), system.qudit("B0")
    cpu = pulse.simulate(buffer_driven, *qudits)
    gpu = pulse.simulate(buffer_driven, *qudits, backend="gpu")
    assert gpu.dims == cpu.dims
    np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-6)


@pytest.mark.gpu
def test_a_pump_on_a_coupling_line_on_the_gpu_matches_the_cpu():
    from cudaq_pulse.ops import drive, get_coupling_line, get_drive_line, square, sync

    system = pulse.quantum_system("cat_chain:2")

    def program(pump):
        @pulse.kernel
        def filled_then_pumped(s, b):
            p, d = get_coupling_line(s, b), get_drive_line(b)
            sync(get_drive_line(s), d, p)
            # The exchange does nothing to vacuum: fill the buffer first.
            drive(d, square(200, 0.5))
            sync(d, p)
            if pump:
                drive(p, square(200, 1.0), tone=p.tone)

        return filled_then_pumped

    qudits = system.qudit("C0"), system.qudit("B0")
    cpu = pulse.simulate(program(True), *qudits)
    without = pulse.simulate(program(False), *qudits)
    gpu = pulse.simulate(program(True), *qudits, backend="gpu")
    assert np.abs(cpu.density_matrix - without.density_matrix).max() > 0.1
    np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-5)


@pytest.mark.gpu
def test_a_float_argument_sets_the_pumps_amplitude_on_the_gpu():
    from cudaq_pulse.ops import drive, get_coupling_line, get_drive_line, square, sync

    system = pulse.quantum_system("cat_chain:2")

    @pulse.kernel
    def pumped_at(s, b, amplitude: float):
        p, d = get_coupling_line(s, b), get_drive_line(b)
        sync(get_drive_line(s), d, p)
        drive(d, square(200, 0.5))
        sync(d, p)
        drive(p, square(200, amplitude), tone=p.tone)

    qudits = system.qudit("C0"), system.qudit("B0")
    states = []
    # One program at two values: the second must not reuse the first's samples.
    for amplitude in (0.3, 0.9):
        cpu = pulse.simulate(pumped_at, *qudits, amplitude)
        gpu = pulse.simulate(pumped_at, *qudits, amplitude, backend="gpu")
        np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-5)
        states.append(cpu.density_matrix)
    assert np.abs(states[0] - states[1]).max() > 0.01
