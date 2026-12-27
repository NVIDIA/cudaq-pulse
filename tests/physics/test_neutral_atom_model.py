# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atoms of two levels with a van der Waals interaction: ``NeutralAtomModel``,
against an independent numpy propagation and closed forms.

With every atom's ground-Rydberg transition taken out and seen from the
drive's tone, offset by D, the Hamiltonian in rad/ns is

    H = sum_k (W / 2) X_k - D sum_k n_k + sum_(a<b) V_ab n_a n_b,
    V_ab = 2 pi C6 / r_ab^6,

for a square drive at amplitude 1 on one line that reaches every atom. The
reference below builds this H from the positions alone and propagates it by
an eigendecomposition; it shares no code with the simulator. Where V is far
above W, two atoms share one Rydberg excitation at the collective rate
sqrt(2) W (the blockade).
"""

from __future__ import annotations

import copy
import json
import math
import pickle
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import _CoarseStepWarning
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import Coupling, Drive, PhysicalQudit, ResidualZZ
from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel
from cudaq_pulse.quantum_systems.tuning import ExchangeControl

_RAD_PER_NS = 2.0 * math.pi * 1.0e-9  # per Hz
# 87Rb in its 70S level: C6 / h = 862.69 GHz um^6.
_C6 = 862.69e9
# W at amplitude 1: a 1 MHz Rabi rate.
_RABI_HZ = 1.0e6
_W = _RABI_HZ * _RAD_PER_NS


def _atoms(positions, *, c6=_C6, residual_zz=(), sited=True, w=_W):
    n = len(positions)
    return pulse.quantum_system(
        name=f"atoms-{n}",
        qudits={
            q: PhysicalQudit(
                q,
                None,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=Drive(amplitude_scale_rad_per_ns=w),
                site=q if sited else None,
            )
            for q in range(n)
        },
        sites=positions if sited else None,
        residual_zz=residual_zz,
        model=NeutralAtomModel(c6_hz_um6=c6),
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    clock_ghz=1.0,
                    drive_lines=[DriveLine(range(n), broadcast=True)] if n > 1 else [0],
                )
            ]
        ),
    )


@pulse.kernel
def _global(atoms, offset_hz: float, duration):
    line = get_drive_line(*atoms)
    shift_frequency(line.tone, offset_hz)
    drive(line, square(duration, 1.0))


def _simulated(system, duration_ns, offset_hz=0.0, **options):
    atoms = system.qudits[0 : len(system.physical_qudits)]
    result = pulse.simulate(_global, atoms, offset_hz, duration_ns * pulse.ns, **options)
    return result.density_matrix


def _reference(positions, duration_ns, offset_hz=0.0, c6=_C6, extra=(), phase=0.0, w=_W):
    """The density matrix from |0...0> under H, propagated exactly in numpy;
    qudit 0 the least significant digit. *extra* adds (a, b, rate_hz) ZZ terms;
    *phase* is the tone's phase phi, the drive (W / 2) (cos(phi) X - sin(phi) Y)."""
    n = len(positions)
    dim = 2**n
    h = np.zeros((dim, dim), dtype=complex)
    d = offset_hz * _RAD_PER_NS
    for index in range(dim):
        bits = [(index >> k) & 1 for k in range(n)]
        h[index, index] -= d * sum(bits)
        for a in range(n):
            for b in range(a + 1, n):
                r = math.dist(positions[a], positions[b])
                h[index, index] += 2 * math.pi * c6 / r**6 * 1e-9 * bits[a] * bits[b]
        for a, b, rate in extra:
            h[index, index] += rate * _RAD_PER_NS * bits[a] * bits[b]
        for k in range(n):
            # Raising atom k takes (W / 2) e^(-i phi), lowering it e^(+i phi).
            turn = -phase if bits[k] == 0 else phase
            h[index ^ (1 << k), index] += w / 2 * complex(math.cos(turn), math.sin(turn))
    energies, vectors = np.linalg.eigh(h)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0
    psi = vectors @ (np.exp(-1j * energies * duration_ns) * (vectors.conj().T @ psi0))
    return np.outer(psi, psi.conj())


def _by_excitations(rho, n):
    out = np.zeros(n + 1)
    for index, p in enumerate(np.real(np.diag(rho))):
        out[index.bit_count()] += p
    return out


# A collective pi pulse: sqrt(2) W t = pi.
_COLLECTIVE_PI_NS = round(math.pi / (math.sqrt(2) * _W))


def test_two_blockaded_atoms_share_one_excitation_at_the_collective_rate():
    # 5 um apart, V / 2 pi = C6 / 5^6 = 55.2 MHz, far above the 1 MHz drive:
    # |00> goes to (|01> + |10>) / sqrt(2) at sqrt(2) W, and |11> stays below
    # (W / V)^2 ~ 3e-4.
    positions = [(0.0, 0.0), (5.0, 0.0)]
    rho = _simulated(_atoms(positions), _COLLECTIVE_PI_NS)
    np.testing.assert_allclose(rho, _reference(positions, _COLLECTIVE_PI_NS), atol=1e-8)
    populations = _by_excitations(rho, 2)
    assert populations[1] == pytest.approx(1.0, abs=2e-3)
    assert populations[2] < 3e-4
    # The single-atom pi time is sqrt(2) longer: at the collective pi time,
    # one free atom reaches only sin^2(pi / (2 sqrt(2))) = 0.80.
    assert math.sin(_W * _COLLECTIVE_PI_NS / 2) ** 2 == pytest.approx(0.80, abs=0.01)


def test_the_blockaded_pair_oscillates_sqrt2_faster_than_one_atom():
    # The singly excited population follows sin^2(sqrt(2) W t / 2) to (W / V)^2.
    positions = [(0.0, 0.0), (5.0, 0.0)]
    system = _atoms(positions)
    for t in (100, 250, 600):
        one = _by_excitations(_simulated(system, t), 2)[1]
        assert one == pytest.approx(math.sin(math.sqrt(2) * _W * t / 2) ** 2, abs=2e-3)


def test_far_atoms_are_driven_alone():
    # 30 um apart, V / 2 pi = 1.2 kHz: each atom flips on its own, P(11) = sin^4(W t / 2).
    positions = [(0.0, 0.0), (30.0, 0.0)]
    t = 500  # a single-atom pi pulse
    rho = _simulated(_atoms(positions), t)
    np.testing.assert_allclose(rho, _reference(positions, t), atol=1e-8)
    assert _by_excitations(rho, 2)[2] == pytest.approx(math.sin(_W * t / 2) ** 4, abs=1e-5)


def test_three_atoms_in_a_line_against_the_reference():
    # Neighbours 6 um apart (V / 2 pi = 18.5 MHz), the ends 12 um (V / 64).
    positions = [(0.0, 0.0), (6.0, 0.0), (12.0, 0.0)]
    rho = _simulated(_atoms(positions), 400)
    np.testing.assert_allclose(rho, _reference(positions, 400), atol=1e-8)


def test_the_pair_terms_follow_the_positions_in_the_plane_and_in_space():
    positions = [(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (0.0, 0.0, 7.0)]
    rho = _simulated(_atoms(positions), 300)
    np.testing.assert_allclose(rho, _reference(positions, 300), atol=1e-8)


def test_a_tone_offset_by_the_interaction_drives_the_doubly_excited_pair():
    # Seen from a tone offset by D = V / 2, |00> -> |11> is a two-photon
    # resonance; the reference pins the populations at any offset (the
    # simulator's coherences turn with each atom's transition, the
    # reference's with the tone).
    positions = [(0.0, 0.0), (7.0, 0.0)]
    v_hz = _C6 / 7.0**6
    for offset in (-2e6, v_hz / 2, 3e6):
        rho = _simulated(_atoms(positions), 300, offset)
        reference = _reference(positions, 300, offset)
        np.testing.assert_allclose(np.diag(rho).real, np.diag(reference).real, atol=1e-8)


def test_the_systems_own_residual_zz_adds_to_the_pair_terms():
    positions = [(0.0, 0.0), (8.0, 0.0)]
    system = _atoms(positions, residual_zz=[ResidualZZ((0, 1), rate_hz=2e6)])
    rho = _simulated(system, 400)
    np.testing.assert_allclose(rho, _reference(positions, 400, extra=[(0, 1, 2e6)]), atol=1e-8)


@pulse.kernel
def _phased(atoms, phase: float, duration):
    line = get_drive_line(*atoms)
    shift_phase(line.tone, phase)
    drive(line, square(duration, 1.0))


def test_the_tones_phase_turns_the_drive_about_minus_phi():
    # shift_phase(tone, pi / 2) then 125 ns at 1 MHz (W t = pi / 4) turns
    # |0> about -Y: rho01 = -cos(pi / 8) sin(pi / 8) = -0.354.
    system = _atoms([(0.0, 0.0)], sited=False)
    rho = pulse.simulate(_phased, system.qudits[0:1], math.pi / 2, 125 * pulse.ns).density_matrix
    assert rho[0, 1].real == pytest.approx(-0.354, abs=1e-3)
    np.testing.assert_allclose(rho, _reference([(0.0, 0.0)], 125, phase=math.pi / 2), atol=1e-8)
    positions = [(0.0, 0.0), (6.0, 0.0)]
    pair = _atoms(positions)
    rho = pulse.simulate(_phased, pair.qudits[0:2], 0.7, 300 * pulse.ns).density_matrix
    np.testing.assert_allclose(rho, _reference(positions, 300, phase=0.7), atol=1e-8)


def test_a_systems_own_pair_term_at_levels_1_1_is_refused_by_name():
    system = _atoms(
        [(0.0, 0.0), (8.0, 0.0)], residual_zz=[ResidualZZ((1, 0), rate_hz=2e6, levels=(1, 1))]
    )
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"adds the \(1, 1\) term of qudits 1 and 0 itself.*residual_zz\[0\]",
    ):
        _simulated(system, 100)


def test_a_strong_pair_term_shortens_the_step():
    # 3 um apart, V / 2 pi = 1.18 GHz: the default 0.05 ns step holds 17 steps
    # per period of V; the model takes 20 or more.
    positions = [(0.0, 0.0), (3.0, 0.0)]
    rho = _simulated(_atoms(positions), 200)
    np.testing.assert_allclose(rho, _reference(positions, 200), atol=1e-7)


def _steps_taken(monkeypatch):
    """The step each simulation of the model runs at, as it hands it on."""
    import cudaq_pulse.runtime.simulate as simulate

    taken = []
    run = simulate._simulate_compiled

    def recorded(*args, **options):
        taken.append(options["dt_ns"])
        return run(*args, **options)

    monkeypatch.setattr(simulate, "_simulate_compiled", recorded)
    return taken


def test_the_default_step_is_shortened_silently(monkeypatch, recwarn):
    # 3 um apart, V / 2 pi = 1.18 GHz: 20 steps per period need 42 ps or less,
    # a whole fraction of the 1 ns cycle: 1/24 ns.
    taken = _steps_taken(monkeypatch)
    _simulated(_atoms([(0.0, 0.0), (3.0, 0.0)]), 100)
    assert taken == [pytest.approx(1 / 24)]
    assert not recwarn.list


def test_the_default_step_resolves_the_sum_of_all_pair_terms(monkeypatch):
    # Three atoms 3 um apart: two pair terms of 1.18 GHz and one of 18.5 MHz
    # add to 2.39 GHz, which needs 21 ps or less, 1/48 ns; the strongest pair
    # alone would give 1/24 ns.
    taken = _steps_taken(monkeypatch)
    positions = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0)]
    rho = _simulated(_atoms(positions), 200)
    assert taken == [pytest.approx(1 / 48)]
    np.testing.assert_allclose(rho, _reference(positions, 200), atol=1e-7)


def test_a_given_step_too_long_for_the_pair_terms_is_used_and_warns_once(monkeypatch):
    # Three atoms at 0, 3 and 10 um: the pair terms add to 1192 MHz, the
    # strongest, atoms 0 and 1, 1183 MHz.
    expected = json.loads(
        (Path(__file__).parents[1] / "parity/fixtures/neutral_atom_coarse_step.json").read_bytes()
    )
    step = expected["coarse_dt_ns"]
    taken = _steps_taken(monkeypatch)
    system = _atoms(expected["positions_um"])
    with pytest.warns(_CoarseStepWarning) as caught:
        _simulated(system, 100, dt_ns=step)
    assert taken == [step]
    assert len(caught) == 1
    assert str(caught[0].message) == expected["message"]


@pytest.mark.level2
def test_a_driven_3x3_register_matches_the_reference(monkeypatch):
    # Nine atoms 3 um apart at a 200 MHz Rabi rate, strong enough to excite
    # several atoms at once: the pair terms add to 15.6 GHz, so the default
    # step is 1/312 ns, and the state matches the numpy propagation within
    # 1e-8 (RK4's error at that step is about 1.3e-9). The square pulse's
    # fixed steps are taken in the Hamiltonian's eigenbasis
    # (simulate.py _Stepper._rk4_eigen): about a second, where stepping
    # 512 levels took 2 to 10 minutes on CI.
    taken = _steps_taken(monkeypatch)
    positions = [(3.0 * x, 3.0 * y) for y in range(3) for x in range(3)]
    w = 2 * math.pi * 200e6 * 1e-9
    rho = _simulated(_atoms(positions, w=w), 4)
    assert taken == [pytest.approx(1 / 312)]
    np.testing.assert_allclose(rho, _reference(positions, 4, w=w), atol=1e-8)


def test_a_given_step_equal_to_the_default_is_used_as_given_and_warns(monkeypatch):
    # 0.05 ns is the default step at a 1 GHz clock; given, it is not shortened.
    taken = _steps_taken(monkeypatch)
    with pytest.warns(_CoarseStepWarning, match="add to 1183 MHz"):
        _simulated(_atoms([(0.0, 0.0), (3.0, 0.0)]), 100, dt_ns=0.05)
    assert taken == [0.05]


def test_a_given_step_fine_enough_is_used_silently(monkeypatch, recwarn):
    taken = _steps_taken(monkeypatch)
    _simulated(_atoms([(0.0, 0.0), (3.0, 0.0)]), 100, dt_ns=0.04)
    assert taken == [0.04]
    assert not recwarn.list


def _tuned_pair(distance_um, couplings=()):
    """Two atoms *distance_um* apart, each on a line of its own at a stated
    6 GHz transition, so that a program on them can take an expectation."""
    return pulse.quantum_system(
        name="tuned-pair",
        qudits={
            q: PhysicalQudit(
                q,
                6.0e9,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=Drive(amplitude_scale_rad_per_ns=_W),
                site=q,
            )
            for q in range(2)
        },
        sites=[(0.0, 0.0), (distance_um, 0.0)],
        couplings=couplings,
        model=NeutralAtomModel(c6_hz_um6=_C6),
        clock_ghz=1.0,
    )


def _number(a):
    return a.conj().T @ a


@pulse.kernel
def _both(a, b, duration):
    drive(get_drive_line(a), square(duration, 1.0))
    drive(get_drive_line(b), square(duration, 1.0))


@pulse.kernel
def _both_then_n0(a, b, duration):
    drive(get_drive_line(a), square(duration, 1.0))
    drive(get_drive_line(b), square(duration, 1.0))
    return expectation(a, _number)


def test_an_expectation_is_taken_with_the_pair_terms():
    # A blockaded pair after the collective pi pulse: atom 0 is in its
    # Rydberg level half the time. Without the pair term it would be
    # sin^2(pi / (2 sqrt(2))) = 0.80.
    system = _tuned_pair(5.0)
    a, b = system.qudits[0], system.qudits[1]
    rho = pulse.simulate(_both, a, b, _COLLECTIVE_PI_NS * pulse.ns).density_matrix
    n0 = rho[1, 1].real + rho[3, 3].real
    assert n0 == pytest.approx(0.5, abs=2e-3)
    taken = pulse.simulate(_both_then_n0, a, b, _COLLECTIVE_PI_NS * pulse.ns).returned
    assert taken == pytest.approx(n0, abs=1e-9)


@pulse.kernel
def _both_and_the_coupling_line(a, b, duration):
    drive(get_drive_line(a), square(duration, 1.0))
    drive(get_drive_line(b), square(duration, 1.0))
    drive(get_coupling_line(a, b), square(duration, 0.1))


def test_a_program_with_a_coupling_line_is_simulated_with_the_pair_terms():
    # An exchange of 1 MHz at every amplitude: the pulse on the coupling
    # line leaves it as it is, so the state is the one without the pulse,
    # blockaded: the pair never reaches |11>.
    flat = ExchangeControl(unit="volt", amplitudes=(-0.2, 0.0, 0.2), exchange_hz=(1e6,) * 3)
    system = _tuned_pair(5.0, couplings=[Coupling((0, 1), strength_hz=1e6, control=flat)])
    a, b = system.qudits[0], system.qudits[1]
    duration = _COLLECTIVE_PI_NS * pulse.ns
    rho = pulse.simulate(_both_and_the_coupling_line, a, b, duration).density_matrix
    plain = pulse.simulate(_both, a, b, duration).density_matrix
    np.testing.assert_allclose(rho, plain, atol=1e-7)
    assert rho[3, 3].real < 3e-4


@pulse.kernel
def _shaped(atoms, duration):
    drive(get_drive_line(*atoms), gaussian(duration, 1.0, duration / 6))


def test_a_shaped_drive_on_atoms_2_um_apart_runs_at_the_shortened_step():
    # V / 2 pi = 13.5 GHz: at the default 0.05 ns step a shaped drive's
    # integration diverges; at the shortened step it matches a step of 2 ps.
    system = _atoms([(0.0, 0.0), (2.0, 0.0)])
    atoms = system.qudits[0:2]
    rho = pulse.simulate(_shaped, atoms, 200 * pulse.ns).density_matrix
    fine = pulse.simulate(_shaped, atoms, 200 * pulse.ns, dt_ns=0.002).density_matrix
    np.testing.assert_allclose(rho, fine, atol=1e-9)


def test_one_atom_needs_no_site():
    system = _atoms([(0.0, 0.0)], sited=False)
    rho = _simulated(system, 500)
    assert rho[1, 1].real == pytest.approx(1.0, abs=1e-9)


def test_atoms_without_sites_are_refused_by_name():
    system = _atoms([(0.0, 0.0), (5.0, 0.0)], sited=False)
    with pytest.raises(pulse.InvalidValueError, match="qudit 0 of 'atoms-2' has none"):
        _simulated(system, 100)


def test_more_levels_than_two_are_refused_by_name():
    system = _atoms([(0.0, 0.0), (5.0, 0.0)])
    with pytest.raises(pulse.InvalidValueError, match="two levels per atom"):
        _simulated(system, 100, levels=3)
    with pytest.raises(pulse.InvalidValueError, match="two levels per atom"):
        _simulated(system, 100, levels={0: 3})


def test_the_gpu_is_refused_by_name():
    system = _atoms([(0.0, 0.0), (5.0, 0.0)])
    with pytest.raises(pulse.UnsupportedError, match="on the CPU only"):
        _simulated(system, 100, backend="gpu")


def test_the_export_holds_no_pair_term_and_is_the_same_without_the_model():
    positions = [(0.0, 0.0), (5.0, 0.0)]
    system = _atoms(positions)
    plain = pulse.quantum_system(
        name="atoms-2",
        qudits=dict(system.physical_qudits),
        sites=positions,
        model=None,
        control_system=system.control_system,
    )
    exported = [
        pulse.compile(_global, quantum_system=qs)
        .lower(qs.qudits[0:2], 0.0, 100 * pulse.ns)
        .export_to_controller()
        for qs in (system, plain)
    ]
    assert exported[0] == exported[1]


@pytest.mark.parametrize("c6", [0.0, -1.0, math.inf, math.nan])
def test_c6_must_be_positive_and_finite(c6):
    with pytest.raises(pulse.InvalidValueError, match="positive finite"):
        NeutralAtomModel(c6_hz_um6=c6)


@pytest.mark.parametrize("c6", [True, "1e9", None])
def test_c6_must_be_a_number(c6):
    with pytest.raises(pulse.InvalidTypeError, match="c6_hz_um6 is a number"):
        NeutralAtomModel(c6_hz_um6=c6)


def test_the_model_is_a_read_only_value():
    model = NeutralAtomModel(c6_hz_um6=_C6)
    assert model == NeutralAtomModel(_C6) and hash(model) == hash(NeutralAtomModel(_C6))
    assert model != NeutralAtomModel(2 * _C6)
    assert pickle.loads(pickle.dumps(model)) == model == copy.deepcopy(model)
    assert repr(model) == "NeutralAtomModel(c6_hz_um6=862690000000.0)"
    assert model.levels_of(7) == 2
    with pytest.raises(AttributeError, match="read-only"):
        model._c6_hz_um6 = 1.0


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_a_distance_or_rabi_rate_must_be_positive_and_finite(value):
    model = NeutralAtomModel(c6_hz_um6=_C6)
    with pytest.raises(pulse.InvalidValueError, match="distance_um must be a positive finite"):
        model.interaction_hz(value)
    with pytest.raises(pulse.InvalidValueError, match="rabi_hz must be a positive finite"):
        model.blockade_radius_um(value)


def test_a_distance_or_rabi_rate_must_be_a_number():
    model = NeutralAtomModel(c6_hz_um6=_C6)
    with pytest.raises(pulse.InvalidTypeError, match="distance_um is a number in um"):
        model.interaction_hz("5")
    with pytest.raises(pulse.InvalidTypeError, match="rabi_hz is a number in Hz"):
        model.blockade_radius_um(True)


def test_the_interaction_and_the_blockade_radius():
    model = NeutralAtomModel(c6_hz_um6=_C6)
    assert model.interaction_hz(5.0) == pytest.approx(_C6 / 5.0**6)
    radius = model.blockade_radius_um(_RABI_HZ)
    assert model.interaction_hz(radius) == pytest.approx(_RABI_HZ)
