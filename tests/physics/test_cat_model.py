# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cat held by the two-photon exchange under ``CatModel``.

- The pump and the buffer drive take the storage from vacuum to
  ``|alpha|^2 = eps_d / g2`` photons, and keep its parity but for
  single-photon loss.
- ``result.code_state`` gives the cat in ``|+alpha>``, ``|-alpha>``.
- ``buffer="eliminated"`` is the numpy Lindblad equation of the storage
  alone with the jump operator ``sqrt(kappa_2) (a^2 - alpha^2)``, and agrees
  with the buffer modeled where the buffer is fast.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems.cat import CatModel

_G2_HZ, _DRIVE_HZ = 1.0e6, 10.0e6  # cat_chain's: g2 at pump 1, eps at amplitude 1


@pulse.kernel
def _hold(storage, buffer, pump: float, buffer_drive: float, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    drive(pump_line, square(duration, pump), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(duration, buffer_drive))  # noqa: F821


def _cat(
    photons=2.0,
    buffer="modeled",
    buffer_t1_us=0.016,
    levels=(16, 4),
    buffer_t2_us=None,
    strength_hz=0.0,
):
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import Table

    one = pulse.quantum_system("cat_chain:1")
    qudits = dict(one.physical_qudits)
    t2 = 2 * buffer_t1_us if buffer_t2_us is None else buffer_t2_us
    qudits[1] = qudits[1].replace(t1_us=buffer_t1_us, t2_star_us=t2)
    pump = Table((-1.0, 0.0, 1.0), (strength_hz - _G2_HZ, strength_hz, strength_hz + _G2_HZ))
    return one.replace(
        qudits=qudits,
        couplings=[Coupling((0, 1), strength_hz, control=pump)],
        model=CatModel(
            cats={0: 1}, photons=photons, levels={0: levels[0], 1: levels[1]}, buffer=buffer
        ),
    )


def _storage(result):
    from cudaq_pulse.runtime._expectations import _reduced

    rho = _reduced(np.asarray(result.density_matrix), result.dims, (result.qudits.index(0),))
    n = rho.shape[0]
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    photons = float(np.real(np.trace(rho @ a.conj().T @ a)))
    parity = float(np.real(np.trace(rho @ np.diag((-1.0) ** np.arange(n)))))
    return rho, photons, parity


def _held(qs, photons, duration_ns):
    return pulse.simulate(
        _hold,
        qs.qudit("C0"),
        qs.qudit("B0"),
        1.0,
        -photons * _G2_HZ / _DRIVE_HZ,
        duration_ns * pulse.ns,
    )


@pytest.mark.level2
def test_the_hold_brings_the_storage_to_eps_d_over_g2_and_keeps_its_parity():
    qs = _cat(photons=2.0)
    result = _held(qs, 2.0, 1000)
    _, photons, parity = _storage(result)
    # kappa_b / g2 = 10: the buffer's own photons hold back a few per cent,
    # and 1 us is a few times the time the cat takes to grow.
    assert photons == pytest.approx(2.0, abs=0.12)
    # Single-photon loss alone flips the parity: at most 2 kappa_1 |alpha|^2 t.
    kappa_1 = 1.0 / (qs.physical_qudits[0].t1_us * 1e3)  # per ns
    assert 1.0 >= parity >= math.exp(-2 * kappa_1 * 2.0 * 1000) - 0.01
    state = result.code_state(qs.qudit("C0"))
    assert state.leakage < 0.01
    # The even cat: an equal superposition, its coherence the parity's half.
    assert state.density_matrix[0, 0].real == pytest.approx(0.5, abs=0.01)
    assert state.density_matrix[0, 1].real == pytest.approx(parity / 2, abs=0.02)


@pytest.mark.level2
def test_the_pump_alone_or_the_buffer_drive_alone_leaves_the_storage_empty():
    qs = _cat()
    c0, b0 = qs.qudit("C0"), qs.qudit("B0")
    for pump, buffer_drive in ((1.0, 0.0), (0.0, -0.2)):
        result = pulse.simulate(_hold, c0, b0, pump, buffer_drive, 200 * pulse.ns)
        assert _storage(result)[1] < 1e-9


def _lindblad_reference(qs, photons, duration_ns, steps):
    """The storage alone, in numpy: L_2 = sqrt(kappa_2) (a^2 - alpha^2),
    its single-photon loss and its Kerr, from vacuum, by RK4."""
    storage, buffer = qs.physical_qudits[0], qs.physical_qudits[1]
    n = qs.model.levels_of(0)
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    kappa_b = 1.0 / (buffer.t1_us * 1e3)  # rad/ns
    g2 = 2 * math.pi * _G2_HZ * 1e-9
    kappa_2 = 4 * g2**2 / kappa_b
    kappa_1 = 1.0 / (storage.t1_us * 1e3)
    kerr = 2 * math.pi * storage.anharmonicity_hz * 1e-9
    number = np.arange(n)
    h = np.diag(kerr / 2 * number * (number - 1)).astype(complex)
    # T2* holds single-photon loss and pure dephasing, which turns the
    # coherence of levels m and k at gamma_phi (m - k)^2.
    gamma_phi = 1.0 / (storage.t2_star_us * 1e3) - kappa_1 / 2
    jumps = [
        math.sqrt(kappa_2) * (a @ a - photons * np.eye(n)),
        math.sqrt(kappa_1) * a,
        math.sqrt(2 * gamma_phi) * np.diag(number).astype(complex),
    ]
    rho = np.zeros((n, n), complex)
    rho[0, 0] = 1.0

    def lindblad(r):
        out = -1j * (h @ r - r @ h)
        for c in jumps:
            cd = c.conj().T
            out += c @ r @ cd - 0.5 * (cd @ c @ r + r @ cd @ c)
        return out

    dt = duration_ns / steps
    for _ in range(steps):
        k1 = lindblad(rho)
        k2 = lindblad(rho + 0.5 * dt * k1)
        k3 = lindblad(rho + 0.5 * dt * k2)
        k4 = lindblad(rho + dt * k3)
        rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


@pytest.mark.level1
def test_the_buffer_left_out_is_the_two_photon_loss_of_the_storage_alone():
    qs = _cat(photons=2.0, buffer="eliminated")
    result = _held(qs, 2.0, 600)
    assert result.qudits == (0,) and result.dims == (16,)
    rho = np.asarray(result.density_matrix)
    reference = _lindblad_reference(qs, 2.0, 600, 6000)
    assert np.allclose(rho, reference, atol=1e-6)


@pytest.mark.level2
def test_the_buffer_left_out_agrees_with_the_buffer_modeled_where_it_is_fast():
    # kappa_b / g2 = 10: what the elimination leaves out is of order
    # (g2 |alpha| / kappa_b)^2, a few in a hundred.
    full = _cat(photons=2.0)
    reduced = _cat(photons=2.0, buffer="eliminated")
    modeled = _held(full, 2.0, 600)
    eliminated = _held(reduced, 2.0, 600)
    rho_m, photons_m, parity_m = _storage(modeled)
    rho_e, photons_e, parity_e = _storage(eliminated)
    assert photons_e == pytest.approx(photons_m, abs=0.05)
    assert parity_e == pytest.approx(parity_m, abs=0.005)
    assert np.abs(rho_e - rho_m).max() < 0.02
    cs_m = modeled.code_state(full.qudit("C0"))
    cs_e = eliminated.code_state(reduced.qudit("C0"))
    assert np.abs(cs_e.density_matrix - cs_m.density_matrix).max() < 0.01
    assert cs_e.leakage == pytest.approx(cs_m.leakage, abs=0.005)


def test_the_buffer_left_out_refuses_what_it_does_not_simulate():
    qs = _cat(buffer="eliminated")
    c0, b0 = qs.qudit("C0"), qs.qudit("B0")
    with pytest.raises(pulse.UnsupportedError, match="shots"):
        pulse.simulate(_hold, c0, b0, 1.0, -0.2, 100 * pulse.ns, shots_count=10)


@pulse.kernel
def _shifted_hold(storage, buffer, pump: float, buffer_drive: float, offset: float, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    shift_frequency(buffer_line.tone, offset)  # noqa: F821
    drive(pump_line, square(duration, pump), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(duration, buffer_drive))  # noqa: F821


@pulse.kernel
def _wait(storage, buffer, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    sync(storage_line, buffer_line)  # noqa: F821
    wait(storage_line, duration)  # noqa: F821
    wait(buffer_line, duration)  # noqa: F821


def _agree(modeled, eliminated, photons=0.05, parity=0.005):
    _, n_m, p_m = _storage(modeled)
    _, n_e, p_e = _storage(eliminated)
    assert n_e == pytest.approx(n_m, abs=photons)
    assert p_e == pytest.approx(p_m, abs=parity)


@pytest.mark.level2
@pytest.mark.parametrize("t2_over_t1", [1.0, 2.0])
def test_the_buffer_left_out_agrees_whatever_the_buffer_s_dephasing(t2_over_t1):
    # The jump is sqrt(2 / Gamma) F, Gamma the buffer's coherence decay:
    # with T2 = T1 the buffer's pure dephasing halves the pair loss
    # sqrt(kappa_b) F / Gamma would give.
    t2 = t2_over_t1 * 0.016
    modeled = _held(_cat(buffer_t2_us=t2), 2.0, 600)
    eliminated = _held(_cat(buffer="eliminated", buffer_t2_us=t2), 2.0, 600)
    _agree(modeled, eliminated)


@pytest.mark.level2
def test_a_static_exchange_turning_far_from_the_buffer_drops_out():
    # Strength 1 MHz, turning at 2 f_s - f_b = 1 GHz: a cat of 2 photons
    # waits 300 ns and keeps them, as with the buffer modeled.
    alpha = math.sqrt(2.0)
    k = np.arange(16)
    v = np.exp(
        -(alpha**2) / 2 + k * math.log(alpha) - np.array([math.lgamma(x + 1) for x in k]) / 2
    )
    v = v / np.linalg.norm(v)
    full = _cat(strength_hz=1.0e6)
    reduced = _cat(buffer="eliminated", strength_hz=1.0e6)
    with_buffer = np.kron(np.eye(4)[0], v)
    modeled = pulse.simulate(
        _wait, full.qudit("C0"), full.qudit("B0"), 300 * pulse.ns, initial_state=with_buffer
    )
    eliminated = pulse.simulate(
        _wait, reduced.qudit("C0"), reduced.qudit("B0"), 300 * pulse.ns, initial_state=v
    )
    _agree(modeled, eliminated, photons=0.001, parity=1e-4)
    assert _storage(eliminated)[1] == pytest.approx(1.994, abs=0.001)


def test_a_pump_too_strong_for_the_buffer_is_refused_with_the_buffer_left_out():
    # kappa_b / g2 = 1: 4 g2^2 / kappa_b^2 = 4.
    qs = _cat(buffer="eliminated", buffer_t1_us=0.16)
    with pytest.raises(
        pulse.UnsupportedError, match='4 g2\\^2 / kappa_b\\^2 = 4.0.*buffer="modeled"'
    ):
        _held(qs, 2.0, 100)


@pytest.mark.level2
@pytest.mark.parametrize("offset_hz", [5.0e6, 20.0e6])
def test_a_buffer_tone_moved_in_frequency_is_followed_by_the_pump(offset_hz):
    # The pump's tone follows the buffer's (decision of the pump-tone
    # step): the buffer is driven off its frequency and the hold slows, as
    # numpy's two modes in the buffer tone's reference give it.
    full, reduced = _cat(), _cat(buffer="eliminated")
    args = (1.0, -0.2, offset_hz, 600 * pulse.ns)
    modeled = pulse.simulate(_shifted_hold, full.qudit("C0"), full.qudit("B0"), *args)
    eliminated = pulse.simulate(_shifted_hold, reduced.qudit("C0"), reduced.qudit("B0"), *args)
    reference = _two_modes_in_the_tone_reference(full, 2 * math.pi * offset_hz * 1e-9, 600)
    rho, photons, _ = _storage(modeled)
    assert np.abs(rho - reference).max() < 1e-6
    _agree(modeled, eliminated, photons=0.05, parity=0.005)
    assert photons < 1.7


def _two_modes_in_the_tone_reference(qs, detuning, duration_ns, steps=6000, storage=0.0):
    """Storage and buffer in numpy, the buffer's reference turning with its
    tone moved by *detuning* (rad/ns), the pump and the drive static: the
    buffer sits at -detuning."""
    storage_detuning = storage
    storage, buffer = qs.physical_qudits[0], qs.physical_qudits[1]
    ns_, nb_ = qs.model.levels_of(0), qs.model.levels_of(1)
    a = np.kron(np.eye(nb_), np.diag(np.sqrt(np.arange(1, ns_)), 1)).astype(complex)
    b = np.kron(np.diag(np.sqrt(np.arange(1, nb_)), 1), np.eye(ns_)).astype(complex)
    n = a.conj().T @ a
    g2 = 2 * math.pi * _G2_HZ * 1e-9
    eps = 2 * math.pi * _DRIVE_HZ * 1e-9
    kerr = 2 * math.pi * storage.anharmonicity_hz * 1e-9
    h = kerr / 2 * n @ (n - np.eye(len(n))) + g2 * (
        a @ a @ b.conj().T + a.conj().T @ a.conj().T @ b
    )
    h = h - 0.2 * eps * (b + b.conj().T) - detuning * (b.conj().T @ b) - storage_detuning * n
    kappa_1 = 1.0 / (storage.t1_us * 1e3)
    gamma_phi = 1.0 / (storage.t2_star_us * 1e3) - kappa_1 / 2
    kappa_b = 1.0 / (buffer.t1_us * 1e3)
    jumps = [math.sqrt(kappa_1) * a, math.sqrt(2 * gamma_phi) * n, math.sqrt(kappa_b) * b]
    decay = sum(c.conj().T @ c for c in jumps)
    effective = h - 0.5j * decay
    rho = np.zeros_like(h)
    rho[0, 0] = 1.0

    def lindblad(r):
        out = -1j * (effective @ r - r @ effective.conj().T)
        for c in jumps:
            out += c @ r @ c.conj().T
        return out

    dt = duration_ns / steps
    for _ in range(steps):
        k1 = lindblad(rho)
        k2 = lindblad(rho + 0.5 * dt * k1)
        k3 = lindblad(rho + 0.5 * dt * k2)
        k4 = lindblad(rho + dt * k3)
        rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho.reshape(nb_, ns_, nb_, ns_).trace(axis1=0, axis2=2)


def test_the_buffer_left_out_refuses_a_register_above_dense_up_to():
    qs = _cat(buffer="eliminated").replace(
        model=CatModel(
            cats={0: 1}, photons=2.0, levels={0: 16, 1: 4}, dense_up_to=8, buffer="eliminated"
        )
    )
    with pytest.raises(
        pulse.UnsupportedError, match="16 levels without its buffers.*dense_up_to=8"
    ):
        _held(qs, 2.0, 100)


@pytest.mark.level2
def test_two_cats_held_with_their_buffers_left_out():
    two = pulse.quantum_system("cat_chain:2")
    qs = two.replace(
        model=CatModel(
            cats={0: 1, 2: 3}, photons=2.0, levels={0: 10, 1: 4, 2: 10, 3: 4}, buffer="eliminated"
        )
    )

    @pulse.kernel
    def hold_both(s0, b0, s1, b1, buffer_drive: float, duration):
        lines = [get_drive_line(s0), get_drive_line(b0), get_drive_line(s1), get_drive_line(b1)]  # noqa: F821
        p0, p1 = get_coupling_line(s0, b0), get_coupling_line(s1, b1)  # noqa: F821
        sync(*lines, p0, p1)  # noqa: F821
        drive(p0, square(duration, 1.0), tone=p0.tone)  # noqa: F821
        drive(get_drive_line(b0), square(duration, buffer_drive))  # noqa: F821
        drive(p1, square(duration, 1.0), tone=p1.tone)  # noqa: F821
        drive(get_drive_line(b1), square(duration, buffer_drive))  # noqa: F821

    handles = [qs.qudit(label) for label in ("C0", "B0", "C1", "B1")]
    both = pulse.simulate(hold_both, *handles, -0.2, 600 * pulse.ns)
    one = _held(_cat(buffer="eliminated", levels=(10, 4)), 2.0, 600)
    assert both.dims == (10, 10)
    _, n_one, p_one = _storage(one)
    from cudaq_pulse.runtime._expectations import _reduced

    for mode in (0, 1):
        rho = _reduced(np.asarray(both.density_matrix), both.dims, (mode,))
        k = np.arange(10)
        assert float(np.real(np.trace(rho @ np.diag(k)))) == pytest.approx(n_one, abs=1e-6)


def test_a_hold_leaves_no_native_object_behind_at_exit():
    import subprocess
    import sys

    # The shipped name and the hold of the cat_chain page.
    code = (
        "import cudaq_pulse as pulse\n"
        "from tests.physics.test_cat_model import _hold\n"
        "one = pulse.quantum_system('cat_chain:1')\n"
        "c0, b0 = one.qudit('C0'), one.qudit('B0')\n"
        "r = pulse.simulate(_hold, c0, b0, 1.0, -0.4, 20 * pulse.ns, dt_ns=0.5)\n"
        "r.code_state(c0)\n"
    )
    from pathlib import Path

    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert "leaked" not in done.stderr, done.stderr


@pulse.kernel
def _storage_shifted_hold(
    storage, buffer, pump: float, buffer_drive: float, offset: float, duration
):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    shift_frequency(storage_line.tone, offset)  # noqa: F821
    drive(pump_line, square(duration, pump), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(duration, buffer_drive))  # noqa: F821


@pytest.mark.level2
@pytest.mark.parametrize("offset_hz", [1.0e6, -1.0e6])
def test_a_storage_tone_moved_in_frequency_is_followed_by_the_pump(offset_hz):
    # The pump turns at twice the storage's offset, a gauge of the storage:
    # in the tones' references the pump is static and the storage sits at
    # -offset. Leaving the buffer out cannot follow a cat held there.
    full, reduced = _cat(levels=(12, 3)), _cat(buffer="eliminated", levels=(12, 3))
    args = (1.0, -0.2, offset_hz, 600 * pulse.ns)
    modeled = pulse.simulate(_storage_shifted_hold, full.qudit("C0"), full.qudit("B0"), *args)
    reference = _two_modes_in_the_tone_reference(
        full, 0.0, 600, storage=2 * math.pi * offset_hz * 1e-9
    )
    rho, photons, _ = _storage(modeled)
    assert np.abs(np.diag(rho) - np.diag(reference)).max() < 1e-6
    assert photons > 0.1
    with pytest.raises(
        pulse.UnsupportedError, match='qudit 0, is moved by 1 MHz.*buffer="modeled"'
    ):
        pulse.simulate(_storage_shifted_hold, reduced.qudit("C0"), reduced.qudit("B0"), *args)


@pytest.mark.level2
@pytest.mark.parametrize("strength_hz", [0.3e6, 1.0e6])
def test_parts_of_a_buffer_close_in_frequency_are_one_jump(strength_hz):
    # A static exchange turning at 1 MHz beside the resonant pump: the
    # buffer sees both within its linewidth, and they act together.
    one = pulse.quantum_system("cat_chain:1")
    qudits = dict(one.physical_qudits)
    storage = qudits[0]
    qudits[1] = qudits[1].replace(frequency_hz=2 * storage.frequency_hz - 1.0e6)
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import Table

    pump = Table((-1.0, 0.0, 1.0), (strength_hz - _G2_HZ, strength_hz, strength_hz + _G2_HZ))
    systems = [
        one.replace(
            qudits=qudits,
            couplings=[Coupling((0, 1), strength_hz, control=pump)],
            model=CatModel(cats={0: 1}, photons=2.0, levels={0: 12, 1: 4}, buffer=buffer),
        )
        for buffer in ("modeled", "eliminated")
    ]
    modeled, eliminated = (_held(qs, 2.0, 600) for qs in systems)
    _agree(modeled, eliminated, photons=0.06, parity=0.01)


def test_a_far_term_is_not_a_pump_and_the_limit_itself_is_allowed():
    # 3 MHz turning at 1 GHz is a ten-thousandth of a resonant pump.
    far = _cat(buffer="eliminated", strength_hz=3.0e6)
    pulse.simulate(_wait, far.qudit("C0"), far.qudit("B0"), 20 * pulse.ns)
    # 4 g2^2 / kappa_b^2 = 0.25 exactly: kappa_b = 4 g2.
    t1_us = 1e6 / (2 * math.pi * 4 * _G2_HZ)
    edge = _cat(buffer="eliminated", buffer_t1_us=t1_us)
    _held(edge, 2.0, 20)
    with pytest.raises(pulse.UnsupportedError, match="past 0.25"):
        _held(_cat(buffer="eliminated", buffer_t1_us=t1_us * 1.01), 2.0, 20)


def test_the_buffer_left_out_refuses_another_integrator_and_honours_a_step():
    qs = _cat(buffer="eliminated", levels=(8, 3))
    c0, b0 = qs.qudit("C0"), qs.qudit("B0")
    # The CPU backend, the only one this model runs on, takes no other.
    with pytest.raises(pulse.InvalidValueError, match="integrator='magnus' is for backend='gpu'"):
        pulse.simulate(_hold, c0, b0, 1.0, -0.2, 50 * pulse.ns, integrator="magnus")
    coarse = pulse.simulate(_gaussian_hold, c0, b0, 50 * pulse.ns)
    fine = pulse.simulate(_gaussian_hold, c0, b0, 50 * pulse.ns, dt_ns=0.01)
    assert np.abs(np.asarray(coarse.density_matrix) - np.asarray(fine.density_matrix)).max() < 1e-5


@pulse.kernel
def _gaussian_hold(storage, buffer, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    drive(pump_line, gaussian(duration, 1.0, duration / 4), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, gaussian(duration, -0.2, duration / 4))  # noqa: F821


@pulse.kernel
def _grow_then_shift(storage, buffer, offset: float, buffer_drive: float):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    drive(pump_line, square(600 * pulse.ns, 1.0), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(600 * pulse.ns, -0.2))  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    shift_frequency(storage_line.tone, offset)  # noqa: F821
    drive(pump_line, square(300 * pulse.ns, 1.0), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(300 * pulse.ns, buffer_drive))  # noqa: F821


@pytest.mark.level2
def test_a_pump_at_a_moved_storage_tone_beside_a_drive_however_small_is_refused():
    # Grow a cat, move the storage tone by 2 MHz, then pump: alone, the
    # pump makes buffer photons 4 MHz off the buffer, as the modeled
    # buffer does; beside a drive of 1e-6 the cat would be held at the
    # moved tone, which leaving the buffer out cannot follow.
    full, reduced = _cat(levels=(12, 3)), _cat(buffer="eliminated", levels=(12, 3))
    handles = [(qs.qudit("C0"), qs.qudit("B0")) for qs in (full, reduced)]
    modeled = pulse.simulate(_grow_then_shift, *handles[0], 2.0e6, 0.0)
    eliminated = pulse.simulate(_grow_then_shift, *handles[1], 2.0e6, 0.0)
    _agree(modeled, eliminated, photons=0.05, parity=0.01)
    with_drive = pulse.simulate(_grow_then_shift, *handles[0], 2.0e6, -0.2e-6)
    assert _storage(with_drive)[1] == pytest.approx(_storage(modeled)[1], abs=1e-4)
    with pytest.raises(pulse.UnsupportedError, match="is moved by 2 MHz"):
        pulse.simulate(_grow_then_shift, *handles[1], 2.0e6, -0.2e-6)


@pytest.mark.level2
def test_the_buffer_left_out_is_continuous_in_the_drive_amplitude():
    reduced = _cat(buffer="eliminated", levels=(12, 3))
    c0, b0 = reduced.qudit("C0"), reduced.qudit("B0")
    photons = [
        _storage(pulse.simulate(_grow_then_shift, c0, b0, 0.0, amplitude))[1]
        for amplitude in (0.0, -0.2e-6, -0.2e-3)
    ]
    assert photons[1] == pytest.approx(photons[0], abs=1e-5)
    assert photons[2] == pytest.approx(photons[0], abs=1e-2)


def test_a_dephasing_buffer_off_its_resonance_is_refused():
    reduced = _cat(buffer="eliminated", levels=(8, 3), buffer_t2_us=0.016)
    with pytest.raises(pulse.UnsupportedError, match="dephasing buffer, qudit 1"):
        pulse.simulate(
            _shifted_hold, reduced.qudit("C0"), reduced.qudit("B0"), 1.0, -0.2, 1.0e6, 50 * pulse.ns
        )


@pytest.mark.level2
def test_the_cut_between_one_jump_and_several_is_continuous():
    # A static exchange of 3 MHz turning at w beside the resonant hold: just
    # inside and just outside the cut the buffer left out gives the same.
    from cudaq_pulse.quantum_systems import Coupling, _cat_eliminated
    from cudaq_pulse.quantum_systems.tuning import Table

    one = pulse.quantum_system("cat_chain:1")
    gamma_hz = 1e6 / (2 * math.pi * 2 * one.physical_qudits[1].t1_us)
    cut_hz = _cat_eliminated._APART * gamma_hz
    photons = []
    for side in (0.99, 1.01):
        qudits = dict(one.physical_qudits)
        qudits[1] = qudits[1].replace(frequency_hz=2 * qudits[0].frequency_hz - side * cut_hz)
        pump = Table((-1.0, 0.0, 1.0), (3.0e6 - _G2_HZ, 3.0e6, 3.0e6 + _G2_HZ))
        qs = one.replace(
            qudits=qudits,
            couplings=[Coupling((0, 1), 3.0e6, control=pump)],
            model=CatModel(cats={0: 1}, photons=2.0, levels={0: 10, 1: 3}, buffer="eliminated"),
        )
        photons.append(_storage(_held(qs, 2.0, 300))[1])
    assert photons[0] == pytest.approx(photons[1], abs=0.01)


@pulse.kernel
def _displace(storage, amplitude: float):
    drive(get_drive_line(storage), square(40 * pulse.ns, amplitude))  # noqa: F821


@pytest.mark.parametrize("buffer", ["modeled", "eliminated"])
def test_a_program_that_leaves_the_buffer_alone_simulates_the_storage_alone(buffer):
    # The exchange is off (strength 0, no pump on its line), so the buffer
    # the program never reaches is not simulated, with the model's buffer
    # modeled or left out alike.
    system = _cat(buffer=buffer)
    scale = system.physical_qudits[0].drive.amplitude_scale_rad_per_ns
    result = pulse.simulate(_displace, system.qudit("C0"), 0.5)
    assert result.dims == (16,)
    photons = float(np.dot(np.arange(16), result.level_populations(system.qudit("C0"))))
    assert photons == pytest.approx((0.5 * scale * 40 / 2) ** 2, rel=1e-3)


def test_a_coupling_on_all_the_time_takes_a_left_out_buffer_in_at_second_order():
    # The buffer left out (7 GHz) is 1 GHz from the two-photon exchange's
    # resonance (2 x 4 GHz): taken in at second order, it moves the cat by
    # (0.1 MHz)^2 / 1 GHz, nothing seen over this pulse.
    with_buffer = pulse.simulate(_displace, _cat(strength_hz=1.0e5).qudit("C0"), 0.5)
    without = pulse.simulate(_displace, _cat(strength_hz=0.0).qudit("C0"), 0.5)
    assert np.abs(with_buffer.density_matrix - without.density_matrix).max() < 1e-4


@pytest.mark.parametrize("dt_ns", [None, 0.025])
def test_the_buffer_left_out_keeps_what_the_simulation_found_of_its_step(dt_ns, monkeypatch):
    """The elimination asks for the default step to compare a given one
    with: whether a step was given stays that of the call, not of that
    question."""
    from cudaq_pulse.quantum_systems import _cat_eliminated
    from cudaq_pulse.runtime import simulate as simulate_module

    seen = []
    evolve = _cat_eliminated._evolve

    def watched(*args, **kwargs):
        seen.append(simulate_module._FOUND.dt_given)
        return evolve(*args, **kwargs)

    monkeypatch.setattr(_cat_eliminated, "_evolve", watched)
    qs = _cat(photons=2.0, buffer="eliminated", levels=(8, 3))
    kwargs = {} if dt_ns is None else {"dt_ns": dt_ns}
    pulse.simulate(
        _hold,
        qs.qudit("C0"),
        qs.qudit("B0"),
        1.0,
        -2.0 * _G2_HZ / _DRIVE_HZ,
        20 * pulse.ns,
        **kwargs,
    )
    assert seen == [dt_ns is not None]
