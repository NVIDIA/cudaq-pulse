# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tone on coupling lines (cat step 5): ``line.tone`` of a coupling line
of two qudits whose operator turns, ``drive(line, waveform, tone=line.tone)``
at it, its phase and frequency changes, and its automatic following of the
qudits' drive tones (a virtual Z on a qudit turns it, scaled by the level
change the operator makes).

What the lowering hands the simulator for such a pulse is checked here
field by field (what 4 and 5 of the mapped samples, recorded on their way
into the simulator's rotating-wave map), and end to end against a numpy
REFERENCE independent of the library:
``exp(-i H T)`` of ``2 pi g (e^{i phi} O + h.c.)`` with ``O = a^2 b^dagger``,
the rotating-wave term of a pump on resonance (6 x 3 levels, g = 2 MHz,
200 ns: |0, 1> = 0.160879, the phase of <0, 1|psi> pi/2 + phi, as exec/probes/cat5/rwa.py prints).
"""

from __future__ import annotations

import linecache
import math
import random
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import CompilationError, UnsupportedError
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.runtime import _coupled
from cudaq_pulse.runtime import simulate as _simulate

_DS, _DB = 6, 3
_HEADER = 10
_DISPLACE = 6


def two_photon(a, b):
    return a @ a @ b.conj().T


def cross_kerr(a, b):
    return a.conj().T @ a @ b.conj().T @ b


def two_parts(a, b):
    return a @ b.conj().T + a @ a @ b.conj().T


def pump(amplitude):
    return 2.0e6 * amplitude


def _system(operator=two_photon, fb=8.0e9, control=pump):
    return pulse.quantum_system(
        name="cat_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )


def _exchange_system():
    return pulse.quantum_system(
        name="pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
            1: PhysicalQudit(1, 5.3e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
        },
        couplings=[Coupling((0, 1), 0.0, control=pump)],
    )


@pulse.kernel
def pumped(s, b, phi: float, amplitude, length: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_phase(p.tone, phi)
    drive(p, square(length, amplitude), tone=p.tone)


@pulse.kernel
def gauged(s, b, theta: float, ramp_hz: float, undone: float):
    # A virtual Z on the storage before everything: unobservable when the
    # pump follows it (the start is a Fock state, and every later pulse turns
    # with it). *undone* takes the following back by hand.
    ds = get_drive_line(s)
    get_drive_line(b)
    shift_phase(ds.tone, theta)
    drive(ds, square(_DISPLACE, 1.0))
    p = get_coupling_line(s, b)
    shift_phase(p.tone, undone)
    shift_frequency(p.tone, ramp_hz)
    drive(p, square(400, 1.0), tone=p.tone)
    drive(ds, square(_DISPLACE, 1.0j))


def _fock(s, b):
    psi = np.zeros(_DS * _DB, complex)
    psi[s + _DS * b] = 1.0
    return psi


def _record(params):
    """Keeps what a pump's record says: what, the tone's Hz and phase at
    the pulse's start, the qudits and the complex samples."""
    what, count = int(params[_HEADER]), int(params[_HEADER + 2])
    qudits = [int(q) for q in params[_HEADER + 3 : _HEADER + 3 + count]]
    at = _HEADER + 3 + count
    tone_hz, phase = params[at] / (2.0e-9 * math.pi), params[at + 1]
    pairs = np.asarray(params[at + 2 :], dtype=float).reshape(-1, 2)
    _MAPPED["calls"].append((what, tone_hz, phase, qudits, pairs[:, 0] + 1j * pairs[:, 1]))
    _MAPPED["starts"].append(params[0])


_MAPPED: dict = {}


@pytest.fixture
def rwa(monkeypatch):
    """Simulation that records each pump's record on its way into the
    simulator's rotating-wave map."""
    _MAPPED.clear()
    _MAPPED["calls"] = []
    _MAPPED["starts"] = []
    mapped = _coupled._Mapping._pumped

    def recorded(self, params):
        _record(params)
        return mapped(self, params)

    monkeypatch.setattr(_coupled._Mapping, "_pumped", recorded)
    return _MAPPED


def _run(kernel, qs, *args, psi0, schedule=None):
    s, b = qs.qudits[0], qs.qudits[1]
    given = {} if schedule is None else {"schedule": schedule}
    lowered = pulse.compile(kernel, quantum_system=qs, **given).lower(s, b, *args)
    rho = pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj())).density_matrix
    return np.asarray(rho)


def _reference(phi, g=2.0e6, t_ns=200.0):
    a = np.kron(np.eye(_DB), np.diag(np.sqrt(np.arange(1, _DS)), 1))
    b = np.kron(np.diag(np.sqrt(np.arange(1, _DB)), 1), np.eye(_DS))
    o = a @ a @ b.conj().T
    h = 2.0 * math.pi * 1.0e-9 * g * (np.exp(1j * phi) * o + np.exp(-1j * phi) * o.conj().T)
    energies, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * energies * t_ns)) @ (vectors.conj().T @ _fock(2, 0))


def test_the_tone_of_a_two_photon_line_is_at_the_operators_frequency():
    qs = _system()
    lowered = pulse.compile(pumped, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.0, 1.0, 40
    )
    text = lowered.mlir()
    # |-2 f_s + f_b| = 2 GHz; a virtual Z x on the storage turns it by 2 x,
    # on the buffer by -x (the level changes of a^2 b^dagger, oriented as
    # the part that turns at +2 GHz).
    assert "pulse.tone %" in text and "pulse.coupling_tone = array<i64: 0, 2, 1, -1>" in text
    assert "2.000000e+09" in text
    assert "pulse.drive %" in text and "!pulse.coupling_line, !pulse.waveform, !pulse.tone" in text
    with pytest.raises(UnsupportedError, match=r"export"):
        lowered.export_to_controller()


@pytest.mark.parametrize("phi", [0.0, 0.3])
def test_a_pump_on_resonance_converts_as_the_reference(rwa, phi):
    rho = _run(pumped, _system(), phi, 1.0, 400, psi0=_fock(2, 0))
    psi = _reference(phi)
    assert rho[_DS, _DS].real == pytest.approx(0.160879, abs=1e-6)
    assert rho[_DS, _DS].real == pytest.approx(abs(psi[_DS]) ** 2, abs=1e-9)
    # The phase the conversion takes: the reference's, which turns with phi.
    assert rho[_DS, 2] == pytest.approx(psi[_DS] * psi[2].conj(), abs=1e-6)
    assert np.angle(psi[_DS]) == pytest.approx(math.pi / 2 + phi, abs=1e-9)
    # One call per term of the operator (its four Hermitian parts).
    assert rwa["calls"] and len(rwa["calls"]) % 4 == 0
    what, tone_hz, phase, qudits, amplitudes = rwa["calls"][0]
    assert (what, qudits) == (4, [0, 1])
    assert tone_hz == pytest.approx(2.0e9, rel=1e-12)
    assert phase == pytest.approx(phi)
    assert np.allclose(amplitudes, 1.0)


def test_a_complex_envelope_reaches_the_control_and_turns_the_other_way(rwa):
    # control(A) takes the complex amplitude (decision 1777); its phase
    # enters as a drive line's envelope phase does, against the tone's.
    rho = _run(pumped, _system(), 0.0, complex(np.exp(0.3j)), 400, psi0=_fock(2, 0))
    assert rho[_DS, _DS].real == pytest.approx(0.160879, abs=1e-6)
    psi = _reference(-0.3)
    assert rho[_DS, 2] == pytest.approx(psi[_DS] * psi[2].conj(), abs=1e-6)
    assert np.allclose(rwa["calls"][0][4], np.exp(0.3j))


@pytest.mark.parametrize("ramp_hz", [0.0, 2.0e5])
def test_a_virtual_z_on_the_storage_is_followed_by_the_pump(rwa, ramp_hz):
    qs = _system()
    plain = _run(gauged, qs, 0.0, ramp_hz, 0.0, psi0=_fock(0, 0))
    turned = _run(gauged, qs, 0.7, ramp_hz, 0.0, psi0=_fock(0, 0))
    unfollowed = _run(gauged, qs, 0.7, ramp_hz, -1.4, psi0=_fock(0, 0))
    # Every pulse after the turn is the plain program's in the storage's
    # turned reference: the state is the plain one turned by e^{-i 0.7 n_s}
    # (the drive's convention: shift_phase(x) multiplies its envelope by
    # e^{-i x}), when the pump turned with the storage's tone.
    n_s = np.tile(np.arange(_DS), _DB)
    turn = np.exp(-0.7j * n_s)
    expected = turn[:, None] * plain * turn.conj()[None, :]
    assert np.abs(turned - expected).max() < 1e-9
    # Not following (the pump's copy of the turn, 2 x 0.7, taken back by
    # hand) is no turn of the plain state.
    assert np.abs(unfollowed - expected).max() > 1e-3
    assert abs(plain[_DS, _DS]) > 1e-4


def test_set_phase_and_set_frequency_on_a_followed_tone_are_refused_by_name():
    qs = _system()

    @pulse.kernel
    def absolute(s, b):
        p = get_coupling_line(s, b)
        drive(p, square(40, 0.5), tone=p.tone)
        set_phase(get_drive_line(s).tone, 0.1)

    @pulse.kernel
    def absolute_frequency(s, b):
        p = get_coupling_line(s, b)
        set_frequency(get_drive_line(b).tone, 8.1e9)
        drive(p, square(40, 0.5), tone=p.tone)

    with pytest.raises(
        CompilationError,
        match=r"set_phase\(\) on the drive tone of qudit 0, .*"
        r"coupling line of qudits 0 and 1 follows; write it as shift_phase",
    ):
        pulse.compile(absolute, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
    with pytest.raises(CompilationError, match=r"set_frequency\(\) on the drive tone of qudit 1"):
        pulse.compile(absolute_frequency, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])


def test_lines_with_no_tone_are_refused_by_name():
    @pulse.kernel
    def toned(s, b):
        get_drive_line(s)
        drive(get_coupling_line(s, b), square(40, 0.5), tone=get_coupling_line(s, b).tone)

    for operator, message in (
        (cross_kerr, r"does not turn in its qudits' references, so its coupling line has no tone"),
        (two_parts, r"turns at 2 GHz and 3 GHz; a coupling line's tone is at one frequency"),
    ):
        qs = _system(operator)
        with pytest.raises(CompilationError, match=message):
            pulse.compile(toned, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])

    @pulse.kernel
    def other_tone(s, b):
        ds = get_drive_line(s)
        drive(get_coupling_line(s, b), square(40, 0.5), tone=ds.tone)

    qs = _system()
    with pytest.raises(CompilationError, match=r"or at the line's own tone"):
        pulse.compile(other_tone, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])


def test_the_exchange_line_has_a_tone_at_the_detuning(rwa):
    qs = _exchange_system()
    lowered = pulse.compile(pumped, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.0, 0.5, 40
    )
    assert "pulse.coupling_tone = array<i64: 0, -1, 1, 1>" in lowered.mlir()
    psi0 = np.zeros(9, complex)
    psi0[1] = 1.0
    pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj()))
    assert {call[0] for call in rwa["calls"]} == {5}
    assert rwa["calls"][0][1] == pytest.approx(3.0e8)


# Following counts each change of a qudit's drive tone from where the
# program places it on the timeline (its scheduled time, after the waits and
# syncs before it on its line), not from where the kernel writes it nor
# where the pump tone stands; a change of a followed tone is never folded
# into a later pulse. The pump's phase at each of its pulses is read from
# what the lowering hands the simulator.
_TWO_PI_NS = 2.0 * math.pi * 1.0e-9


def _pump_phases(rwa):
    """(start ns, tone phase, tone Hz) of each pumped pulse, once each."""
    seen = {}
    for (_, tone_hz, phase, _, _), start in zip(rwa["calls"], rwa["starts"], strict=True):
        seen.setdefault(round(start, 6), (start, phase, tone_hz))
    return [seen[k] for k in sorted(seen)]


def _off_lab(start, phase):
    """The pump's phase at *start* less the phase of 2 GHz from t = 0."""
    x = phase - _TWO_PI_NS * 2.0e9 * start
    return (x + math.pi) % (2.0 * math.pi) - math.pi


@pulse.kernel
def late_frequency(s, b, hz: float):
    # The storage plays 0-50 ns, then its tone moves by hz at 50 ns; the pump
    # plays at 80 ns. The pump gains 2 hz from 50 ns, not from 0.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(ds, square(100, 0.01))
    sync(ds, p)
    shift_frequency(ds.tone, hz)
    drive(ds, square(60, 0.01))
    wait(p, 60)
    drive(p, square(40, 1.0), tone=t)


def test_a_frequency_change_is_followed_from_the_time_it_is_made(rwa):
    _run(late_frequency, _system(), 1.0e6, psi0=_fock(2, 0), schedule="asap")
    ((start, phase, tone_hz),) = _pump_phases(rwa)
    assert start == pytest.approx(80.0)
    assert _off_lab(start, phase) == pytest.approx(_TWO_PI_NS * 2.0e6 * 30.0, abs=1e-9)
    assert tone_hz == pytest.approx(2.0e9 + 2.0e6, rel=1e-12)


@pulse.kernel
def z_beside_pump(s, b, theta: float, first: int):
    # The pump plays 30-50 ns (as late as possible), the storage's Z is made
    # at 50 ns: after the pump on the timeline, written before or after it.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(ds, square(100, 0.01))
    if first:
        shift_phase(ds.tone, theta)
        drive(p, square(40, 1.0), tone=t)
    else:
        drive(p, square(40, 1.0), tone=t)
        shift_phase(ds.tone, theta)


def test_a_z_made_after_a_pump_does_not_turn_it_wherever_it_is_written(rwa):
    psi0 = _fock(2, 0)
    plain = _run(z_beside_pump, _system(), 0.0, 0, psi0=psi0, schedule="alap")
    for first in (1, 0):
        rwa["calls"].clear()
        rwa["starts"].clear()
        turned = _run(z_beside_pump, _system(), 0.7, first, psi0=psi0, schedule="alap")
        ((start, phase, _),) = _pump_phases(rwa)
        assert start == pytest.approx(30.0)
        assert _off_lab(start, phase) == pytest.approx(0.0, abs=1e-9)
        assert np.abs(turned - plain).max() < 1e-12


@pulse.kernel
def reordered(s, b, theta_s: float, theta_b: float, hand: float, last):
    # On the timeline: both qudits play 0-50 ns, then a Z on each (at 50 ns),
    # a first pump at 0-20 ns (written after the Zs, played before them), a
    # second pump at 100-120 ns, then the storage again. *hand* turns the
    # second pump and *last* is the last storage pulse's amplitude: turned by
    # hand, e^{-i x} 0.3, as the storage's Z turns it.
    ds = get_drive_line(s)
    db = get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(ds, square(100, 0.3))
    drive(db, square(100, 0.02))
    shift_phase(ds.tone, theta_s)
    shift_phase(db.tone, theta_b)
    drive(p, square(40, 1.0), tone=t)
    wait(p, 160)
    shift_phase(t, hand)
    drive(p, square(40, 1.0), tone=t)
    sync(ds, p)
    drive(ds, square(100, last))


@pytest.mark.parametrize(("theta_s", "theta_b"), [(0.7, 0.0), (0.0, 0.45), (0.7, 0.45)])
def test_a_z_turns_only_the_pumps_after_it_on_the_timeline(rwa, theta_s, theta_b):
    # The Z on the storage (buffer) turns the pump by 2 x (-x) from 50 ns: the
    # same state as no Z, the second pump turned by hand and the storage's own
    # pulse after it turned as the Z turns it. The first pump, written after
    # the Zs but played before them, is not turned.
    qs = _system()
    psi0 = _fock(2, 0)
    followed = _run(reordered, qs, theta_s, theta_b, 0.0, 0.3, psi0=psi0, schedule="asap")
    starts = [start for start, _, _ in _pump_phases(rwa)]
    by_hand = _run(
        reordered,
        qs,
        0.0,
        0.0,
        2.0 * theta_s - theta_b,
        complex(0.3 * np.exp(-1j * theta_s)),
        psi0=psi0,
        schedule="asap",
    )
    assert starts == pytest.approx([0.0, 100.0])
    assert np.abs(followed - by_hand).max() < 1e-10
    # Not a test that passes anyway: the program without the Zs differs.
    plain = _run(reordered, qs, 0.0, 0.0, 0.0, 0.3, psi0=psi0, schedule="asap")
    assert np.abs(followed - plain).max() > 1e-3


@pulse.kernel
def changes_each_round(s, b, theta: float, hz: float, rounds: int):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(rounds):
        drive(ds, square(40, 0.01))
        shift_phase(ds.tone, theta)
        shift_frequency(ds.tone, hz)
        sync(ds, p)
        drive(p, square(40, 1.0), tone=t)


def test_a_kept_loop_follows_each_rounds_changes_at_their_times(rwa):
    qs = _system()
    lowered = pulse.compile(changes_each_round, quantum_system=qs, schedule="asap").lower(
        qs.qudits[0], qs.qudits[1], 0.3, 1.0e5, 12
    )
    assert "scf.for" in lowered.mlir()
    pulse.simulate(lowered, initial_state=np.outer(_fock(2, 0), _fock(2, 0).conj()))
    pumps = _pump_phases(rwa)
    assert len(pumps) == 12
    starts = [start for start, _, _ in pumps]
    for k, (start, phase, tone_hz) in enumerate(pumps):
        # Round j's changes are made where the storage's pulse of round j
        # ends, which is where round j's pump starts.
        gained = sum(start - starts[j] for j in range(k + 1))
        expected = 2.0 * 0.3 * (k + 1) + 2.0 * _TWO_PI_NS * 1.0e5 * gained
        assert (_off_lab(start, phase) - expected + math.pi) % (2.0 * math.pi) - math.pi == (
            pytest.approx(0.0, abs=1e-9)
        )
        assert tone_hz == pytest.approx(2.0e9 + 2.0e5 * (k + 1), rel=1e-12)


@pulse.kernel
def z_in_a_measured_if(s, b, theta: float):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    if readout(get_readout_line(b), square(40, 0.01)):
        shift_phase(db.tone, theta)
    sync(ds, db, p, get_readout_line(b))
    drive(p, square(40, 1.0), tone=t)


def test_a_change_in_a_measured_if_is_followed_on_its_path_only(rwa):
    qs = _system()
    lowered = pulse.compile(z_in_a_measured_if, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.4
    )
    # From |0, 1> the readout of the buffer is 1, from |0, 0> it is 0.
    for psi0, turned in ((_fock(0, 1), -0.4), (_fock(0, 0), 0.0)):
        rwa["calls"].clear()
        rwa["starts"].clear()
        pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj()))
        ((start, phase, _),) = _pump_phases(rwa)
        assert _off_lab(start, phase) == pytest.approx(turned, abs=1e-9)


@pulse.kernel
def z_during_pump(s, b):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(p, square(400, 1.0), tone=t)
    drive(ds, square(40, 0.01))
    shift_phase(ds.tone, 0.2)
    drive(ds, square(40, 0.01))


def test_a_change_made_while_the_pump_plays_is_refused_by_name(rwa):
    with pytest.raises(
        pulse.CompilationError,
        match=r"drive tone of qudit 0 is made at 20 ns, while the drive at 0-200 ns at the "
        r"tone of the coupling line of qudits 0 and 1",
    ) as raised:
        _run(z_during_pump, _system(), psi0=_fock(2, 0), schedule="asap")
    assert "pulse.drive" not in str(raised.value)


@pulse.kernel
def waited_during_pump(s, b):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(p, square(400, 1.0), tone=t)
    drive(ds, square(40, 0.01))
    wait(ds, 20)
    shift_phase(ds.tone, 0.2)


def test_the_refusal_names_the_time_the_change_is_placed_at(rwa):
    # Placed after the wait, at 30 ns, not where the storage is free (20 ns).
    with pytest.raises(pulse.CompilationError, match=r"qudit 0 is made at 30 ns"):
        _run(waited_during_pump, _system(), psi0=_fock(2, 0), schedule="asap")


@pulse.kernel
def pump_sync_z(s, b, theta: float):
    # Each round: the pump, a sync, then the storage's Z. The storage never
    # plays: the Z is placed where the sync meets, after the round's pump.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        drive(p, square(40, 1.0), tone=t)
        sync(ds, p)
        shift_phase(ds.tone, theta)


@pulse.kernel
def z_pump_sync(s, b, theta: float):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        shift_phase(ds.tone, theta)
        drive(p, square(40, 1.0), tone=t)
        sync(ds, p)


@pytest.mark.parametrize("threshold", [0, 64])
@pytest.mark.parametrize(
    ("kernel", "expected"), [(pump_sync_z, [0.0, 0.2, 0.4]), (z_pump_sync, [0.2, 0.4, 0.6])]
)
def test_a_z_in_each_round_turns_the_pumps_after_it_kept_or_unrolled(
    rwa, kernel, expected, threshold
):
    qs = _system()
    lowered = pulse.compile(kernel, quantum_system=qs, unroll_threshold=threshold).lower(
        qs.qudits[0], qs.qudits[1], 0.1
    )
    assert ("scf.for" in lowered.mlir()) == (threshold == 0)
    pulse.simulate(lowered, initial_state=np.outer(_fock(2, 0), _fock(2, 0).conj()))
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([0.0, 20.0, 40.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        expected, abs=1e-9
    )


@pulse.kernel
def synced_storage(s, b, theta: float):
    # The pump plays 0-40 ns, the storage 0-25 ns; synced at 40 ns, the Z,
    # the storage again, and a second pump at 65 ns.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(p, square(80, 1.0), tone=t)
    drive(ds, square(50, 0.05))
    sync(ds, p)
    shift_phase(ds.tone, theta)
    drive(ds, square(50, 0.05))
    sync(ds, p)
    drive(p, square(40, 1.0), tone=t)


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_a_synced_z_follows_the_same_under_every_schedule(rwa, schedule):
    _run(synced_storage, _system(), 0.3, psi0=_fock(2, 0), schedule=schedule)
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([0.0, 65.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        [0.0, 0.6], abs=1e-9
    )


@pulse.kernel
def never_played(s, b, theta: float):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(p, square(80, 1.0), tone=t)
    sync(ds, p)
    shift_phase(ds.tone, theta)
    drive(p, square(40, 1.0), tone=t)


def test_a_z_on_a_storage_that_never_played_counts_from_the_sync(rwa):
    _run(never_played, _system(), 0.3, psi0=_fock(2, 0), schedule="asap")
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([0.0, 40.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        [0.0, 0.6], abs=1e-9
    )


@pulse.kernel
def waited_z(s, b, theta: float, hz: float):
    # The storage plays 0-50 ns and waits to 150 ns; then a frequency change
    # and its undoing, and the Z. The pump plays 60-80 ns, before them all,
    # and again after a sync, at 150 ns.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(ds, square(100, 0.01))
    wait(ds, 200)
    shift_frequency(ds.tone, hz)
    shift_frequency(ds.tone, -hz)
    shift_phase(ds.tone, theta)
    wait(p, 120)
    drive(p, square(40, 0.5), tone=t)
    sync(ds, p)
    drive(p, square(40, 0.5), tone=t)


@pytest.mark.parametrize("hz", [0.0, 1.0e6])
def test_a_z_after_a_wait_counts_from_where_it_is_placed(rwa, hz):
    _run(waited_z, _system(), 0.3, hz, psi0=_fock(2, 0), schedule="asap")
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([60.0, 150.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        [0.0, 0.6], abs=1e-9
    )


@pulse.kernel
def two_rounds(s, b, theta: float, hand: float, last):
    # Two rounds of "Z; pump; sync", then the storage plays. *hand* turns
    # each pump by hand as the Zs before it would; *last* is the storage
    # pulse's amplitude.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    drive(ds, square(40, 0.3))
    sync(ds, p)
    for _ in range(2):
        shift_phase(ds.tone, theta)
        shift_phase(t, hand)
        drive(p, square(40, 1.0), tone=t)
        sync(ds, p)
    drive(ds, square(40, last))


def test_each_round_s_z_turns_the_pumps_from_its_round_on_as_by_hand(rwa):
    qs = _system()
    psi0 = _fock(2, 0)
    followed = _run(two_rounds, qs, 0.35, 0.0, 0.3, psi0=psi0, schedule="asap")
    by_hand = _run(
        two_rounds, qs, 0.0, 0.7, complex(0.3 * np.exp(-0.7j)), psi0=psi0, schedule="asap"
    )
    assert np.abs(followed - by_hand).max() < 1e-10
    plain = _run(two_rounds, qs, 0.0, 0.0, 0.3, psi0=psi0, schedule="asap")
    assert np.abs(followed - plain).max() > 1e-3


@pulse.kernel
def stepped(s, b, rounds: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_phase(p.tone, 0.3)
    for _ in range(rounds):
        drive(p, square(200, 0.8), tone=p.tone)
        shift_phase(p.tone, 0.25)


def test_a_pump_tone_changed_before_a_kept_loop_and_in_it_compiles(rwa):
    qs = _system()
    lowered = pulse.compile(stepped, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1], 12)
    assert "scf.for" in lowered.mlir()
    pulse.simulate(lowered, initial_state=np.outer(_fock(2, 0), _fock(2, 0).conj()))
    for k, (start, phase, _) in enumerate(_pump_phases(rwa)):
        assert _off_lab(start, phase) == pytest.approx(
            ((0.3 + 0.25 * k) + math.pi) % (2.0 * math.pi) - math.pi, abs=1e-9
        )


@pulse.kernel
def z_pump_storage_sync(s, b, theta: float):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        shift_phase(ds.tone, theta)
        drive(p, square(40, 0.25), tone=t)
        drive(ds, square(24, 0.05))
        sync(ds, p)


@pulse.kernel
def pump_sync_z_storage(s, b, theta: float, length: int):
    # Each round: the pump, a sync, the storage's Z, then the storage plays;
    # no sync closes the round. The sync puts the Z after the round's pump.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        drive(p, square(40, 1.0), tone=t)
        sync(ds, p)
        shift_phase(ds.tone, theta)
        drive(ds, square(length, 0.05))


@pulse.kernel
def storage_sync_z_pump(s, b, theta: float):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        drive(ds, square(20, 0.05))
        sync(ds, p)
        shift_phase(ds.tone, theta)
        drive(p, square(40, 1.0), tone=t)


@pulse.kernel
def pump_wait_sync_z_storage(s, b, theta: float):
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        drive(p, square(40, 1.0), tone=t)
        wait(p, 10)
        sync(ds, p)
        shift_phase(ds.tone, theta)
        drive(ds, square(20, 0.05))


def _records(kernel, schedule, threshold, *args):
    qs = _system()
    lowered = pulse.compile(
        kernel, quantum_system=qs, schedule=schedule, unroll_threshold=threshold
    ).lower(qs.qudits[0], qs.qudits[1], *args)
    assert ("scf.for" in lowered.mlir()) == (threshold == 0)
    return lowered


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        (z_pump_storage_sync, (0.3,)),
        (z_pump_sync, (0.1,)),
        (pump_sync_z, (0.1,)),
        (changes_each_round, (0.3, 1.0e5, 3)),
        (pump_sync_z_storage, (0.3, 20)),
        (pump_sync_z_storage, (0.3, 40)),
        (pump_sync_z_storage, (0.3, 60)),
        (storage_sync_z_pump, (0.3,)),
        (pump_wait_sync_z_storage, (0.3,)),
    ],
)
def test_a_kept_loop_places_a_followed_change_where_its_rounds_written_out_do(
    rwa, schedule, kernel, args
):
    psi0 = np.outer(_fock(2, 0), _fock(2, 0).conj())
    found = []
    for threshold in (0, 1_000_000):
        rwa["calls"].clear()
        rwa["starts"].clear()
        pulse.simulate(_records(kernel, schedule, threshold, *args), initial_state=psi0)
        found.append(
            [(start, _off_lab(start, phase), hz) for start, phase, hz in _pump_phases(rwa)]
        )
    kept, written_out = found
    assert len(kept) == len(written_out) == 3
    for (s0, p0, f0), (s1, p1, f1) in zip(kept, written_out, strict=True):
        assert s0 == pytest.approx(s1)
        assert p0 == pytest.approx(p1, abs=1e-9)
        assert f0 == pytest.approx(f1, rel=1e-12)


# Kept loops in a row, each round a storage drive, a sync of three lines, a
# Z on the storage and a pump. The first pump of the first loop makes the
# pump tone, so that loop is written out and the next is kept; with a pump
# before the loops, every loop is kept.


@pulse.kernel
def pumped_loops_after_one(s, b, rounds: int):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    p = get_coupling_line(s, b)
    for _ in range(rounds):
        drive(ds, square(16, 0.1))
        sync(ds, db, p)
        shift_phase(ds.tone, 0.1)
        drive(p, square(16, 0.1), tone=p.tone)
    for _ in range(rounds):
        drive(ds, square(16, 0.1))
        sync(ds, db, p)
        shift_phase(ds.tone, 0.1)
        drive(p, square(16, 0.1), tone=p.tone)


@pulse.kernel
def pumped_loops_all_kept(s, b, rounds: int):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    p = get_coupling_line(s, b)
    drive(p, square(16, 0.1), tone=p.tone)
    for _ in range(rounds):
        drive(ds, square(16, 0.1))
        sync(ds, db, p)
        shift_phase(ds.tone, 0.1)
        drive(p, square(16, 0.1), tone=p.tone)
    for _ in range(rounds):
        drive(ds, square(16, 0.1))
        sync(ds, db, p)
        shift_phase(ds.tone, 0.1)
        drive(p, square(16, 0.1), tone=p.tone)
    for _ in range(rounds):
        drive(ds, square(16, 0.1))
        sync(ds, db, p)
        shift_phase(ds.tone, 0.1)
        drive(p, square(16, 0.1), tone=p.tone)


@pulse.kernel
def pumped_rounds_that_differ(s, b, rounds: int):
    # The storage and the pump take rounds of other lengths, and the Z
    # after the measured arm is where the storage's drive ends in the first
    # round but where the pump's ends in the others.
    ds = get_drive_line(s)
    get_drive_line(b)
    r = get_readout_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(rounds):
        shift_frequency(ds.tone, 1.0e5)
        drive(p, square(60, 1.0), tone=t)
        drive(ds, square(20, 0.05))
        if readout(r, square(64, 0.05)):
            shift_phase(ds.tone, 0.2)
            drive(p, square(40, 1.0), tone=t)
        shift_phase(ds.tone, 0.3)


def _unplaced(kernel, rounds, schedule="asap"):
    qs = _system()
    text = (
        pulse.compile(kernel, quantum_system=qs, schedule=schedule, unroll_threshold=0)
        .lower(qs.qudits[0], qs.qudits[1], rounds)
        .mlir()
    )
    return text.count("scf.for"), re.findall(r'pulse.unplaced = "([^"]*)"', text)


@pytest.mark.parametrize("rounds", [2, 63, 64, 66, 70, 200])
def test_a_pumped_kept_loop_after_another_is_placed_at_any_length(rounds):
    # The Z's line in the second loop is free where the first loop's syncs
    # leave it: 64 or more of them in a row were once not followed back.
    loops, unplaced = _unplaced(pumped_loops_after_one, rounds)
    assert loops == 1
    assert unplaced == []


@pytest.mark.parametrize("rounds", [2, 64, 70, 200, 5000, 1_000_000])
def test_pumped_kept_loops_in_a_row_are_placed_at_any_length(rounds):
    loops, unplaced = _unplaced(pumped_loops_all_kept, rounds)
    assert loops == 3
    assert unplaced == []


@pytest.mark.parametrize("rounds", [3, 64, 200, 1_000_000])
def test_a_kept_loop_whose_rounds_place_a_z_at_other_times_is_refused(rounds):
    loops, unplaced = _unplaced(pumped_rounds_that_differ, rounds)
    assert loops == 1
    assert unplaced == [
        f"in a kept loop of {rounds - 1} rounds, where the rounds written out place it "
        "at other times in some rounds"
    ]


def _deep(depth: int, body: list[str]):
    """A kernel of a chain of *depth* kept loops, the outermost of the
    kernel's rounds and the others of 2, around *body*, after a pump."""
    lines = [
        "def deep(s, b, rounds: int):",
        "    ds = get_drive_line(s)",
        "    db = get_drive_line(b)",
        "    r = get_readout_line(b)",
        "    p = get_coupling_line(s, b)",
        "    t = p.tone",
        "    drive(p, square(16, 0.1), tone=t)",
    ]
    pad = "    "
    for level in range(depth):
        lines.append(pad + ("for _ in range(rounds):" if level == 0 else "for _ in range(2):"))
        pad += "    "
    source = "\n".join(lines + [pad + line for line in body]) + "\n"
    name = f"<deep {depth} {len(body)}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope: dict = {}
    exec(compile(source, name, "exec"), globals(), scope)
    return pulse.kernel(scope["deep"])


_SYNCED_PUMPED_ROUND = [
    "drive(ds, square(16, 0.1))",
    "sync(ds, db, p)",
    "shift_phase(ds.tone, 0.1)",
    "drive(p, square(16, 0.1), tone=t)",
]

_ROUND_THAT_DIFFERS = [
    "shift_frequency(ds.tone, 1.0e5)",
    "drive(p, square(60, 1.0), tone=t)",
    "drive(ds, square(20, 0.05))",
    "if readout(r, square(64, 0.05)):",
    "    shift_phase(ds.tone, 0.2)",
    "    drive(p, square(40, 1.0), tone=t)",
    "shift_phase(ds.tone, 0.3)",
]


@pytest.mark.parametrize("depth", [8, 12])
@pytest.mark.parametrize("rounds", [2, 1000, 1_000_000])
def test_a_pumped_round_deep_in_kept_loops_is_placed(depth, rounds):
    # The buffer line is carried only through the syncs of the three lines:
    # 8 or more loops deep, it was once found round by round.
    loops, unplaced = _unplaced(_deep(depth, _SYNCED_PUMPED_ROUND), rounds)
    assert loops == depth
    assert unplaced == []


@pytest.mark.parametrize("rounds", [2, 1000])
def test_rounds_that_differ_deep_in_kept_loops_are_refused(rounds):
    loops, unplaced = _unplaced(_deep(8, _ROUND_THAT_DIFFERS), rounds)
    assert loops == 8
    assert unplaced == [
        "in a kept loop of 2 rounds (inside 7 other loops), where its line is not free at one "
        "time in each round, so it has no one place in each round that the rounds written out "
        "give it"
    ]


def test_a_z_on_tones_a_kept_loop_swaps_each_round_is_refused_at_any_length():
    # test/Dialect/Pulse/swapped_tones_in_kept_loops.mlir, at 3 to 40
    # rounds: an inner kept loop passes two tones round to round in swapped
    # places, so what it carries alternates from round to round; the Z on
    # the carried tone is refused at every length, by a walk of the rounds
    # where they are few and by sets of rounds where they are many.
    import shutil
    import subprocess
    from pathlib import Path

    driver = Path(pulse.__file__).parent.parent.parent / "bin" / "cudaq-pulse-opt"
    found = str(driver) if driver.exists() else shutil.which("cudaq-pulse-opt")
    if found is None:
        pytest.skip("cudaq-pulse-opt is neither in the build tree nor on PATH")
    source = (
        Path(__file__).resolve().parents[2]
        / "test"
        / "Dialect"
        / "Pulse"
        / "swapped_tones_in_kept_loops.mlir"
    ).read_text()
    for rounds in range(3, 41):
        text = source.replace(
            "%c3 = arith.constant 40 : index", f"%c3 = arith.constant {rounds} : index"
        )
        out = subprocess.run(
            [found, "--pulse-frame-changes"],
            input=text,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
        refused = [
            line.split(" = ", 1)[0].strip()
            for line in out.splitlines()
            if "written out place it at other times in some rounds" in line
        ]
        assert refused == ["%38"], (rounds, refused)


@pytest.mark.parametrize("kernel", [pumped_loops_after_one, pumped_loops_all_kept])
@pytest.mark.parametrize("rounds", [66, 70])
def test_pumped_kept_loops_give_the_pumps_their_rounds_written_out_do(records_only, kernel, rounds):
    written = _outcome(records_only, kernel, "asap", 1_000_000, (rounds,))
    kept = _outcome(records_only, kernel, "asap", 0, (rounds,))
    assert not isinstance(written, CompilationError), written
    assert not isinstance(kept, CompilationError), kept
    assert _same_records(kept, written)


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_a_z_storage_and_pump_round_follows_under_every_schedule(rwa, schedule):
    psi0 = np.outer(_fock(2, 0), _fock(2, 0).conj())
    pulse.simulate(_records(z_pump_storage_sync, schedule, 0, 0.3), initial_state=psi0)
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([0.0, 20.0, 40.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        [0.6, 1.2, 1.8], abs=1e-9
    )


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("threshold", [0, 1_000_000])
def test_a_z_after_a_sync_turns_only_the_pumps_after_the_sync(rwa, schedule, threshold):
    # Round k's Z is placed where its sync meets, at the end of round k's
    # pump: it turns the later pumps by 2 theta each, never its own.
    psi0 = np.outer(_fock(2, 0), _fock(2, 0).conj())
    pulse.simulate(_records(pump_sync_z_storage, schedule, threshold, 0.3, 40), initial_state=psi0)
    pumps = _pump_phases(rwa)
    assert [start for start, _, _ in pumps] == pytest.approx([0.0, 20.0, 40.0])
    assert [_off_lab(start, phase) for start, phase, _ in pumps] == pytest.approx(
        [0.0, 0.6, 1.2], abs=1e-9
    )


# Random pump-tone programs: kept loops (single and nested), measured arms,
# syncs of several lines, phase and frequency changes of both qudits'
# drive tones before and after pumps. Each compiles kept and written out
# under every schedule policy: the pumps' records are the same, or the kept
# form is refused by name; never a silent difference.

_LINES = ("ds", "db", "p", "r")


def _random_statements(rng, depth, armed, count):
    out = []
    for _ in range(count):
        roll = rng.random()
        if roll < 0.12 and depth < 2:
            body = _random_statements(rng, depth + 1, armed, rng.randint(2, 5))
            out.append((f"for _ in range({rng.choice((2, 3))}):", body))
        elif roll < 0.2 and not armed:
            body = _random_statements(rng, depth, True, rng.randint(1, 3))
            out.append(("if readout(r, square(64, 0.05)):", body))
        elif roll < 0.4:
            amplitude = rng.choice((0.5, 1.0))
            out.append(f"drive(p, square({rng.choice((20, 40, 60))}, {amplitude}), tone=t)")
        elif roll < 0.5:
            line, amplitude = rng.choice((("ds", 0.05), ("db", 0.02)))
            out.append(f"drive({line}, square({rng.choice((20, 40, 60))}, {amplitude}))")
        elif roll < 0.68:
            tone = rng.choice(("ds", "db"))
            out.append(f"shift_phase({tone}.tone, {rng.choice((0.1, 0.2, 'x', 'y'))})")
        elif roll < 0.74:
            tone = rng.choice(("ds", "db"))
            out.append(f"shift_frequency({tone}.tone, {rng.choice((1.0e5, -2.0e5))})")
        elif roll < 0.92:
            lines = rng.sample(_LINES, rng.randint(2, 4))
            out.append(f"sync({', '.join(lines)})")
        else:
            out.append(f"wait({rng.choice(_LINES)}, {rng.choice((10, 20))})")
    return out


def _source(statements, indent):
    text = []
    for statement in statements:
        if isinstance(statement, tuple):
            head, body = statement
            text.append(" " * indent + head)
            text.extend(_source(body, indent + 4))
        else:
            text.append(" " * indent + statement)
    return text


def _kernel(text, name):
    source = (
        "def program(s, b, x: float, y: float):\n"
        "    ds = get_drive_line(s)\n"
        "    db = get_drive_line(b)\n"
        "    r = get_readout_line(b)\n"
        "    p = get_coupling_line(s, b)\n"
        "    t = p.tone\n" + text + "\n"
    )
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    space: dict = {}
    exec(compile(source, name, "exec"), globals(), space)
    return pulse.kernel(space["program"]), source


def _random_program(seed):
    """A kernel (s, b) of random statements with a kept loop and a pump in
    it, its source, and the kernel without its phase and frequency changes
    (the same timeline)."""
    rng = random.Random(seed)
    while True:
        statements = _random_statements(rng, 0, False, rng.randint(3, 6))
        text = "\n".join(_source(statements, 4))
        if "for _" in text and "tone=t" in text and "shift_" in text:
            break
    kernel, source = _kernel(text, f"<pump program {seed}>")
    unchanged = "\n".join(
        line.split("shift_")[0] + "pass" if "shift_" in line else line for line in text.splitlines()
    )
    plain, _ = _kernel(unchanged, f"<pump program {seed} without changes>")
    return kernel, source, plain


def _pump_records(rwa, clock_ghz):
    """Each pumped pulse's (start ns, end ns, tone phase off the lab, tone
    Hz, amplitude), each path's; pulses one after the other at one tone and
    amplitude as one (the written-out rounds' pulses can be fused)."""
    found = sorted(
        {
            (
                round(start, 6),
                round(start + len(amplitudes) / clock_ghz, 6),
                round(_off_lab(start, phase), 9),
                round(hz, 3),
                round(complex(amplitudes[0]).real, 9),
            )
            for (_, hz, phase, _, amplitudes), start in zip(
                rwa["calls"], rwa["starts"], strict=True
            )
        }
    )
    merged: list = []
    for record in found:
        if merged:
            start, end, phase, hz, amplitude = merged[-1]
            # Where the last pulse's tone is at this one's start.
            gained = 2.0 * math.pi * (hz - 2.0e9) * 1.0e-9 * (record[0] - start)
            turn = (phase + gained - record[2] + math.pi) % (2.0 * math.pi) - math.pi
            if end == record[0] and abs(turn) < 1e-7 and (hz, amplitude) == record[3:]:
                merged[-1] = (start, record[1], phase, hz, amplitude)
                continue
        merged.append(record)
    return merged


def _same_records(a, b):
    if len(a) != len(b):
        return False
    for (s0, e0, p0, f0, a0), (s1, e1, p1, f1, a1) in zip(a, b, strict=True):
        turn = (p0 - p1 + math.pi) % (2.0 * math.pi) - math.pi
        if abs(s0 - s1) > 1e-6 or abs(e0 - e1) > 1e-6 or abs(turn) > 1e-7:
            return False
        if abs(f0 - f1) > 1e-3 or abs(a0 - a1) > 1e-9:
            return False
    return True


@pytest.fixture
def records_only(rwa, monkeypatch):
    """Simulation that maps each interval's pulses (the pumps' records) and
    leaves the state as it was: the records do not depend on it. The
    measured arms are both taken from a state with the buffer at 0 and 1."""

    def mapped_only(self, state, entries, t0, t1):
        with self.lock:
            self.module.set_attributes(
                self.base, _simulate._interval_attributes(entries, t0, t1, 1)
            )
            program = self.module.operator_program(self.arguments)
        # Each pulse's term: its start and size.
        for term in program[1]:
            params = term[3]
            if isinstance(params, (list, tuple)) and params:
                rwa["terms"].append((round(float(params[0]), 6), len(params)))
        return state

    monkeypatch.setattr(_coupled._MappingBackend, "evolve", mapped_only)
    rwa["terms"] = []
    return rwa


_PATH = "no outcome on the path"


def _outcome(rwa, kernel, schedule, threshold, args=(0.3, -0.25)):
    """The pump records of *kernel* compiled under *schedule* with
    *threshold*, or the CompilationError that refuses it."""
    rwa["calls"].clear()
    rwa["starts"].clear()
    rwa.setdefault("terms", []).clear()
    qs = _system()
    rho0 = 0.5 * (
        np.outer(_fock(2, 0), _fock(2, 0).conj()) + np.outer(_fock(2, 1), _fock(2, 1).conj())
    )
    try:
        options = {} if threshold is None else {"unroll_threshold": threshold}
        lowered = pulse.compile(kernel, quantum_system=qs, schedule=schedule, **options).lower(
            qs.qudits[0], qs.qudits[1], *args
        )
        pulse.simulate(lowered, initial_state=rho0)
    except CompilationError as error:
        return error
    except RuntimeError as error:
        # On main, simulating a kept loop with a measured arm in a program
        # with a coupling line and float arguments stops here.
        if "no outcome on pulse.path" not in str(error):
            raise
        return _PATH
    return _pump_records(rwa, qs.clock_ghz)


def _timeline(rwa, kernel, schedule, threshold):
    """The pumps' times and every pulse's term (start, size) of *kernel*."""
    records = _outcome(rwa, kernel, schedule, threshold)
    if not isinstance(records, list):
        return str(records), []
    return sorted({(start, end) for start, end, *_ in records}), sorted(set(rwa["terms"]))


def _compare_random_programs(rwa, seeds):
    """How many of the programs of *seeds*, each under the four policies,
    give the same pumps kept and written out, are refused kept by name, are
    refused both ways, or play their pulses at other times kept than written
    out (a kept loop's rounds take one period on every line, and pulses one
    after the other written out can be fused), or stop with an error (as
    main does at a kept loop's measured arm with float arguments): those are
    not compared."""
    counts = dict.fromkeys(("same", "refused", "both", "retimed", "unsimulated"), 0)
    for seed in seeds:
        kernel, source, plain = _random_program(seed)
        for schedule in ("asap", "alap", "rcp", "alap_rcp"):
            written = _outcome(rwa, kernel, schedule, 1_000_000)
            kept = _outcome(rwa, kernel, schedule, 0)
            if _PATH in (written, kept):
                counts["unsimulated"] += 1
                continue
            refusal = isinstance(kept, CompilationError)
            if refusal and isinstance(written, CompilationError):
                counts["both"] += 1
                continue
            if refusal and "qudit" in str(kept) and "sync its line" in str(kept):
                counts["refused"] += 1
                continue
            if not refusal and not isinstance(written, CompilationError):
                if _same_records(kept, written):
                    counts["same"] += 1
                    continue
                # The changes can move pulses too (they keep pulses apart
                # that would be fused).
                if {r[:2] for r in kept} != {r[:2] for r in written}:
                    counts["retimed"] += 1
                    continue
            # Any other outcome holds only where the kept loop moves the pumps.
            timeline = [_timeline(rwa, plain, schedule, t) for t in (1_000_000, 0)]
            assert timeline[0] != timeline[1], (
                schedule,
                source,
                kept,
                written,
            )
            counts["retimed"] += 1
    return counts


def test_random_pump_programs_kept_and_written_out_agree_or_are_refused(records_only):
    counts = _compare_random_programs(records_only, range(40))
    assert sum(counts.values()) == 160
    assert counts["same"] >= 40


@pytest.mark.level2
@pytest.mark.parametrize("block", range(20))
def test_many_random_pump_programs_kept_and_written_out_agree_or_are_refused(records_only, block):
    _compare_random_programs(records_only, range(1000 + 25 * block, 1025 + 25 * block))


@pulse.kernel
def sync_of_four_lines(s, b, x: float, y: float):
    # A sync of the storage, buffer, coupling and readout lines, then Zs on
    # both qudits: the Zs turn the pumps after the sync, under every policy.
    ds = get_drive_line(s)
    db = get_drive_line(b)
    r = get_readout_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(3):
        drive(p, square(40, 1.0), tone=t)
        drive(db, square(60, 0.02))
        sync(ds, db, p, r)
        shift_phase(ds.tone, x)
        shift_phase(db.tone, y)
        drive(ds, square(20, 0.05))


@pulse.kernel
def synced_in_an_inner_loop(s, b, x: float, y: float):
    # The inner rounds' syncs and Zs, then a Z and the storage in the outer.
    ds = get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(2):
        for _ in range(2):
            drive(p, square(40, 1.0), tone=t)
            sync(ds, p)
            shift_phase(ds.tone, x)
        shift_phase(ds.tone, y)
        drive(ds, square(20, 0.05))


@pulse.kernel
def synced_after_a_measured_pump(s, b, x: float, y: float):
    # The coupling line's length depends on a measurement before the sync.
    ds = get_drive_line(s)
    get_drive_line(b)
    r = get_readout_line(b)
    p = get_coupling_line(s, b)
    t = p.tone
    for _ in range(2):
        drive(p, square(40, 1.0), tone=t)
        sync(p, r)
        if readout(r, square(64, 0.05)):
            drive(p, square(40, 0.7), tone=t)
        sync(ds, p)
        shift_phase(ds.tone, x)
        drive(ds, square(20, 0.05))


@pytest.mark.parametrize("threshold", [0, None])
@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize(
    "kernel", [sync_of_four_lines, synced_in_an_inner_loop, synced_after_a_measured_pump]
)
def test_a_kept_loop_after_a_sync_gives_the_pumps_its_rounds_written_out_do(
    records_only, schedule, kernel, threshold
):
    written = _outcome(records_only, kernel, schedule, 1_000_000)
    kept = _outcome(records_only, kernel, schedule, threshold)
    assert not isinstance(written, CompilationError), written
    assert not isinstance(kept, CompilationError), kept
    assert _same_records(kept, written), (kept, written)
