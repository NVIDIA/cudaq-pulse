# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit with a carrier per transition, against closed forms.

A qudit of three or more levels that gives neither a frequency nor an
anharmonicity (``PhysicalQudit(i, None, ...)``) has no ladder: each
transition has a carrier of its own, its tone (``line.tones[(i, j)]``,
``line.tone`` for (0, 1)) is at an offset from that carrier, and it drives
that transition alone with matrix element 1. So each transition is a
two-level Rabi problem at the qudit's drive scale, and a sequence of them is
a product of two-level rotations.
"""

import ast
import copy
import json
import math
import pickle
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import (
    DispersiveReadout,
    DragPulse,
    Drive,
    Offset,
    OscillatorModel,
    PhysicalQudit,
    ReadoutCrosstalk,
    ResidualZZ,
    TransmonModel,
)

# Rad/ns at amplitude 1: a pi on any transition in 50 ns.
SCALE = math.pi / 50
# The step that keeps the integrator's error below the tolerance.
DT_NS = 0.05
TOLERANCE = 1e-6


def _system(levels=3, alpha=None, frequency=None, t1_us=0.0, t2_star_us=0.0, **qudit):
    return pulse.quantum_system(
        name="carriers",
        clock_ghz=1.0,
        qudits={
            0: PhysicalQudit(
                0,
                frequency,
                t1_us,
                t2_star_us,
                anharmonicity_hz=alpha,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                **qudit,
            )
        },
        model=TransmonModel(levels={0: levels}),
    )


def _populations(qs, kernel, *args, start=0, levels=None, **options):
    d = levels or qs.model.levels_of(0)
    state = np.zeros(d, dtype=complex)
    state[start] = 1.0
    lowered = pulse.compile(kernel, quantum_system=qs).lower(qs.qudits[0], *args)
    result = pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS, levels=levels, **options)
    return np.real(np.diag(result.density_matrix)), result.density_matrix


def _rabi(transition):
    if transition == (0, 1):

        @pulse.kernel
        def own(q, t: int, a: float):
            drive(get_drive_line(q), square(t, a))

        return own

    @pulse.kernel
    def other(q, t: int, a: float):
        d = get_drive_line(q)
        drive(d, square(t, a), tone=d.tones[transition])

    return other


@pytest.mark.parametrize("transition", [(0, 1), (1, 2), (0, 2)], ids=["01", "12", "02"])
@pytest.mark.parametrize("t", [20, 50, 85])
def test_each_transition_rabis_alone_at_the_drive_scale(transition, t):
    lower, upper = transition
    amplitude = 0.7
    p, _ = _populations(_system(), _rabi(transition), t, amplitude, start=lower)
    angle = SCALE * amplitude * t
    expected = np.zeros(3)
    expected[lower] = math.cos(angle / 2) ** 2
    expected[upper] = math.sin(angle / 2) ** 2
    assert np.max(np.abs(p - expected)) < TOLERANCE


def test_a_ladder_of_pi_pulses_climbs_one_level_at_a_time():
    @pulse.kernel
    def climb(q):
        d = get_drive_line(q)
        drive(d, square(50, 1.0))
        drive(d, square(50, 1.0), tone=d.tones[(1, 2)])
        drive(d, square(25, 1.0), tone=d.tones[(2, 3)])

    p, _ = _populations(_system(levels=4), climb)
    # pi, pi, then pi / 2: half at level 2, half at level 3.
    assert np.max(np.abs(p - [0.0, 0.0, 0.5, 0.5])) < TOLERANCE


def test_a_detuned_transition_tone_rabis_at_the_generalized_rate():
    detuning_hz = 4.0e6

    @pulse.kernel
    def detuned(q, t: int):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        set_frequency(tone, detuning_hz)
        drive(d, square(t, 1.0), tone=tone)

    for t in (30, 70):
        p, _ = _populations(_system(), detuned, t, start=1)
        omega, delta = SCALE, 2 * math.pi * detuning_hz * 1e-9
        rate = math.hypot(omega, delta)
        p2 = (omega / rate) ** 2 * math.sin(rate * t / 2) ** 2
        assert np.max(np.abs(p - [0.0, 1.0 - p2, p2])) < TOLERANCE


def test_each_transition_tone_keeps_its_own_phase():
    # X90 - phase phi - X90 on 1-2 from |1>: P2 = cos^2(phi / 2); a phase
    # on the 0-1 tone between them changes nothing.
    @pulse.kernel
    def ramsey(q, phi: float):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        drive(d, square(25, 1.0), tone=tone)
        shift_phase(tone, phi)
        shift_phase(d.tone, 1.0)
        drive(d, square(25, 1.0), tone=tone)

    for phi in (0.0, 1.1, math.pi):
        p, _ = _populations(_system(), ramsey, phi, start=1)
        p2 = math.cos(phi / 2) ** 2
        assert np.max(np.abs(p - [0.0, 1.0 - p2, p2])) < TOLERANCE


def _evolve(segments, d=3):
    # Each segment (lower, upper, amplitude, ns, phase) driven on its own:
    # H = Omega / 2 (e^{-i phase} |upper><lower| + h.c.), Omega = SCALE *
    # amplitude, the phase convention of a two-level qubit's tone.
    psi = np.zeros(d, dtype=complex)
    psi[0] = 1.0
    for lower, upper, amplitude, ns, phase in segments:
        h = np.zeros((d, d), dtype=complex)
        h[upper, lower] = 0.5 * SCALE * amplitude * np.exp(-1j * phase)
        h[lower, upper] = np.conj(h[upper, lower])
        w, v = np.linalg.eigh(h)
        psi = (v * np.exp(-1j * w * ns)) @ v.conj().T @ psi
    return np.outer(psi, psi.conj())


@pytest.mark.parametrize(("p1", "p2"), [(0.7, 1.3), (math.pi / 2, -0.4)])
def test_phases_across_transitions_give_numpy_s_density_matrix(p1, p2):
    # X90 on 0-1, X90 on 1-2 at phase p1, X90 on 0-1 at phase p2, then a
    # part-pulse on 1-2: the whole density matrix, so the sign of each
    # tone's y quadrature counts, not only populations of one transition.
    @pulse.kernel
    def phases(q, p1: float, p2: float):
        d = get_drive_line(q)
        u = d.tones[(1, 2)]
        drive(d, square(25, 1.0))
        shift_phase(u, p1)
        drive(d, square(25, 1.0), tone=u)
        shift_phase(d.tone, p2)
        drive(d, square(25, 1.0))
        drive(d, square(19, 0.6), tone=u)

    _, rho = _populations(_system(), phases, p1, p2)
    expected = _evolve(
        [(0, 1, 1.0, 25, 0.0), (1, 2, 1.0, 25, p1), (0, 1, 1.0, 25, p2), (1, 2, 0.6, 19, p1)]
    )
    assert np.max(np.abs(rho - expected)) < TOLERANCE


def _measured(*body):
    head = (
        "@pulse.kernel\n"
        "def k(q):\n"
        "    a = get_drive_line(q)\n"
        "    m = readout(get_readout_line(q), square(40, 0.05))\n"
    )
    scope = {"pulse": pulse}
    exec(head + "".join(f"    {line}\n" for line in body), scope)  # noqa: S102
    return scope["k"]


@pytest.mark.parametrize("after", ["shift_phase(t, 0.5)", "set_frequency(t, 1.0e6)"])
def test_a_name_the_arms_bind_to_two_transitions_tones_is_refused(after):
    # Both tones start at 0 Hz with phase 0: only their transitions tell
    # them apart, so a change after the if must not act on one merged tone.
    qs = _system()
    kernel = _measured(
        "if m:", "    t = a.tones[(1, 2)]", "else:", "    t = a.tones[(0, 2)]", after
    )
    with pytest.raises(pulse.CompilationError) as raised:
        pulse.compile(kernel, quantum_system=qs).lower(qs.qudits[0])
    assert str(raised.value).startswith(
        "after this if, t holds one tone when the measurement is set and another when it is not"
    )
    # The same transition in both arms is one tone.
    same = _measured("if m:", "    t = a.tones[(1, 2)]", "else:", "    t = a.tones[(1, 2)]", after)
    pulse.compile(same, quantum_system=qs).lower(qs.qudits[0])


def test_a_kept_loop_drives_a_transition_tone_as_its_rounds_written_out():
    @pulse.kernel
    def kept(q):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        for _ in range(5):
            drive(d, square(7, 1.0), tone=tone)
            shift_phase(tone, 0.4)

    @pulse.kernel
    def written(q):
        d = get_drive_line(q)
        tone = d.tones[(1, 2)]
        drive(d, square(7, 1.0), tone=tone)
        shift_phase(tone, 0.4)
        drive(d, square(7, 1.0), tone=tone)
        shift_phase(tone, 0.4)
        drive(d, square(7, 1.0), tone=tone)
        shift_phase(tone, 0.4)
        drive(d, square(7, 1.0), tone=tone)
        shift_phase(tone, 0.4)
        drive(d, square(7, 1.0), tone=tone)
        shift_phase(tone, 0.4)

    _, rho_kept = _populations(_system(), kept, start=1)
    _, rho_written = _populations(_system(), written, start=1)
    assert np.max(np.abs(rho_kept - rho_written)) < 1e-12
    assert rho_kept[0, 0].real < 1e-12


def test_a_transition_calibration_is_a_pi_at_matrix_element_one():
    qs = _system(
        calibrations={
            pulse.gates.X: DragPulse(duration_ns=40.0, sigma_ns=10.0),
            (pulse.gates.X, (1, 2)): DragPulse(duration_ns=40.0, sigma_ns=10.0),
        }
    )
    published = qs.qudits[0].get_calibration(pulse.gates.X)
    assert qs.qudits[0].get_calibration(pulse.gates.X, (1, 2)) == published

    @pulse.kernel
    def x_then_ef(q):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.X))
        drive(d, d.get_calibration(pulse.gates.X, (1, 2)), tone=d.tones[(1, 2)])

    p, _ = _populations(qs, x_then_ef)
    assert np.max(np.abs(p - [0.0, 0.0, 1.0])) < 1e-4


def test_a_qudit_with_a_ladder_is_as_before():
    # With an anharmonicity, the 1-2 tone drives the ladder: sqrt(2) on 1-2.
    @pulse.kernel
    def pi_then_ef(q):
        d = get_drive_line(q)
        drive(d, square(50, 1.0))
        drive(d, square(50, 1.0), tone=d.tones[(1, 2)])

    p, _ = _populations(_system(alpha=-2e8), pi_then_ef)
    assert p[2] == pytest.approx(math.sin(math.pi * math.sqrt(2) / 2) ** 2, abs=1e-2)
    # A stated frequency, or an offset, still needs the anharmonicity.
    for frequency in (5e9, Offset(0.0)):
        with pytest.raises(pulse.InvalidValueError, match="gives no anharmonicity_hz"):
            _ = _system(frequency=frequency).transition_freq
        stated = _system(frequency=frequency)
        with pytest.raises(pulse.InvalidValueError, match="gives no anharmonicity_hz"):
            pulse.compile(_rabi((1, 2)), quantum_system=stated).lower(stated.qudits[0], 10, 1.0)
    # An oscillator's levels stay a ladder: its tones say no transition.
    oscillator = pulse.quantum_system(
        name="mode",
        clock_ghz=1.0,
        qudits={0: PhysicalQudit(0, None, 0.0, 0.0, drive=Drive(amplitude_scale_rad_per_ns=SCALE))},
        model=OscillatorModel(levels={0: 3}),
    )
    assert type(oscillator.model.transitions_hz(oscillator.physical_qudits[0], 3)) is dict
    p, _ = _populations(oscillator, _rabi((0, 1)), 50, 1.0)
    assert p[2] > 0.1


def test_the_system_reads_back_and_its_tones_are_at_their_carriers():
    qs = _system()
    assert qs.transition_freq[0, 0, 1] == qs.transition_freq[0, 1, 2] == 0.0
    assert pulse.QuantumSystem.from_dict(qs.as_dict()) == qs
    assert pulse.QuantumSystem.from_dict(qs.as_dict()).fingerprint == qs.fingerprint
    assert pickle.loads(pickle.dumps(qs)) == qs
    assert qs.fingerprint != _system(alpha=-2e8).fingerprint


def test_the_export_refuses_a_transition_tone_and_takes_the_line_tone():
    qs = _system()
    lowered = pulse.compile(_rabi((1, 2)), quantum_system=qs).lower(qs.qudits[0], 10, 1.0)
    for version in (1, 2):
        with pytest.raises(
            pulse.UnsupportedError, match=r"tone of transition \(1, 2\) of a qudit with a carrier"
        ):
            lowered.export_to_controller(version=version)
    # A pickled program keeps its tones' transitions.
    copy = pickle.loads(pickle.dumps(lowered))
    with pytest.raises(pulse.UnsupportedError, match="carrier per transition"):
        copy.export_to_controller(version=2)
    state = np.array([0.0, 1.0, 0.0])
    assert np.array_equal(
        pulse.simulate(copy, initial_state=state).density_matrix,
        pulse.simulate(lowered, initial_state=state).density_matrix,
    )
    own = pulse.compile(_rabi((0, 1)), quantum_system=qs).lower(qs.qudits[0], 10, 1.0)
    program = own.export_to_controller(version=2)
    assert program["lines"][0]["native_frequencies_hz"] == [0.0]


_POINTER = (
    "state its decay per transition instead, as t1_us={(1, 0): 50.0, (2, 1): 100.0} "
    "(from, to) and t2_star_us={(0, 1): 30.0, (1, 2): 20.0} (lower, upper)"
)


@pytest.mark.parametrize(
    ("qudit", "named", "pointer"),
    [
        ({"t1_us": 20.0}, "t1_us=20.0", True),
        ({"t2_star_us": 0.5}, "t2_star_us=0.5", True),
        ({"t2_echo_us": 15.0}, "t2_echo_us=15.0", True),
        # The per-transition form states no thermal population.
        ({"thermal_population": 0.01}, "thermal_population=0.01", False),
        # Any T1 or T2 in the list, not only the first named.
        (
            {"thermal_population": 0.01, "t2_echo_us": 15.0},
            "t2_echo_us=15.0, thermal_population=0.01",
            True,
        ),
    ],
)
def test_decay_on_a_carrier_qudit_is_refused_and_points_to_its_transitions(qudit, named, pointer):
    with pytest.raises(pulse.UnsupportedError) as raised:
        _populations(_system(**qudit), _rabi((0, 1)), 10, 1.0)
    text = str(raised.value)
    assert f"no law for {named} on such a qudit" in text
    assert text.endswith(_POINTER) is pointer
    if not pointer:
        assert text.endswith(", or with two levels")
    # Two simulated levels: the 0-1 pair the values are measured on.
    p, _ = _populations(_system(**qudit), _rabi((0, 1)), 10, 1.0, levels=2)
    assert p.shape == (2,)


def test_the_pointer_s_decay_is_taken_as_copied():
    with pytest.raises(pulse.UnsupportedError) as raised:
        _populations(_system(t1_us=20.0), _rabi((0, 1)), 10, 1.0)
    pointer = str(raised.value).split("; state its decay per transition instead, as ")[1]
    t1 = ast.literal_eval(re.search(r"t1_us=(\{[^}]*\})", pointer).group(1))
    t2 = ast.literal_eval(re.search(r"t2_star_us=(\{[^}]*\})", pointer).group(1))
    qs = _system(t1_us=t1, t2_star_us=t2)

    @pulse.kernel
    def rest(q, t: int):
        wait(get_drive_line(q), t)

    t = 1000
    state = np.array([1.0, 1.0, 1.0], dtype=complex) / math.sqrt(3)
    lowered = pulse.compile(rest, quantum_system=qs).lower(qs.qudits[0], t)
    rho = pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS).density_matrix
    # Level 2 decays to 1 alone at 1 / T(2, 1); each stated pair's
    # coherence at 1 / T2*, the levels rotating at 0 Hz with their carriers.
    assert abs(rho[2, 2].real - math.exp(-t / (t1[(2, 1)] * 1e3)) / 3) < TOLERANCE
    for pair, t2_us in t2.items():
        assert abs(abs(rho[pair]) - math.exp(-t / (t2_us * 1e3)) / 3) < TOLERANCE


def test_terms_that_count_a_ladder_are_refused():
    pair = pulse.quantum_system(
        name="pair",
        clock_ghz=1.0,
        qudits={
            i: PhysicalQudit(i, None, 0.0, 0.0, drive=Drive(amplitude_scale_rad_per_ns=SCALE))
            for i in range(2)
        },
        residual_zz=[ResidualZZ((0, 1), rate_hz=1e6)],
        model=TransmonModel(levels={0: 3, 1: 3}),
    )

    @pulse.kernel
    def both(a, b):
        drive(get_drive_line(a), square(10, 1.0))
        drive(get_drive_line(b), square(10, 1.0))

    lowered = pulse.compile(both, quantum_system=pair).lower(pair.qudits[0], pair.qudits[1])
    # No decay named: no pointer to the per-transition decay.
    shift = r"no law for residual_zz\[0\] on such a qudit: .*, or with two levels$"
    with pytest.raises(pulse.UnsupportedError, match=shift):
        pulse.simulate(lowered)
    # A partner the program does not simulate shifts nothing.
    alone = pulse.compile(_rabi((0, 1)), quantum_system=pair).lower(pair.qudits[0], 10, 1.0)
    assert pulse.simulate(alone).density_matrix.shape == (3, 3)
    read = pair.replace(
        residual_zz=[],
        readout_crosstalk=[ReadoutCrosstalk(1, 0, -2e4)],
        qudits={
            i: PhysicalQudit(
                i,
                None,
                0.0,
                0.0,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                readout=DispersiveReadout(),
            )
            for i in range(2)
        },
    )
    lowered = pulse.compile(both, quantum_system=read).lower(read.qudits[0], read.qudits[1])
    with pytest.raises(pulse.UnsupportedError, match=r"no law for readout_crosstalk\[0\]"):
        pulse.simulate(lowered)
    # Two levels: no ladder to count, and no tone of transition (1, 2).
    assert pulse.simulate(lowered, levels=2).density_matrix.shape == (4, 4)
    qs = _system()
    ef = pulse.compile(_rabi((1, 2)), quantum_system=qs).lower(qs.qudits[0], 10, 1.0)
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"^the tone of transition \(1, 2\) .* drives qudit 0, simulated with 2 levels; "
        r"simulate it with the levels of that transition$",
    ):
        pulse.simulate(ef, levels=2)


def _pair(residual_zz=(), t1_us=0.0, t2_star_us=0.0, **system):
    return pulse.quantum_system(
        name="pair",
        clock_ghz=1.0,
        qudits={
            i: PhysicalQudit(
                i,
                None,
                t1_us,
                t2_star_us,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                readout=DispersiveReadout(),
            )
            for i in range(2)
        },
        residual_zz=list(residual_zz),
        model=TransmonModel(levels={0: 3, 1: 3}),
        **system,
    )


@pulse.kernel
def _both_upper(a, b, t: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(t, 1.0), tone=da.tones[(1, 2)])
    drive(db, square(t, 1.0), tone=db.tones[(1, 2)])


def _blockade_reference(rate_hz, t_ns, t1_us=()):
    """|1, 1> after both 1-2 transitions are driven for *t_ns*, with
    2 pi rate_hz |2, 2><2, 2| and the decays *t1_us* on each qudit, in
    numpy (qudit 0 the least significant digit)."""
    eye = np.eye(3)
    x = np.zeros((3, 3), complex)
    x[1, 2] = x[2, 1] = SCALE / 2
    p2 = np.diag([0.0, 0.0, 1.0])
    h = np.kron(eye, x) + np.kron(x, eye) + 2 * math.pi * rate_hz * 1e-9 * np.kron(p2, p2)
    ops = []
    for (start, end), time in dict(t1_us).items():
        c = np.zeros((3, 3), complex)
        c[end, start] = math.sqrt(1.0 / (time * 1e3))
        ops += [np.kron(eye, c), np.kron(c, eye)]
    rho = np.zeros((9, 9), complex)
    rho[4, 4] = 1.0
    steps = 5000
    dt = t_ns / steps

    def rate(r):
        out = -1j * (h @ r - r @ h)
        for c in ops:
            cd = c.conj().T
            out += c @ r @ cd - 0.5 * (cd @ c @ r + r @ cd @ c)
        return out

    for _ in range(steps):
        k1 = rate(rho)
        k2 = rate(rho + dt / 2 * k1)
        k3 = rate(rho + dt / 2 * k2)
        k4 = rate(rho + dt * k3)
        rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.real(np.diag(rho))


@pytest.mark.parametrize("t1_us", [{}, {(1, 0): 0.3, (2, 1): 0.25}], ids=["closed", "decay"])
def test_a_pair_term_that_names_levels_blocks_a_pair_of_carrier_qudits(t1_us):
    # A Rydberg-style blockade: |2, 2> shifted by 200 MHz, both 1-2 tones
    # driven from |1, 1>. A term that names its levels is a product of
    # projectors, which has a law on a qudit with a carrier per transition,
    # also beside decay stated per transition.
    decay = {"t1_us": t1_us, "t2_star_us": {}} if t1_us else {}
    pair = _pair([ResidualZZ((0, 1), rate_hz=2e8, levels=(2, 2))], **decay)
    lowered = pulse.compile(_both_upper, quantum_system=pair).lower(
        pair.qudits[0], pair.qudits[1], 50
    )
    state = np.zeros(9, dtype=complex)
    state[4] = 1.0
    rho = pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS).density_matrix
    p = np.real(np.diag(rho))
    np.testing.assert_allclose(p, _blockade_reference(2e8, 50, t1_us), atol=TOLERANCE)
    # Blocked: without the term both qudits reach level 2.
    assert p[8] < 0.01
    free = _pair(**decay)
    lowered = pulse.compile(_both_upper, quantum_system=free).lower(
        free.qudits[0], free.qudits[1], 50
    )
    p_free = np.real(
        np.diag(pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS).density_matrix)
    )
    np.testing.assert_allclose(p_free, _blockade_reference(0.0, 50, t1_us), atol=TOLERANCE)
    # The entry without levels still counts a ladder there.
    plain = _pair([ResidualZZ((0, 1), rate_hz=2e8)], **decay)
    lowered = pulse.compile(_both_upper, quantum_system=plain).lower(
        plain.qudits[0], plain.qudits[1], 50
    )
    with pytest.raises(pulse.UnsupportedError, match=r"no law for residual_zz\[0\]"):
        pulse.simulate(lowered, initial_state=state)


@pytest.mark.parametrize("stated", [False, True], ids=["levels", "levels_and_decay"])
def test_a_system_whose_carrier_qudits_name_levels_keeps_them_through_copies(stated):
    decay = (
        {"t1_us": {(1, 0): 50.0, (2, 1): 100.0}, "t2_star_us": {(0, 1): 30.0, (1, 2): 20.0}}
        if stated
        else {}
    )
    named = [ResidualZZ((0, 1), rate_hz=2e8, levels=(2, 2))]
    crosstalk = [ReadoutCrosstalk(1, 0, -2e4)]
    for qs in (_pair(named, **decay), _pair(named, **decay).replace(readout_crosstalk=crosstalk)):
        assert qs.fingerprint not in {
            _pair(**decay).fingerprint,
            _pair([ResidualZZ((0, 1), rate_hz=2e8, levels=(1, 2))], **decay).fingerprint,
        }
        if stated:
            assert qs.fingerprint != _pair(named).fingerprint
        for again in (
            pickle.loads(pickle.dumps(qs)),
            copy.deepcopy(qs),
            qs.replace(name="pair"),
            pulse.QuantumSystem.from_dict(json.loads(json.dumps(qs.as_dict()))),
        ):
            assert again == qs and again.fingerprint == qs.fingerprint
            assert type(again) is type(qs)
            assert again.residual_zz[0].levels == (2, 2)
            if stated:
                assert again.t1_times[0] == decay["t1_us"]


def test_a_tone_above_the_simulated_levels_is_an_invalid_value():
    @pulse.kernel
    def top(q):
        d = get_drive_line(q)
        drive(d, square(25, 1.0), tone=d.tones[(2, 3)])

    qs = _system(levels=4)
    lowered = pulse.compile(top, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(
        pulse.InvalidValueError, match=r"transition \(2, 3\) .* simulated with 3 levels; "
    ) as raised:
        pulse.simulate(lowered, levels=3)
    # The reason alone, without the operation it stopped at.
    assert "pulse.drive" not in str(raised.value)


def test_a_carrier_program_on_a_system_with_a_ladder_is_an_invalid_value():
    qs = _system()
    ef = pulse.compile(_rabi((1, 2)), quantum_system=qs).lower(qs.qudits[0], 10, 1.0)
    # The same qudit with an anharmonicity: a ladder, no carrier per transition.
    ladder = _system(alpha=-2e8)
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"transition \(1, 2\) .* drives qudit 0, which has a ladder in the system "
        r"simulated; simulate the program with the system it was compiled for$",
    ):
        pulse.simulate(ef, quantum_system=ladder)


def _with_ef_line(**line):
    from cudaq_pulse.controller import DriveLine

    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, DriveLine(0, name="ef", transition=(1, 2), **line)],
                readout_lines=[0],
            )
        ]
    )
    return pulse.quantum_system(
        name="carriers",
        clock_ghz=1.0,
        qudits={0: PhysicalQudit(0, None, 0.0, 0.0, drive=Drive(amplitude_scale_rad_per_ns=SCALE))},
        model=TransmonModel(levels={0: 3}),
        control_system=control,
    )


@pulse.kernel
def _ef_line_pi(q):
    drive(get_drive_line(q, line="ef"), square(50, 1.0))


@pulse.kernel
def _ef_line_tagged_pi(q):
    ef = get_drive_line(q, line="ef")
    drive(ef, square(50, 1.0), tone=ef.tones[(1, 2)])


@pulse.kernel
def _ef_line_tagged_01_pi(q):
    ef = get_drive_line(q, line="ef")
    drive(ef, square(50, 1.0), tone=ef.tones[(0, 1)])


@pytest.mark.parametrize("kernel", [_ef_line_pi, _ef_line_tagged_pi], ids=["line_tone", "tagged"])
def test_a_line_s_transition_drives_that_carrier(kernel):
    p, _ = _populations(_with_ef_line(), kernel, start=1)
    assert np.max(np.abs(p - [0.0, 0.0, 1.0])) < TOLERANCE


def test_a_tone_s_tag_wins_over_its_line_s_transition():
    p, _ = _populations(_with_ef_line(), _ef_line_tagged_01_pi, start=1)
    assert np.max(np.abs(p - [1.0, 0.0, 0.0])) < TOLERANCE


@pytest.mark.parametrize("kernel", [_ef_line_pi, _ef_line_tagged_pi], ids=["line_tone", "tagged"])
def test_a_line_s_rabi_scale_is_at_matrix_element_one_on_a_carrier(kernel):
    # The qudit's own scale is pi/50 too; a line's at half of it gives a pi/2.
    p, _ = _populations(_with_ef_line(amplitude_scale_rad_per_ns=SCALE / 2), kernel, start=1)
    assert np.max(np.abs(p - [0.0, 0.5, 0.5])) < TOLERANCE
