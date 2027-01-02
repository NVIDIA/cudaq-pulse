# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The map of a kernel that a result's process readers (``gate_error``,
``leakage``, ``pauli_error``) read, seen from the program's tones: its
figures against closed forms (a detuned wait is a Z rotation, a decaying one
amplitude damping), the tone reference against simulate's own, composition,
the labels of the Pauli errors, and what it refuses."""

from __future__ import annotations

import math
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import InvalidTypeError, InvalidValueError
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems.drift import Drift
from cudaq_pulse.runtime._map import KernelMap

from tests._tools import under_sanitizers

PI_AMP = math.pi / 20
I2 = np.eye(2)


def test_a_map_validates_its_input_state():
    identity = KernelMap(np.eye(4), (0,), (2,))
    for state, error, message in [
        ([2, 0], InvalidValueError, "norm"),
        ([[0.5, 0.2], [0.0, 0.5]], InvalidValueError, "Hermitian"),
        ([[1.1, 0.0], [0.0, -0.1]], InvalidValueError, "eigenvalue -0.1;"),
        ([["bad", 0], [0, 1]], InvalidTypeError, "convertible"),
    ]:
        with pytest.raises(error, match=message):
            identity(state)

    mixed = np.diag([0.25, 0.75])
    np.testing.assert_allclose(identity(mixed), mixed)
    np.testing.assert_allclose(identity([1, 0]), np.diag([1, 0]))


def test_a_map_counts_qudits_in_ideal_gate_errors():
    one = KernelMap(np.eye(4), (0,), (2,))
    two = KernelMap(np.eye(16), (0, 1), (2, 2))
    with pytest.raises(InvalidValueError, match="map is on 1 qudit:"):
        one.gate_error(np.eye(4))
    with pytest.raises(InvalidValueError, match="map is on 2 qudits:"):
        two.gate_error(np.eye(8))


@pytest.mark.level0
def test_ideal_gate_rejects_invalid_inputs():
    identity = KernelMap(np.eye(4), (0,), (2,))
    for ideal, error, message in (
        (None, InvalidTypeError, "a unitary matrix or a gate of pulse.gates"),
        ({}, InvalidTypeError, "a unitary matrix or a gate of pulse.gates"),
        ([[1, 0], ["a", 1]], InvalidTypeError, "a unitary matrix or a gate of pulse.gates"),
        (np.eye(3), InvalidValueError, "its ideal gate is 2 x 2"),
    ):
        for reader in (identity.gate_error, identity.pauli_error):
            with pytest.raises(error, match=message):
                reader(ideal)


@pytest.mark.parametrize(
    "ideal",
    [
        [["1", "0"], ["0", "1"]],
        np.array([[1, 0], ["1", 1]], dtype=object),
        np.array([[1, 0], [None, 1]], dtype=object),
    ],
)
def test_ideal_gate_does_not_coerce_non_numeric_entries(ideal):
    identity = KernelMap(np.eye(4), (0,), (2,))
    for reader in (identity.gate_error, identity.pauli_error):
        with pytest.raises(InvalidTypeError, match="a unitary matrix or a gate of pulse.gates"):
            reader(ideal)


def test_ideal_gate_accepts_numeric_object_arrays():
    identity = KernelMap(np.eye(4), (0,), (2,))
    ideal = np.eye(2, dtype=object)
    assert identity.gate_error(ideal) == pytest.approx(0)
    assert all(value == pytest.approx(0) for value in identity.pauli_error(ideal).values())


def _map_of(program, *args, **options):
    """The map of one run of *program* that the process readers of
    ``simulate``'s result read (``SimulationResult._process_map``)."""
    return pulse.simulate(program, *args, **options)._process_map()


def _target(t1_us=0.0, qudit_count=1, offset_hz=0.0, couplings=()):
    qudits = {
        i: PhysicalQudit(
            index=i,
            frequency_hz=5e9 + 1e8 * i + (offset_hz if i == 0 else 0.0),
            anharmonicity_hz=-2e8,
            t1_us=t1_us,
            t2_star_us=0.0,
        )
        for i in range(qudit_count)
    }
    if couplings:
        return pulse.quantum_system(name="sim", qudits=qudits, couplings=list(couplings))
    return pulse.quantum_system(name="sim", qudits=qudits)


@pulse.kernel
def idle(q, wait_ns: float):
    wait(get_drive_line(q), wait_ns * pulse.ns)


@pulse.kernel
def half(q):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def half_wait_half(q, wait_ns: float):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    wait(d, wait_ns * pulse.ns)
    drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def phase_after_half(q, phase: float):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    shift_phase(d.tone, phase)


@pulse.kernel
def idle_pair(a, b, wait_ns: float):
    wait(get_drive_line(a), wait_ns * pulse.ns)
    wait(get_drive_line(b), wait_ns * pulse.ns)


def test_a_detuned_wait_is_a_z_rotation_seen_from_the_tone():
    calibrated = _target()
    program = idle.lower(calibrated.qudits[0], 1000.0)
    theta = 2 * math.pi * 100e3 * 1e-6
    m = _map_of(program, levels=2, quantum_system=_target(offset_hz=100e3))
    assert m.qudits == (0,) and m.levels == (2,)
    assert m.leakage() == pytest.approx(0.0, abs=1e-12)
    assert m.gate_error(I2) == pytest.approx(2 * math.sin(theta / 2) ** 2 / 3, rel=1e-6)
    p = m.pauli_error(I2)
    assert list(p) == ["X", "Y", "Z"]
    assert p["Z"] == pytest.approx(math.sin(theta / 2) ** 2, rel=1e-6)
    assert p["X"] == pytest.approx(0.0, abs=1e-12) and p["Y"] == pytest.approx(0.0, abs=1e-12)
    # The rotation itself is the ideal: error 0 against it.
    rz = np.diag([1, np.exp(1j * theta)])
    assert min(m.gate_error(rz), m.gate_error(rz.conj())) == pytest.approx(0.0, abs=1e-9)
    # simulate reports no phase at all from the move; the map shows the tone's.
    plus = np.array([1, 1]) / math.sqrt(2)
    reported = pulse.simulate(
        program, levels=2, initial_state=plus, quantum_system=_target(offset_hz=100e3)
    ).density_matrix
    assert np.angle(reported[0, 1]) == pytest.approx(0.0, abs=1e-9)
    assert np.angle(m(plus)[0, 1]) == pytest.approx(theta, rel=1e-6)


def test_a_decaying_wait_is_amplitude_damping():
    t1_us, wait_ns = 20.0, 5000.0
    qs = _target(t1_us=t1_us)
    m = _map_of(idle, qs.qudits[0], wait_ns, levels=2)
    gamma = 1 - math.exp(-wait_ns / 1e3 / t1_us)
    p = m.pauli_error(I2)
    assert p["X"] == pytest.approx(gamma / 4, rel=1e-4)
    assert p["Y"] == pytest.approx(gamma / 4, rel=1e-4)
    assert p["Z"] == pytest.approx((2 - gamma - 2 * math.sqrt(1 - gamma)) / 4, rel=1e-3)
    # Of a channel that keeps the subspace: error = (2 / 3) (1 - p_I).
    assert m.gate_error(I2) == pytest.approx(2 / 3 * sum(p.values()), rel=1e-9)


def test_figures_add_up_with_leakage_counted():
    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def x_gate(q):
        d = get_drive_line(q)
        drive(d, d.get_calibration(pulse.gates.X))

    m = _map_of(x_gate, qs.qudits[4], levels=3)
    assert m.levels == (3,) and m.superoperator.shape == (9, 9)
    leak, p = m.leakage(), m.pauli_error(pulse.gates.X)
    assert 1e-5 < leak < 1e-3
    d = 2
    p_identity = 1 - leak - sum(p.values())
    assert m.gate_error(pulse.gates.X) == pytest.approx(
        (d * (1 - p_identity) + leak) / (d + 1), rel=1e-9
    )
    # A gate of pulse.gates and its matrix give the same figure.
    assert m.gate_error(pulse.gates.X) == m.gate_error(np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="read-only"):
        m.superoperator[0, 0] = 1.0


def test_maps_compose_to_the_whole_kernel():
    calibrated = _target(t1_us=30.0)
    moved = _target(t1_us=30.0, offset_hz=200e3)
    q = calibrated.qudits[0]
    whole = _map_of(half_wait_half, q, 400.0, levels=3, quantum_system=moved)
    first = _map_of(half, q, levels=3, quantum_system=moved)
    gap = _map_of(idle, q, 400.0, levels=3, quantum_system=moved)
    composed = first @ gap @ first
    np.testing.assert_allclose(composed.superoperator, whole.superoperator, atol=1e-9)
    ground = np.array([1, 0, 0])
    assert composed(ground)[1, 1].real == pytest.approx(whole(ground)[1, 1].real, abs=1e-9)
    with pytest.raises(ValueError, match="same qudits with the same levels"):
        _map_of(half, q, levels=2) @ first


def test_the_tones_phase_changes_are_part_of_the_reference():
    qs = _target()
    q = qs.qudits[0]
    plain = _map_of(phase_after_half, q, 0.0, levels=2)
    shifted = _map_of(phase_after_half, q, math.pi / 2, levels=2)
    rx = np.array([[1, -1j], [-1j, 1]]) / math.sqrt(2)
    s = np.diag([1, 1j])
    # shift_phase(pi / 2) after a pi / 2 pulse is the S gate after it.
    assert shifted.gate_error(s @ rx) == pytest.approx(plain.gate_error(rx), abs=1e-9)
    assert shifted.gate_error(s.conj().T @ rx) > 0.5


@pulse.kernel
def shifted_tone(
    q, s1: float, s2: float, s3: float, s4: float, g1: float, g2: float, g3: float, g4: float
):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    shift_frequency(d.tone, s1)
    wait(d, g1 * pulse.ns)
    shift_frequency(d.tone, s2)
    wait(d, g2 * pulse.ns)
    shift_frequency(d.tone, s3)
    wait(d, g3 * pulse.ns)
    shift_frequency(d.tone, s4)
    wait(d, g4 * pulse.ns)


_CASES = {
    "late": ([0.0, 1e6, 0.0, 0.0], [400.0, 400.0, 4.0, 4.0]),
    "late-and-back": ([0.0, 1e6, -1e6, 0.0], [400.0, 400.0, 4.0, 4.0]),
    "several": ([0.0, 1e6, -3e6, 0.5e6], [200.0, 200.0, 300.0, 100.0]),
    "at-the-start": ([2e6, 0.0, 0.0, 0.0], [600.0, 4.0, 4.0, 4.0]),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_the_tone_is_the_one_at_the_end_after_frequency_changes(case):
    shifts, gaps = _CASES[case]
    qs = _target()
    m = _map_of(shifted_tone, qs.qudits[0], *shifts, *gaps, levels=2)
    # After a pi / 2 pulse rho01 is at pi / 2; while the tone runs `offset`
    # above the qubit, the qubit falls behind it at -2 pi offset per second.
    offset, angle = 0.0, math.pi / 2
    for shift, gap in zip(shifts, gaps, strict=True):
        offset += shift
        angle -= 2 * math.pi * offset * gap * 1e-9
    rho = m(np.array([1, 0]))
    assert abs(rho[0, 1]) == pytest.approx(0.5, abs=1e-6)
    assert np.angle(rho[0, 1] * np.exp(-1j * angle)) == pytest.approx(0.0, abs=1e-6)


def test_a_closing_change_back_to_the_native_tone_changes_no_map():
    qs = _target(t1_us=30.0)
    late = _map_of(shifted_tone, qs.qudits[0], 0.0, 1e6, 0.0, 0.0, 400.0, 400.0, 4.0, 4.0, levels=2)
    back = _map_of(
        shifted_tone, qs.qudits[0], 0.0, 1e6, -1e6, 0.0, 400.0, 400.0, 4.0, 4.0, levels=2
    )
    # The closing change keeps the tone's phase: only the last 8 ns differ,
    # by the 1 MHz the qubit and tone are apart then.
    turn = np.exp(-1j * 2 * math.pi * 1e6 * 8e-9)
    rho_late, rho_back = late(np.array([1, 0])), back(np.array([1, 0]))
    assert rho_back[0, 1] == pytest.approx(rho_late[0, 1] / turn, abs=1e-6)


def test_two_qudits_label_the_first_qudit_first():
    qs = _target(qudit_count=2)
    moved = _target(qudit_count=2, offset_hz=200e3)  # only qudit 0 moves
    m = _map_of(idle_pair, qs.qudits[0], qs.qudits[1], 1000.0, levels=2, quantum_system=moved)
    p = m.pauli_error(np.eye(4))
    assert list(p) == [
        "IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ"
    ]  # fmt: skip
    theta = 2 * math.pi * 200e3 * 1e-6
    assert p["ZI"] == pytest.approx(math.sin(theta / 2) ** 2, rel=1e-6)
    assert p["IZ"] == pytest.approx(0.0, abs=1e-12)


def test_a_map_reads_the_system_at_a_drift_age():
    qs = _target()
    drift = Drift({0: {"frequency_hz": lambda v, s, w: v + 1e5 * s}}, seed=0)
    aged = drift(qs, 1 * pulse.s)  # 100 kHz above
    program = idle.lower(qs.qudits[0], 1000.0)
    from_age = _map_of(program, levels=2, quantum_system=aged)
    by_hand = _map_of(program, levels=2, quantum_system=_target(offset_hz=100e3))
    np.testing.assert_allclose(from_age.superoperator, by_hand.superoperator, atol=1e-12)


def test_a_measured_branch_is_averaged_and_a_branch_that_turns_the_tone_is_refused():
    @pulse.kernel
    def reset(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            drive(d, square(40, PI_AMP))

    @pulse.kernel
    def turned(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            shift_phase(d.tone, 1.0)

    qs = _target()
    m = _map_of(reset, qs.qudits[0], levels=2)
    # Whatever it starts in, the qubit ends in |0> when its pi / 2 is
    # undone by the outcome: here the map of a measure-and-flip.
    assert np.trace(m(np.array([1, 0]))).real == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(pulse.UnsupportedError, match="on a branch of a measurement"):
        _map_of(turned, qs.qudits[0], levels=2)


@pulse.classical(max_latency_ns=200)
def _phase_from(bits: pulse.Bits) -> float:
    return 0.5 if bits[0] else 0.0


def test_a_tone_set_by_a_value_known_at_run_time_is_refused():
    @pulse.kernel
    def answered(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        shift_phase(d.tone, _phase_from.submit([m]).result())
        drive(d, square(40, PI_AMP / 2))

    with pytest.raises(pulse.UnsupportedError, match="known only at run time"):
        _map_of(answered, _target().qudits[0], levels=2)


def test_a_map_says_what_it_cannot_take():
    qs = _target()
    m = _map_of(half, qs.qudits[0], levels=2)
    with pytest.raises(InvalidValueError, match="its ideal gate is 2 x 2"):
        m.gate_error(np.eye(4))
    with pytest.raises(InvalidValueError, match="not unitary"):
        m.gate_error(np.ones((2, 2)))
    with pytest.raises(InvalidValueError, match="no ideal unitary"):
        m.gate_error(pulse.gates.READOUT)
    with pytest.raises(InvalidTypeError, match="a unitary matrix or a gate of pulse.gates"):
        m.gate_error("x")
    with pytest.raises(InvalidTypeError, match="expects a kernel and its arguments"):
        _map_of("half")
    with pytest.raises(InvalidValueError, match=r"acts on must have shape \(2,\) or \(2, 2\)"):
        m(np.eye(3))
    assert repr(m) == "<KernelMap of qudits (0,) at levels (2,)>"


# An option the map is simulated with, checked as simulate checks it,
# before the kernel is lowered and simulated: the class and a fragment.
_WRONG_OPTIONS = {
    "integrator-on-cpu": (
        {"integrator": "magnus"},
        InvalidValueError,
        "integrator='magnus' is for backend='gpu': the CPU backend integrates with RK4",
    ),
    "integrator-unknown": ({"integrator": "rk3"}, InvalidValueError, "unknown integrator 'rk3'"),
    "integrator-not-a-string": (
        {"integrator": 4},
        InvalidTypeError,
        "integrator must be 'crank_nicolson', 'magnus', 'rk1', 'rk2' or 'rk4', got 4",
    ),
    "backend-unknown": ({"backend": "tpu"}, InvalidValueError, "unknown backend 'tpu'"),
    "backend-not-a-string": ({"backend": 3}, InvalidTypeError, "backend must be 'cpu' or 'gpu'"),
    "dephasing-unknown": ({"dephasing": "t1"}, InvalidValueError, "unknown dephasing 't1'"),
    "dephasing-not-a-string": (
        {"dephasing": None},
        InvalidTypeError,
        "dephasing must be 't2_star' or 't2_echo', got None",
    ),
}


@pytest.mark.parametrize("option", list(_WRONG_OPTIONS))
def test_the_map_options_are_checked_before_lowering(option, monkeypatch):
    options, error, message = _WRONG_OPTIONS[option]

    def unexpected_lower(*args, **kwargs):
        pytest.fail(f"simulate lowered the kernel before checking {option}")

    monkeypatch.setattr(type(half), "lower", unexpected_lower)
    with pytest.raises(error, match=re.escape(message)):
        _map_of(half, _target().qudits[0], levels=2, **options)


# ── The tone at the end, as the next pulse sees it ───────────────────────────
# Populations do not depend on the reference a state is seen in, so the map of
# a program, then the map of a probe pulse on the line's own tone, must give
# the populations of the program and the probe simulated as one.


@pulse.kernel
def probe(q):
    drive(get_drive_line(q), square(40, PI_AMP / 2))


@pulse.kernel
def virtual_z_then_drive(q, with_probe: bool):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    shift_phase(d.tone, math.pi / 2)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def shift_then_drive(q, with_probe: bool):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    shift_frequency(d.tone, 1e6)
    wait(d, 400 * pulse.ns)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 400 * pulse.ns)
    if with_probe:
        # Back at the native frequency, the probe plays as it does alone;
        # the change keeps the tone's phase.
        shift_frequency(d.tone, -1e6)
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def other_tone_then_drive(q, with_probe: bool):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP))
    drive(d, square(40, PI_AMP / 4), tone=d.tones[(1, 2)])
    shift_phase(d.tones[(1, 2)], 1.0)
    shift_phase(d.tone, 0.7)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pytest.mark.parametrize(
    "kernel",
    [virtual_z_then_drive, shift_then_drive, other_tone_then_drive],
    ids=["virtual-z", "frequency-change", "other-tone"],
)
@pytest.mark.parametrize("levels", [2, 3])
def test_the_map_is_seen_from_the_tone_of_the_next_pulse(kernel, levels):
    qs = _target(t1_us=30.0)
    q = qs.qudits[0]
    if kernel is other_tone_then_drive and levels == 2:
        pytest.skip("the 1-2 tone needs a third level")
    ground = np.zeros(levels)
    ground[0] = 1
    composed = _map_of(probe, q, levels=levels) @ _map_of(kernel, q, False, levels=levels)
    whole = pulse.simulate(kernel, q, True, levels=levels, initial_state=ground)
    np.testing.assert_allclose(
        np.diag(composed(ground)).real, np.diag(whole.density_matrix).real, atol=1e-6
    )


def _probe_check(kernel, qs, *qudits, levels=2, control_system=None, args=()):
    """The largest difference of populations between the map of *kernel*
    then the map of the probe, and the two simulated as one, from three
    states of each qudit."""

    def lowered(k, *more):
        compiled = pulse.compile(k, quantum_system=qs, control_system=control_system)
        return compiled.lower(*[qs.qudits[q] for q in qudits], *more)

    first = _map_of(lowered(kernel, *args, False), levels=levels, quantum_system=qs)
    then = _map_of(lowered(probe_all), levels=levels, quantum_system=qs)
    worst = 0.0
    single = [np.array([1, 0, 0][:levels], complex)]
    single.append(np.array([1, 1, 0][:levels], complex) / math.sqrt(2))
    single.append(np.array([1, 1j, 0][:levels], complex) / math.sqrt(2))
    for psi in single:
        state = psi
        for _ in first.qudits[1:]:
            state = np.kron(psi, state)
        predicted = (then @ first)(state)
        whole = pulse.simulate(
            lowered(kernel, *args, True), levels=levels, initial_state=state, quantum_system=qs
        ).density_matrix
        worst = max(worst, float(np.max(np.abs(np.diag(whole).real - np.diag(predicted).real))))
    return worst


@pulse.kernel
def probe_all(q):
    drive(get_drive_line(q), square(40, PI_AMP / 2))


@pulse.kernel
def measured_xor(q, frequency: bool, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m0 = readout(r, square(40, 0.05))
    sync(d, r)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m1 = readout(r, square(40, 0.05))
    sync(d, r)
    drive(d, square(40, PI_AMP / 2))
    # A correction on the parity of the two outcomes.
    if m0:
        if not m1:
            if frequency:
                shift_frequency(d.tone, 1e6)
            else:
                shift_phase(d.tone, math.pi)
    else:
        if m1:
            if frequency:
                shift_frequency(d.tone, 1e6)
            else:
                shift_phase(d.tone, math.pi)
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pytest.mark.parametrize("frequency", [False, True], ids=["phase", "frequency"])
def test_a_tone_changed_on_the_parity_of_two_outcomes_is_refused(frequency):
    qs = _target(t1_us=30.0)
    with pytest.raises(pulse.UnsupportedError, match="on a branch of a measurement"):
        _map_of(measured_xor, qs.qudits[0], frequency, False, levels=2)


@pulse.kernel
def measured_plain(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    if m:
        drive(d, square(40, PI_AMP))
    shift_phase(d.tone, 0.4)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


def test_a_drive_on_a_branch_leaves_the_tone_one_way():
    qs = _target(t1_us=30.0)
    assert _probe_check(measured_plain, qs, 0) < 1e-9


@pulse.kernel
def many_outcomes(q):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(11):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            shift_phase(d.tone, 0.1)


def _sampled(program, *args, **options):
    """A result of *program* whose own simulation follows one shot's
    branches, for a program of many outcome paths: its map is read as any
    result's (the map takes no shots or branches)."""
    return pulse.simulate(program, *args, shots_count=1, seed=0, branches="sampled", **options)


def test_past_1024_outcome_paths_a_tone_changed_on_a_branch_is_refused():
    result = _sampled(many_outcomes, _target().qudits[0], levels=2)
    with pytest.raises(pulse.UnsupportedError, match="more than 1024"):
        result.gate_error(pulse.gates.X)


@pulse.kernel
def on_the_line(q, change: int, with_probe: bool):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 200 * pulse.ns)
    if change == 1:
        shift_phase(d.tone, 0.5)
    if change == 2:
        shift_frequency(d.tone, 1e6)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 100 * pulse.ns)
    if change == 2:
        shift_frequency(d.tone, -1e6)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pytest.mark.parametrize("change", [0, 1, 2], ids=["none", "phase", "frequency"])
@pytest.mark.parametrize("stated", [None, 5.002e9], ids=["line-unstated", "line-at-5.002GHz"])
def test_a_broadcast_line_gives_each_qudit_it_reaches_its_tone(change, stated):
    from cudaq_pulse.controller import DriveLine

    qs = pulse.quantum_system(
        name="sim",
        qudits={
            i: PhysicalQudit(
                index=i, frequency_hz=5e9, anharmonicity_hz=-2e8, t1_us=30.0, t2_star_us=0.0
            )
            for i in range(2)
        },
    )
    line = DriveLine([0, 1], broadcast=True, frequency_hz=stated)
    box = pulse.Controller(clock_ghz=1.0, drive_lines=[line], readout_lines=[0, 1])
    worst = _probe_check(on_the_line, qs, 0, control_system=box, args=(change,))
    assert worst < 1e-9


@pytest.mark.parametrize("frequency_hz", [None, "offset"], ids=["not-stated", "offset"])
def test_a_qudit_without_an_absolute_frequency_is_seen_from_its_tone(frequency_hz):
    from cudaq_pulse.quantum_systems import Offset

    stated = Offset(1e8) if frequency_hz == "offset" else None
    qs = pulse.quantum_system(
        name="sim",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=stated,
                anharmonicity_hz=None,
                t1_us=30.0,
                t2_star_us=0.0,
            )
        },
    )
    for change in (0, 1, 2):
        assert _probe_check(on_the_line, qs, 0, args=(change,)) < 1e-9


@pulse.classical(max_latency_ns=200)
def _turn_from(bits: pulse.Bits) -> float:
    return 0.5 if bits[0] else 0.0


@pulse.kernel
def other_tone_from_an_answer(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    shift_phase(d.tones[(1, 2)], _turn_from.submit([m]).result())
    drive(d, square(40, PI_AMP / 4), tone=d.tones[(1, 2)])
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def answer_then_set(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    shift_phase(d.tone, _turn_from.submit([m]).result())
    drive(d, square(40, PI_AMP / 2))
    set_phase(d.tone, 0.3)
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


def test_a_value_known_at_run_time_is_refused_only_where_the_end_tone_needs_it():
    qs = _target(t1_us=30.0)
    _map_of(other_tone_from_an_answer, qs.qudits[0], False, levels=3)
    _map_of(answer_then_set, qs.qudits[0], False, levels=2)
    assert _probe_check(answer_then_set, qs, 0) < 1e-9


def test_a_change_on_a_branch_that_a_later_drive_takes_gets_the_branch_message():
    @pulse.kernel
    def branch_then_drive(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            shift_phase(d.tone, 1.0)
        drive(d, square(40, PI_AMP / 2))

    with pytest.raises(pulse.UnsupportedError, match="on a branch of a measurement"):
        _map_of(branch_then_drive, _target().qudits[0], levels=2)


@pulse.classical(max_latency_ns=200)
def _big_turn(bits: pulse.Bits) -> float:
    return 1.5 if bits[0] else 0.0


@pulse.kernel
def answer_on_both_tones(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    v = _big_turn.submit([m]).result()
    drive(d, square(40, PI_AMP / 4))
    shift_phase(d.tones[(1, 2)], v)
    drive(d, square(40, PI_AMP / 4), tone=d.tones[(1, 2)])
    shift_phase(d.tone, v)
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


def test_an_answer_that_is_the_last_change_of_the_lines_own_tone_is_refused():
    with pytest.raises(pulse.UnsupportedError, match="known only at run time"):
        _map_of(answer_on_both_tones, _target(t1_us=30.0).qudits[0], False, levels=3)


@pulse.kernel
def reset_rounds(q, rounds: int, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            drive(d, square(40, PI_AMP))
        shift_phase(d.tone, 0.2)
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


def test_a_measured_reset_in_every_round_keeps_one_tone():
    # 11 rounds are 2048 paths of outcomes: a drive on a branch changes no
    # tone, so the tone is read once and the map is exact.
    qs = _target()
    assert _probe_check(reset_rounds, qs, 0, args=(11,)) < 1e-9


def test_a_refusal_comes_before_the_simulations(monkeypatch):
    import time

    from cudaq_pulse.runtime import simulate as simulate_module

    result = _sampled(many_outcomes, _target().qudits[0], levels=2)

    def unexpected_simulation(*args, **kwargs):
        pytest.fail("the process map started a simulation before checking its outcome paths")

    monkeypatch.setattr(simulate_module, "simulate", unexpected_simulation)
    started = time.perf_counter()
    with pytest.raises(pulse.UnsupportedError, match="more than 1024 paths"):
        result.leakage()
    if not under_sanitizers():
        assert time.perf_counter() - started < 2.0


# ── Tones read from the program: which tone a change is on, and run-time values ─


@pulse.kernel
def answer_on_the_own_tone_beside_the_other(q, with_probe: bool):
    # The other tone is set to the own tone's frequency: no frequency says
    # which tone a drive or a change is on.
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    v = _big_turn.submit([m]).result()
    drive(d, square(40, PI_AMP / 4))
    set_frequency(d.tones[(1, 2)], 5e9)
    shift_phase(d.tone, v)
    drive(d, square(40, 0.0), tone=d.tones[(1, 2)])
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def answer_on_the_other_tone_at_the_own_frequency(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    v = _big_turn.submit([m]).result()
    drive(d, square(40, PI_AMP / 4))
    set_frequency(d.tones[(1, 2)], 5e9)
    shift_phase(d.tones[(1, 2)], v)
    drive(d, square(40, 0.0), tone=d.tones[(1, 2)])
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def answer_on_one_arm(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    v = _big_turn.submit([m]).result()
    drive(d, square(40, PI_AMP / 4))
    if m:
        shift_phase(d.tone, v)
    else:
        drive(d, square(40, 0.0))
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pulse.kernel
def known_change_on_an_answer(q, with_probe: bool):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    v = _big_turn.submit([m]).result()
    drive(d, square(40, PI_AMP / 4))
    if v > 1.0:
        shift_phase(d.tone, 1.0)
    wait(d, 100 * pulse.ns)
    if with_probe:
        drive(d, square(40, PI_AMP / 2))


@pytest.mark.parametrize(
    "kernel",
    [answer_on_the_own_tone_beside_the_other, answer_on_one_arm, known_change_on_an_answer],
    ids=["own-tone-at-the-other-frequency", "on-one-arm", "under-a-condition-on-an-answer"],
)
def test_a_tone_a_value_known_at_run_time_changes_is_refused(kernel):
    with pytest.raises(pulse.UnsupportedError, match="known only at run time"):
        _map_of(kernel, _target(t1_us=30.0).qudits[0], False, levels=3)


def test_a_value_known_at_run_time_on_the_other_tone_at_the_own_frequency_is_accepted():
    qs = _target(t1_us=30.0)
    assert _probe_check(answer_on_the_other_tone_at_the_own_frequency, qs, 0, levels=3) < 1e-9


# ── States evolved together: one run of the stepper for a batch of them ──


@pulse.kernel
def drive_pair(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(40, PI_AMP / 2))
    drive(db, gaussian(48, PI_AMP, 12))
    sync(da, db)
    wait(da, 20 * pulse.ns)


@pulse.kernel
def drive_then_idle(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, square(40, PI_AMP / 2))
    drive(db, square(40, PI_AMP / 2))
    sync(da, db)
    wait(da, 400 * pulse.ns)
    wait(db, 400 * pulse.ns)
    drive(da, square(40, PI_AMP / 2))


@pulse.kernel
def measured(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    readout(r, square(40, 0.05))


def z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


@pulse.kernel
def taken(q):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    n = expectation(q, z)
    shift_phase(d.tone, 0.3)
    drive(d, square(40, PI_AMP / 4))
    return n


def _batches(monkeypatch):
    """The sizes of the batches the map tries (``made``) and of
    those the stepper runs (``run``), as they come."""
    from cudaq_pulse.runtime import simulate as simulate_module

    made: list[int] = []
    run: list[int] = []

    class Counted(simulate_module._Batch):
        __slots__ = ()

        def __init__(self, states):
            made.append(len(states))
            super().__init__(states)

    batched = simulate_module._batched

    def counted(batch, *args, **kwargs):
        run.append(len(batch.states))
        return batched(batch, *args, **kwargs)

    monkeypatch.setattr(simulate_module, "_Batch", Counted)
    monkeypatch.setattr(simulate_module, "_batched", counted)
    return made, run


def _one_at_a_time(*args, **options):
    """The map with every batch refused: its states run one by one."""
    from cudaq_pulse.runtime import simulate as simulate_module

    def refused(*_, **__):
        raise simulate_module._UnbatchedError

    with pytest.MonkeyPatch.context() as m:
        m.setattr(simulate_module, "_batched", refused)
        return _map_of(*args, **options)


def _state_by_state(lowered, levels):
    """The superoperator of *lowered* as the map defines it, from
    one ``simulate`` of each state, written out here, each on the fixed
    default step as the map runs them (``_FIXED_STEPS``)."""
    from cudaq_pulse.runtime import simulate as simulate_module
    from cudaq_pulse.runtime._map import _reference_turns

    dims = (levels,) * len(lowered.qudits)
    dim = math.prod(dims)

    def end(psi):
        token = simulate_module._FIXED_STEPS.set(True)
        try:
            found = pulse.simulate(lowered, initial_state=psi, levels=levels)
        finally:
            simulate_module._FIXED_STEPS.reset(token)
        return np.asarray(found.density_matrix)

    basis = np.eye(dim, dtype=complex)
    diagonal = [end(basis[i]) for i in range(dim)]
    columns = np.zeros((dim * dim, dim * dim), dtype=complex)
    for i in range(dim):
        columns[:, i * dim + i] = diagonal[i].reshape(-1)
        for j in range(i + 1, dim):
            plus = end((basis[i] + basis[j]) / math.sqrt(2))
            turned = end((basis[i] + 1j * basis[j]) / math.sqrt(2))
            off = plus + 1j * turned - 0.5 * (1 + 1j) * (diagonal[i] + diagonal[j])
            columns[:, i * dim + j] = off.reshape(-1)
            columns[:, j * dim + i] = off.conj().T.reshape(-1)
    turns = _reference_turns(lowered, lowered.quantum_system, float(lowered.duration))
    phase = np.zeros(dim)
    for flat in range(dim):
        rest = flat
        for k in range(len(dims)):
            phase[flat] += (rest % levels) * turns[k]
            rest //= levels
    u = np.exp(-1j * phase)
    return np.outer(u, u.conj()).reshape(-1)[:, None] * columns


@pytest.mark.parametrize("levels", [2, 3])
def test_a_map_evolves_its_states_together_as_it_would_one_at_a_time(levels, monkeypatch):
    """The states of a map run as one batch through the stepper (kept maps
    at 4 levels in all, RK4 on the states at 9); one at a time, they give
    the same map to rounding."""
    qs = _target(t1_us=30.0, qudit_count=2)
    program = drive_pair.lower(qs.qudits[0], qs.qudits[1])
    with monkeypatch.context() as m:
        made, run = _batches(m)
        together = _map_of(program, levels=levels)
    assert made == run == [levels**4]
    alone = _one_at_a_time(program, levels=levels)
    np.testing.assert_allclose(together.superoperator, alone.superoperator, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        together.superoperator, _state_by_state(program, levels), rtol=0, atol=1e-12
    )


def test_a_map_of_more_states_than_a_batch_takes_runs_them_in_batches(monkeypatch):
    """16 states, batches of at most 5: four runs, of 5, 5, 5 and 1, a pair's
    sum and its turned sum in two of them, and the map as one at a time."""
    from cudaq_pulse.runtime import _map

    qs = _target(t1_us=30.0, qudit_count=2)
    program = drive_pair.lower(qs.qudits[0], qs.qudits[1])
    with monkeypatch.context() as m:
        m.setattr(_map, "_MAP_BATCH_BYTES", 5 * _map._COPIES * 16 * 4 * 4)
        made, run = _batches(m)
        together = _map_of(program, levels=2)
    assert run == [5, 5, 5, 1]
    alone = _one_at_a_time(program, levels=2)
    np.testing.assert_allclose(together.superoperator, alone.superoperator, rtol=0, atol=1e-12)


def test_coupled_qudits_idle_as_a_batch_as_they_would_one_at_a_time(monkeypatch):
    """Two coupled qudits 100 MHz apart, with decay: their idle stretch is
    propagated exactly (runtime/_idle.py), on the whole batch, and the map
    is the map of their states one at a time."""
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.runtime import _idle

    qs = _target(t1_us=30.0, qudit_count=2, couplings=[Coupling((0, 1), 5.0e6)])
    program = drive_then_idle.lower(qs.qudits[0], qs.qudits[1])
    advanced: list[int] = []
    advance = _idle.Idle.advance

    def counted(self, state, t, duration_ns):
        advanced.append(state.ndim)
        return advance(self, state, t, duration_ns)

    with monkeypatch.context() as m:
        m.setattr(_idle.Idle, "advance", counted)
        made, run = _batches(m)
        together = _map_of(program, levels=3)
    assert run == [81] and 3 in advanced
    alone = _one_at_a_time(program, levels=3)
    np.testing.assert_allclose(together.superoperator, alone.superoperator, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("kernel", "args"),
    [(taken, ()), (answer_then_set, (False,))],
    ids=["expectation", "call"],
)
def test_a_program_the_batch_does_not_take_runs_its_states_one_at_a_time(kernel, args, monkeypatch):
    """A program that takes an expectation or calls a function is not tried
    in batches: its states run one at a time, and the map is that of one
    ``simulate`` of each. Given a batch, its simulation refuses it."""
    from cudaq_pulse.runtime import simulate as simulate_module

    qs = _target(t1_us=30.0)
    program = kernel.lower(qs.qudits[0], *args)
    with monkeypatch.context() as m:
        made, run = _batches(m)
        found = _map_of(program, levels=2)
    assert made == run == []
    np.testing.assert_allclose(found.superoperator, _state_by_state(program, 2), rtol=0, atol=1e-12)
    batch = simulate_module._Batch(np.eye(2, dtype=complex)[None])
    with pytest.raises(simulate_module._UnbatchedError):
        pulse.simulate(program, initial_state=batch, levels=2)


def test_a_batch_its_simulation_refuses_runs_its_states_one_at_a_time(monkeypatch):
    """A program the check before the map lets through, that its
    simulation then refuses (here one that takes an expectation, the check
    told it may batch): the first batch is refused before anything is
    evolved, and the states run one at a time from there."""
    from cudaq_pulse.runtime import simulate as simulate_module

    qs = _target(t1_us=30.0)
    program = taken.lower(qs.qudits[0])
    with monkeypatch.context() as m:
        m.setattr(simulate_module, "_batch_refused", lambda lowered, backend: False)
        made, run = _batches(m)
        found = _map_of(program, levels=2)
    assert run == [] and len(made) == 1
    np.testing.assert_allclose(found.superoperator, _state_by_state(program, 2), rtol=0, atol=1e-12)


def test_16_levels_in_all_run_in_batches_and_25_one_at_a_time(monkeypatch):
    """Two qudits of 4 levels (16 in all) run their 256 states in batches,
    with the map of one at a time; two of 5 (25) run theirs one at a time."""
    from cudaq_pulse.runtime import _map

    qs = _target(t1_us=30.0, qudit_count=2)
    program = drive_pair.lower(qs.qudits[0], qs.qudits[1])
    size = _map._MAP_BATCH_BYTES // (_map._COPIES * 16 * 16 * 16)
    with monkeypatch.context() as m:
        made, run = _batches(m)
        together = _map_of(program, levels=4)
    assert run == [size] * (256 // size) + ([256 % size] if 256 % size else [])
    alone = _one_at_a_time(program, levels=4)
    np.testing.assert_allclose(together.superoperator, alone.superoperator, rtol=0, atol=1e-12)
    short = idle_pair.lower(qs.qudits[0], qs.qudits[1], 4.0)
    with monkeypatch.context() as m:
        made, run = _batches(m)
        _map_of(short, levels=5)
    assert made == run == []


# ── A program that measures runs its states together, summed over outcomes ─────


@pulse.kernel
def unread_rounds(q, rounds: int):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        readout(r, square(40, 0.05))
        sync(d, r)


@pulse.kernel
def unread_rounds_each_driven_differently(q, rounds: int):
    d, r = get_drive_line(q), get_readout_line(q)
    for i in range(rounds):
        drive(d, square(40, PI_AMP / (i + 2)))
        sync(d, r)
        readout(r, square(40, 0.05))
        sync(d, r)


@pulse.kernel
def first_outcome_read_after_the_second_readout(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    first = readout(r, square(40, 0.05))
    sync(d, r)
    drive(d, square(40, PI_AMP / 3))
    sync(d, r)
    readout(r, square(40, 0.05))
    sync(d, r)
    if first:
        drive(d, square(40, PI_AMP))


@pulse.kernel
def a_drive_on_both_outcomes(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    first = readout(r, square(40, 0.05))
    sync(d, r)
    drive(d, square(40, PI_AMP / 3))
    sync(d, r)
    second = readout(r, square(40, 0.05))
    sync(d, r)
    if first:
        if second:
            drive(d, square(40, PI_AMP))


@pulse.kernel
def flip_on_zero(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    if not m:
        drive(d, square(40, PI_AMP))


@pulse.kernel
def flip_on_zero_rounds(q, rounds: int):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if not m:
            drive(d, square(40, PI_AMP))
        sync(d, r)


@pulse.kernel
def the_same_phase_change_on_both_arms(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    if m:
        shift_phase(d.tone, 0.3)
        drive(d, square(40, PI_AMP))
    else:
        shift_phase(d.tone, 0.3)
    drive(d, square(40, PI_AMP / 2))


def _evolves(monkeypatch):
    """The number of states in each run of the CPU stepper, as they come."""
    from cudaq_pulse.runtime import simulate as simulate_module

    sizes: list[int] = []
    evolve = simulate_module._CpuBackend.evolve

    def counted(self, state, entries, t0, t1):
        sizes.append(len(state) if state.ndim == 3 else 1)
        return evolve(self, state, entries, t0, t1)

    monkeypatch.setattr(simulate_module._CpuBackend, "evolve", counted)
    return sizes


_MEASURING = {
    "measured": (measured, ()),
    "measured_plain": (measured_plain, (False,)),
    "measured_plain_probed": (measured_plain, (True,)),
    "unread_rounds": (unread_rounds, (3,)),
    "unread_rounds_each_driven_differently": (unread_rounds_each_driven_differently, (4,)),
    "flip_on_zero": (flip_on_zero, ()),
    "flip_on_zero_rounds": (flip_on_zero_rounds, (3,)),
    "reset_rounds": (reset_rounds, (3, False)),
    "reset_rounds_probed": (reset_rounds, (2, True)),
    "first_outcome_read_later": (first_outcome_read_after_the_second_readout, ()),
    "a_drive_on_both_outcomes": (a_drive_on_both_outcomes, ()),
    "the_same_phase_change_on_both_arms": (the_same_phase_change_on_both_arms, ()),
}


def _measured_against_one_at_a_time(name, levels, t1_us):
    kernel, args = _MEASURING[name]
    qs = _target(t1_us=t1_us)
    program = kernel.lower(qs.qudits[0], *args)
    together = _map_of(program, levels=levels, quantum_system=qs)
    alone = _one_at_a_time(program, levels=levels, quantum_system=qs)
    np.testing.assert_allclose(together.superoperator, alone.superoperator, rtol=0, atol=1e-9)
    return together


@pytest.mark.parametrize(
    "name",
    ["measured", "flip_on_zero", "flip_on_zero_rounds", "reset_rounds", "first_outcome_read_later"],
)
def test_a_measuring_program_gives_the_map_of_its_states_one_at_a_time(name):
    _measured_against_one_at_a_time(name, 2, 30.0)


def test_flip_on_zero_does_not_relabel_outcome_1_before_outcome_0_finishes():
    """An empty arm (outcome 1) waits for outcome 0's flip to finish before
    joining, so resetting to |1> gives P(1) = 1.00 from both |0> and |1>."""
    found = _measured_against_one_at_a_time("flip_on_zero", 2, 0.0)
    assert found.superoperator[3, 0].real == pytest.approx(1.0, abs=1e-9)
    assert found.superoperator[3, 3].real == pytest.approx(1.0, abs=1e-9)


@pytest.mark.level2
@pytest.mark.parametrize("t1_us", [0.0, 30.0], ids=["closed", "relaxing"])
@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("name", list(_MEASURING))
def test_every_measuring_program_gives_the_map_of_its_states_one_at_a_time(name, levels, t1_us):
    _measured_against_one_at_a_time(name, levels, t1_us)


def test_rounds_driven_differently_are_not_one_round_repeated():
    """Equal durations do not make equal rounds: the map of rounds whose
    drives differ is the map of those rounds, not of the first one's
    channel repeated (the two maps differ by far more than rounding)."""
    qs = _target(t1_us=30.0)
    q = qs.qudits[0]
    varied = _map_of(unread_rounds_each_driven_differently, q, 4, levels=2)
    repeated = _map_of(unread_rounds, q, 4, levels=2)
    assert np.abs(varied.superoperator - repeated.superoperator).max() > 1e-2
    alone = _one_at_a_time(unread_rounds_each_driven_differently, q, 4, levels=2)
    np.testing.assert_allclose(varied.superoperator, alone.superoperator, rtol=0, atol=1e-9)


def test_a_first_outcome_read_after_a_second_readout_keeps_its_arms_apart_until_then(monkeypatch):
    """The second readout is read by nothing, so its outcomes are summed at
    once; the first is read by the last drive, so its two arms run apart
    through the second readout and are summed after that drive. Summing
    them earlier changes the map (the delayed feedback of the thread of the
    issue)."""
    qs = _target(t1_us=30.0)
    program = first_outcome_read_after_the_second_readout.lower(qs.qudits[0])
    result = pulse.simulate(program, levels=2)
    with monkeypatch.context() as m:
        made, run = _batches(m)
        sizes = _evolves(m)
        found = result._process_map()
    assert made == run == [4]
    # To the first readout; each arm to the second; each arm through its end.
    assert sizes == [4] * 5
    alone = _one_at_a_time(program, levels=2)
    np.testing.assert_allclose(found.superoperator, alone.superoperator, rtol=0, atol=1e-9)


def test_unread_outcomes_are_summed_where_they_are_measured(monkeypatch):
    """One run of the stepper for each stretch between measurements, of all
    the map's states together, however many rounds."""
    qs = _target(t1_us=30.0)
    for rounds in (1, 6):
        program = unread_rounds.lower(qs.qudits[0], rounds)
        result = pulse.simulate(program, levels=2)
        with monkeypatch.context() as m:
            made, run = _batches(m)
            sizes = _evolves(m)
            result._process_map()
        assert made == run == [4]
        assert sizes == [4] * rounds


def test_a_measured_if_is_summed_once_its_arms_have_ended(monkeypatch):
    """Two arms a round, each run to the next readout, then one stack."""
    qs = _target(t1_us=30.0)
    for rounds in (1, 5):
        program = reset_rounds.lower(qs.qudits[0], rounds, False)
        result = pulse.simulate(program, levels=2)
        with monkeypatch.context() as m:
            sizes = _evolves(m)
            result._process_map()
        assert sizes == [4] * (2 * rounds + 1)


def test_arms_that_a_later_read_may_tell_apart_stay_apart_to_the_end(monkeypatch):
    """A branch in a branch reads outcomes where the walk does not see them
    all: every path runs apart, and the sum comes at the end of the program,
    as the map of one state at a time sums its branches."""
    qs = _target(t1_us=30.0)
    program = a_drive_on_both_outcomes.lower(qs.qudits[0])
    result = pulse.simulate(program, levels=2)
    with monkeypatch.context() as m:
        sizes = _evolves(m)
        found = result._process_map()
    assert sizes == [4] * 6
    alone = _one_at_a_time(program, levels=2)
    np.testing.assert_allclose(found.superoperator, alone.superoperator, rtol=0, atol=1e-9)


def test_arms_that_change_a_tone_are_not_summed_before_the_end(monkeypatch):
    """A phase change on a branch moves what every later drive plays with,
    even when both arms make the same change and the tone ends one way:
    the arms run apart to the end."""
    qs = _target(t1_us=30.0)
    program = the_same_phase_change_on_both_arms.lower(qs.qudits[0])
    result = pulse.simulate(program, levels=2)
    with monkeypatch.context() as m:
        sizes = _evolves(m)
        result._process_map()
    assert sizes == [4] * 3


@pulse.kernel
def swept_reset_round(q, amp: float):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, amp))
    sync(d, r)
    m = readout(r, square(40, 0.05))
    sync(d, r)
    if m:
        drive(d, square(40, PI_AMP))


def test_sweep_of_a_measuring_program_reads_process_figures_as_channels(monkeypatch):
    """A parameter sweep of a measuring kernel reads gate_error, leakage and
    pauli_error through batched channel simulation, matching each member's
    single-state process map."""
    qs = _target(t1_us=30.0)
    q = qs.qudits[0]
    amps = [PI_AMP / 3, PI_AMP / 2, PI_AMP]
    sweep = pulse.simulate(swept_reset_round, q, amps, levels=2)
    with monkeypatch.context() as m:
        made, run = _batches(m)
        sizes = _evolves(m)
        errors = sweep.gate_error(I2)
        leaks = sweep.leakage()
        paulis = sweep.pauli_error(I2)
    assert made == run == [4] * len(amps)
    assert sizes == [4] * (3 * len(amps))
    for i, amp in enumerate(amps):
        alone = _one_at_a_time(swept_reset_round, q, amp, levels=2)
        assert errors[i] == pytest.approx(alone.gate_error(I2), abs=1e-9)
        assert leaks[i] == pytest.approx(alone.leakage(), abs=1e-9)
        alone_p = alone.pauli_error(I2)
        for label in ("X", "Y", "Z"):
            assert paulis[label][i] == pytest.approx(alone_p[label], abs=1e-9)


@pytest.mark.parametrize("kernel", [unread_rounds, reset_rounds], ids=["unread", "reset"])
def test_a_loop_of_measured_rounds_does_not_grow_exponentially_in_its_rounds(kernel, monkeypatch):
    """The runs of the stepper grow by the same number with each round, each
    of the map's 9 states at once, whereas following every path of outcomes
    would double them with each round (3 outcomes at 3 levels)."""
    qs = _target(t1_us=30.0)

    def runs(rounds):
        args = (rounds,) if kernel is unread_rounds else (rounds, False)
        program = kernel.lower(qs.qudits[0], *args)
        result = pulse.simulate(
            program, levels=3, quantum_system=qs, branches="sampled", shots_count=1
        )
        with monkeypatch.context() as m:
            sizes = _evolves(m)
            result._process_map()
        assert set(sizes) == {9}, sizes
        return len(sizes)

    counts = [runs(rounds) for rounds in (2, 3, 5, 10)]
    per_round = counts[1] - counts[0]
    assert per_round > 0
    assert counts == [counts[0] + per_round * (rounds - 2) for rounds in (2, 3, 5, 10)]


@pulse.kernel
def the_same_phase_change_on_both_arms_rounds(q, rounds: int):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            shift_phase(d.tone, 0.3)
            drive(d, square(40, PI_AMP))
        else:
            shift_phase(d.tone, 0.3)
        sync(d, r)
    drive(d, square(40, PI_AMP / 2))


def _fell_back(monkeypatch):
    """Whether each batch run through measurements was refused, as they come."""
    from cudaq_pulse.runtime import simulate as simulate_module

    refused: list[bool] = []
    through = simulate_module._through_measurements

    def counted(*args, **kwargs):
        try:
            found = through(*args, **kwargs)
        except simulate_module._UnbatchedError:
            refused.append(True)
            raise
        refused.append(False)
        return found

    monkeypatch.setattr(simulate_module, "_through_measurements", counted)
    return refused


@pytest.mark.parametrize(
    ("kernel", "args", "apart"),
    [
        (a_drive_on_both_outcomes, (), True),
        (the_same_phase_change_on_both_arms, (), True),
        (the_same_phase_change_on_both_arms_rounds, (3,), True),
        (unread_rounds, (3,), False),
    ],
    ids=["unnamed-reads", "tone-on-both-arms", "tone-on-both-arms-rounds", "unread"],
)
def test_paths_kept_apart_past_the_bytes_a_batch_holds_run_one_at_a_time(
    kernel, args, apart, monkeypatch
):
    """With room for one stack, a program whose paths of outcomes stay apart
    gives up the batch at its first measurement and runs its states one at
    a time; one whose outcomes are summed as they come keeps the batch. The
    map is the same either way."""
    from cudaq_pulse.runtime import _map

    qs = _target(t1_us=30.0)
    program = kernel.lower(qs.qudits[0], *args)
    batched = _map_of(program, levels=2, quantum_system=qs)
    with monkeypatch.context() as m:
        # The four states of a qubit's map, each a 2 x 2 density matrix.
        m.setattr(_map, "_MAP_PATHS_BYTES", 4 * 2 * 2 * 16)
        refused = _fell_back(m)
        found = _map_of(program, levels=2, quantum_system=qs)
    assert refused == [apart]
    np.testing.assert_allclose(found.superoperator, batched.superoperator, rtol=0, atol=1e-9)
    alone = _one_at_a_time(program, levels=2, quantum_system=qs)
    np.testing.assert_allclose(found.superoperator, alone.superoperator, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("kind", "rounds"),
    [
        ("reset", 3),
        ("reset", 4),
        ("reset", 6),
        ("reset", 16),
        ("unread", 7),
        ("flip0", 16),
        ("two-readouts", 3),
    ],
)
def test_dense_and_explicit_paths_agree_at_loop_jump_boundaries(kind, rounds, monkeypatch):
    from cudaq_pulse.runtime import simulate as simulate_module

    kernel, args = {
        "reset": (reset_rounds, (rounds, True)),
        "unread": (unread_rounds, (rounds,)),
        "flip0": (flip_on_zero_rounds, (rounds,)),
        "two-readouts": (first_outcome_read_after_the_second_readout, ()),
    }[kind]
    qs = _target(t1_us=30.0)
    program = kernel.lower(qs.qudits[0], *args)
    options = dict(levels=3, quantum_system=qs, branches="sampled", shots_count=1)
    captured = []
    through = simulate_module._through_measurements

    def capture(module, engine, *args, **kwargs):
        captured.append((module, engine))
        return through(module, engine, *args, **kwargs)

    result = pulse.simulate(program, **options)
    with monkeypatch.context() as m:
        m.setattr(simulate_module, "_through_measurements", capture)
        sizes = _evolves(m)
        fast = result._process_map()
    assert captured
    if kind == "unread":
        assert sizes == [9] * rounds, "retired outcomes must join into one stack"
    module, engine = captured[0]

    if kind != "two-readouts":
        for length in sorted({0, 1, rounds // 2, rounds - 1, rounds}):
            for index in sorted({-1, 0, length - 1} if length else {-1}):
                explicit = [[0, i, 1 if i == index else 0] for i in range(length)]
                dense = (length, index, 1 if index >= 0 else 0)
                assert module.next_measurement_dense(*dense) == module.next_measurement(explicit)
                ended, unrun, unnamed = module.outcome_reads(explicit)
                d_ended, d_unrun, d_unnamed = module.outcome_reads_dense(*dense)
                assert d_unnamed == unnamed
                assert list(d_ended) == [e for e in ended if index >= 0 and list(e[1]) == [index]]
                assert list(d_unrun) == [e for e in unrun if index >= 0 and list(e[1]) == [index]]

        path = simulate_module._DensePath(())
        for i in range(rounds):
            path = simulate_module._extend_path(path, (0, i, 1 if i == rounds - 1 else 0))
        explicit = [list(entry) for entry in path]
        # The original explicit encoding and the compact one lower alike,
        # including when successive intervals switch between them.
        lowered = []
        for entries in (explicit, path, explicit, path):
            attributes = simulate_module._interval_attributes(entries, 0.0, 120.0, 1)
            module.set_attributes(engine.base, attributes)
            lowered.append(repr(module.operator_program(engine.arguments)))
        assert all(item == lowered[0] for item in lowered[1:])

    class ExplicitPath(simulate_module._DensePath):
        def __new__(cls, entries, dense=None):
            return super().__new__(cls, entries, None)

    with monkeypatch.context() as m:
        m.setattr(simulate_module, "_DensePath", ExplicitPath)
        reference = _map_of(program, **options)
    np.testing.assert_allclose(fast.superoperator, reference.superoperator, rtol=0, atol=1e-9)


def test_measured_reset_loop_scales_linearly(monkeypatch):
    """Each interval passes a constant-size path, and four times as many
    rounds take well under the sixteen times as long of a quadratic walk."""
    import time

    from cudaq_pulse.runtime import simulate as simulate_module

    qs = _target(t1_us=30.0)
    times = {}
    for rounds in (40, 160, 640):
        program = reset_rounds.lower(qs.qudits[0], rounds, False)
        result = pulse.simulate(
            program, levels=2, quantum_system=qs, branches="sampled", shots_count=1
        )
        serialized = []
        interval = simulate_module._interval_attributes

        def counted(entries, *args, _interval=interval, _serialized=serialized):
            text = _interval(entries, *args)
            _serialized.append(len(text))
            return text

        with monkeypatch.context() as m:
            m.setattr(simulate_module, "_interval_attributes", counted)
            start = time.process_time()
            result._process_map()
            times[rounds] = time.process_time() - start
        assert serialized
        assert len(serialized) <= 8 * rounds + 32
        assert max(serialized) < 256, "an interval serialized a growing measurement path"

    # Allow for fixed costs and timing noise while rejecting quadratic growth.
    assert times[640] < 10 * max(times[160], 1e-6) + 0.1, times
    assert times[640] < 40 * max(times[40], 1e-6) + 0.1, times
