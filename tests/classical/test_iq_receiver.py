# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The time-domain receiver of IQ points: ring-up and ring-down from the
readout's envelope, the receiver's phase and delay, and acquisition
windows and weights, against the analytic solution of a flat drive."""

from __future__ import annotations

import cmath
import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse
from cudaq_pulse.runtime._calls import IQModel, ReadoutSignal

CHI, LINEWIDTH, ETA = 1e6, 2e6, 0.5
KAPPA = 2 * math.pi * LINEWIDTH * 1e-9


def _device(t1_us=0.0, readout=None, **tuned):
    fields = {"dispersive_shift_hz": CHI, "linewidth_hz": LINEWIDTH, "efficiency": ETA}
    fields.update(readout or {})
    # Read out at 0.05, the calibrated amplitude: 4 photons midway.
    tuned.setdefault("amplitude", 0.05)
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=t1_us,
        t2_star_us=0.0,
        readout=DispersiveReadout(**fields),
        calibrations={pulse.gates.READOUT: ReadoutPulse(**tuned)},
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


def _lam(level, detuning_hz=0.0):
    return complex(KAPPA / 2, -2 * math.pi * (detuning_hz - (2 * level - 1) * CHI) * 1e-9)


def _settled(level, photons=4.0, detuning_hz=0.0):
    # Midway the calibrated amplitude holds *photons*.
    epsilon = math.sqrt(photons) * abs(complex(KAPPA / 2, -2 * math.pi * CHI * 1e-9))
    return epsilon / _lam(level, detuning_hz)


def _ring_up_integral(level, t_ns, detuning_hz=0.0):
    # The integral over [0, t] of alpha(t) = alpha_ss (1 - exp(-lambda t)).
    lam = _lam(level, detuning_hz)
    return _settled(level, detuning_hz=detuning_hz) * (t_ns - (1 - cmath.exp(-lam * t_ns)) / lam)


def _point(integral, window_ns):
    return math.sqrt(ETA * KAPPA) * integral / math.sqrt(window_ns)


def test_a_flat_readout_rings_up_as_the_analytic_solution():
    model = IQModel(_device()._description, (0,), decay=False)
    for level in (0, 1):
        got = model.center(0, level, math.nan, 0.05, 300.0)
        assert got == pytest.approx(_point(_ring_up_integral(level, 300.0), 300.0), rel=1e-9)
    # A window long against 1 / kappa tends to the steady state's point.
    long = model.center(0, 0, math.nan, 0.05, 40000.0)
    steady = math.sqrt(ETA * KAPPA * 40000.0) * _settled(0)
    assert long == pytest.approx(steady, rel=0.01)
    assert abs(long) < abs(steady)


def test_a_window_longer_than_the_readout_integrates_the_ring_down():
    dev = _device(integration_ns=400.0)
    model = IQModel(dev._description, (0,), decay=False)
    lam = _lam(1)
    held = _settled(1) * (1 - cmath.exp(-lam * 300.0))
    tail = held * (1 - cmath.exp(-lam * 100.0)) / lam
    expected = _point(_ring_up_integral(1, 300.0) + tail, 400.0)
    assert model.center(0, 1, math.nan, 0.05, 300.0) == pytest.approx(expected, rel=1e-9)


def test_the_delay_starts_the_signal_late_in_the_window_and_a_late_window_recovers_it():
    dev = _device(readout={"delay_ns": 50.0})
    model = IQModel(dev._description, (0,), decay=False)
    clock = dev.clock_ghz
    envelope = [0.05] * int(300 * clock)
    late = model.center(0, 0, math.nan, 0.05, 300.0)
    assert late == pytest.approx(_point(_ring_up_integral(0, 250.0), 300.0), rel=1e-9)
    # An acquisition whose window starts 50 ns after its probe hears it all.
    weights = [1.0] * int(300 * clock)
    shifted = ReadoutSignal(envelope, int(50 * clock), len(weights), weights, True)
    recovered = model.center(0, 0, math.nan, 0.05, 300.0, signal=shifted)
    assert recovered == pytest.approx(_point(_ring_up_integral(0, 300.0), 300.0), rel=1e-9)


def test_the_receiver_phase_turns_every_point():
    plain = IQModel(_device()._description, (0,), decay=False)
    turned = IQModel(_device(readout={"phase_rad": 0.7})._description, (0,), decay=False)
    for level in (0, 1):
        a = plain.center(0, level, math.nan, 0.05, 300.0)
        b = turned.center(0, level, math.nan, 0.05, 300.0)
        assert b == pytest.approx(a * cmath.exp(0.7j), rel=1e-12)


def test_the_delay_winds_the_phase_against_the_detuning():
    # The resonator stated at 5 GHz; the window starts with the readout and a
    # long readout makes the ring-up's own turn small next to the winding.
    delay = 20.0
    base = _device(readout={"frequency_hz": 5e9}, integration_ns=None)
    late = _device(readout={"frequency_hz": 5e9, "delay_ns": delay})
    a = IQModel(base._description, (0,), decay=False)
    b = IQModel(late._description, (0,), decay=False)
    for df in (-2e6, 2e6):
        f = 5e9 + df
        on_time = a.center(0, 0, f, 0.05, 300.0)
        delayed = b.center(0, 0, f, 0.05, 300.0)
        # The delayed point is the point of a window delay shorter, turned.
        shorter = a.center(0, 0, f, 0.05, 300.0 - delay) * math.sqrt((300.0 - delay) / 300.0)
        assert delayed == pytest.approx(shorter * cmath.exp(2j * math.pi * df * delay * 1e-9))
        assert abs(on_time) > abs(delayed)


def test_the_delay_turns_the_phase_with_the_tone_as_the_resonator_does():
    # Both the resonator and the output line delay the signal, so the phase
    # of each rises with the tone's frequency: d arg / d omega is the
    # resonator's group delay, and the line adds its delay_ns to it.
    delay, duration = 20.0, 3000.0
    base = _device(readout={"frequency_hz": 5e9}, integration_ns=None)
    late = _device(readout={"frequency_hz": 5e9, "delay_ns": delay}, integration_ns=None)
    a = IQModel(base._description, (0,), decay=False)
    b = IQModel(late._description, (0,), decay=False)
    df = 1e5

    def turn(model, window):
        up = model.center(0, 0, 5e9 + df, 0.05, window)
        down = model.center(0, 0, 5e9 - df, 0.05, window)
        return cmath.phase(up / down) / (2 * math.pi * 2 * df * 1e-9)  # ns

    resonator = turn(a, duration)
    # The delayed window hears delay_ns less of the field; the rest of its
    # turn is the line's.
    line = turn(b, duration) - turn(a, duration - delay)
    assert resonator > 0
    assert line == pytest.approx(delay, rel=1e-6)


def test_relaxation_in_the_window_rings_toward_zero_as_the_analytic_solution():
    model = IQModel(_device(t1_us=1.0)._description, (0,), decay=True)
    response = model._response(0, math.nan, 0.05, 300.0, None, None)
    t = 100.0  # on a cycle boundary
    lam1, lam0 = _lam(1), _lam(0)
    a1, a0 = _settled(1), _settled(0)
    before = _ring_up_integral(1, t)
    held = a1 * (1 - cmath.exp(-lam1 * t))
    rest = 300.0 - t
    after = a0 * rest + (held - a0) * (1 - cmath.exp(-lam0 * rest)) / lam0
    expected = _point(before + after, 300.0)
    assert model._switched(response, 1, 0, t) == pytest.approx(expected, rel=1e-9)
    # A change before the window's end only; one after it changes nothing.
    assert model._switched(response, 1, 0, 1e6) == model.center(0, 1, math.nan, 0.05, 300.0)
    assert model._switched(response, 1, 0, 0.0) == pytest.approx(
        model.center(0, 0, math.nan, 0.05, 300.0), rel=1e-12
    )


def test_acquire_weights_set_the_point_and_its_noise():
    model = IQModel(_device()._description, (0,), decay=False)
    cycles = 600
    envelope = [0.05] * cycles

    def center(weights):
        signal = ReadoutSignal(envelope, 0, cycles, weights, True)
        return model.center(0, 0, math.nan, 0.05, 300.0, signal=signal)

    one = center([1.0] * cycles)
    assert one == pytest.approx(model.center(0, 0, math.nan, 0.05, 300.0), rel=1e-12)
    assert center([-1.0] * cycles) == pytest.approx(-one, rel=1e-12)
    assert center([0.5] * cycles) == pytest.approx(0.5 * one, rel=1e-12)
    # Weights i take the quadrature: the point times -i.
    assert center([1j] * cycles) == pytest.approx(-1j * one, rel=1e-12)
    half = ReadoutSignal(envelope, 0, cycles, [0.5] * cycles, True)
    rng = np.random.default_rng(3)
    points = np.array([complex(*model.sample(rng, 0, (0, ()), math.nan, 0.05, 300.0, signal=half))
                       for _ in range(20000)])  # fmt: skip
    assert np.std(points.real) == pytest.approx(0.5 * math.sqrt(0.5), rel=0.03)


def _probe_kernel(record, offset):
    @pulse.kernel
    def measure(q):
        r = get_readout_line(q)
        p = probe(r, square(600, 0.05))
        record.submit(acquire(p, offset, square(600, 1.0))).result()

    return measure


def test_a_probe_and_its_acquisition_feed_an_iq_call():
    dev = _device(amplitude=0.05)
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    lowered = pulse.compile(_probe_kernel(record, 0), quantum_system=dev).lower(dev.qudits[0])
    pulse.simulate(lowered, initial_state=[1, 0], shots_count=2000, seed=4, levels=2)
    expected = IQModel(dev._description, (0,), decay=False).center(0, 0, math.nan, 0.05, 300.0)
    assert abs(np.mean(seen) - expected) < 4 * math.sqrt(0.5 / 2000)


def test_acquisitions_at_offsets_hear_their_own_windows_of_the_probe():
    # One probe, two windows: one inside it, one that outlasts it and hears
    # the ring-down.
    dev = _device(amplitude=0.05)
    seen: list[list[complex]] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(points: list[complex]) -> bool:
        seen.append(points)
        return False

    @pulse.kernel
    def measure(q):
        r = get_readout_line(q)
        p = probe(r, square(600, 0.05))
        inside = acquire(p, 100, square(300, 1.0))
        after = acquire(p, 400, square(400, 1.0))
        record.submit([inside, after]).result()

    lowered = pulse.compile(measure, quantum_system=dev).lower(dev.qudits[0])
    pulse.simulate(lowered, initial_state=[1, 0], shots_count=2000, seed=6, levels=2)
    model = IQModel(dev._description, (0,), decay=False)
    envelope = [0.05] * 600
    for column, (offset, cycles) in enumerate(((100, 300), (400, 400))):
        signal = ReadoutSignal(envelope, offset, cycles, [1.0] * cycles, True)
        expected = model.center(0, 0, math.nan, 0.05, 300.0, signal=signal)
        mean = np.mean([points[column] for points in seen])
        assert abs(mean - expected) < 4 * math.sqrt(0.5 / 2000)
    # The two windows hear different signals.
    first, second = (
        model.center(
            0, 0, math.nan, 0.05, 300.0, signal=ReadoutSignal(envelope, o, n, [1.0] * n, True)
        )
        for o, n in ((100, 300), (400, 400))
    )
    assert abs(first - second) > 10 * math.sqrt(0.5 / 2000)


def test_a_tone_phase_change_before_a_readout_does_not_turn_its_point():
    dev = _device()
    means = []
    for phase in (0.0, 1.0):
        seen: list[complex] = []

        @pulse.classical(max_latency_ns=0, name="record")
        def record(point: complex) -> bool:
            seen.append(point)  # noqa: B023
            return False

        @pulse.kernel
        def k(q, x: float):
            r = get_readout_line(q)
            shift_phase(r.tone, x)
            record.submit(readout(r, square(600, 0.05))).result()

        lowered = pulse.compile(k, quantum_system=dev).lower(dev.qudits[0], phase)
        pulse.simulate(lowered, initial_state=[1, 0], shots_count=500, seed=9, levels=2)
        means.append(np.mean(seen))
    assert means[0] == pytest.approx(means[1], abs=1e-12)


def test_the_receiver_phase_and_delay_round_trip_through_a_system_file():
    import json

    dev = _device(readout={"phase_rad": 0.25, "delay_ns": 40.0})
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(dev.as_dict())))
    assert back.physical_qudits[0].readout == dev.physical_qudits[0].readout


def _ramp(calibrated, seconds, w):
    # 0.2 rad per hour, a law of one's own.
    return calibrated + 0.2 * seconds / 3600


def test_a_drift_of_the_receiver_phase_turns_the_points_by_its_age():
    from cudaq_pulse.quantum_systems.drift import Drift

    dev = _device(readout={"frequency_hz": 5e9})
    drift = Drift({0: {"readout": {"phase_rad": _ramp}}}, seed=5)
    start = IQModel(dev._description, (0,), decay=False).center(0, 0, 5e9, 0.05, 300.0)
    for hours in (0, 1, 2, 4):
        aged = drift(dev, hours * 3600 * pulse.s)
        readout = aged.true_qudits[0].readout
        assert readout.phase_rad == pytest.approx(0.2 * hours)
        model = IQModel(aged._true_system()._description, (0,), decay=False)
        got = model.center(0, 0, 5e9, 0.05, 300.0)
        assert got == pytest.approx(start * cmath.exp(0.2j * hours), rel=1e-12)
