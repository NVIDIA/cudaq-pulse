# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls that take IQ points synthesized from the dispersive readout model."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse
from cudaq_pulse.runtime._calls import IQModel, ReadoutSignal

PI_AMP = math.pi / 20
PLUS = [2**-0.5, 2**-0.5]


def _device(t1_us=0.0, thermal_population=0.0, **readout):
    # 4 photons at 0.05, the amplitude these tests read out at.
    fields = {
        "dispersive_shift_hz": 1e6,
        "linewidth_hz": 2e6,
        "efficiency": 0.5,
        "photons_at_unit_amplitude": 4 / 0.05**2,
    }
    tuned = {k: readout.pop(k) for k in ReadoutPulse._fields if k in readout}
    fields.update(readout)
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=t1_us,
        t2_star_us=0.0,
        thermal_population=thermal_population,
        readout=DispersiveReadout(**fields),
        calibrations={pulse.gates.READOUT: ReadoutPulse(**tuned)},
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


def _centers(dev, amplitude=0.05, duration_ns=None):
    model = IQModel(dev._description, (0,), decay=False)
    tau = duration_ns if duration_ns is not None else 1000 / dev.clock_ghz
    return [model.center(0, k, math.nan, amplitude, tau) for k in (0, 1)]


def _threshold(dev):
    c0, c1 = _centers(dev)
    axis = (c1 - c0) / abs(c1 - c0)
    middle = (c0 + c1) / 2

    @pulse.classical(max_latency_ns=0)
    def discriminate(points: list[complex]) -> pulse.Bits:
        return [int(((points[0] - middle) * axis.conjugate()).real > 0)]

    return discriminate


def _iq_reset(discriminate):
    @pulse.kernel
    def iq_reset(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        result = readout(r, square(1000, 0.05))
        sync(d, r)
        if discriminate.submit([result]).result()[0]:
            drive(d, square(40, PI_AMP))

    return iq_reset


def test_discrimination_errors_match_the_gaussian_overlap():
    dev = _device(photons_at_unit_amplitude=0.4 / 0.05**2)
    q = dev.qudits[0]
    discriminate = _threshold(dev)
    shots_count = 4000
    result = pulse.simulate(
        pulse.compile(_iq_reset(discriminate), quantum_system=dev).lower(q),
        initial_state=PLUS,
        shots_count=shots_count,
        seed=11,
        levels=2,
    )
    c0, c1 = _centers(dev)
    expected = 0.5 * math.erfc(abs(c1 - c0) / 2)  # sigma^2 = 1/2 per quadrature
    assert 0.1 < expected < 0.25
    tolerance = 4 * math.sqrt(expected * (1 - expected) / shots_count)
    wrong = sum(b.probability for b in result.branches if b.calls[0].answer[0] != b.levels[0])
    assert wrong == pytest.approx(expected, abs=tolerance)
    # A wrong answer leaves |1> in place or flips |0> to |1>.
    p1 = float(np.real(result.density_matrix[1, 1]))
    assert p1 == pytest.approx(expected, abs=tolerance)
    assert result.records is not None and len(result.records) == shots_count


def test_iq_points_scale_with_the_readout_amplitude():
    dev = _device(amplitude=0.05)
    q = dev.qudits[0]
    seen: dict[float, list] = {0.05: [], 0.1: []}

    for amplitude in seen:

        @pulse.classical(max_latency_ns=0, name="record")
        def record(point: complex) -> bool:
            seen[amplitude].append(point)  # noqa: B023
            return False

        @pulse.kernel
        def probe(q, a: float):
            r = get_readout_line(q)
            result = readout(r, square(1000, a))
            record.submit(result).result()

        pulse.simulate(
            pulse.compile(probe, quantum_system=dev).lower(q, amplitude),
            shots_count=600,
            seed=5,
            levels=2,
        )

    mean_low = np.mean(seen[0.05])
    mean_high = np.mean(seen[0.1])
    assert abs(mean_high / mean_low) == pytest.approx(2.0, rel=0.1)
    # Left out, the photons at unit amplitude are 4 / A**2 of the READOUT
    # amplitude A: 4 photons at 0.05 here, and at 1.0 without one.
    tau = 1000 / dev.clock_ghz
    stated = IQModel(dev._description, (0,), decay=False)
    derived = IQModel(
        _device(amplitude=0.05, photons_at_unit_amplitude=None)._description, (0,), decay=False
    )
    assert derived.center(0, 0, math.nan, 0.05, tau) == pytest.approx(
        stated.center(0, 0, math.nan, 0.05, tau), rel=1e-12
    )
    free = IQModel(_device(photons_at_unit_amplitude=None)._description, (0,), decay=False)
    assert free.center(0, 0, math.nan, 1.0, tau) == pytest.approx(
        stated.center(0, 0, math.nan, 0.05, tau), rel=1e-12
    )
    assert free.center(0, 0, math.nan, 0.05, tau) == pytest.approx(
        free.center(0, 0, math.nan, 1.0, tau) / 20, rel=1e-12
    )


def test_iq_points_follow_a_readout_amplitude_computed_from_an_answer():
    from cudaq_pulse.classical import emulation

    dev = _device(amplitude=0.05)
    q = dev.qudits[0]
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0)
    def setting(x: float) -> float:
        return 0.2

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    @pulse.kernel
    def probe(q):
        a = setting.submit(0.0).result()
        r = get_readout_line(q)
        record.submit(readout(r, square(1000, a * 0.5))).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(q)
    emulation.emulate(lowered, shots_count=400, outcomes=lambda q, _, rng: 0, seed=2)
    pulse.simulate(lowered, initial_state=[1, 0], shots_count=400, seed=2, levels=2)
    # Played at 0.1, twice the readout's amplitude: the points are twice as far.
    (c0, _), (r0, _) = _centers(dev, amplitude=0.1), _centers(dev, amplitude=0.05)
    assert c0 == pytest.approx(2 * r0)
    assert abs(np.mean(seen[:400]) - c0) < 0.15
    assert abs(np.mean(seen[400:]) - c0) < 0.15


def test_a_readout_the_model_cannot_evaluate_is_an_error():
    dev = _device(amplitude=0.05)
    q = dev.qudits[0]

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        return False

    @pulse.kernel
    def probe(q):
        r = get_readout_line(q)
        record.submit(readout(r, custom_samples([0.05] * 200))).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(q)
    # The receiver samples a custom envelope of constant samples.
    pulse.simulate(lowered, shots_count=10, seed=2, levels=2)
    # A peak amplitude that is not a number is an error.
    message = r"qudit 0 depend on its pulse's peak amplitude, which is not a number"
    with pytest.raises(pulse.UnsupportedError, match=message):
        IQModel(dev._description, (0,), False).center(0, 0, math.nan, math.nan, 500)
    # Without a READOUT amplitude, and photons derived from 1.0, it simulates too.
    plain = _device(photons_at_unit_amplitude=None)
    pulse.simulate(
        pulse.compile(probe, quantum_system=plain).lower(plain.qudits[0]),
        shots_count=10,
        seed=2,
        levels=2,
    )
    # Nor, without a readout frequency, does the frequency; with one, an unknown
    # frequency is an error.
    assert math.isfinite(
        abs(IQModel(_device()._description, (0,), False).center(0, 0, math.nan, 0.1, 500))
    )
    model = IQModel(_device(frequency_hz=7e9)._description, (0,), decay=False)
    message = r"its tone's frequency, .*DispersiveReadout's frequency_hz"
    with pytest.raises(pulse.UnsupportedError, match=message):
        model.center(0, 0, math.nan, 0.1, 500)


def test_an_unstated_resonator_sits_at_the_tone_its_readout_line_starts_at():
    # The readout line starts at the qudit's 5 GHz; the kernel moves its
    # tone 3 MHz up, which detunes the readout from a resonator without a
    # stated frequency as from one stated at 5 GHz.
    from cudaq_pulse.classical import emulation

    dev = _device()
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    @pulse.kernel
    def probe(q):
        r = get_readout_line(q)
        shift_frequency(r.tone, 3e6)
        record.submit(readout(r, square(1000, 0.05))).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(dev.qudits[0])
    emulation.emulate(lowered, shots_count=400, outcomes=lambda q, _, rng: 0, seed=2)
    pulse.simulate(lowered, initial_state=[1, 0], shots_count=400, seed=2, levels=2)
    tau = 1000 / dev.clock_ghz
    stated = IQModel(_device(frequency_hz=5e9)._description, (0,), decay=False)
    expected = stated.center(0, 0, 5e9 + 3e6, 0.05, tau)
    at_tone = _centers(dev)[0]
    assert abs(expected - at_tone) > 0.5
    assert abs(np.mean(seen[:400]) - expected) < 0.15
    assert abs(np.mean(seen[400:]) - expected) < 0.15


def test_the_centers_follow_the_readout_frequency():
    dev = _device(frequency_hz=7e9)
    model = IQModel(dev._description, (0,), decay=False)
    tau = 500.0
    # On resonance with the resonator pulled by |1> (f_r + chi), |1> rings
    # up most; on resonance with |0> (f_r - chi), |0> does.
    on_one = [abs(model.center(0, k, 7e9 + 1e6, 0.05, tau)) for k in (0, 1)]
    on_zero = [abs(model.center(0, k, 7e9 - 1e6, 0.05, tau)) for k in (0, 1)]
    assert on_one[1] > on_one[0]
    assert on_zero[0] > on_zero[1]
    assert on_one[1] == pytest.approx(on_zero[0])


def _window_points(t1_us, mode, thermal=0.0, initial_state=None, shots_count=4000):
    """IQ points and true levels of one readout of 1000 samples, simulated
    with readout=*mode*; the readout starts at time 0."""
    dev = _device(t1_us=t1_us, thermal_population=thermal)
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    @pulse.kernel
    def probe(q):
        r = get_readout_line(q)
        record.submit(readout(r, square(1000, 0.05))).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(dev.qudits[0])
    result = pulse.simulate(
        lowered,
        initial_state=initial_state,
        shots_count=shots_count,
        seed=7,
        levels=2,
        readout=mode,
        branches="sampled",
    )
    window = 1000 / dev.clock_ghz
    true_zero = float(np.mean(np.asarray(result.true_records)[:, 0] == 0))
    return np.array(seen), true_zero, window, _centers(dev, duration_ns=window)


def _window_mean(dev, window, start_one, decay=True):
    """The exact mean point of "model_with_decay" (*decay*, else "model")
    under the receiver, for a readout of *window* ns, flat at 0.05, whose
    qudit is at |1> with probability *start_one* when the window starts:
    per end level, the shots that changed level once in the window are
    drawn at the start's point, or with *decay* ring from the start's field
    to the end's from the cycle the change falls in."""
    model = IQModel(dev._description, (0,), decay=decay)
    response = model._response(0, math.nan, 0.05, window, None, None)
    g, _ = model._ladder(0, 2)
    down, up = g[0][1], g[1][0]
    rate = down + up
    steady = up / rate
    end_one = steady + (start_one - steady) * math.exp(-window * rate)
    step = 1 / dev.clock_ghz
    edges = np.arange(0.0, window + step / 2, step)
    leave = (up, down)
    mean = 0j
    for level, weight in ((0, 1 - end_one), (1, end_one)):
        starts = model.window_starts(0, [1 - end_one, end_one], window)[level]
        changed = 1 - starts[level] if starts else 0.0
        r = leave[1 - level] - leave[level]
        if abs(r * window) > 1e-12:
            chance = (np.exp(-r * edges[:-1]) - np.exp(-r * edges[1:])) / -math.expm1(-r * window)
        else:
            chance = np.full(len(edges) - 1, 1 / (len(edges) - 1))
        moved = (
            sum(
                c * model._switched(response, 1 - level, level, t)
                for c, t in zip(chance, edges[:-1], strict=True)
            )
            if decay
            else model.center(0, 1 - level, math.nan, 0.05, window)
        )
        mean += weight * (
            changed * moved + (1 - changed) * model.center(0, level, math.nan, 0.05, window)
        )
    return mean


def _boxcar(c0, c1, window, t1, p, start_one=1.0):
    """The decay mean of a resonator that follows the qudit at once: P_1
    held over the window, c0 + (c1 - c0) mean P_1(t), with P_1(t) = p +
    (start_one - p) exp(-t / T1)."""
    held = p + (start_one - p) * (t1 / window) * (1 - math.exp(-window / t1))
    return c0 + (c1 - c0) * held


def _close(points, expected, c0, c1):
    """The mean of *points* is *expected*, within 5 standard errors of
    the shots (the noise and the spread of the levels)."""
    spread = math.sqrt(0.5 * 2 + abs(c1 - c0) ** 2 / 4)
    assert abs(np.mean(points) - expected) < 5 * spread / math.sqrt(len(points))


@pytest.mark.parametrize("t1_us", [0.2, 1.0, 5.0])
def test_a_readout_counts_the_relaxation_in_its_window_once(t1_us):
    # T1 0.2 us is short against the 500 ns window, 5 us long.
    t1 = t1_us * 1e3
    model, true_zero, window, (c0, c1) = _window_points(t1_us, "model", initial_state=[0, 1])
    # The true level is taken at the window's end, relaxation in it included.
    lost = 1 - math.exp(-window / t1)
    assert true_zero == pytest.approx(lost, abs=4 * math.sqrt(lost * (1 - lost) / 4000))
    # "model" draws every point at |1>, the level the window started at.
    _close(model, c1, c0, c1)
    # "model_with_decay" relaxes once, at t ~ Exp(T1): the field of |1>
    # until t rings towards |0>'s after.
    decay, true_zero, _, _ = _window_points(t1_us, "model_with_decay", initial_state=[0, 1])
    assert true_zero == pytest.approx(lost, abs=4 * math.sqrt(lost * (1 - lost) / 4000))
    dev = _device(t1_us=t1_us)
    expected = _window_mean(dev, window, 1.0)
    _close(decay, expected, c0, c1)
    # It lies between the two points, and ring-up keeps it off the mean of
    # a resonator that follows the qudit at once by less than the ring time.
    assert 0 < abs(expected - c1) < abs(c1 - c0)


def test_iq_points_follow_the_thermal_population():
    p, t1_us = 0.1, 1.0
    # The thermal mixture is steady: P(|1>) = p at the start and the end.
    model, true_zero, window, (c0, c1) = _window_points(t1_us, "model", thermal=p)
    assert true_zero == pytest.approx(1 - p, abs=4 * math.sqrt(p * (1 - p) / 4000))
    _close(model, (1 - p) * c0 + p * c1, c0, c1)
    dev = _device(t1_us=t1_us, thermal_population=p)
    decay, _, _, _ = _window_points(t1_us, "model_with_decay", thermal=p)
    _close(decay, _window_mean(dev, window, p), c0, c1)
    # From |1>, relaxation towards p: P_1(t) = p + (1 - p) exp(-t / T1).
    model, _, _, _ = _window_points(t1_us, "model", thermal=p, initial_state=[0, 1])
    _close(model, c1, c0, c1)
    decay, _, _, _ = _window_points(t1_us, "model_with_decay", thermal=p, initial_state=[0, 1])
    _close(decay, _window_mean(dev, window, 1.0), c0, c1)


@pytest.mark.parametrize(("t1_us", "p"), [(0.2, 0.0), (1.0, 0.0), (5.0, 0.0), (1.0, 0.1)])
def test_a_fast_resonator_gives_the_held_population(t1_us, p):
    # A resonator that rings in 1/kappa = 0.16 ns follows the qudit at once:
    # "model" gives P_1s c1 + (1 - P_1s) c0, and "model_with_decay"
    # c0 + (c1 - c0) mean P_1(t) over the window.
    dev = _device(t1_us=t1_us, thermal_population=p, linewidth_hz=1e9, dispersive_shift_hz=2e8)
    window, t1 = 500.0, t1_us * 1e3
    c0, c1 = _centers(dev, duration_ns=window)
    for start_one in (1.0, 0.3):
        model = _window_mean(dev, window, start_one, decay=False)
        assert model == pytest.approx(start_one * c1 + (1 - start_one) * c0, abs=1e-9 * abs(c1))
        # With a thermal population the qudit may change level twice in the
        # window (up and back down), which the points leave out: a few 1e-3.
        assert abs(
            _window_mean(dev, window, start_one) - _boxcar(c0, c1, window, t1, p, start_one)
        ) < (6e-3 if p else 2e-3) * abs(c1 - c0)


def test_the_start_of_a_window_is_inferred_from_its_end():
    from types import MappingProxyType

    model = IQModel(_device(t1_us=1.0, thermal_population=0.1)._description, (0,), decay=False)
    window = 500.0
    moved = 1 - math.exp(-window / 1e3)
    # The steady mixture, P(|1>) = 0.1 at both ends.
    starts = model.window_starts(0, [0.9, 0.1], window)
    changed, stayed = 0.1 * 0.9 * moved, 0.9 * (1 - 0.1 * moved)
    assert starts[0] == pytest.approx((stayed / (changed + stayed), changed / (changed + stayed)))
    changed, stayed = 0.9 * 0.1 * moved, 0.1 * (1 - 0.9 * moved)
    assert starts[1] == pytest.approx((changed / (changed + stayed), stayed / (changed + stayed)))
    # A window the end no longer tells the start of starts steady.
    assert model.window_starts(0, [0.5, 0.5], 1e6)[0] == pytest.approx((0.9, 0.1))
    # Three levels: from |2> every end level started at |2>.
    t1 = 1e3
    alone = IQModel(_device(t1_us=1.0)._description, (0,), decay=False)
    one, two = math.exp(-300 / t1), math.exp(-600 / t1)
    ends = [1 - 2 * one + two, 2 * (one - two), two]
    assert ends == pytest.approx([0.0672, 0.384, 0.5488], abs=1e-4)
    for start in alone.window_starts(0, ends, 300.0):
        assert start == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)
    # Without T1 every level started where it ended (no probabilities to draw).
    still = IQModel(_device()._description, (0,), decay=False)
    assert still.window_starts(0, [0.2, 0.3, 0.5], 300.0) == [(), (), ()]
    # The simulation's rates: per transition, or from T1 and the thermal
    # population through the ladder (k (1 - p) / T1 down from k, k p / T1 up to it).
    rates = IQModel._rates(MappingProxyType({(1, 0): 2.0, (0, 1): 50.0, (2, 0): 4.0}), 0.0, 3)
    assert rates == pytest.approx(
        np.array([[-1 / 50e3, 1 / 2e3, 1 / 4e3], [1 / 50e3, -1 / 2e3, 0.0], [0.0, 0.0, -1 / 4e3]])
    )
    assert IQModel._rates(1.0, 0.1, 3) == pytest.approx(
        np.array(
            [[-0.1e-3, 0.9e-3, 0.0], [0.1e-3, -0.9e-3 - 0.2e-3, 1.8e-3], [0.0, 0.2e-3, -1.8e-3]]
        )
    )
    assert not IQModel._rates(0.0, 0.1, 3).any()


@pytest.mark.parametrize("mode", ["ideal", "model", "model_with_decay"])
def test_a_qutrit_that_cascades_in_the_window_is_drawn_from_where_it_started(mode):
    # From |2> with T1 = 1 us over the 500 ns window: 2 -> 1 at 2 / T1 and
    # 1 -> 0 at 1 / T1; most shots end at |1> or |0>, every one started at |2>.
    # The resonator rings in 0.16 ns, so it follows the qudit at once.
    t1_us = 1.0
    t1 = t1_us * 1e3
    dev = _device(t1_us=t1_us, linewidth_hz=1e9, dispersive_shift_hz=2e8)
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return False

    @pulse.kernel
    def probe(q):
        r = get_readout_line(q)
        record.submit(readout(r, square(1000, 0.05))).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(dev.qudits[0])
    result = pulse.simulate(
        lowered,
        initial_state=np.diag([0.0, 0.0, 1.0]).astype(complex),
        shots_count=4000,
        seed=7,
        levels=3,
        readout=mode,
        branches="sampled",
    )
    window = 1000 / dev.clock_ghz
    model = IQModel(dev._description, (0,), decay=False)
    c0, c1, c2 = (model.center(0, k, math.nan, 0.05, window) for k in range(3))
    two = math.exp(-2 * window / t1)
    assert np.mean(np.asarray(result.true_records)[:, 0] == 2) == pytest.approx(
        two, abs=4 * math.sqrt(two * (1 - two) / 4000)
    )
    points = np.array(seen)
    if mode != "model_with_decay":
        expected = c2
    else:
        # The time average over the window of P_2 = e^(-2t/T1),
        # P_1 = 2 (e^(-t/T1) - e^(-2t/T1)) and P_0 the rest.
        one = (t1 / window) * (1 - math.exp(-window / t1))
        held2 = (t1 / (2 * window)) * (1 - two)
        held1 = 2 * (one - held2)
        expected = held2 * c2 + held1 * c1 + (1 - held1 - held2) * c0
    spread = math.sqrt(1.0 + abs(c2 - c0) ** 2 / 4)
    assert abs(np.mean(points) - expected) < 5 * spread / math.sqrt(len(points))


def test_an_integration_past_the_readout_relaxes_the_rest():
    # integration_ns 2000 over a 500 ns readout: a |1> still there at the
    # readout's end may relax in the 1500 ns after it.
    t1_us, tau = 1.0, 2000.0
    t1 = t1_us * 1e3
    dev = _device(t1_us=t1_us, integration_ns=tau)
    model = IQModel(dev._description, (0,), decay=True)
    c0 = model.center(0, 0, math.nan, 0.05, tau)
    c1 = model.center(0, 1, math.nan, 0.05, tau)
    rng = np.random.default_rng(2)
    window = 500.0
    points = [complex(*model.sample(rng, 0, (1, ()), math.nan, 0.05, window)) for _ in range(20000)]
    # E[point] over the relaxation time t = window + Exp(T1), at the cycle it
    # falls in (the receiver changes the qudit's level at a cycle boundary);
    # one past the integration leaves the point of |1>.
    response = model._response(0, math.nan, 0.05, window, None, None)
    held = model.center(0, 1, math.nan, 0.05, window)
    step = 1 / dev.clock_ghz
    edges = np.arange(window, tau + step / 2, step)
    chance = np.exp(-(edges[:-1] - window) / t1) - np.exp(-(edges[1:] - window) / t1)
    expected = (
        sum(p * model._switched(response, 1, 0, t) for p, t in zip(chance, edges[:-1], strict=True))
        + math.exp(-(tau - window) / t1) * held
    )
    assert abs(np.mean(points) - expected) < 0.03 * abs(c1 - c0)
    # Most shots relax after the readout: the mean lies between the two.
    assert 0 < abs(expected - held) < abs(c1 - c0)


def test_iq_calls_need_shots_and_are_seeded():
    dev = _device()
    q = dev.qudits[0]
    lowered = pulse.compile(_iq_reset(_threshold(dev)), quantum_system=dev).lower(q)
    with pytest.raises(ValueError, match="simulate with shots"):
        pulse.simulate(lowered, initial_state=PLUS, levels=2)
    a = pulse.simulate(lowered, initial_state=PLUS, shots_count=50, seed=4, levels=2)
    b = pulse.simulate(lowered, initial_state=PLUS, shots_count=50, seed=4, levels=2)
    assert np.array_equal(a.density_matrix, b.density_matrix)


def test_depletion_time_follows_kappa():
    dev = _device(linewidth_hz=1e6)
    model = IQModel(dev._description, (0,), decay=False)
    kappa = 2 * math.pi * 1e6 * 1e-9
    assert model.depletion_ns(0) == pytest.approx(math.log(100) / kappa)


def test_emulation_draws_iq_points_at_the_reported_levels():
    from cudaq_pulse.classical import emulation

    dev = _device(photons_at_unit_amplitude=10.0 / 0.05**2)
    lowered = pulse.compile(_iq_reset(_threshold(dev)), quantum_system=dev).lower(dev.qudits[0])
    result = emulation.emulate(lowered, shots_count=200, outcomes=lambda q, _, rng: 1, seed=3)
    answers = [traces[0].answer for traces in result.calls]
    assert all(a == [1] for a in answers)  # 5 sigma apart: no errors expected
    points = [traces[0].inputs[0][0] for traces in result.calls]
    _, c1 = _centers(dev)
    assert abs(np.mean(points) - c1) < 0.2


def test_the_17_qudit_twin_separates_its_readout_states():
    from cudaq_pulse.classical import emulation
    from cudaq_pulse.systems import transmon_surface17

    dev = transmon_surface17()
    q = dev.qudits[0]
    model = IQModel(dev._description, (0,), decay=False)
    given = dev.physical_qudits[0].readout
    tau = float(dev.qudits[0].get_calibration(pulse.gates.READOUT).integration_ns)
    c0, c1 = (model.center(0, k, given.frequency_hz, 1.0, tau) for k in (0, 1))
    assert abs(c1 - c0) > 3  # a high-fidelity single-shot readout

    @pulse.classical(name="transmon_surface17_iq", max_latency_ns=0)
    def record(points: list[complex]) -> pulse.Bits:
        return [0]

    @pulse.kernel
    def probe(q):
        r = get_readout_line(q)
        result = readout(r, square(400, 0.1))
        record.submit([result]).result()

    lowered = pulse.compile(probe, quantum_system=dev).lower(q)
    result = emulation.emulate(lowered, shots_count=200, outcomes=lambda q, _, rng: 0, seed=1)
    points = [traces[0].inputs[0][0] for traces in result.calls]
    assert all(math.isfinite(p.real) and math.isfinite(p.imag) for p in points)
    # The readout line's own tone is at the resonator, so the points gather
    # at the |0> point of this readout: 200 ns, integrated over the 400 ns window.
    driven = ReadoutSignal([0.1] * 400, 0, 400, None, False)
    expected = model.center(0, 0, given.frequency_hz, 0.1, 200.0, signal=driven)
    assert abs(np.mean(points) - expected) < 0.25
