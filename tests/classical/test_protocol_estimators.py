# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The on-controller calibration estimators against exact results and the
papers' numbers.

Marciniak et al. (arXiv:2602.11912) report T1 = 18.3 +- 4.7 us from the
analytical decay estimator with 50 shots per delay; Berritta et al.
(arXiv:2506.09576) report T1 = 159 us, 68% interval [131, 202] us, after 50
adaptive shots from the prior (3, 450 us) with assignment errors 0.11 and
0.14. The binary search's posterior narrows by the factor its equations
give per shot: from 1 MHz to about 0.37 MHz in 15 shots.
"""

from __future__ import annotations

import decimal
import itertools
import math
from fractions import Fraction

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.controller import OpCounts

# ── Adaptive T1 ─────────────────────────────────────────────────────────────

_K0, _THETA0 = 3.0, 450_000.0  # shape, rate (ns)
_ALPHA, _BETA = 0.11, 0.14


def _p_excited(wait, t1):
    return _BETA + (1 - _ALPHA - _BETA) * math.exp(-wait / t1)


@pytest.mark.parametrize("excited", [0, 1])
def test_the_t1_update_matches_the_exact_posterior_moments(excited):
    wait = 200_000.0
    rates = np.linspace(1e-9, 80e-6, 400_001)
    prior = rates ** (_K0 - 1) * np.exp(-_THETA0 * rates)
    likely = _BETA + (1 - _ALPHA - _BETA) * np.exp(-rates * wait)
    posterior = prior * (likely if excited else 1 - likely)
    mean = np.sum(rates * posterior) / np.sum(posterior)
    variance = np.sum(rates**2 * posterior) / np.sum(posterior) - mean**2
    shape, rate = cal.adaptive_t1_update(_K0, _THETA0, excited, wait, _ALPHA, _BETA)
    assert shape / rate == pytest.approx(mean, rel=1e-6)
    assert shape / rate**2 == pytest.approx(variance, rel=1e-5)


def test_adaptive_t1_reaches_the_papers_interval_in_fifty_shots():
    rng = np.random.default_rng(11)
    rows = 3000
    estimates, shapes, rates = np.empty(rows), np.empty(rows), np.empty(rows)
    for i in range(rows):
        shape, rate = _K0, _THETA0
        for _ in range(50):
            wait = cal.adaptive_t1_wait(shape, rate, 0.51)
            bit = int(rng.random() < _p_excited(wait, 160_000.0))
            shape, rate = cal.adaptive_t1_update(shape, rate, bit, wait, _ALPHA, _BETA)
        estimates[i], shapes[i], rates[i] = rate / shape / 1e3, shape, rate
    median = int(np.argsort(estimates)[rows // 2])
    draws = 1e-3 / rng.gamma(shapes[median], 1.0 / rates[median], 100_000)
    lo, hi = np.quantile(draws, [0.16, 0.84])
    # The paper: 159 us, [131, 202] us; 156 us, [125, 209] us for the
    # reference implementation of the same equations at a true 160 us.
    assert 150 < np.median(estimates) < 163
    assert 118 < lo < 136 and 195 < hi < 222
    assert 0.2 < np.sqrt(np.mean((estimates / 160.0 - 1) ** 2)) < 0.3


# ── Frequency binary search ─────────────────────────────────────────────────


@pytest.mark.parametrize("outcome", [-1, 1])
def test_the_binary_search_update_matches_the_exact_posterior_moments(outcome):
    mean0, sigma0, wait = 30e3, 400e3, 300.0
    offsets = np.linspace(mean0 - 8 * sigma0, mean0 + 8 * sigma0, 200_001)
    prior = np.exp(-0.5 * ((offsets - mean0) / sigma0) ** 2)
    t = wait * 1e-9
    plus = 0.5 + 0.5 * (
        -0.02 + 0.6 * math.exp(-wait / 1e4) * np.sin(2 * np.pi * (offsets - mean0) * t)
    )
    posterior = prior * (plus if outcome == 1 else 1 - plus)
    mean = np.sum(offsets * posterior) / np.sum(posterior)
    variance = np.sum(offsets**2 * posterior) / np.sum(posterior) - mean**2
    found, sigma = cal.binary_search_update(mean0, sigma0, outcome, wait)
    assert found == pytest.approx(mean, rel=1e-6)
    assert sigma**2 == pytest.approx(variance, rel=1e-6)


def test_the_binary_search_wait_and_phase():
    sigma, coherence = 1e6, 10_000.0
    s2 = sigma**2
    expected = (math.sqrt(16 * math.pi**2 * s2 + 1e18 / coherence**2) - 1e9 / coherence) / (
        8 * math.pi**2 * s2
    )
    assert cal.binary_search_wait(sigma, coherence) == pytest.approx(expected * 1e9)
    # The phase puts the estimate on the fringe's steepest point.
    wait = 250.0
    phase = cal.binary_search_phase(40e3, wait)
    assert math.cos(2 * math.pi * 40e3 * wait * 1e-9 + phase) == pytest.approx(0.0, abs=1e-12)


def test_the_binary_search_narrows_as_its_equations_give():
    rng = np.random.default_rng(12)
    rows = 3000
    sigmas, errors = np.empty(rows), np.empty(rows)
    for i in range(rows):
        truth, mean, sigma = rng.normal(0.0, 1e6), 0.0, 1e6
        for _ in range(15):
            wait = cal.binary_search_wait(sigma)
            p = 0.5 + 0.5 * (
                -0.02
                + 0.6 * math.exp(-wait / 1e4) * math.sin(2 * math.pi * (truth - mean) * wait * 1e-9)
            )
            outcome = 1 if rng.random() < p else -1
            mean, sigma = cal.binary_search_update(mean, sigma, outcome, wait)
        sigmas[i], errors[i] = sigma, mean - truth
    # The reference implementation of the same equations: 366 kHz, and an
    # rms error of 647 kHz (the Gaussian posterior's tails are too thin).
    assert 355e3 < np.median(sigmas) < 378e3
    assert 560e3 < np.sqrt(np.mean(errors**2)) < 720e3


# ── Analytical decay estimator ──────────────────────────────────────────────


@pytest.mark.parametrize(("t1", "spacing"), [(18.3e3, 18.3e3), (30e3, 12e3), (5e3, 9e3)])
@pytest.mark.parametrize(("amplitude", "offset"), [(0.9, 0.04), (-0.5, 0.7)])
def test_the_decay_estimator_is_exact_whatever_the_amplitude_and_offset(
    t1, spacing, amplitude, offset
):
    t0 = 16.0
    p = [offset + amplitude * math.exp(-t / t1) for t in (t0, t0 + spacing, t0 + 3 * spacing)]
    estimate, _, ok = cal.decay_time(*p, spacing, 50)
    assert ok and estimate == pytest.approx(t1, rel=1e-12)


def test_the_decay_estimator_reports_points_that_do_not_decay():
    assert cal.decay_time(0.5, 0.5, 0.3, 100.0, 50)[2] is False
    assert cal.decay_time(0.9, 0.5, 0.95, 100.0, 50)[2] is False
    assert cal.decay_time(0.9, 0.5, -1.0, 100.0, 50)[2] is False


def test_the_decay_estimators_spread_matches_the_papers_and_its_own_error():
    rng = np.random.default_rng(13)
    t1 = spacing = 18.3e3
    ts = np.array([16.0, 16.0 + spacing, 16.0 + 3 * spacing])
    p = 0.05 + 0.85 * np.exp(-ts / t1)
    counts = rng.binomial(50, p, (20_000, 3)) / 50
    found = [cal.decay_time(*row, spacing, 50) for row in counts]
    estimates = np.array([t for t, _, ok in found if ok])
    errors = np.array([s for _, s, ok in found if ok])
    assert len(estimates) > 0.99 * len(found)
    lo, median, hi = np.quantile(estimates, [0.16, 0.5, 0.84])
    # The paper's single estimate: 18.3 +- 4.7 us.
    assert 17e3 < median < 19.5e3
    assert 3.5e3 < (hi - lo) / 2 < 7e3
    # The propagated error tracks the spread around the median.
    assert 0.8 < np.median(errors) / ((hi - lo) / 2) < 1.25


# ── Sparse phase estimator ──────────────────────────────────────────────────


@pytest.mark.parametrize("theta0", [-2.5, -0.3, 0.0, 0.7, 2.9])
def test_the_sparse_phase_estimator_is_exact_whatever_the_amplitude_and_offset(theta0):
    a, c = 0.37, 0.48
    p = [a * math.cos(theta0 + d) + c for d in (-math.pi / 2, 0.0, math.pi / 2)]
    theta, _ = cal.sparse_phase(*p, 100)
    assert theta == pytest.approx(theta0, abs=1e-12)


def test_the_sparse_phase_error_matches_its_spread():
    rng = np.random.default_rng(14)
    theta0, shots_count = 0.4, 64
    p = np.array([0.5 - 0.45 * math.cos(theta0 + d) for d in (-math.pi / 2, 0.0, math.pi / 2)])
    counts = rng.binomial(shots_count, p, (20_000, 3)) / shots_count
    found = [cal.sparse_phase(*row, shots_count) for row in counts]
    thetas = np.array([t for t, _ in found])
    assert np.std(thetas) == pytest.approx(np.median([s for _, s in found]), rel=0.15)


def _train_estimate(error, turns):
    # P(1) = (1 - cos R) / 2 for a train that rotates by R.
    rotation = turns * math.pi * (1 + error)
    p = [0.5 - 0.5 * math.cos(rotation * s) for s in (1 - 0.5 / turns, 1.0, 1 + 0.5 / turns)]
    theta, _ = cal.sparse_phase(*p, 64)
    return cal.pi_train_amplitude(1.0, theta, turns)


@pytest.mark.each_value
@pytest.mark.parametrize("error", [-0.02, -0.005, 0.0, 0.01, 0.02])
@pytest.mark.parametrize("turns", [21, 41])
def test_a_pulse_train_corrects_the_amplitude(error, turns):
    assert _train_estimate(error, turns) == pytest.approx(1 / (1 + error), abs=2e-4)


def test_a_pulse_train_captures_errors_below_one_over_its_turns():
    # 41 turns at 2.5% puts the train's phase past pi: the estimate aliases.
    assert abs(_train_estimate(0.025, 41) - 1 / 1.025) > 0.01
    assert _train_estimate(0.025, 21) == pytest.approx(1 / 1.025, abs=5e-4)


@pytest.mark.parametrize("detuning", [-180e3, -60e3, 0.0, 25e3, 200e3])
def test_ramsey_phases_give_the_detuning(detuning):
    wait, mean = 2000.0, 10e3
    phase0 = -2 * math.pi * mean * wait * 1e-9
    p = [
        (1 - math.cos(2 * math.pi * detuning * wait * 1e-9 + phase0 + d)) / 2
        for d in (-math.pi / 2, 0.0, math.pi / 2)
    ]
    theta, _ = cal.sparse_phase(*p, 64)
    assert cal.ramsey_detuning(mean, theta, wait) == pytest.approx(detuning, abs=1e-6)


def test_counting_ones():
    assert cal.count_ones([1, 0, 1, 1, 0]) == 3
    assert cal.count_ones.controller_cost(150) == OpCounts(popcount=5, add=5)


# ── Rounding at the edges of the estimators' domains ────────────────────────


@pytest.mark.parametrize(
    ("shots_count", "error", "message"),
    [
        (0, pulse.InvalidValueError, "must be at least 1, got 0"),
        (-1, pulse.InvalidValueError, "must be at least 1, got -1"),
        (2.5, pulse.InvalidTypeError, "must be an int, got 2.5"),
        (True, pulse.InvalidTypeError, "must be an int, got True"),
    ],
)
def test_the_estimators_refuse_a_shots_count_that_is_no_count(shots_count, error, message):
    with pytest.raises(error, match=f"decay_time: shots_count {message}"):
        cal.decay_time(0.95, 0.75, 0.47, 5_000, shots_count)
    # Points that give no estimate don't hide the count.
    with pytest.raises(error, match=f"decay_time: shots_count {message}"):
        cal.decay_time(0.5, 0.5, 0.3, 5_000, shots_count)
    with pytest.raises(error, match=f"sparse_phase: shots_count {message}"):
        cal.sparse_phase(0.15, 0.15, 0.85, shots_count)


@pytest.mark.parametrize("count", [int, np.int64])
def test_a_shots_count_gives_the_estimates_of_the_docstrings(count):
    p = [0.9 * math.exp(-t / 20_000) + 0.05 for t in (0, 5_000, 15_000)]
    t, sigma, ok = cal.decay_time(*p, 5_000, count(1000))
    assert (round(t), round(sigma), ok) == (20000, 7561, True)
    theta, sigma = cal.sparse_phase(0.15, 0.15, 0.85, shots_count=count(100))
    assert (round(theta, 3), round(sigma, 3)) == (-2.356, 0.072)


def _count_triples(shots_count):
    return itertools.product(range(shots_count + 1), repeat=3)


@pytest.mark.level0
def test_the_sparse_phase_error_of_counts_at_a_fringe_edge():
    # 20, 50 and 50 ones of 50 shots: the error is 0, and written as a
    # difference its variance rounded to -8.4e-19.
    theta, sigma = cal.sparse_phase(20 / 50, 1.0, 1.0, 50)
    assert theta == pytest.approx(-math.pi / 4, abs=1e-15)
    assert 0.0 <= sigma < 1e-15


@pytest.mark.parametrize("shots_count", [12, 25, 50, 100])
def test_the_sparse_phase_estimator_takes_every_count(shots_count):
    n = shots_count
    for minus, zero, plus in _count_triples(n):
        theta, sigma = cal.sparse_phase(minus / n, zero / n, plus / n, n)
        assert -math.pi <= theta <= math.pi and 0.0 <= sigma < math.inf, (minus, zero, plus)


@pytest.mark.parametrize("shots_count", [12, 25])
def test_the_sparse_phase_error_is_the_exact_one_for_every_count(shots_count):
    n = shots_count
    for minus, zero, plus in _count_triples(n):
        p_minus, p_zero, p_plus = Fraction(minus, n), Fraction(zero, n), Fraction(plus, n)
        y = p_minus - p_plus
        x = 2 * p_zero - p_minus - p_plus
        if x == 0 and y == 0:
            continue
        variance = (
            (x + y) ** 2 * p_minus * (1 - p_minus)
            + (y - x) ** 2 * p_plus * (1 - p_plus)
            + 4 * y**2 * p_zero * (1 - p_zero)
        ) / (n * (x * x + y * y) ** 2)
        _, sigma = cal.sparse_phase(minus / n, zero / n, plus / n, n)
        assert sigma == pytest.approx(math.sqrt(variance), rel=1e-9, abs=1e-15), (minus, zero, plus)


@pytest.mark.parametrize("shots_count", [5, 12, 25, 50])
def test_the_decay_estimator_forms_an_estimate_where_the_counts_give_one(shots_count):
    n = shots_count
    for first, second, third in _count_triples(n):
        t, sigma, ok = cal.decay_time(first / n, second / n, third / n, 1000.0, n)
        # c = (p3 - p0) / (p1 - p0), exactly: 0 of 5, 1 of 5 and 3 of 5 put
        # it on 3, and the ratio of the rounded differences just below.
        formed = second != first and 1 < Fraction(third - first, second - first) < 3
        assert ok is formed, (first, second, third)
        if ok:
            assert 0.0 < t < 1000.0 * 2 * n * n and 0.0 <= sigma < math.inf, (first, second, third)


def _exact_t1_update(shape, rate, excited, wait, error_1to0, error_0to1):
    """The moment-matched posterior from its definition, in 120 digits."""
    with decimal.localcontext() as context:
        context.prec = 120
        k, theta, w, e10, e01 = (
            decimal.Decimal(x) for x in (shape, rate, wait, error_1to0, error_0to1)
        )
        decay = ((theta / (theta + w)).ln() * k).exp()
        base, weight = (e01, 1 - e10 - e01) if excited else (1 - e01, e10 + e01 - 1)
        norm = base + weight * decay
        mean = (base * k / theta + weight * k / (theta + w) * decay) / norm
        square = (
            base * k * (k + 1) / theta**2 + weight * k * (k + 1) / (theta + w) ** 2 * decay
        ) / norm
        variance = square - mean * mean
        return float(mean * mean / variance), float(mean / variance)


_PRIORS = [(3.0, 1e5), (60.0, 2.4e6), (0.5, 49.0), (24.2, 2618428.3), (1000.0, 7.0)]
_READOUTS = [(0.0, 0.0), (0.0, 0.25), (0.25, 0.0), (0.03, 0.02), (0.11, 0.14)]


def test_the_t1_update_without_a_wait_is_the_prior_at_every_rate():
    # rate * (1 / rate) is below 1 for one rate in seven; the survival of no
    # wait is 1 all the same.
    rng = np.random.default_rng(21)
    shapes = 10.0 ** rng.uniform(-1, 3, 20_000)
    rates = 10.0 ** rng.uniform(0, 8, 20_000)
    assert sum(float(rate) * (1.0 / float(rate)) != 1.0 for rate in rates) > 1000
    priors = [(3.0, 49.0), (3.0, 1604376.48), (24.2, 2618428.3), *zip(shapes, rates, strict=True)]
    for shape, rate in priors:
        prior = (float(shape), float(rate))
        for excited in (0, 1):
            for error_1to0, error_0to1 in ((0.0, 0.0), (0.0, 0.3), (0.03, 0.02)):
                found = cal.adaptive_t1_update(*prior, excited, 0.0, error_1to0, error_0to1)
                assert found == prior, (prior, excited, error_1to0, error_0to1)


@pytest.mark.parametrize(("shape", "rate"), _PRIORS)
def test_a_1_through_a_readout_that_never_reads_0_as_1_adds_the_wait_to_the_rate(shape, rate):
    # The likelihood is exp(-Gamma wait): Gamma(shape, rate + wait), from
    # waits far below the rate to those whose survival is 0 in a double.
    for exponent in np.arange(-30.0, 120.0, 0.5):
        wait = 10.0 ** float(exponent)
        for error_1to0 in (0.0, 0.25):
            found = cal.adaptive_t1_update(shape, rate, 1, wait, error_1to0, 0.0)
            assert found == (shape, rate + wait), (wait, error_1to0)


@pytest.mark.each_value
@pytest.mark.parametrize(("shape", "rate"), _PRIORS)
@pytest.mark.parametrize("excited", [0, 1])
def test_the_t1_update_is_the_exact_posterior_from_short_waits_to_long(shape, rate, excited):
    # Against 120-digit arithmetic, from waits of 1e-18 of the rate, where
    # the survival is 1 in a double, to 1e14 of it, where it is 0.
    worst = 0.0
    for error_1to0, error_0to1 in _READOUTS:
        if excited and error_0to1 == 0.0:
            continue
        for exponent in np.arange(-18.0, 14.0, 0.25):
            wait = rate * 10.0 ** float(exponent)
            found = cal.adaptive_t1_update(shape, rate, excited, wait, error_1to0, error_0to1)
            exact = _exact_t1_update(shape, rate, excited, wait, error_1to0, error_0to1)
            assert found == pytest.approx(exact, rel=1e-9), (wait, error_1to0, error_0to1)
            worst = max(worst, abs(found[0] / exact[0] - 1.0))
    # The shape is one over a difference from 1: 16 digits less the shape's.
    assert worst < 1e-12 * max(shape, 1.0)


def test_the_t1_update_is_the_exact_posterior_for_random_shots():
    rng = np.random.default_rng(22)
    for _ in range(2000):
        shape = 10.0 ** rng.uniform(-1, 3)
        rate = 10.0 ** rng.uniform(0, 8)
        wait = rate * 10.0 ** rng.uniform(-18, 14)
        excited = int(rng.integers(2))
        error_1to0 = float(rng.choice([0.0, rng.uniform(0, 0.3)]))
        error_0to1 = float(rng.choice([0.0, rng.uniform(0, 0.3)]))
        found = cal.adaptive_t1_update(shape, rate, excited, wait, error_1to0, error_0to1)
        if excited and error_0to1 == 0.0:
            assert found == (shape, rate + wait)
            continue
        exact = _exact_t1_update(shape, rate, excited, wait, error_1to0, error_0to1)
        assert found == pytest.approx(exact, rel=1e-9), (shape, rate, excited, wait)
        # Nothing here is near the shape the variance's floor gives.
        assert found[0] < 1e4


def test_a_0_after_a_short_wait_tends_to_one_more_in_the_shape():
    # The likelihood 1 - exp(-Gamma wait) tends to Gamma wait.
    for error_0to1 in (0.0, 0.25):
        for wait in (1e-3, 1e-9, 1e-10, 10.0**-10.6, 1e-12, 1e-30, 1e-200):
            found = cal.adaptive_t1_update(3.0, 1e5, 0, wait, 0.0, error_0to1)
            assert found == pytest.approx((4.0, 1e5 + wait / 2), rel=1e-12), wait
        # A wait whose ratio to the rate is not a double: the limit itself.
        assert cal.adaptive_t1_update(3.0, 1e5, 0, 5e-324, 0.0, error_0to1) == (4.0, 1e5)


@pytest.mark.parametrize(
    ("excited", "wait", "error_1to0", "error_0to1"),
    [
        (0, 0.0, 0.0, 0.0),  # no wait, and |1> is never read as 0
        (0, 0.0, 0.0, 0.3),
        (1, 0.0, 0.0, 0.0),  # no wait says nothing
        (1, 200.0, 1.0, 0.0),  # the readout never reports 1
        (0, 200.0, 0.0, 1.0),  # the readout never reports 0
        (0, math.inf, 0.03, 0.02),  # the qudit has decayed whatever the rate
        (1, math.inf, 0.03, 0.02),
        (1, math.inf, 0.0, 0.0),
        (0, -5.0, 0.03, 0.02),  # no wait is negative
        (1, -5.0, 0.0, 0.0),
        (0, math.nan, 0.03, 0.02),
        (1, math.nan, 0.0, 0.0),
    ],
)
def test_the_t1_update_keeps_the_prior_of_a_shot_that_says_nothing(
    excited, wait, error_1to0, error_0to1
):
    found = cal.adaptive_t1_update(3.0, 1e5, excited, wait, error_1to0, error_0to1)
    assert found == (3.0, 1e5)


@pytest.mark.parametrize(("shape", "rate"), [(3.0, 0.0), (3.0, -1.0), (0.0, 1e5), (-2.0, 1e5)])
def test_the_t1_update_keeps_a_prior_that_is_no_gamma_distribution(shape, rate):
    assert cal.adaptive_t1_update(shape, rate, 0, 200.0, 0.03, 0.02) == (shape, rate)


def test_the_t1_update_is_finite_and_positive_far_from_the_rate():
    shapes = (1e-3, 1.0, 3.0, 50.0, 1e3, 1e6)
    rates = (1e-6, 64.0, 1.2e5, 1e12)
    waits_per_rate = (0.0, 1e-300, 1e-17, 2e-16, 1e-12, 1e-6, 1.0, 1e3, 1e12, 1e100, 1e290)
    errors = (0.0, 1e-300, 1e-17, 0.03, 0.5, 1.0)
    for shape, rate, excited, per_rate, error_1to0, error_0to1 in itertools.product(
        shapes, rates, (0, 1), waits_per_rate, errors, errors
    ):
        if error_1to0 + error_0to1 > 1.0:
            continue
        found = cal.adaptive_t1_update(
            shape, rate, excited, rate * per_rate, error_1to0, error_0to1
        )
        assert all(math.isfinite(v) and v > 0.0 for v in found), (
            shape,
            rate,
            excited,
            per_rate,
            error_1to0,
            error_0to1,
        )
        assert found[0] <= 1e12


def test_the_binary_search_wait_of_a_narrow_posterior_is_the_coherence_time():
    # Past the width where 16 pi^2 s^2 is lost beside 1/T^2, the wait is T.
    assert cal.binary_search_wait(0.0, 10_000.0) == 10_000.0
    assert cal.binary_search_wait(1e-200, 10_000.0) == 10_000.0
    assert cal.binary_search_wait(1e-4, 10_000.0) == pytest.approx(10_000.0, rel=1e-12)
    # Before that, the first correction: T (1 - 4 pi^2 s^2 T^2).
    narrowed = 1.0 - 4.0 * math.pi**2 * (10.0 * 1e-5) ** 2
    assert cal.binary_search_wait(10.0, 10_000.0) == pytest.approx(10_000.0 * narrowed, rel=1e-11)
